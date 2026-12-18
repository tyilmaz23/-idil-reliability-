from __future__ import annotations

from dataclasses import dataclass
from math import log

import torch
from torch import nn
from torch.nn import functional


@dataclass(frozen=True)
class PEGSWLSOutput:
    """Auditable outputs from Prequential Evidence-Gated Shock-Wear Survival."""

    fused_logits: torch.Tensor
    wear_logits: torch.Tensor
    shock_logits: torch.Tensor
    fused_survival: torch.Tensor
    wear_survival: torch.Tensor
    shock_survival: torch.Tensor
    shock_gate: torch.Tensor
    wear_state: torch.Tensor
    shock_state: torch.Tensor
    wear_evidence: torch.Tensor
    shock_evidence: torch.Tensor
    wear_trajectory: torch.Tensor
    shock_trajectory: torch.Tensor
    gate_trajectory: torch.Tensor


def _survival_to_hazard_logits(
    survival: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Convert survival at increasing bin edges into conditional hazard logits."""

    bounded = survival.clamp(epsilon, 1.0)
    previous = torch.cat([torch.ones_like(bounded[:, :1]), bounded[:, :-1]], dim=1)
    hazard = 1.0 - bounded / previous
    return torch.logit(hazard.clamp(epsilon, 1.0 - epsilon))


def _bernoulli_entropy(probability: torch.Tensor, epsilon: float) -> torch.Tensor:
    probability = probability.clamp(epsilon, 1.0 - epsilon)
    return -(probability * torch.log(probability) + (1.0 - probability) * torch.log1p(-probability))


class PositiveLinear(nn.Module):
    """Linear map with non-negative weights for monotone risk effects."""

    def __init__(self, input_dim: int, output_dim: int = 1):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.raw_weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = functional.softplus(self.raw_weight) / self.raw_weight.shape[1]
        return functional.linear(inputs, weight, self.bias)


class MaskedSharedPrivateEncoder(nn.Module):
    """Separate cross-model SMART signals from model-specific sensor channels."""

    def __init__(
        self,
        input_dim: int,
        context_dim: int,
        common_feature_dim: int,
        num_groups: int,
    ):
        super().__init__()
        if not 1 <= common_feature_dim <= input_dim:
            raise ValueError("common_feature_dim must be in [1, input_dim]")
        if num_groups < 0:
            raise ValueError("num_groups cannot be negative")
        self.input_dim = input_dim
        self.common_feature_dim = common_feature_dim
        self.private_feature_dim = input_dim - common_feature_dim
        self.num_groups = num_groups
        self.common_encoder = nn.Sequential(
            nn.Linear(2 * common_feature_dim, context_dim),
            nn.Tanh(),
        )
        if self.private_feature_dim:
            self.private_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(2 * self.private_feature_dim, context_dim),
                nn.Tanh(),
            )
        else:
            self.private_encoder = None
        group_dim = max(2, context_dim // 4) if num_groups else 0
        self.group_embedding = nn.Embedding(num_groups + 1, group_dim) if num_groups else None
        fusion_dim = context_dim + (context_dim if self.private_encoder else 0) + group_dim
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, context_dim), nn.Tanh())

    def forward(
        self,
        features: torch.Tensor,
        sensor_mask: torch.Tensor | None,
        group_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError("features must have shape [batch, input_dim]")
        if sensor_mask is None:
            sensor_mask = torch.ones_like(features)
        if sensor_mask.shape != features.shape:
            raise ValueError("sensor_mask must match features")
        mask = sensor_mask.to(dtype=features.dtype).clamp(0.0, 1.0)
        values = torch.nan_to_num(features) * mask
        common = torch.cat(
            [values[:, : self.common_feature_dim], mask[:, : self.common_feature_dim]],
            dim=-1,
        )
        encoded = [self.common_encoder(common)]
        if self.private_encoder is not None:
            private = torch.cat(
                [values[:, self.common_feature_dim :], mask[:, self.common_feature_dim :]],
                dim=-1,
            )
            encoded.append(self.private_encoder(private))
        if self.group_embedding is not None:
            if group_ids is None:
                group_ids = torch.full(
                    (features.shape[0],),
                    self.num_groups,
                    dtype=torch.long,
                    device=features.device,
                )
            group_ids = group_ids.to(device=features.device, dtype=torch.long).reshape(-1)
            if group_ids.shape[0] != features.shape[0]:
                raise ValueError("group_ids must contain one id per batch row")
            if bool(((group_ids < 0) | (group_ids > self.num_groups)).any()):
                raise ValueError("group_ids contains an out-of-range id")
            encoded.append(self.group_embedding(group_ids))
        return self.fusion(torch.cat(encoded, dim=-1))


class CoupledShockWearCell(nn.Module):
    """Monotone wear memory coupled to an elapsed-time-decaying shock memory."""

    def __init__(self, context_dim: int, wear_dim: int, shock_dim: int, minimum_scale: float):
        super().__init__()
        self.minimum_scale = minimum_scale
        self.coupling_enabled = True
        self.monotone_wear = True
        self.shock_decay_enabled = True
        self.initial_wear = nn.Linear(context_dim, wear_dim)
        self.initial_shock = nn.Linear(context_dim, shock_dim)
        self.wear_rate = nn.Linear(context_dim * 2 + shock_dim, wear_dim)
        self.shock_decay = nn.Linear(context_dim + wear_dim, shock_dim)
        self.shock_impulse = nn.Linear(context_dim * 2 + wear_dim, shock_dim)

    def initialize(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            functional.softplus(self.initial_wear(context)),
            functional.softplus(self.initial_shock(context)),
        )

    def forward(
        self,
        context: torch.Tensor,
        innovation: torch.Tensor,
        elapsed: torch.Tensor,
        wear_state: torch.Tensor,
        shock_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        elapsed = elapsed.clamp_min(0.0).unsqueeze(-1)
        innovation_magnitude = innovation.abs()
        coupled_shock = shock_state if self.coupling_enabled else torch.zeros_like(shock_state)
        raw_rate=self.wear_rate(torch.cat([context, innovation_magnitude, coupled_shock], dim=-1))
        wear_rate=functional.softplus(raw_rate) if self.monotone_wear else raw_rate
        next_wear = wear_state + elapsed * wear_rate
        coupled_wear = next_wear if self.coupling_enabled else torch.zeros_like(next_wear)
        decay = (
            functional.softplus(self.shock_decay(torch.cat([context, coupled_wear], dim=-1)))
            + self.minimum_scale
        )
        impulse_scale = functional.softplus(
            self.shock_impulse(torch.cat([context, innovation_magnitude, coupled_wear], dim=-1))
        )
        # A repeated identical observation cannot create a synthetic shock through bias.
        impulse = impulse_scale * innovation_magnitude.mean(dim=-1, keepdim=True)
        retained=shock_state * torch.exp(-decay * elapsed) if self.shock_decay_enabled else shock_state
        next_shock = retained + impulse
        return next_wear, next_shock


class PrequentialEvidenceGatedShockWearSurvival(nn.Module):
    """PEG-SWLS: causal shock/wear dynamics with evidence-weighted survival fusion."""

    def __init__(
        self,
        input_dim: int,
        bin_edges_days: tuple[float, ...],
        common_feature_dim: int | None = None,
        num_groups: int = 0,
        context_dim: int = 32,
        wear_dim: int = 16,
        shock_dim: int = 16,
        time_scale_days: float = 30.0,
        evidence_half_life_days: float = 90.0,
        evidence_temperature: float = 1.0,
        sensor_evidence_weight: float = 0.25,
        uncertainty_penalty: float = 0.05,
        minimum_scale: float = 1e-5,
        survival_evidence_weight: float = 1.0,
    ):
        super().__init__()
        if not bin_edges_days or tuple(sorted(bin_edges_days)) != bin_edges_days:
            raise ValueError("bin_edges_days must be a non-empty increasing tuple")
        if time_scale_days <= 0 or evidence_half_life_days <= 0:
            raise ValueError("time scales must be positive")
        if evidence_temperature <= 0 or minimum_scale <= 0:
            raise ValueError("evidence_temperature and minimum_scale must be positive")
        if sensor_evidence_weight < 0 or uncertainty_penalty < 0:
            raise ValueError("evidence weights cannot be negative")
        common_feature_dim = common_feature_dim or input_dim
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.wear_dim = wear_dim
        self.shock_dim = shock_dim
        self.time_scale_days = time_scale_days
        self.evidence_half_life = evidence_half_life_days / time_scale_days
        self.evidence_temperature = evidence_temperature
        self.sensor_evidence_weight = sensor_evidence_weight
        self.uncertainty_penalty = uncertainty_penalty
        self.survival_evidence_weight = survival_evidence_weight
        self.minimum_scale = minimum_scale
        self.encoder = MaskedSharedPrivateEncoder(
            input_dim, context_dim, common_feature_dim, num_groups
        )
        self.cell = CoupledShockWearCell(context_dim, wear_dim, shock_dim, minimum_scale)

        self.wear_risk = PositiveLinear(wear_dim)
        self.wear_log_scale = nn.Parameter(torch.tensor(1.0))
        self.wear_raw_shape = nn.Parameter(torch.tensor(0.5))
        self.shock_base_from_wear = PositiveLinear(wear_dim)
        self.shock_amplitude = PositiveLinear(shock_dim)
        self.shock_decay = nn.Linear(wear_dim + shock_dim, 1)
        self.wear_innovation_scale = nn.Linear(wear_dim, 1)
        self.shock_innovation_scale = nn.Linear(shock_dim, 1)
        self.gate_prior = nn.Linear(wear_dim + shock_dim + context_dim, 1)

        edges = torch.tensor(bin_edges_days, dtype=torch.float32) / time_scale_days
        self.register_buffer("horizon_edges", edges)

    def _wear_survival(self, wear_state: torch.Tensor, horizons: torch.Tensor) -> torch.Tensor:
        horizons = horizons.clamp_min(0.0)
        scale = (
            functional.softplus(self.wear_log_scale - self.wear_risk(wear_state))
            + self.minimum_scale
        )
        shape = 1.0 + functional.softplus(self.wear_raw_shape)
        # Compute the capped Weibull cumulative hazard in log space. Evaluating
        # ``pow`` first and clamping afterwards can yield a finite survival but an
        # ``inf * 0 = NaN`` gradient once the learned shape or risk becomes large.
        positive_horizons = horizons.clamp_min(self.minimum_scale)
        log_cumulative_hazard = shape * (torch.log(positive_horizons) - torch.log(scale))
        cumulative_hazard = torch.exp(log_cumulative_hazard.clamp_max(log(60.0)))
        cumulative_hazard = torch.where(
            horizons > 0.0, cumulative_hazard, torch.zeros_like(cumulative_hazard)
        )
        return torch.exp(-cumulative_hazard)

    def _shock_survival(
        self,
        wear_state: torch.Tensor,
        shock_state: torch.Tensor,
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        horizons = horizons.clamp_min(0.0)
        base_rate = functional.softplus(self.shock_base_from_wear(wear_state))
        amplitude = functional.softplus(self.shock_amplitude(shock_state))
        decay = (
            functional.softplus(self.shock_decay(torch.cat([wear_state, shock_state], dim=-1)))
            + self.minimum_scale
        )
        cap_log = log(60.0)
        tiny = torch.finfo(wear_state.dtype).tiny
        positive_horizons = horizons.clamp_min(tiny)

        # These terms are mathematically identical to the original shock
        # cumulative hazard, but products are capped before exponentiation.
        # ``expm1`` also avoids cancellation when decay * horizon is small.
        base_log_hazard = torch.log(base_rate.clamp_min(tiny)) + torch.log(positive_horizons)
        base_hazard = torch.exp(base_log_hazard.clamp_max(cap_log))
        scaled_horizon = decay * horizons
        transient_numerator = -torch.expm1(-scaled_horizon)
        transient_log_hazard = (
            torch.log(amplitude.clamp_min(tiny))
            + torch.log(transient_numerator.clamp_min(tiny))
            - torch.log(decay)
        )
        transient_hazard = torch.exp(transient_log_hazard.clamp_max(cap_log))
        positive = horizons > 0.0
        base_hazard = torch.where(positive, base_hazard, torch.zeros_like(base_hazard))
        transient_hazard = torch.where(
            positive, transient_hazard, torch.zeros_like(transient_hazard)
        )
        cumulative_hazard = (base_hazard + transient_hazard).clamp_max(60.0)
        return torch.exp(-cumulative_hazard)

    def _update_evidence(
        self,
        wear_state: torch.Tensor,
        shock_state: torch.Tensor,
        innovation: torch.Tensor,
        elapsed: torch.Tensor,
        wear_evidence: torch.Tensor,
        shock_evidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        horizon = elapsed.clamp_min(0.0).unsqueeze(-1)
        wear_survival = self._wear_survival(wear_state, horizon)
        shock_survival = self._shock_survival(wear_state, shock_state, horizon)
        wear_entropy = _bernoulli_entropy(1.0 - wear_survival, self.minimum_scale)
        shock_entropy = _bernoulli_entropy(1.0 - shock_survival, self.minimum_scale)

        # This is the same RMS innovation magnitude as sqrt(mean(square)), but
        # vector_norm defines the valid zero subgradient for repeated observations.
        magnitude = torch.linalg.vector_norm(innovation, dim=-1, keepdim=True) / (
            innovation.shape[-1] ** 0.5
        )
        wear_scale = (
            functional.softplus(self.wear_innovation_scale(wear_state)) + self.minimum_scale
        )
        shock_scale = (
            functional.softplus(self.shock_innovation_scale(shock_state)) + self.minimum_scale
        )
        wear_sensor_score = -torch.log(wear_scale) - 0.5 * (magnitude / wear_scale).square()
        shock_sensor_score = -torch.log(shock_scale) - 0.5 * (magnitude / shock_scale).square()

        retention = torch.exp(-log(2.0) * horizon / self.evidence_half_life)
        wear_increment = (
            self.survival_evidence_weight * torch.log(wear_survival.clamp_min(self.minimum_scale))
            + self.sensor_evidence_weight * wear_sensor_score
            - self.uncertainty_penalty * wear_entropy
        )
        shock_increment = (
            self.survival_evidence_weight * torch.log(shock_survival.clamp_min(self.minimum_scale))
            + self.sensor_evidence_weight * shock_sensor_score
            - self.uncertainty_penalty * shock_entropy
        )
        return (
            retention * wear_evidence + wear_increment,
            retention * shock_evidence + shock_increment,
        )

    def _gate(
        self,
        wear_state: torch.Tensor,
        shock_state: torch.Tensor,
        context: torch.Tensor,
        wear_evidence: torch.Tensor,
        shock_evidence: torch.Tensor,
    ) -> torch.Tensor:
        prior = self.gate_prior(torch.cat([wear_state, shock_state, context], dim=-1))
        log_evidence_ratio = (shock_evidence - wear_evidence) / self.evidence_temperature
        return torch.sigmoid(prior + log_evidence_ratio)

    def _validate_inputs(
        self,
        features: torch.Tensor,
        timespans: torch.Tensor,
        lengths: torch.Tensor,
        sensor_mask: torch.Tensor | None,
    ) -> None:
        if features.ndim != 3 or timespans.shape != features.shape[:2]:
            raise ValueError("Expected features [B,L,D] and timespans [B,L]")
        if features.shape[-1] != self.input_dim:
            raise ValueError("Unexpected feature dimension")
        if lengths.ndim != 1 or lengths.shape[0] != features.shape[0]:
            raise ValueError("lengths must contain one value per batch row")
        if bool(((lengths < 1) | (lengths > features.shape[1])).any()):
            raise ValueError("lengths contains an out-of-range value")
        if sensor_mask is not None and sensor_mask.shape != features.shape:
            raise ValueError("sensor_mask must match features")

    def forward_components(
        self,
        features: torch.Tensor,
        timespans: torch.Tensor,
        lengths: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        *,
        record_trajectories: bool = True,
    ) -> PEGSWLSOutput:
        self._validate_inputs(features, timespans, lengths, sensor_mask)
        batch, steps, _ = features.shape
        device_lengths = lengths.to(features.device)
        wear = features.new_zeros((batch, self.wear_dim))
        shock = features.new_zeros((batch, self.shock_dim))
        wear_evidence = features.new_zeros((batch, 1))
        shock_evidence = features.new_zeros((batch, 1))
        previous_context = features.new_zeros((batch, self.context_dim))
        gate = features.new_full((batch, 1), 0.5)
        wear_history: list[torch.Tensor] | None = [] if record_trajectories else None
        shock_history: list[torch.Tensor] | None = [] if record_trajectories else None
        gate_history: list[torch.Tensor] | None = [] if record_trajectories else None

        for step in range(steps):
            token_mask = None if sensor_mask is None else sensor_mask[:, step]
            context = self.encoder(features[:, step], token_mask, group_ids)
            valid = (step < device_lengths).unsqueeze(-1)
            if step == 0:
                candidate_wear, candidate_shock = self.cell.initialize(context)
                candidate_wear_evidence = wear_evidence
                candidate_shock_evidence = shock_evidence
            else:
                innovation = context - previous_context
                candidate_wear_evidence, candidate_shock_evidence = self._update_evidence(
                    wear,
                    shock,
                    innovation,
                    timespans[:, step],
                    wear_evidence,
                    shock_evidence,
                )
                candidate_wear, candidate_shock = self.cell(
                    context,
                    innovation,
                    timespans[:, step],
                    wear,
                    shock,
                )
            candidate_gate = self._gate(
                candidate_wear,
                candidate_shock,
                context,
                candidate_wear_evidence,
                candidate_shock_evidence,
            )
            wear = torch.where(valid, candidate_wear, wear)
            shock = torch.where(valid, candidate_shock, shock)
            wear_evidence = torch.where(valid, candidate_wear_evidence, wear_evidence)
            shock_evidence = torch.where(valid, candidate_shock_evidence, shock_evidence)
            gate = torch.where(valid, candidate_gate, gate)
            previous_context = torch.where(valid, context, previous_context)
            if wear_history is not None:
                wear_history.append(wear)
                shock_history.append(shock)
                gate_history.append(gate)

        horizons = self.horizon_edges.unsqueeze(0)
        wear_survival = self._wear_survival(wear, horizons)
        shock_survival = self._shock_survival(wear, shock, horizons)
        fused_survival = gate * shock_survival + (1.0 - gate) * wear_survival
        wear_logits = _survival_to_hazard_logits(wear_survival, self.minimum_scale)
        shock_logits = _survival_to_hazard_logits(shock_survival, self.minimum_scale)
        fused_logits = _survival_to_hazard_logits(fused_survival, self.minimum_scale)
        return PEGSWLSOutput(
            fused_logits=fused_logits,
            wear_logits=wear_logits,
            shock_logits=shock_logits,
            fused_survival=fused_survival,
            wear_survival=wear_survival,
            shock_survival=shock_survival,
            shock_gate=gate,
            wear_state=wear,
            shock_state=shock,
            wear_evidence=wear_evidence,
            shock_evidence=shock_evidence,
            wear_trajectory=(
                torch.stack(wear_history, dim=1)
                if wear_history is not None
                else wear.unsqueeze(1)
            ),
            shock_trajectory=(
                torch.stack(shock_history, dim=1)
                if shock_history is not None
                else shock.unsqueeze(1)
            ),
            gate_trajectory=(
                torch.stack(gate_history, dim=1)
                if gate_history is not None
                else gate.unsqueeze(1)
            ),
        )

    def forward(
        self,
        features: torch.Tensor,
        timespans: torch.Tensor,
        lengths: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_components(
            features, timespans, lengths, sensor_mask, group_ids
        ).fused_logits


def peg_swls_loss(
    output: PEGSWLSOutput,
    duration_bins: torch.Tensor,
    event_observed: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    wear_weight: float = 0.15,
    shock_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Censor-aware fused likelihood plus expert-identifiability objectives."""

    from .losses import discrete_time_nll

    if wear_weight < 0 or shock_weight < 0:
        raise ValueError("expert loss weights cannot be negative")
    fused = discrete_time_nll(output.fused_logits, duration_bins, event_observed, sample_weight)
    wear = discrete_time_nll(output.wear_logits, duration_bins, event_observed, sample_weight)
    shock = discrete_time_nll(output.shock_logits, duration_bins, event_observed, sample_weight)
    gate_entropy = _bernoulli_entropy(
        output.shock_gate, torch.finfo(output.shock_gate.dtype).eps
    ).mean()
    total = fused + wear_weight * wear + shock_weight * shock
    return total, {
        "fused_nll": fused,
        "wear_nll": wear,
        "shock_nll": shock,
        "gate_entropy": gate_entropy,
    }
