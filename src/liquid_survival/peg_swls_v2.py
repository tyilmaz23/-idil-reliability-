from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .losses import discrete_time_nll
from .peg_swls import (
    PrequentialEvidenceGatedShockWearSurvival,
    _bernoulli_entropy,
)


@dataclass(frozen=True)
class PEGSWLSV2Output:
    """Auditable outputs from the combined PEG-SWLS v2 candidate."""

    fused_logits: torch.Tensor
    mechanistic_logits: torch.Tensor
    wear_logits: torch.Tensor
    shock_logits: torch.Tensor
    fused_survival: torch.Tensor
    mechanistic_survival: torch.Tensor
    wear_survival: torch.Tensor
    shock_survival: torch.Tensor
    shock_gate: torch.Tensor
    residual_logits: torch.Tensor
    wear_state: torch.Tensor
    shock_state: torch.Tensor
    wear_evidence: torch.Tensor
    shock_evidence: torch.Tensor
    wear_trajectory: torch.Tensor
    shock_trajectory: torch.Tensor
    gate_trajectory: torch.Tensor


class HorizonGatedResidualShockWearSurvival(
    PrequentialEvidenceGatedShockWearSurvival
):
    """PEG-SWLS v2 with horizon routing and a bounded hazard correction.

    The v1 causal shock/wear states and prequential evidence are retained. V2
    routes conditional hazards at each horizon, which permits short- and
    long-horizon specialization while preserving a valid survival curve. A
    bounded residual logit corrector can repair misspecification without
    replacing the mechanistic prediction.
    """

    def __init__(
        self,
        *args,
        horizon_conditioned_gate: bool = True,
        residual_hazard_enabled: bool = True,
        residual_hidden_dim: int = 32,
        residual_logit_limit: float = 1.0,
        evidence_enabled: bool = True,
        fixed_gate: float | None = None,
        expert_mode: str = "both",
        coupling_enabled: bool = True,
        unit_time_gaps: bool = False,
        logit_fusion: bool = False,
        monotone_wear: bool = True,
        shock_decay_enabled: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if residual_hidden_dim < 1:
            raise ValueError("residual_hidden_dim must be positive")
        if residual_logit_limit < 0:
            raise ValueError("residual_logit_limit cannot be negative")
        self.horizon_conditioned_gate = horizon_conditioned_gate
        self.residual_hazard_enabled = residual_hazard_enabled
        self.residual_logit_limit = residual_logit_limit
        self.evidence_enabled = evidence_enabled
        self.fixed_gate = fixed_gate
        self.expert_mode = expert_mode
        self.cell.coupling_enabled = coupling_enabled
        self.cell.monotone_wear = monotone_wear
        self.cell.shock_decay_enabled = shock_decay_enabled
        self.unit_time_gaps = unit_time_gaps
        self.logit_fusion = logit_fusion
        if expert_mode not in {"both", "wear", "shock"}:
            raise ValueError("expert_mode must be both, wear or shock")
        bins = int(self.horizon_edges.numel())
        gate_input_dim = self.wear_dim + self.shock_dim + self.context_dim
        self.gate_prior = nn.Linear(gate_input_dim, bins)
        # softplus(0.5413...) is approximately one, so prequential evidence
        # initially has the same scale as v1 at every horizon.
        self.raw_evidence_sensitivity = nn.Parameter(torch.full((bins,), 0.54132485))
        residual_input_dim = self.wear_dim + self.shock_dim + bins
        self.residual_network = nn.Sequential(
            nn.Linear(residual_input_dim, residual_hidden_dim),
            nn.Tanh(),
            nn.Linear(residual_hidden_dim, bins),
        )

    def _shock_survival(self,wear_state,shock_state,horizons):
        if getattr(self,"expert_mode","both")=="shock":
            wear_state=torch.zeros_like(wear_state)
        return super()._shock_survival(wear_state,shock_state,horizons)

    def _gate(
        self,
        wear_state: torch.Tensor,
        shock_state: torch.Tensor,
        context: torch.Tensor,
        wear_evidence: torch.Tensor,
        shock_evidence: torch.Tensor,
    ) -> torch.Tensor:
        prior = self.gate_prior(torch.cat([wear_state, shock_state, context], dim=-1))
        evidence_ratio = (shock_evidence - wear_evidence) / self.evidence_temperature
        if not self.evidence_enabled:
            evidence_ratio = torch.zeros_like(evidence_ratio)
        sensitivity = torch.nn.functional.softplus(self.raw_evidence_sensitivity).unsqueeze(0)
        gate = torch.sigmoid(prior + evidence_ratio * sensitivity)
        if not self.horizon_conditioned_gate:
            gate = gate.mean(dim=1, keepdim=True).expand_as(gate)
        if self.fixed_gate is not None:
            gate = torch.full_like(gate, self.fixed_gate)
        if self.expert_mode == "wear":
            gate = torch.zeros_like(gate)
        elif self.expert_mode == "shock":
            gate = torch.ones_like(gate)
        return gate

    def forward_components(
        self,
        features: torch.Tensor,
        timespans: torch.Tensor,
        lengths: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        *,
        record_trajectories: bool = True,
    ) -> PEGSWLSV2Output:
        if self.unit_time_gaps:
            timespans = torch.ones_like(timespans)
            timespans[:, 0] = 0.0
        base = super().forward_components(
            features,
            timespans,
            lengths,
            sensor_mask=sensor_mask,
            group_ids=group_ids,
            record_trajectories=record_trajectories,
        )
        epsilon = self.minimum_scale
        wear_hazard = torch.sigmoid(base.wear_logits)
        shock_hazard = torch.sigmoid(base.shock_logits)
        mechanistic_hazard = (
            base.shock_gate * shock_hazard + (1.0 - base.shock_gate) * wear_hazard
        ).clamp(epsilon, 1.0 - epsilon)
        mechanistic_logits = torch.logit(mechanistic_hazard)
        if self.logit_fusion:
            mechanistic_logits = (base.shock_gate * base.shock_logits
                                  + (1.0 - base.shock_gate) * base.wear_logits)
            mechanistic_hazard = torch.sigmoid(mechanistic_logits)
        mechanistic_survival = torch.cumprod(1.0 - mechanistic_hazard, dim=1)

        residual_inputs = torch.cat(
            [base.wear_state, base.shock_state, base.shock_gate], dim=-1
        )
        raw_residual = self.residual_network(residual_inputs)
        residual_logits = self.residual_logit_limit * torch.tanh(raw_residual)
        if not self.residual_hazard_enabled:
            residual_logits = torch.zeros_like(residual_logits)
        fused_logits = mechanistic_logits + residual_logits
        fused_survival = torch.cumprod(1.0 - torch.sigmoid(fused_logits), dim=1)
        return PEGSWLSV2Output(
            fused_logits=fused_logits,
            mechanistic_logits=mechanistic_logits,
            wear_logits=base.wear_logits,
            shock_logits=base.shock_logits,
            fused_survival=fused_survival,
            mechanistic_survival=mechanistic_survival,
            wear_survival=base.wear_survival,
            shock_survival=base.shock_survival,
            shock_gate=base.shock_gate,
            residual_logits=residual_logits,
            wear_state=base.wear_state,
            shock_state=base.shock_state,
            wear_evidence=base.wear_evidence,
            shock_evidence=base.shock_evidence,
            wear_trajectory=base.wear_trajectory,
            shock_trajectory=base.shock_trajectory,
            gate_trajectory=base.gate_trajectory,
        )


def peg_swls_v2_loss(
    output: PEGSWLSV2Output,
    duration_bins: torch.Tensor,
    event_observed: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    wear_weight: float = 0.05,
    shock_weight: float = 0.05,
    gate_balance_weight: float = 0.005,
    residual_penalty_weight: float = 0.001,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Censor-aware v2 objective before the optional IPCW-Brier term."""

    for name, value in (
        ("wear_weight", wear_weight),
        ("shock_weight", shock_weight),
        ("gate_balance_weight", gate_balance_weight),
        ("residual_penalty_weight", residual_penalty_weight),
    ):
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
    fused = discrete_time_nll(
        output.fused_logits, duration_bins, event_observed, sample_weight
    )
    mechanistic = discrete_time_nll(
        output.mechanistic_logits, duration_bins, event_observed, sample_weight
    )
    wear = discrete_time_nll(
        output.wear_logits, duration_bins, event_observed, sample_weight
    )
    shock = discrete_time_nll(
        output.shock_logits, duration_bins, event_observed, sample_weight
    )
    gate_entropy = _bernoulli_entropy(
        output.shock_gate, torch.finfo(output.shock_gate.dtype).eps
    ).mean()
    gate_balance = (output.shock_gate.mean() - 0.5).square()
    residual_penalty = output.residual_logits.square().mean()
    total = (
        fused
        + wear_weight * wear
        + shock_weight * shock
        + gate_balance_weight * gate_balance
        + residual_penalty_weight * residual_penalty
    )
    return total, {
        "fused_nll": fused,
        "mechanistic_nll": mechanistic,
        "wear_nll": wear,
        "shock_nll": shock,
        "gate_entropy": gate_entropy,
        "gate_balance": gate_balance,
        "residual_penalty": residual_penalty,
    }
