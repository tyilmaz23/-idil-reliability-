from __future__ import annotations
import torch
from .models import MatchedGRUSurvival

def _survival_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.cumprod(1.0 - torch.sigmoid(logits), dim=1)


def _build_network(name: str, manifest: dict[str, object], model_config: dict[str, object]):
    feature_count = len(manifest["feature_names"])
    bins = tuple(float(value) for value in manifest["bin_edges_days"])
    hidden = int(model_config.get("hidden_dim", 64))
    if name == "peg_swls_v2":
        from .peg_swls_v2 import HorizonGatedResidualShockWearSurvival

        return HorizonGatedResidualShockWearSurvival(
            input_dim=feature_count,
            common_feature_dim=feature_count if model_config.get("shared_encoder_only") else int(manifest["common_feature_dim"]),
            num_groups=0 if model_config.get("shared_encoder_only") or model_config.get("no_group_id") else len(manifest["group_ids"]),
            bin_edges_days=bins,
            context_dim=int(model_config.get("context_dim", 32)),
            wear_dim=int(model_config.get("wear_dim", 16)),
            shock_dim=int(model_config.get("shock_dim", 16)),
            time_scale_days=float(manifest["time_scale_days"]),
            evidence_half_life_days=float(model_config.get("evidence_half_life_days", 90.0)),
            evidence_temperature=float(model_config.get("evidence_temperature", 1.0)),
            sensor_evidence_weight=float(model_config.get("sensor_evidence_weight", 0.25)),
            uncertainty_penalty=float(model_config.get("uncertainty_penalty", 0.05)),
            horizon_conditioned_gate=bool(
                model_config.get("horizon_conditioned_gate", True)
            ),
            residual_hazard_enabled=bool(
                model_config.get("residual_hazard_enabled", True)
            ),
            residual_hidden_dim=int(model_config.get("residual_hidden_dim", 32)),
            residual_logit_limit=float(model_config.get("residual_logit_limit", 1.0)),
            evidence_enabled=bool(model_config.get("evidence_enabled", True)),
            fixed_gate=model_config.get("fixed_gate"),
            expert_mode=str(model_config.get("expert_mode", "both")),
            coupling_enabled=bool(model_config.get("coupling_enabled", True)),
            unit_time_gaps=bool(model_config.get("unit_time_gaps", False)),
            logit_fusion=bool(model_config.get("logit_fusion", False)),
            survival_evidence_weight=float(model_config.get("survival_evidence_weight",1.0)),
            monotone_wear=bool(model_config.get("monotone_wear",True)),
            shock_decay_enabled=bool(model_config.get("shock_decay_enabled",True)),
        )
    if name == "gru_matched":
        return MatchedGRUSurvival(feature_count, hidden, len(bins), float(model_config.get("dropout", 0.1)))
    raise ValueError(name)


def _forward(
    model,
    name: str,
    batch: dict[str, torch.Tensor],
    *,
    record_trajectories: bool = True,
):
    if name in {"peg_swls", "peg_swls_v2"}:
        arguments = {
            "sensor_mask": batch["sensor_mask"],
            "group_ids": batch["group_ids"],
        }
        if name == "peg_swls_v2":
            arguments["record_trajectories"] = record_trajectories
        output = model.forward_components(
            batch["features"], batch["timespans"], batch["lengths"], **arguments
        )
        return output, output.fused_logits, output.fused_survival
    extra = {"sensor_mask": batch["sensor_mask"]} if getattr(model, "accepts_mask", False) else {}
    if getattr(model,"accepts_group",False):extra["group_ids"]=batch["group_ids"]
    logits = model(batch["features"], batch["timespans"], batch["lengths"], **extra)
    return None, logits, _survival_from_logits(logits)


def _trim_padded_timesteps(
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Drop only columns that are padding for every row in the batch."""

    steps = int(batch["lengths"].max().item())
    if steps >= batch["features"].shape[1]:
        return batch
    trimmed = dict(batch)
    for name in ("features", "sensor_mask", "timespans"):
        trimmed[name] = batch[name][:, :steps]
    return trimmed
