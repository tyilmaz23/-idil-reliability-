from __future__ import annotations


def discrete_time_nll(
    logits,
    duration_bins,
    event_observed,
    sample_weight=None,
):
    """Discrete-hazard negative log-likelihood with right censoring."""

    import torch
    from torch.nn import functional

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, bins]")
    hazards_log = functional.logsigmoid(logits)
    survival_log = functional.logsigmoid(-logits)
    batch, bins = logits.shape
    duration_bins = duration_bins.reshape(-1)
    event_observed = event_observed.reshape(-1).bool()
    if duration_bins.shape[0] != batch or event_observed.shape[0] != batch:
        raise ValueError("Targets must contain one value per batch row")
    if bool(((duration_bins < 0) | (duration_bins >= bins)).any()):
        raise ValueError("duration_bins contains an out-of-range value")
    indices = torch.arange(bins, device=logits.device).unsqueeze(0).expand(batch, -1)
    before = indices < duration_bins.unsqueeze(1)
    at = indices == duration_bins.unsqueeze(1)
    contributions = torch.where(before, survival_log, torch.zeros_like(logits))
    contributions += torch.where(
        at & event_observed.unsqueeze(1), hazards_log, torch.zeros_like(logits)
    )
    contributions += torch.where(
        at & ~event_observed.unsqueeze(1), survival_log, torch.zeros_like(logits)
    )
    losses = -contributions.sum(dim=1)
    if sample_weight is None:
        return losses.mean()
    weights = sample_weight.to(device=losses.device, dtype=losses.dtype).reshape(-1)
    if weights.shape != losses.shape:
        raise ValueError("sample_weight must contain one value per batch row")
    if bool((weights < 0).any()) or not bool(weights.sum() > 0):
        raise ValueError("sample_weight must be non-negative with a positive sum")
    return (losses * weights).sum() / weights.sum()
