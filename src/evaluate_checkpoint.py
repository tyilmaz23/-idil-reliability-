import math
import numpy as np

def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    positive = float(weights[labels].sum())
    negative = float(weights[~labels].sum())
    if positive <= 0 or negative <= 0:
        return math.nan
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    weights = weights[order]
    tp = np.cumsum(weights * labels)
    fp = np.cumsum(weights * (~labels))
    boundaries = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    tpr = np.r_[0.0, tp[boundaries] / positive]
    fpr = np.r_[0.0, fp[boundaries] / negative]
    return float(np.trapezoid(tpr, fpr))


def weighted_auprc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    positive = float(weights[labels].sum())
    if positive <= 0:
        return math.nan
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    weights = weights[order]
    tp = np.cumsum(weights * labels)
    total = np.cumsum(weights)
    boundaries = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    recall = tp[boundaries] / positive
    precision = tp[boundaries] / np.maximum(total[boundaries], np.finfo(float).eps)
    prevalence = positive / float(weights.sum())
    recall = np.r_[0.0, recall]
    precision = np.r_[prevalence, precision]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


