"""Global LogSigma and the cross-lingual consistency penalty."""

import torch
import torch.nn as nn


class GlobalLogSigma(nn.Module):
    """Two unconstrained log-variance parameters, one per axis, initialized at zero.

    L = 0.5 * sum_k (exp(-s_k) * mean((pred_k - gold_k)^2) + s_k)
    """

    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(2))

    def loss(self, prediction, target):
        mse = (prediction.float() - target.float()).square().mean(0)
        scale = self.log_vars.float()
        return 0.5 * (torch.exp(-scale) * mse + scale).sum()


class GroupLogSigma(nn.Module):
    """One log-variance pair per language (6) or per dataset (10).

    Each example uses its own group's parameters. The global formula is the
    special case of one shared pair.
    """

    def __init__(self, n_groups):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(int(n_groups), 2))

    def loss(self, prediction, target, group_id):
        """Sum the two axes, then average over examples.

        This matches Global LogSigma when every group uses the same parameters:
        0.5 * sum_k (exp(-s_k) * mean_i error_ik + s_k).
        """
        error = (prediction.float() - target.float()).square()
        scale = self.log_vars[group_id.long()].float()
        per_example = (torch.exp(-scale) * error + scale).sum(dim=-1)
        return 0.5 * per_example.mean()

    def report(self):
        values = self.log_vars.detach().float().cpu()
        return {"log_variance": values.tolist(), "weight": torch.exp(-values).tolist()}


def mse_loss(prediction, target):
    return (prediction.float() - target.float()).square().mean()


MIN_CCC_ROWS = 8


def concordance_coefficient(pred, gold):
    """Lin's CCC in FP32. None when the gold axis is too small or nearly constant."""
    pred = pred.detach().float() if not pred.requires_grad else pred.float()
    gold = gold.float()
    if int(pred.numel()) < MIN_CCC_ROWS:
        return None
    pred_mean = pred.mean()
    gold_mean = gold.mean()
    pred_var = (pred - pred_mean).square().mean()
    gold_var = (gold - gold_mean).square().mean()
    if float(gold_var.detach()) < 1e-6:
        return None
    covariance = ((pred - pred_mean) * (gold - gold_mean)).mean()
    denominator = pred_var + gold_var + (pred_mean - gold_mean).square()
    if float(denominator.detach()) < 1e-8:
        return None
    coefficient = 2.0 * covariance / denominator
    if not torch.isfinite(coefficient):
        return None
    return coefficient


def macro_ccc_penalty(prediction, target, dataset_id, axis, detail=None):
    """Mean of (1 - CCC) over datasets with at least eight varying gold rows.

    Returns the penalty, the number of datasets that contributed, and the number seen.
    """
    total = prediction.new_zeros(())
    valid = 0
    seen = 0
    for dataset in dataset_id.unique().tolist():
        mask = dataset_id == int(dataset)
        seen += 1
        coefficient = concordance_coefficient(prediction[mask, axis], target[mask, axis])
        if detail is not None:
            detail[int(dataset)] = None if coefficient is None else float((1.0 - coefficient).detach())
        if coefficient is None:
            continue
        total = total + (1.0 - coefficient)
        valid += 1
    if valid == 0:
        return prediction.new_zeros(()), 0, seen
    return total / valid, valid, seen


def batch_objective(logsigma, prediction, target, dataset_id, language_id, objective, ccc_v, ccc_a):
    """One training loss. CCC is added per axis after a dataset-wise macro average."""
    stats = {"penalty_v": 0.0, "penalty_a": 0.0, "groups_v": 0, "groups_a": 0, "seen_v": 0, "seen_a": 0, "detail_v": {}, "detail_a": {}}
    if objective == "mse":
        loss = mse_loss(prediction, target)
    elif logsigma.log_vars.ndim == 1:
        loss = logsigma.loss(prediction, target)
    else:
        group = language_id if int(logsigma.log_vars.shape[0]) == 6 else dataset_id
        loss = logsigma.loss(prediction, target, group)
    if float(ccc_v) or float(ccc_a):
        if float(ccc_v):
            penalty, valid, seen = macro_ccc_penalty(prediction, target, dataset_id, 0, stats["detail_v"])
            loss = loss + float(ccc_v) * penalty
            stats["penalty_v"] = float(penalty.detach())
            stats["groups_v"] = valid
            stats["seen_v"] = seen
        if float(ccc_a):
            penalty, valid, seen = macro_ccc_penalty(prediction, target, dataset_id, 1, stats["detail_a"])
            loss = loss + float(ccc_a) * penalty
            stats["penalty_a"] = float(penalty.detach())
            stats["groups_a"] = valid
            stats["seen_a"] = seen
    return loss, stats


def consistency_loss(prediction):
    """Mean pairwise squared difference over (rus, ukr, tat) and both axes.

    `prediction` has shape [triplets, 3, 2].
    """
    rus, ukr, tat = prediction[:, 0], prediction[:, 1], prediction[:, 2]
    paired = ((rus - ukr).square() + (rus - tat).square() + (ukr - tat).square()) / 3.0
    return paired.mean()
