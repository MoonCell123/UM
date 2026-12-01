"""Validation-only selection between the mean-fusion teacher and student."""

import math


def validation_rank(auc: float, auprc: float) -> tuple[float, float]:
    """Rank checkpoints by finite AUC, using finite AUPRC to break exact ties."""
    if not math.isfinite(auc):
        return (-math.inf, -math.inf)
    return (auc, auprc if math.isfinite(auprc) else -math.inf)


def validation_score(auc: float, auprc: float) -> float:
    """Arithmetic mean for cross-stage selection; undefined metrics cannot win."""
    if not (math.isfinite(auc) and math.isfinite(auprc)):
        return -math.inf
    return (auc + auprc) / 2.0


def select_stage(stage1_auc: float, stage2_auc: float, *,
                 stage1_auprc: float, stage2_auprc: float) -> str:
    """Compare S=(AUC+AUPRC)/2 on inner validation; exact ties keep Stage 1."""
    score1 = validation_score(stage1_auc, stage1_auprc)
    score2 = validation_score(stage2_auc, stage2_auprc)
    if not math.isfinite(score1):
        raise ValueError("Stage 1 must have finite inner-validation AUC and AUPRC.")
    return "stage2" if score2 > score1 else "stage1"
