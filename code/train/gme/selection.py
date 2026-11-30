"""Validation-only selection between the mean-fusion teacher and student."""

import math


def validation_rank(auc: float, auprc: float) -> tuple[float, float]:
    """Rank checkpoints by finite AUC, using finite AUPRC to break exact ties."""
    if not math.isfinite(auc):
        return (-math.inf, -math.inf)
    return (auc, auprc if math.isfinite(auprc) else -math.inf)


def select_stage(stage1_auc: float, stage2_auc: float, *,
                 stage1_auprc: float = math.nan, stage2_auprc: float = math.nan) -> str:
    """Keep Stage 1 when both validation metrics tie."""
    if not math.isfinite(stage1_auc):
        raise ValueError("Stage 1 must have a finite inner-validation AUC.")
    if validation_rank(stage2_auc, stage2_auprc) > validation_rank(stage1_auc, stage1_auprc):
        return "stage2"
    return "stage1"
