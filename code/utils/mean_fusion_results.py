"""Combine Stage-1 outer-test results without pooling predictions across folds."""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def summarize_mean_fusion(fold_files: Sequence[Path], output_dir: Path) -> None:
    """Write fold rows plus the same summary statistics as GME summary_metrics."""
    frames = [pd.read_csv(path) for path in fold_files if path.is_file()]
    if not frames:
        return  # Online-attribution runs do not produce a Stage-1 checkpoint.
    folds = pd.concat(frames, ignore_index=True)
    folds = folds.loc[folds["row_type"] == "fold"].copy()
    if folds.empty:
        return
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    if folds["fold"].duplicated().any():
        raise ValueError("Duplicate folds in mean-fusion results; refusing to double-count them.")
    folds = folds.sort_values("fold")
    summary = {stat: {"row_type": stat, "fold": None} for stat in ("mean", "std", "min", "median", "max")}
    for metric in ("auc", "auprc", "f1"):
        values = pd.to_numeric(folds[metric], errors="coerce")
        count = values.notna().sum()
        statistics = {
            "mean": values.mean(),
            "std": values.std(ddof=1) if count > 1 else (0.0 if count == 1 else np.nan),
            "min": values.min(), "median": values.median(), "max": values.max(),
        }
        for stat, value in statistics.items():
            summary[stat][metric] = value
    result = pd.concat([folds, pd.DataFrame(summary.values())], ignore_index=True)
    result["fold"] = result["fold"].astype("Int64")
    result.to_csv(output_dir / "mean_fusion.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
