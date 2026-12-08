"""Patient-disjoint outer-fold validation and inner stratified holdouts."""

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def clinical_patient_table(clinical: pd.DataFrame, slide_ids: Sequence[str], label_col=None):
    """Resolve slide-to-patient membership without guessing missing identifiers."""
    columns = ["slide_id", "patient_id"] + ([label_col] if label_col else [])
    missing = set(columns) - set(clinical.columns)
    if missing:
        raise ValueError(f"Patient splitting requires clinical columns: {sorted(missing)}")
    table = clinical[columns].copy()
    table["slide_id"] = table["slide_id"].astype(str)
    ids = [str(sid) for sid in slide_ids]
    table = table[table.slide_id.isin(ids)]
    patients = table["patient_id"].astype("string").str.strip()
    invalid = patients.isna() | patients.str.lower().isin(["", "nan", "none", "null", "<na>"])
    if invalid.any():
        raise ValueError(f"Missing patient_id for slides: {table.loc[invalid, 'slide_id'].head().tolist()}")
    table["patient_id"] = patients.astype(str)
    for column in columns[1:]:
        conflicting = table.groupby("slide_id")[column].nunique(dropna=False)
        if (conflicting > 1).any():
            raise ValueError(f"Conflicting {column} for slides: {conflicting[conflicting > 1].index[:5].tolist()}")
    table = table.drop_duplicates("slide_id").set_index("slide_id")
    unknown = sorted(set(ids) - set(table.index))
    if unknown:
        raise ValueError(f"No clinical patient mapping for slides: {unknown[:5]}")
    table = table.loc[ids].reset_index()
    if label_col:
        if table[label_col].isna().any():
            raise ValueError("Patient stratification requires non-missing labels.")
        counts = table.groupby("patient_id")[label_col].nunique()
        if (counts > 1).any():
            raise ValueError(f"Conflicting labels within patients: {counts[counts > 1].index[:5].tolist()}")
    return table


def patient_split_assignments(clinical: pd.DataFrame, splits: Mapping[str, Sequence[str]]):
    """Build an auditable slide table and reject patient overlap between splits."""
    frames = []
    for split, ids in splits.items():
        table = clinical_patient_table(clinical, ids)
        table["split"] = split
        frames.append(table)
    result = pd.concat(frames, ignore_index=True)
    counts = result.groupby("patient_id")["split"].nunique()
    overlap = counts[counts > 1].index.tolist()
    if overlap:
        raise ValueError(f"Patient leakage between splits: {overlap[:5]}")
    return result


def validate_outer_patient_split(manifest: pd.DataFrame, clinical: pd.DataFrame, fold: int):
    """Audit existing manifests against clinical IDs, regardless of metadata."""
    rows = manifest.loc[manifest["fold"].astype(int) == int(fold)]
    if set(rows["split"].astype(str)) != {"train", "val"}:
        raise ValueError(f"Fold {fold} must contain outer train and val (test) splits.")
    splits = {split: group["slide_id"].astype(str).drop_duplicates().tolist()
              for split, group in rows.groupby("split")}
    try:
        return patient_split_assignments(clinical, splits)
    except ValueError as exc:
        raise ValueError(f"Invalid outer patient split in fold {fold}: {exc}. "
                         "Correct clinical IDs or rebuild the manifest with --build-manifest.") from exc


def validate_cv_manifest(manifest, clinical, label_col, slide_ids, encoder_names, cv_folds):
    """Check the complete patient-disjoint CV partition before any fold is used."""
    required = {"fold", "split", "slide_id", "feature_dir", "h5_path", "feature_dim"}
    if not required.issubset(manifest):
        raise ValueError(f"Incomplete manifest schema: missing {sorted(required - set(manifest))}")
    folds = set(range(1, cv_folds + 1))
    if set(manifest["fold"].unique()) != folds:
        raise ValueError(f"Manifest must contain folds {sorted(folds)}")
    if set(manifest["feature_dir"]) != set(encoder_names):
        raise ValueError("Manifest encoder set differs from requested encoders.")
    truth = clinical_patient_table(clinical, slide_ids, label_col).set_index("slide_id")
    if set(truth[label_col].unique()) != {0, 1}:
        raise ValueError("Binary CV requires both label classes.")
    already_tested = set()
    for fold, rows in manifest.groupby("fold"):
        if set(rows.slide_id) != set(slide_ids):
            raise ValueError(f"Fold {fold}: slide inventory differs from eligible feature/clinical intersection")
        if rows.duplicated(["slide_id", "feature_dir"]).any() or not (
            rows.groupby("slide_id").size() == len(encoder_names)
        ).all():
            raise ValueError(f"Fold {fold}: expected one row per slide and requested encoder")
        if "patient_id" in rows and not rows.patient_id.astype(str).eq(rows.slide_id.map(truth.patient_id)).all():
            raise ValueError(f"Fold {fold}: manifest patient IDs disagree with clinical table.")
        validate_outer_patient_split(rows, clinical, fold)
        for split, split_rows in rows.groupby("split"):
            if set(split_rows.slide_id.map(truth[label_col])) != {0, 1}:
                raise ValueError(f"Fold {fold} {split} lacks both label classes required for evaluation")
        held_out = set(rows.loc[rows.split == "val", "slide_id"])
        if already_tested & held_out:
            raise ValueError(f"Fold {fold}: repeated outer-test slide across folds")
        already_tested.update(held_out)
    if already_tested != set(slide_ids):
        raise ValueError("Each eligible slide must appear exactly once in outer test.")


def split_seed(args):
    configured = getattr(args, "split_seed", None)
    return int(args.seed if configured is None else configured)


def stratified_patient_split_indices(dataset, val_fraction: float, seed: int):
    """Split patients by class, then expand to dataset indices (never split a patient).

    val_fraction applies to patients per class, not to the number of slides.
    At least two patients per class are needed to represent both classes in
    inner train and validation; otherwise fail before AUC-based selection.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    table = clinical_patient_table(dataset.clinical.reset_index(), dataset.slide_ids, dataset.label_col)
    patients = table.drop_duplicates("patient_id").sort_values("patient_id")
    if set(patients[dataset.label_col]) != {0, 1}:
        raise ValueError("Inner patient split requires both binary labels for AUC.")
    rng = np.random.default_rng(int(seed))
    val_patients = set()
    for label, group in patients.groupby(dataset.label_col, sort=True):
        ids = group["patient_id"].tolist()
        if len(ids) < 2:
            raise ValueError(f"Inner patient split needs at least 2 patients for label {label}; got {len(ids)}.")
        rng.shuffle(ids)
        n_val = min(max(int(round(len(ids) * val_fraction)), 1), len(ids) - 1)
        val_patients.update(ids[:n_val])
    is_val = table["patient_id"].isin(val_patients).to_numpy()
    train_indices = np.flatnonzero(~is_val).tolist()
    val_indices = np.flatnonzero(is_val).tolist()
    if not train_indices or not val_indices:
        raise ValueError("Cannot create non-empty patient-disjoint inner splits.")
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices
