"""Data loading helpers for aligned multi-encoder GME training."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from data_utils.patch_coordinates import align_patch_coordinates, read_patch_coordinates


FEATURE_KEYS = ("feats", "features")


def feature_key(handle: h5py.File) -> str:
    for key in FEATURE_KEYS:
        if isinstance(handle.get(key), h5py.Dataset):
            return key
    candidates = [key for key, item in handle.items()
                  if key != "coords" and isinstance(item, h5py.Dataset) and item.ndim in (1, 2)]
    if len(candidates) != 1:
        raise ValueError(f"{handle.filename}: cannot identify a unique feature dataset: {candidates}")
    return candidates[0]


def get_dataset_key(h5_path: Path) -> str:
    with h5py.File(h5_path, "r") as handle:
        return feature_key(handle)


def _feature_spec(handle, key):
    key = key if pd.notna(key) else feature_key(handle)
    dataset = handle.get(str(key))
    if not isinstance(dataset, h5py.Dataset) or dataset.ndim not in (1, 2) or min(dataset.shape) <= 0:
        raise ValueError(f"{handle.filename}: expected a nonempty feature matrix at {key!r}")
    return str(key), dataset.shape[0] if dataset.ndim == 2 else 1


def aligned_patch_rows(paths, keys=None, slide_id=""):
    """Return feature keys, common XYs, and matching rows. A single unpaired bag may omit XYs."""
    resolved, coords, metadata = {}, {}, {}
    for name, path in paths.items():
        with h5py.File(path, "r") as handle:
            resolved[name], count = _feature_spec(handle, keys.get(name) if keys else None)
            if len(paths) == 1 and "coords" not in handle:
                return resolved, None, {name: np.arange(count, dtype=np.int64)}
            coords[name], metadata[name] = read_patch_coordinates(handle, count)
    common, indices = align_patch_coordinates(coords, metadata, slide_id=slide_id)
    return resolved, common, indices


def read_h5_features(h5_path: Path, dataset_key: str | None = None,
                     row_indices: np.ndarray | slice | None = None) -> np.ndarray:
    with h5py.File(h5_path, "r") as handle:
        dataset = handle[dataset_key or feature_key(handle)]
        if dataset.ndim not in (1, 2) or min(dataset.shape) <= 0:
            raise ValueError(f"{h5_path}: expected nonempty feature matrix, got {dataset.shape}")
        if dataset.ndim == 1:
            features = dataset[:].reshape(1, -1)
            if row_indices is not None:
                features = features[row_indices]
        elif row_indices is None:
            features = dataset[:]
        elif isinstance(row_indices, slice):
            features = dataset[row_indices]
        elif len(row_indices) >= dataset.shape[0] // 2:
            if len(row_indices) == dataset.shape[0] and np.array_equal(row_indices, np.arange(dataset.shape[0])):
                features = dataset[:]
            else:
                features = dataset[:][row_indices]
        else:
            unique, inverse = np.unique(row_indices, return_inverse=True)
            features = dataset[unique][inverse]
    features = np.asarray(features, dtype=np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def infer_input_dims(manifest: pd.DataFrame, fold: int | None = None) -> Dict[str, int]:
    rows = manifest if fold is None else manifest[manifest["fold"] == fold]
    if rows.empty:
        raise ValueError(f"No manifest rows found for fold={fold}")

    input_dims: Dict[str, int] = {}
    for feature_dir, group in rows.groupby("feature_dir"):
        dims = sorted(group["feature_dim"].astype(int).unique().tolist())
        if len(dims) != 1:
            raise ValueError(f"{feature_dir}: expected one feature_dim, got {dims}")
        input_dims[str(feature_dir)] = int(dims[0])
    return input_dims


def subset_patch_indices(
    n_patches: int, max_patches: int, training: bool
) -> np.ndarray | None:
    if max_patches <= 0 or n_patches <= max_patches:
        return None
    if training:
        return np.sort(np.random.choice(n_patches, size=max_patches, replace=False))
    return np.arange(max_patches)


class MultiEncoderSlideDataset:
    """Slide-level dataset returning aligned raw features for every encoder."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        fold: int,
        split: str,
        clinical_df: pd.DataFrame,
        label_col: str = "d3m3",
        max_patches: int = 0,
        training: bool = True,
        encoder_names: Sequence[str] | None = None,
    ) -> None:
        rows = manifest[
            (manifest["fold"].astype(int) == int(fold))
            & (manifest["split"].astype(str) == split)
        ].copy()
        if rows.empty:
            raise ValueError(f"No manifest rows found for fold={fold}, split={split}.")

        self.label_col = label_col
        self.max_patches = int(max_patches)
        self.training = bool(training)
        self.clinical = clinical_df.assign(slide_id=clinical_df.slide_id.astype(str)).set_index("slide_id")
        all_names = sorted(manifest.feature_dir.astype(str).unique())
        self.encoder_names = sorted(encoder_names) if encoder_names is not None else all_names
        rows = rows[rows.feature_dir.isin(self.encoder_names)]
        if rows.duplicated(["slide_id", "feature_dir"]).any():
            raise ValueError(f"Duplicate slide/encoder rows in fold {fold} {split}.")
        self.slide_rows: Dict[str, pd.DataFrame] = {}
        self._patch_layouts = {}

        for slide_id, group in rows.groupby("slide_id"):
            sid = str(slide_id)
            if sid not in self.clinical.index:
                continue
            if pd.isna(self.clinical.loc[sid, label_col]):
                continue
            present = set(group["feature_dir"].astype(str))
            if present != set(self.encoder_names):
                raise ValueError(f"{sid}: incomplete encoder set, missing {sorted(set(self.encoder_names) - present)}")
            self.slide_rows[sid] = group.copy()

        self.slide_ids = sorted(self.slide_rows)
        if not self.slide_ids:
            raise RuntimeError(
                f"Fold {fold}, split={split}: no usable slides after clinical/feature filtering."
            )

    def __len__(self) -> int:
        return len(self.slide_ids)

    def _patch_layout(self, slide_id: str):
        if slide_id in self._patch_layouts:
            return self._patch_layouts[slide_id]
        paths, keys = {}, {}
        for row in self.slide_rows[slide_id].sort_values("feature_dir").itertuples(index=False):
            paths[row.feature_dir] = Path(row.h5_path)
            keys[row.feature_dir] = getattr(row, "dataset_key", None)
        if len(paths) == 1:
            name = self.encoder_names[0]
            with h5py.File(paths[name], "r") as handle:
                keys[name], n = _feature_spec(handle, keys[name])
            order = {name: None}
        else:
            keys, xy, order = aligned_patch_rows(paths, keys, slide_id)
            n = len(xy)
            identity = np.arange(n)
            order = {name: slice(n) if np.array_equal(ix, identity) else ix for name, ix in order.items()}
        files = {name: (path, keys[name]) for name, path in paths.items()}
        self._patch_layouts[slide_id] = files, order, n
        return files, order, n

    def _read_aligned(self, slide_id, patch_indices):
        files, order, _ = self._patch_layout(slide_id)
        result = {}
        for name in self.encoder_names:
            idx = patch_indices
            if isinstance(order[name], slice):
                idx = order[name] if idx is None else idx
            elif order[name] is not None:
                idx = order[name] if idx is None else order[name][idx]
            result[name] = read_h5_features(*files[name], row_indices=idx)
        return result

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], int, str]:
        slide_id = self.slide_ids[int(idx)]
        _, _, n = self._patch_layout(slide_id)
        indices = subset_patch_indices(n, self.max_patches, self.training)
        tensor_features = {name: torch.from_numpy(values) for name, values
                           in self._read_aligned(slide_id, indices).items()}

        label = int(self.clinical.loc[slide_id, self.label_col])
        return tensor_features, label, slide_id
