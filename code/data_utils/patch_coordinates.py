"""Validate H5 patch coordinates and align encoder views by exact (x, y) identity."""

from __future__ import annotations

import h5py
import numpy as np


# Only compare attributes whose meaning is explicit. For example a generic
# extractor "image_size" may describe a resized network input, not a WSI tile.
_GEOMETRY_FIELDS = {
    "coords_level": "coords_level", "coord_level": "coords_level", "coordinate_level": "coords_level",
    "coord_space": "coord_space", "coords_space": "coord_space", "coordinate_space": "coord_space",
    "coord_origin": "coord_origin", "coords_origin": "coord_origin", "coordinate_origin": "coord_origin",
    "coords_units": "coord_units", "coordinate_units": "coord_units", "coord_units": "coord_units",
    "patch_level": "patch_level", "patch_size": "patch_size",
    "patch_size_level0": "patch_size_level0", "patch_size_level_0": "patch_size_level0",
    "downsample": "downsample", "patch_downsample": "patch_downsample",
}
_XY_FIELDS = {"patch_size", "patch_size_level0", "downsample", "patch_downsample"}


def _geometry_value(field, value):
    values = np.asarray(value).reshape(-1).tolist()
    values = tuple(v.decode() if isinstance(v, bytes) else v for v in values)
    if field in _XY_FIELDS and len(values) == 1:
        values = values * 2
    return values


def _validate_xy(xy, source):
    if (xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] == 0
            or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all()):
        raise ValueError(f"{source}: expected finite numeric coords with shape (nonempty N, 2), got {xy.shape}")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError(f"{source}: duplicate patch coordinates prevent unambiguous alignment")


def read_patch_coordinates(handle, n_rows):
    """Read one coordinate per feature row and known geometry declarations."""
    dataset = handle.get("coords")
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{handle.filename}: missing coords dataset required for cross-encoder alignment")
    if dataset.shape != (n_rows, 2):
        raise ValueError(f"{handle.filename}: expected finite numeric coords with shape {(n_rows, 2)}, got {dataset.shape}")
    xy = np.asarray(dataset)
    geometry = {}
    for attrs in (handle.attrs, dataset.attrs):
        for key, field in _GEOMETRY_FIELDS.items():
            if key in attrs:
                value = _geometry_value(field, attrs[key])
                if field in geometry and geometry[field] != value:
                    raise ValueError(f"{handle.filename}: conflicting {field} metadata")
                geometry[field] = value
    return xy, geometry


def align_patch_coordinates(coords_by_encoder, metadata_by_encoder=None, *, slide_id=""):
    """Return common XYs and row indices, in the first encoder's original row order."""
    if not coords_by_encoder:
        raise ValueError(f"{slide_id}: no encoders supplied for coordinate alignment")
    declared = {}
    for name, attrs in (metadata_by_encoder or {}).items():
        for field, value in attrs.items():
            if field in declared and declared[field][1] != value:
                other, previous = declared[field]
                raise ValueError(f"{slide_id}: incompatible {field} for {other} ({previous}) and {name} ({value})")
            declared[field] = (name, value)

    coords = {name: np.asarray(xy) for name, xy in coords_by_encoder.items()}
    for name, xy in coords.items():
        _validate_xy(xy, f"{slide_id}/{name}")
    reference = next(iter(coords.values()))
    if all(xy.dtype == reference.dtype and np.array_equal(xy, reference) for xy in coords.values()):
        indices = np.arange(len(reference), dtype=np.int64)
        return reference, {name: indices for name in coords}

    # Use Python integers/floats for exact comparisons across numeric dtypes.
    # In particular, uint64 coordinates above 2**53 must not be rounded to float.
    maps = {name: {tuple(point): idx for idx, point in enumerate(xy.tolist())}
            for name, xy in coords.items()}
    first = next(iter(maps))
    common = [point for point in maps[first] if all(point in points for points in maps.values())]
    if not common:
        raise ValueError(f"{slide_id}: encoders have no common patch coordinates")
    indices = {name: np.asarray([points[xy] for xy in common], dtype=np.int64) for name, points in maps.items()}
    return reference[indices[first]], indices
