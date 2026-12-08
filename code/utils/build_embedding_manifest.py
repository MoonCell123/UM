"""
Create CV manifests for middle-fusion experiments over h5 embeddings.

Projection itself is intentionally not performed here. In the CGME/GME design,
projection should be a trainable network layer optimized by the downstream
classification loss, not an offline reconstruction objective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import sys
from pathlib import Path
from typing import List, Sequence

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_utils.cohort import load_experiment_data
from data_utils.patient_splits import clinical_patient_table, split_seed, validate_cv_manifest
from data_utils.gme_dataset import feature_key
from data_utils.patch_coordinates import align_patch_coordinates, read_patch_coordinates


DEFAULT_FEAT_BASE = Path(r"L:\20x_256px_0px_overlap")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "Middle_Fusion_Manifests"
DEFAULT_CLINICAL_PATH = Path(__file__).resolve().parents[2] / "clinical_information.csv"
DEFAULT_FEATURE_DIRS = [
    "features_hoptimus1",
    "features_virchow",
    "features_hoptimus0",
]
CACHE_SCHEMA = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create 5-fold train/val manifests for middle-fusion h5 embeddings."
    )
    parser.add_argument("--feat-base", type=Path, default=DEFAULT_FEAT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--feature-dirs", nargs="+", default=DEFAULT_FEATURE_DIRS)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clinical-path", type=Path, default=DEFAULT_CLINICAL_PATH)
    parser.add_argument(
        "--experiment-name",
        default="UVM",
        help="Cohort selector: UVM uses D3/M3; BLCA uses TP53 mutation labels.",
    )
    return parser.parse_args()


def load_labels(clinical_path: Path, experiment_name: str):
    clinical, _, _, cohort = load_experiment_data(experiment_name, clinical_path)
    labels = clinical[["slide_id", cohort.label_col, "patient_id"]].copy()
    return labels, cohort


def list_h5_slide_ids(feature_dir: Path) -> List[str]:
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    return sorted(path.stem for path in feature_dir.glob("*.h5"))


def get_common_slide_ids(feat_base: Path, feature_dirs: Sequence[str]) -> List[str]:
    id_sets = []
    for feature_dir_name in feature_dirs:
        slide_ids = set(list_h5_slide_ids(feat_base / feature_dir_name))
        if not slide_ids:
            raise RuntimeError(f"No .h5 files found in {feat_base / feature_dir_name}")
        id_sets.append(slide_ids)
    return sorted(set.intersection(*id_sets))


def _inspect_slide_features(base, names, slide_id):
    rows, coords, metadata = [], {}, {}
    for name in names:
        path = base / name / f"{slide_id}.h5"
        with h5py.File(path, "r") as handle:
            key = feature_key(handle)
            shape = handle[key].shape
            if len(shape) not in (1, 2) or min(shape) <= 0:
                raise ValueError(f"{path}: invalid feature shape {shape}")
            n = shape[0] if len(shape) == 2 else 1
            if len(names) > 1:
                coords[name], metadata[name] = read_patch_coordinates(handle, n)
            rows.append({"slide_id": slide_id, "feature_dir": name, "h5_path": str(path),
                         "dataset_key": key, "n_patches": n, "feature_dim": shape[-1],
                         "has_coords": "coords" in handle})
    if len(names) > 1:
        common, _ = align_patch_coordinates(coords, metadata, slide_id=slide_id)
        common_count = len(common)
    else:
        common_count = rows[0]["n_patches"]
    for row in rows:
        row["n_common_patches"] = common_count
    return rows


def _manifest_inputs(feat_base, feature_dirs, clinical_path, cohort_name, cv_folds, seed):
    names = sorted(feature_dirs)
    if not names or len(names) != len(set(names)):
        raise ValueError("Specify a nonempty list of unique feature directories")
    if cv_folds < 2:
        raise ValueError("At least two outer CV folds are required")
    labels, cohort = load_labels(clinical_path, cohort_name)
    common = get_common_slide_ids(feat_base, names)
    ids = sorted(set(common) & set(labels.slide_id.astype(str)))
    if not ids:
        raise ValueError("No labelled slides have feature files from all requested encoders.")
    if len(ids) < len(common):
        print(f"Excluded {len(common) - len(ids)} common H5 slides without an eligible clinical label.")
    missing_features = len(set(labels.slide_id.astype(str)) - set(common))
    if missing_features:
        print(f"Excluded {missing_features} labelled slides lacking features in one or more selected encoders.")
    labels = clinical_patient_table(labels, ids, cohort.label_col)
    if labels.patient_id.nunique() < cv_folds:
        raise ValueError(f"Need at least {cv_folds} eligible patients.")
    if set(labels[cohort.label_col]) != {0, 1} or (
        labels.drop_duplicates("patient_id").groupby(cohort.label_col).size() < cv_folds
    ).any():
        raise ValueError(f"Need at least {cv_folds} distinct patients per class for outer CV.")
    # Detect changed input files without rereading potentially gigabyte-sized H5 arrays.
    digest = hashlib.sha256()
    for record in labels.itertuples(index=False, name=None):
        digest.update((json.dumps(record, ensure_ascii=False) + "\n").encode())
    for sid in ids:
        for name in names:
            fstat = (feat_base / name / f"{sid}.h5").stat()
            digest.update(f"{fstat.st_size},{fstat.st_mtime_ns}\n".encode())
    config = {
        "schema_version": CACHE_SCHEMA, "feat_base": str(feat_base), "clinical_path": str(clinical_path),
        "feature_dirs": names, "cv_folds": cv_folds, "seed": seed, "cohort": cohort.name,
        "label_col": cohort.label_col, "splitter": "StratifiedGroupKFold", "split_unit": "patient",
        "patient_id_policy": cohort.patient_id_policy, "input_signature": digest.hexdigest(),
        "common_slide_count": len(common), "eligible_slide_count": len(ids),
    }
    return config, labels, ids


def _generate_manifest(config, labels, ids):
    base = Path(config["feat_base"])
    names = config["feature_dirs"]
    infos = []
    for sid in ids:
        infos.extend(_inspect_slide_features(base, names, sid))
    features = pd.DataFrame(infos)
    if (features.groupby("feature_dir")["feature_dim"].nunique() != 1).any():
        raise ValueError("Feature dimensions vary across slides for the same encoder")
    by_slide = labels.set_index("slide_id").loc[ids]
    features["patient_id"] = features.slide_id.map(by_slide.patient_id)
    splitter = StratifiedGroupKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    frames = []
    for fold, (_, held_out) in enumerate(splitter.split(ids, by_slide[config["label_col"]], by_slide.patient_id), 1):
        val_ids = {ids[i] for i in held_out}
        frame = features.assign(fold=fold, split=np.where(features.slide_id.isin(val_ids), "val", "train"))
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    validate_cv_manifest(result, labels, config["label_col"], ids, names, config["cv_folds"])
    return result


def _existing_manifest(path, config, labels, ids):
    """Retain valid supplied assignments, including manifests from older runs."""
    meta_path = path.parent / "middle_fusion_manifest_config.json"
    if not path.is_file():
        return None
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for field in ("seed", "cv_folds", "label_col", "cohort", "splitter"):
        if metadata and metadata.get(field) != config[field]:
            return None
    if metadata and (sorted(metadata.get("feature_dirs", [])) != config["feature_dirs"]
                     or Path(metadata.get("feat_base", "")).resolve() != Path(config["feat_base"])):
        return None
    # Supplied legacy splits have no input signature: check actual patient IDs,
    # feature paths and H5 metadata against today's sources before adoption.
    if metadata.get("input_signature", config["input_signature"]) != config["input_signature"]:
        return None
    if metadata.get("clinical_path", config["clinical_path"]) != config["clinical_path"]:
        return None
    frame = pd.read_csv(path, dtype={"slide_id": str, "patient_id": str})
    if not metadata and set(frame["feature_dir"]) != set(config["feature_dirs"]):
        raise ValueError(f"{path}: supplied encoder set differs from configured feature_dirs")
    validate_cv_manifest(frame, labels, config["label_col"], ids, config["feature_dirs"], config["cv_folds"])
    sources = frame[["slide_id", "feature_dir", "h5_path"]].drop_duplicates()
    if sources.duplicated(["slide_id", "feature_dir"]).any():
        raise ValueError(f"{path}: inconsistent feature locations across folds")
    for row in sources.itertuples(index=False):
        expected = Path(config["feat_base"]) / row.feature_dir / f"{row.slide_id}.h5"
        if Path(row.h5_path).resolve() != expected:
            raise ValueError(f"{path}: unexpected H5 path for {row.slide_id}/{row.feature_dir}")
    records = []
    for sid in ids:
        records.extend(_inspect_slide_features(Path(config["feat_base"]), config["feature_dirs"], sid))
    features = pd.DataFrame(records)
    if (features.groupby("feature_dir").feature_dim.nunique() != 1).any():
        raise ValueError(f"{path}: inconsistent H5 feature dimensions across slides")
    # Keep the supplied folds while replacing unverified legacy H5 metadata.
    assignments = frame[["slide_id", "fold", "split"]].drop_duplicates()
    frame = assignments.merge(features, on="slide_id")
    frame["patient_id"] = frame.slide_id.map(labels.set_index("slide_id").patient_id)
    return frame


def _copy_atomic(source, destination):
    # A launcher can start several workers using the same public filename.
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        tmp_name = Path(tmp.name)
    try:
        shutil.copyfile(source, tmp_name)
        os.replace(tmp_name, destination)
    finally:
        tmp_name.unlink(missing_ok=True)


def _assignment_signature(frame):
    assignments = frame[["fold", "split", "slide_id"]].drop_duplicates().sort_values(["fold", "slide_id"])
    return hashlib.sha256(assignments.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def _publish_aliases(cache, manifest_path, output_dir, cv_folds, metadata_name):
    # A fixed alias may be shared by fold workers and different configurations.
    # Serialize the short alias update using a process-owned lock (released on exit).
    lock_path = manifest_path.parent / ".fusion_manifest.lock"
    with lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for fold in range(1, cv_folds + 1):
            target = output_dir / f"fold_{fold}_manifest.csv"
            _copy_atomic(cache / target.name, target)
        _copy_atomic(cache / metadata_name, manifest_path.parent / metadata_name)
        _copy_atomic(cache / "fusion_manifest.csv", manifest_path)


def prepare_manifest(feat_base, names, clinical_path, cohort_name, cv_folds, seed,
                     manifest_path, output_dir, rebuild=False):
    feat_base, clinical_path = Path(feat_base).resolve(), Path(clinical_path).resolve()
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    config, labels, ids = _manifest_inputs(feat_base, names, clinical_path, cohort_name, cv_folds, seed)
    root = output_dir / ".fusion_manifests"
    root.mkdir(parents=True, exist_ok=True)
    # Validate existing split assignments and include them in the immutable cache
    # identity, so different supplied splits can share an input root safely.
    metadata_name = "middle_fusion_manifest_config.json"
    public_meta = manifest_path.parent / metadata_name
    published = json.loads(public_meta.read_text(encoding="utf-8")) if public_meta.is_file() else {}
    previous = None
    if manifest_path.is_file() and not rebuild:
        if published.get("schema_version") == CACHE_SCHEMA:
            # The public alias can be replaced by another process using a different
            # encoder set. Only follow its metadata to a verified immutable bundle.
            supplied_signature = published.get("assignment_signature")
            if supplied_signature and published == {**config, "assignment_signature": supplied_signature}:
                config["assignment_signature"] = supplied_signature
        else:
            previous = _existing_manifest(manifest_path, config, labels, ids)
            if previous is not None:
                config["assignment_signature"] = _assignment_signature(previous)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:32]
    cache = root / digest
    csv_path = cache / "fusion_manifest.csv"
    if root in manifest_path.parents and manifest_path != csv_path:
        raise ValueError(f"The pinned manifest {manifest_path} belongs to different inputs or splits. "
                         "Use a public manifest path when creating a new run.")

    if rebuild or not csv_path.is_file():
        if "assignment_signature" in config and previous is None:
            previous = _existing_manifest(manifest_path, config, labels, ids)
            if previous is None:
                raise ValueError(f"Cannot restore supplied patient assignments from {manifest_path}")
            if _assignment_signature(previous) != config["assignment_signature"]:
                raise ValueError(f"Changed patient assignments in {manifest_path}")
        # Publish a complete immutable bundle with one directory rename. Simultaneous
        # builders for the same identity produce the same CV and may reuse the winner.
        with tempfile.TemporaryDirectory(dir=root) as work:
            staged = Path(work) / "bundle"
            staged.mkdir()
            generated = previous if previous is not None else _generate_manifest(config, labels, ids)
            generated.to_csv(staged / "fusion_manifest.csv", index=False, encoding="utf-8-sig")
            for fold, frame in generated.groupby("fold"):
                frame.to_csv(staged / f"fold_{fold}_manifest.csv", index=False, encoding="utf-8-sig")
            (staged / metadata_name).write_text(json.dumps(config, indent=2), encoding="utf-8")
            if not cache.exists():
                try:
                    staged.rename(cache)
                except OSError:
                    if not csv_path.is_file():
                        raise
            if rebuild and (staged / "fusion_manifest.csv").exists() and (
                (staged / "fusion_manifest.csv").read_bytes() != csv_path.read_bytes()
            ):
                raise RuntimeError(f"Conflicting split contents for immutable manifest {csv_path}")
    saved_config = json.loads((cache / metadata_name).read_text(encoding="utf-8"))
    if saved_config != config:
        raise ValueError(f"Cache metadata mismatch: {cache}")
    frame = pd.read_csv(csv_path, dtype={"slide_id": str, "patient_id": str})
    validate_cv_manifest(frame, labels, config["label_col"], ids, config["feature_dirs"], cv_folds)
    # Maintain human-readable/public files, but return the immutable path to the
    # trainer so a concurrent run for a different encoder set cannot switch its data.
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path != csv_path:
        _publish_aliases(cache, manifest_path, output_dir, cv_folds, metadata_name)
    print(f"Manifest: {len(ids)} labelled slides, {len(config['feature_dirs'])} encoders, "
          f"{cv_folds} patient-grouped folds; {csv_path}")
    return csv_path


def ensure_training_manifest(args, project_path):
    return prepare_manifest(project_path(args.feat_base), args.feature_dirs, project_path(args.clinical_path),
                            args.cohort, int(args.cv_folds), split_seed(args), project_path(args.manifest),
                            project_path(args.manifest_dir), bool(args.build_manifest))


def main() -> None:
    args = parse_args()
    prepare_manifest(args.feat_base, args.feature_dirs, args.clinical_path, args.experiment_name,
                     args.cv_folds, args.seed, args.output_dir / "fusion_manifest.csv", args.output_dir)


if __name__ == "__main__":
    main()
