"""Patient-disjoint two-stage classification: mean fusion then embedding routing."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_DIR = PROJECT_ROOT / "code"
for path in (PROJECT_ROOT, CODE_DIR, CODE_DIR / "architecture", CODE_DIR / "modules"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from architecture.gme_model import GMEModel
from data_utils.cohort import load_experiment_data
from data_utils.gme_dataset import MultiEncoderSlideDataset, infer_input_dims
from train.gme.profiling import move_features, profile_gme_efficiency
from train.gme.config import parse_args
from train.gme.selection import select_stage, validation_rank, validation_score
from data_utils.patient_splits import (
    stratified_patient_split_indices, validate_outer_patient_split, patient_split_assignments,
)
from data_utils.patient_splits import split_seed
from utils.build_embedding_manifest import ensure_training_manifest
from utils.output_guard import allocate_run_dir, prepare_explicit_run_dir
from utils.mean_fusion_results import summarize_mean_fusion


DEFAULT_MANIFEST = PROJECT_ROOT / "output" / "Manifests" / "Manifests_seed35" / "fusion_manifest.csv"
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "output" / "Manifests"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "GME"
DEFAULT_FEATURE_DIRS = [
    "features_hoptimus1",
    "features_virchow",
    "features_hoptimus0",
]



DEFAULT_DECISION_THRESHOLD = 0.5

def project_path(value: str | Path) -> Path:
    """Resolve repository-relative paths independently of the caller's cwd."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class EvalResult:
    auc: float
    auprc: float
    threshold: float
    accuracy: float
    f1: float
    precision: float
    recall: float
    tn: int
    fp: int
    fn: int
    tp: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split_indices(dataset, val_fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    return stratified_patient_split_indices(dataset, val_fraction, seed)


def resolve_device(args: argparse.Namespace) -> torch.device:
    device_name = str(args.device).lower()
    if device_name.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[Warning] CUDA requested but unavailable. Falling back to CPU.")
            args.device = "cpu"
            return torch.device("cpu")
        if args.gpu_id is not None and device_name == "cuda":
            args.device = f"cuda:{int(args.gpu_id)}"
        device = torch.device(args.device)
        if device.index is not None:
            torch.cuda.set_device(device)
        return device
    if device_name != "cpu":
        raise ValueError(f"Unsupported device: {args.device}. Use 'cpu', 'cuda', or 'cuda:<index>'.")
    return torch.device("cpu")


def ensure_manifest(args: argparse.Namespace) -> Path:
    return ensure_training_manifest(args, project_path)


def compute_metrics(labels: Sequence[int], probs: Sequence[float], decision_threshold: float) -> EvalResult:
    labels_np = np.asarray(labels, dtype=int)
    probs_np = np.asarray(probs, dtype=float)
    threshold = float(decision_threshold)
    if not np.isfinite(threshold):
        raise ValueError(f"decision_threshold must be finite, got {threshold}")
    preds_np = (probs_np >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels_np, preds_np, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(labels_np, probs_np)
    except ValueError:
        auc = np.nan
    try:
        auprc = average_precision_score(labels_np, probs_np)
    except ValueError:
        auprc = np.nan

    return EvalResult(
        auc=float(auc),
        auprc=float(auprc),
        threshold=float(threshold),
        accuracy=float(accuracy_score(labels_np, preds_np)),
        f1=float(f1_score(labels_np, preds_np, zero_division=0)),
        precision=float(precision_score(labels_np, preds_np, zero_division=0)),
        recall=float(recall_score(labels_np, preds_np, zero_division=0)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def save_checkpoint(path: Path, model: GMEModel, epoch: int, metrics: EvalResult, extra: Mapping[str, object] | None = None) -> None:
    payload = {
        "epoch": int(epoch),
        "state_dict": model.state_dict(),
        "projection_heads": model.projection_heads.state_dict(),
        "downstream_head": model.downstream_head,
        "metrics": asdict(metrics),
    }
    if extra:
        payload.update(dict(extra))
    torch.save(payload, path)


@torch.no_grad()
def evaluate_mean_teacher(
    model: GMEModel,
    dataset,
    device: torch.device,
    decision_threshold: float,
    predictions_path: Path | None = None,
) -> EvalResult:
    model.eval()
    labels: List[int] = []
    probabilities: List[float] = []
    slide_ids = []
    for idx in range(len(dataset)):
        raw_features, label, slide_id = dataset[idx]
        raw_features = move_features(raw_features, device)
        logits, _ = model.forward_mean_fusion(model.project(raw_features))
        labels.append(int(label))
        probabilities.append(float(torch.softmax(logits, dim=1)[0, 1].cpu()))
        slide_ids.append(slide_id)
    metrics = compute_metrics(labels, probabilities, decision_threshold)
    if predictions_path is not None:
        pd.DataFrame({
            "slide_id": slide_ids, "label": labels, "prob_class1": probabilities,
            "threshold": decision_threshold,
            "pred": [int(prob >= decision_threshold) for prob in probabilities],
        }).to_csv(predictions_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    return metrics


def evaluate_mean_checkpoint(model, checkpoint_path, dataset, device, decision_threshold, predictions_path):
    """Load the actual inner-selected teacher, then evaluate its explicit mean path.

    This replaces the supplied model's weights. Call only after all final-model
    artifacts and profiling have been saved; no selection uses these test scores.
    """
    payload = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(payload["state_dict"], strict=True)
    metrics = evaluate_mean_teacher(model, dataset, device, decision_threshold, predictions_path)
    return metrics, int(payload["epoch"])


def summarize_metrics(fold_rows: List[Mapping[str, object]], output_dir: Path) -> None:
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    summary_rows = []
    for metric in ["auc", "auprc", "accuracy", "f1", "precision", "recall", "parameters", "flops", "inference_time",
                   "peak_gpu_memory", "peak_gpu_memory_max"]:
        values = pd.to_numeric(fold_df[metric], errors="coerce")
        if values.notna().sum() == 0:
            summary_rows.append({
                "metric": metric,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "median": np.nan,
                "max": np.nan,
            })
            continue
        summary_rows.append({
            "metric": metric,
            "mean": float(values.mean(skipna=True)),
            "std": float(values.std(skipna=True, ddof=1)) if values.notna().sum() > 1 else 0.0,
            "min": float(values.min(skipna=True)),
            "median": float(values.median(skipna=True)),
            "max": float(values.max(skipna=True)),
        })
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "summary_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    seed_everything(args.seed)

    manifest_path = ensure_manifest(args)
    args.manifest = manifest_path
    manifest = pd.read_csv(manifest_path, dtype={"slide_id": str, "patient_id": str})
    clinical_df, _, _, cohort = load_experiment_data(args.experiment_name, args.clinical_path)
    if cohort.label_col != args.label_col:
        raise RuntimeError("Resolved cohort label does not match the training configuration.")
    clinical_df["slide_id"] = clinical_df["slide_id"].astype(str)

    all_folds = sorted(manifest["fold"].dropna().astype(int).unique().tolist())
    folds = args.folds if args.folds else all_folds
    missing_folds = sorted(set(folds) - set(all_folds))
    if missing_folds:
        raise ValueError(f"Requested folds not found in manifest: {missing_folds}. Available: {all_folds}")

    if args.run_dir is not None:
        # An explicit run directory is accepted only when it is new or empty.
        # This prevents a typo such as ``--run-dir output`` from reusing a
        # directory that contains previous experiments.
        output_dir = prepare_explicit_run_dir(args.run_dir)
    else:
        output_dir = allocate_run_dir(args.output_dir, args.experiment_name)
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    print("=" * 80)
    print("Middle-fusion training")
    print("=" * 80)
    print(f"Manifest: {manifest_path}")
    print(f"Clinical: {args.clinical_path}")
    print(f"Folds: {folds}")
    print(f"Training protocol: {args.training_protocol}")
    if args.training_protocol == "fixed_split_no_refit" and len(folds) > 1:
        print(
            "[Note] fixed_split_no_refit runs once per selected fold. "
            "Set folds: [1] for a single fixed train/validation/test experiment."
        )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.current_device()} | {torch.cuda.get_device_name(device)}")
    print(f"Output: {output_dir}")
    print()

    fold_rows: List[Mapping[str, object]] = []
    for fold in folds:
        fold_row = run_fold(args, int(fold), manifest, clinical_df, device, output_dir)
        fold_rows.append(fold_row)
        summarize_metrics(fold_rows, output_dir)
        summarize_mean_fusion(
            [output_dir / f"fold_{row['fold']}" / "mean_fusion.csv" for row in fold_rows], output_dir
        )

    summarize_metrics(fold_rows, output_dir)

    print("\nSummary:")
    print(pd.read_csv(output_dir / "summary_metrics.csv").to_string(index=False))
    print(f"\nSaved output: {output_dir}")


def train_epoch(model, dataset, optimizer, device, grad_clip, stage):
    model.train()
    total = 0.0
    for index in np.random.permutation(len(dataset)):
        features, label, _ = dataset[int(index)]
        features = move_features(features, device)
        optimizer.zero_grad(set_to_none=True)
        if stage == "stage1":
            logits, _ = model.forward_mean_fusion(model.project(features))
        else:
            logits, _, _ = model(features)
        loss = F.cross_entropy(logits, torch.tensor([label], device=device, dtype=torch.long))
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.detach().cpu())
    return total / len(dataset)


@torch.no_grad()
def evaluate_stage2(model, dataset, device, decision_threshold, fused_output_dir=None):
    model.eval()
    rows, weight_rows = [], []
    if fused_output_dir is not None:
        fused_output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(len(dataset)):
        features, label, slide_id = dataset[index]
        logits, _, routed = model(move_features(features, device))
        prob = float(torch.softmax(logits, dim=1)[0, 1].cpu())
        rows.append(dict(slide_id=slide_id, label=int(label), prob_class1=prob))
        for name, weight, score in zip(routed.encoder_names, routed.weights.cpu().tolist(), routed.combined_scores.cpu().tolist()):
            weight_rows.append(dict(slide_id=slide_id, encoder=name, weight=weight, routing_score=score))
        if fused_output_dir is not None:
            with h5py.File(fused_output_dir / f"{slide_id}.h5", "w") as handle:
                handle.create_dataset("features", data=routed.fused.cpu().numpy(), compression="gzip")
    predictions = pd.DataFrame(rows)
    metrics = compute_metrics(predictions.label, predictions.prob_class1, decision_threshold)
    predictions["threshold"] = decision_threshold
    predictions["pred"] = (predictions.prob_class1 >= decision_threshold).astype(int)
    return metrics, predictions, pd.DataFrame(weight_rows)


def save_fold_outputs(fold_dir, stage_name, metrics, predictions, weights=None, efficiency=None):
    pd.DataFrame([dict(stage=stage_name, **asdict(metrics), **(efficiency or {}))]).to_csv(
        fold_dir / f"{stage_name}_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    predictions.to_csv(fold_dir / f"{stage_name}_predictions.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame([[metrics.tn, metrics.fp], [metrics.fn, metrics.tp]],
                 index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
                     fold_dir / f"{stage_name}_confusion_matrix.csv", encoding="utf-8-sig")
    if weights is not None:
        weights.to_csv(fold_dir / f"{stage_name}_routing_weights.csv", index=False, encoding="utf-8-sig", float_format="%.6f")


def run_fold(args, fold, manifest, clinical_df, device, output_dir):
    validate_outer_patient_split(manifest, clinical_df, fold)
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    def make_dataset(split, training, cap):
        return MultiEncoderSlideDataset(manifest=manifest, fold=fold, split=split,
            clinical_df=clinical_df, label_col=args.label_col, max_patches=cap, training=training)
    train_ds = make_dataset("train", True, args.max_patches)
    train_eval_ds = make_dataset("train", False, args.eval_max_patches)
    test_ds = make_dataset("val", False, args.eval_max_patches)
    train_idx, val_idx = stratified_split_indices(train_ds, args.inner_val_fraction, split_seed(args) + fold)
    inner_train, inner_val = Subset(train_ds, train_idx), Subset(train_eval_ds, val_idx)
    assignments = patient_split_assignments(clinical_df, {
        "train": [train_ds.slide_ids[i] for i in train_idx],
        "validation": [train_ds.slide_ids[i] for i in val_idx], "test": test_ds.slide_ids})
    for filename in ("patient_split_assignments.csv", "fixed_split_assignments.csv"):
        assignments.to_csv(fold_dir / filename, index=False, encoding="utf-8-sig")
    dims = infer_input_dims(manifest, fold=fold)
    dims = {name: dims[name] for name in train_ds.encoder_names}
    seed_everything(args.seed + fold)
    model = GMEModel(input_dims=dims, target_dim=args.target_dim,
        projection_dropout=args.projection_dropout, d_inner=args.d_inner, d_attn=args.d_attn,
        n_classes=args.n_classes, droprate=args.droprate, downstream_head=args.downstream_head,
        mlp_hidden_dim=args.mlp_hidden_dim, gnn_hidden_dim=args.gnn_hidden_dim, gnn_layers=args.gnn_layers,
        student_router_hidden_dim=args.student_router_hidden_dim,
        student_router_temperature=args.student_router_temperature).to(device)
    print(f"Fold {fold}: inner train={len(inner_train)}, validation={len(inner_val)}, test={len(test_ds)}")
    paths = {"stage1": fold_dir / "best_teacher.pt", "stage2": fold_dir / "best_stage2_model.pt"}
    best = {}
    stages = ("stage1", "stage2") if args.mean_fusion_warm_start else ("stage2",)
    print(f"Mean-fusion warm start: {args.mean_fusion_warm_start}; stages={stages}")
    for stage in stages:
        if stage == "stage2" and args.mean_fusion_warm_start:
            payload = torch.load(paths["stage1"], map_location=device)
            # Only these two trained components cross the stage boundary.
            model.projection_heads.load_state_dict(payload["projection_heads"])
            model.classifier.load_state_dict(payload["classifier"])
        if stage == "stage2":
            # Same Stage-2 data-order/dropout seed in the warm-start and scratch arms.
            seed_everything(args.seed + fold)
        epochs = args.teacher_epochs if stage == "stage1" else args.stage2_epochs
        patience = args.teacher_patience if stage == "stage1" else args.patience
        lr = args.teacher_lr if stage == "stage1" else args.lr_stage2
        parameters = (list(model.projection_heads.parameters()) + list(model.classifier.parameters())
                      if stage == "stage1" else list(model.parameters()))
        optimizer = torch.optim.AdamW([p for p in parameters if p.requires_grad], lr=lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr*.01)
        best_rank, stale, history = (-math.inf, -math.inf), 0, []
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, inner_train, optimizer, device, args.grad_clip, stage)
            if stage == "stage1":
                metrics = evaluate_mean_teacher(model, inner_val, device, DEFAULT_DECISION_THRESHOLD)
            else:
                metrics, _, _ = evaluate_stage2(model, inner_val, device, DEFAULT_DECISION_THRESHOLD)
            scheduler.step()
            history.append(dict(epoch=epoch, train_loss=loss, train_cls_loss=loss,
                                inner_auc=metrics.auc, inner_auprc=metrics.auprc, inner_f1=metrics.f1))
            history_name = "teacher_training_history.csv" if stage == "stage1" else "stage2_training_history.csv"
            pd.DataFrame(history).to_csv(fold_dir / history_name, index=False, encoding="utf-8-sig")
            print(f"Fold {fold} | {stage} | epoch {epoch} | loss={loss:.4f} | inner AUC={metrics.auc:.4f} | AUPRC={metrics.auprc:.4f}")
            rank = validation_rank(metrics.auc, metrics.auprc)
            if rank > best_rank:
                best_rank, stale = rank, 0
                best[stage] = dict(epoch=epoch, metrics=asdict(metrics))
                save_checkpoint(paths[stage], model, epoch, metrics, {
                    "input_dims": dims, "stage": stage, "selected_stage": stage,
                    "classifier": model.classifier.state_dict()})
            else:
                stale += 1
                if stale >= patience:
                    break
        del optimizer, scheduler
        if stage == "stage1" and stage not in best:
            raise RuntimeError(f"Fold {fold}: no Stage-1 checkpoint with finite validation AUC.")
    missing_metrics = {"auc": math.nan, "auprc": math.nan}
    m1 = best.get("stage1", {}).get("metrics", missing_metrics)
    m2 = best.get("stage2", {}).get("metrics", {"auc": math.nan, "auprc": math.nan})
    if args.mean_fusion_warm_start:
        selected = select_stage(m1["auc"], m2["auc"], stage1_auprc=m1["auprc"], stage2_auprc=m2["auprc"])
    else:
        if "stage2" not in best:
            raise RuntimeError(f"Fold {fold}: no Stage-2 checkpoint with finite validation AUC.")
        selected = "stage2"
    selection = dict(selected_stage=selected, selected_inner_epoch=best[selected]["epoch"],
        mean_fusion_warm_start=bool(args.mean_fusion_warm_start),
        score_formula="(auc + auprc) / 2",
        selection_rule=("inner_validation_mean_auc_auprc_ties_stage1" if args.mean_fusion_warm_start
                        else "stage2_only_inner_validation_auc_then_auprc"),
        stage1_checkpoint=paths["stage1"].name if args.mean_fusion_warm_start else None,
        stage2_checkpoint=paths["stage2"].name if "stage2" in best else None)
    for stage, metrics in (("stage1", m1), ("stage2", m2)):
        for key in ("auc", "auprc"):
            selection[f"{stage}_inner_{key}"] = metrics[key] if math.isfinite(metrics[key]) else None
        score = validation_score(metrics["auc"], metrics["auprc"])
        selection[f"{stage}_inner_score"] = score if math.isfinite(score) else None
    with open(fold_dir / "stage_selection.json", "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    print(f"Fold {fold}: selected {selected}, S1={selection['stage1_inner_score']}, S2={selection['stage2_inner_score']}")
    model.load_state_dict(torch.load(paths[selected], map_location=device)["state_dict"])
    model.selected_stage = selected
    metrics, predictions, weights = evaluate_stage2(model, inner_val, device, DEFAULT_DECISION_THRESHOLD)
    save_fold_outputs(fold_dir, "inner_selection", metrics, predictions, weights)
    metrics, predictions, weights = evaluate_stage2(model, test_ds, device, DEFAULT_DECISION_THRESHOLD,
        fold_dir / "fused_val_h5" if args.save_fused_h5 else None)
    efficiency = profile_gme_efficiency(model, test_ds, device, args.profile_samples, args.profile_warmup, args.profile_repeat)
    save_fold_outputs(fold_dir, "final", metrics, predictions, weights, efficiency)
    save_checkpoint(fold_dir / "best_gme_model.pt", model, best[selected]["epoch"], metrics,
        dict(input_dims=dims, stage=f"{selected}_selected_inner_checkpoint_no_refit",
             training_protocol=args.training_protocol, **selection))
    with open(fold_dir / "decision_threshold.json", "w") as handle:
        json.dump(dict(threshold=DEFAULT_DECISION_THRESHOLD, source="internal_default"), handle)
    row = dict(fold=fold, training_protocol=args.training_protocol, n_train=len(inner_train),
        n_selection_val=len(inner_val), n_test=len(test_ds), n_val=len(test_ds), weight_source="raw",
        **selection, **asdict(metrics), **efficiency)
    if args.mean_fusion_warm_start:
        mean_metrics, teacher_epoch = evaluate_mean_checkpoint(model, paths["stage1"], test_ds, device,
            DEFAULT_DECISION_THRESHOLD, fold_dir / "mean_fusion_predictions.csv")
        pd.DataFrame([dict(row_type="fold", fold=fold, auc=mean_metrics.auc, auprc=mean_metrics.auprc,
            f1=mean_metrics.f1, threshold=DEFAULT_DECISION_THRESHOLD, n_test=len(test_ds), teacher_epoch=teacher_epoch,
            checkpoint=str(paths["stage1"].resolve()))]).to_csv(fold_dir / "mean_fusion.csv", index=False,
                                                            encoding="utf-8-sig", float_format="%.6f")
    return row


if __name__ == "__main__":
    main()
