"""
MPD-DF 真实数据训练入口。

示例：
    python train_mpddf.py --data-dir "D:\\1dcnn\\data\\MPD-DF\\preprocessed" --dry-run
    python train_mpddf.py --data-dir "D:\\1dcnn\\data\\MPD-DF\\preprocessed" --epochs 2
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from config import BATCH_SIZE, CHECKPOINT_DIR, LOG_DIR, MAX_EPOCHS, NUM_CLASSES
from inference import predict_modalities
from model import MPDDFFatigueNet
from mpddf_dataset import (
    MPDDFDataset,
    MPDDFSubjectData,
    label_distribution,
    load_mpddf_directory,
    split_subjects,
)
from trainer import Trainer
from utils import evaluate_predictions


def _parse_args():
    parser = argparse.ArgumentParser(description="Train MPD-DF fatigue model")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="D:\\1dcnn\\data\\MPD-DF\\preprocessed",
        help="MPD-DF preprocessed dataset root directory",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--log-dir",
        type=str,
        default=LOG_DIR,
        help="TensorBoard root log directory",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Limit subjects for quick smoke tests",
    )
    parser.add_argument(
        "--max-windows-per-subject",
        type=int,
        default=None,
        help="Limit windows per subject for quick smoke training",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load data, split subjects and print shapes without training",
    )
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="fatigue_f1",
        choices=["fatigue_f1", "balanced_accuracy", "pr_auc", "roc_auc"],
        help="Validation metric used to choose the fatigue decision threshold",
    )
    return parser.parse_args()


def _subject_ids(subjects):
    return [subject.subject_id for subject in subjects]


def _limit_windows(subjects, max_windows):
    if max_windows is None:
        return subjects
    limited = []
    for subject in subjects:
        n = min(max_windows, len(subject))
        limited.append(
            MPDDFSubjectData(
                subject_id=subject.subject_id,
                eeg=subject.eeg[:n],
                ecg=subject.ecg[:n],
                eog=subject.eog[:n],
                res=subject.res[:n],
                labels=subject.labels[:n],
                discarded_windows=subject.discarded_windows,
            )
        )
    return limited


def _print_split_summary(name, subjects):
    distribution = label_distribution(subjects)
    n_windows = sum(len(subject) for subject in subjects)
    discarded = sum(subject.discarded_windows for subject in subjects)
    print(
        f"{name}: subjects={len(subjects)}, windows={n_windows}, "
        f"awake={distribution[0]}, fatigue={distribution[1]}, discarded={discarded}"
    )
    print(f"  subject_ids={_subject_ids(subjects)}")


def _compute_class_weights(subjects, num_classes=NUM_CLASSES):
    labels = np.concatenate([subject.labels for subject in subjects])
    counts = np.bincount(labels, minlength=num_classes)[:num_classes]
    total = int(np.sum(counts))
    weights = np.ones(num_classes, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    return torch.tensor(weights, dtype=torch.float32)


def _make_loaders(train_subjects, val_subjects, test_subjects, batch_size):
    train_loader = torch.utils.data.DataLoader(
        MPDDFDataset(train_subjects), batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        MPDDFDataset(val_subjects), batch_size=batch_size, shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        MPDDFDataset(test_subjects), batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader


def _print_first_batch(loader):
    batch = next(iter(loader))
    eeg, ecg, eog, res, labels = batch
    print("First batch shapes:")
    print(f"  EEG: {tuple(eeg.shape)}")
    print(f"  ECG: {tuple(ecg.shape)}")
    print(f"  EOG: {tuple(eog.shape)}")
    print(f"  RES: {tuple(res.shape)}")
    print(f"  labels: {tuple(labels.shape)}")


def _print_device_info(device):
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")


def _make_tensorboard_log_dir(
    base_log_dir, seed, batch_size, epochs, run_started_at=None
):
    run_started_at = run_started_at or datetime.now()
    timestamp = run_started_at.strftime("%Y%m%d_%H%M%S")
    run_group = f"mpddf_seed{seed}_bs{batch_size}_ep{epochs}"
    return Path(base_log_dir) / run_group / timestamp


def _collect_probabilities(model, loader):
    y_true = []
    y_probs = []

    for batch in loader:
        *inputs, labels = batch
        probs = predict_modalities(model, *inputs).cpu().numpy()
        y_true.extend(labels.numpy().tolist())
        y_probs.extend(probs[:, 1].tolist())

    return np.asarray(y_true), np.asarray(y_probs)


def _predictions_from_threshold(y_probs, threshold):
    return (np.asarray(y_probs) >= threshold).astype(np.int64)


def _search_best_threshold(
    y_true,
    y_probs,
    thresholds=None,
    metric_name="fatigue_f1",
):
    thresholds = (
        np.asarray(thresholds, dtype=float)
        if thresholds is not None
        else np.round(np.arange(0.10, 0.91, 0.01), 2)
    )
    best_threshold = 0.5
    best_metrics = None
    best_value = float("-inf")

    for threshold in thresholds:
        y_pred = _predictions_from_threshold(y_probs, float(threshold))
        metrics = evaluate_predictions(y_true, y_pred, y_probs)
        value = metrics.get(metric_name, float("-inf"))
        if np.isnan(value):
            continue
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
            best_metrics = metrics

    if best_metrics is None:
        best_metrics = _evaluate_probabilities(y_true, y_probs, threshold=0.5)
    return best_threshold, best_metrics


def _evaluate_probabilities(y_true, y_probs, threshold):
    y_pred = _predictions_from_threshold(y_probs, threshold)
    return evaluate_predictions(y_true, y_pred, y_probs)


def _evaluate_model(model, test_loader, threshold=0.5):
    y_true, y_probs = _collect_probabilities(model, test_loader)
    return _evaluate_probabilities(y_true, y_probs, threshold=threshold)


def main():
    args = _parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data-dir does not exist: {data_dir}")

    print("MPD-DF training pipeline")
    print(f"data_dir={data_dir}")
    print(f"batch_size={args.batch_size}, epochs={args.epochs}, seed={args.seed}")

    subjects = load_mpddf_directory(data_dir, max_subjects=args.max_subjects)
    subjects = _limit_windows(subjects, args.max_windows_per_subject)
    print(f"Loaded subjects: {len(subjects)}")

    train_subjects, val_subjects, test_subjects = split_subjects(
        subjects, seed=args.seed
    )
    train_loader, val_loader, test_loader = _make_loaders(
        train_subjects, val_subjects, test_subjects, args.batch_size
    )

    _print_split_summary("train", train_subjects)
    _print_split_summary("val", val_subjects)
    _print_split_summary("test", test_subjects)
    _print_first_batch(train_loader)

    if not val_subjects or not test_subjects:
        print(
            "WARNING: val/test split is empty. Dry-run can inspect shapes, "
            "but formal training needs at least 3 subjects."
        )

    if args.dry_run:
        print("Dry run complete. No training executed.")
        return

    if not val_subjects or not test_subjects:
        raise ValueError(
            "训练需要非空 val/test split。请不要在正式训练时使用过小的 "
            "--max-subjects；建议至少使用 3 个被试，正式实验使用全部被试。"
        )

    first_subject = train_subjects[0]
    model = MPDDFFatigueNet(
        eeg_channels=first_subject.eeg.shape[1],
        ecg_channels=first_subject.ecg.shape[1],
        eog_channels=first_subject.eog.shape[1],
        res_channels=first_subject.res.shape[1],
        num_classes=NUM_CLASSES,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_device_info(device)
    tensorboard_log_dir = _make_tensorboard_log_dir(
        args.log_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    class_weights = _compute_class_weights(train_subjects)
    print(f"class_weights={class_weights.tolist()}")
    print(f"tensorboard_log_dir={tensorboard_log_dir}")
    print(f"TensorBoard command: D:\\Python39\\python.exe -m tensorboard.main --logdir {Path(args.log_dir)}")

    trainer = Trainer(
        model,
        device=device,
        max_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        tensorboard_log_dir=str(tensorboard_log_dir),
        class_weights=class_weights,
    )
    history = trainer.fit(train_loader, val_loader)

    val_y_true, val_y_probs = _collect_probabilities(trainer.model, val_loader)
    best_threshold, best_threshold_metrics = _search_best_threshold(
        val_y_true,
        val_y_probs,
        metric_name=args.threshold_metric,
    )
    print(f"threshold_metric={args.threshold_metric}")
    print(f"best_threshold={best_threshold:.2f}")
    print(
        "best_threshold_val_metrics="
        f"fatigue_precision={best_threshold_metrics['fatigue_precision']:.4f}, "
        f"fatigue_recall={best_threshold_metrics['fatigue_recall']:.4f}, "
        f"fatigue_f1={best_threshold_metrics['fatigue_f1']:.4f}, "
        f"balanced_accuracy={best_threshold_metrics['balanced_accuracy']:.4f}, "
        f"pr_auc={best_threshold_metrics['pr_auc']:.4f}, "
        f"roc_auc={best_threshold_metrics['roc_auc']:.4f}"
    )
    metrics = _evaluate_model(
        trainer.model,
        test_loader,
        threshold=best_threshold,
    )

    print("Training complete")
    print(f"best_val_loss={history['best_val_loss']:.4f}")
    print(f"test_threshold={best_threshold:.2f}")
    print(f"test_accuracy={metrics['accuracy']:.4f}")
    print(f"test_f1={metrics['f1_score']:.4f}")
    if "fatigue_precision" in metrics:
        print(f"test_fatigue_precision={metrics['fatigue_precision']:.4f}")
        print(f"test_fatigue_recall={metrics['fatigue_recall']:.4f}")
        print(f"test_fatigue_f1={metrics['fatigue_f1']:.4f}")
        print(f"test_balanced_accuracy={metrics['balanced_accuracy']:.4f}")
    if "pr_auc" in metrics and not np.isnan(metrics["pr_auc"]):
        print(f"test_pr_auc={metrics['pr_auc']:.4f}")
    print(f"test_confusion_matrix={metrics['confusion_matrix']}")
    if "roc_auc" in metrics and not np.isnan(metrics["roc_auc"]):
        print(f"test_roc_auc={metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
