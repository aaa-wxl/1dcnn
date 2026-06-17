import torch
from datetime import datetime
import numpy as np
import pytest

import train_mpddf


def test_print_device_info_includes_cuda_gpu_name(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")

    train_mpddf._print_device_info(torch.device("cuda"))

    output = capsys.readouterr().out
    assert "device=cuda" in output
    assert "gpu=Test GPU" in output


def test_make_tensorboard_log_dir_uses_run_settings(tmp_path):
    log_dir = train_mpddf._make_tensorboard_log_dir(
        tmp_path,
        seed=42,
        batch_size=8,
        epochs=10,
        run_started_at=datetime(2026, 6, 13, 11, 55, 39),
    )

    assert log_dir == tmp_path / "mpddf_seed42_bs8_ep10" / "20260613_115539"


def test_compute_class_weights_from_training_subjects():
    subject = train_mpddf.MPDDFSubjectData(
        subject_id="01",
        eeg=np.zeros((4, 32, 5000), dtype=np.float32),
        ecg=np.zeros((4, 1, 10240), dtype=np.float32),
        eog=np.zeros((4, 2, 2560), dtype=np.float32),
        res=np.zeros((4, 1, 320), dtype=np.float32),
        labels=np.asarray([0, 0, 0, 1], dtype=np.int64),
    )

    weights = train_mpddf._compute_class_weights([subject])

    assert torch.allclose(weights, torch.tensor([4 / 6, 2.0], dtype=torch.float32))


class OneInputProbModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return torch.log(
            torch.tensor(
                [
                    [0.8, 0.2],
                    [0.4, 0.6],
                    [0.3, 0.7],
                ],
                dtype=torch.float32,
                device=x.device,
            )
        )


def test_collect_probabilities_returns_labels_and_fatigue_probs():
    x = torch.zeros(3, 1)
    labels = torch.tensor([0, 1, 1], dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, labels),
        batch_size=3,
        shuffle=False,
    )

    y_true, y_probs = train_mpddf._collect_probabilities(OneInputProbModel(), loader)

    assert y_true.tolist() == [0, 1, 1]
    assert np.allclose(y_probs, [0.2, 0.6, 0.7])


def test_search_best_threshold_optimizes_fatigue_f1():
    y_true = np.asarray([0, 0, 1, 1])
    y_probs = np.asarray([0.45, 0.55, 0.40, 0.90])
    thresholds = np.asarray([0.50, 0.65])

    threshold, metrics = train_mpddf._search_best_threshold(
        y_true,
        y_probs,
        thresholds=thresholds,
        metric_name="fatigue_f1",
    )

    assert threshold == 0.65
    assert metrics["fatigue_precision"] == 1.0
    assert metrics["fatigue_recall"] == 0.5
    assert metrics["fatigue_f1"] == pytest.approx(2 / 3)


def test_evaluate_probabilities_uses_threshold():
    y_true = np.asarray([0, 0, 1, 1])
    y_probs = np.asarray([0.45, 0.55, 0.60, 0.90])

    metrics = train_mpddf._evaluate_probabilities(y_true, y_probs, threshold=0.65)

    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]
    assert metrics["fatigue_precision"] == 1.0
    assert metrics["fatigue_recall"] == 0.5


def test_parse_args_accepts_threshold_metric(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["train_mpddf.py", "--threshold-metric", "balanced_accuracy"],
    )

    args = train_mpddf._parse_args()

    assert args.threshold_metric == "balanced_accuracy"
