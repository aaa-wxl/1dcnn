import numpy as np

from utils import evaluate_predictions


def test_evaluate_predictions_returns_fatigue_metrics():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    y_probs = np.array([0.9, 0.4, 0.8, 0.1])

    metrics = evaluate_predictions(y_true, y_pred, y_probs)

    assert metrics["fatigue_precision"] == 0.5
    assert metrics["fatigue_recall"] == 0.5
    assert metrics["fatigue_f1"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert "pr_auc" in metrics
    assert "roc_auc" in metrics
