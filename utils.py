"""
辅助工具模块。

提供准确率、F1-score、混淆矩阵等评估指标。
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_accuracy(y_true, y_pred):
    """计算准确率。

    参数
    ----------
    y_true : array-like
        真实标签。
    y_pred : array-like
        预测标签。

    返回
    -------
    acc : float
        准确率。
    """
    return float(accuracy_score(y_true, y_pred))


def compute_f1(y_true, y_pred, average="weighted"):
    """计算 F1-score。

    参数
    ----------
    y_true : array-like
        真实标签。
    y_pred : array-like
        预测标签。
    average : str
        多分类平均策略，'weighted'、'macro' 或 'binary'。

    返回
    -------
    f1 : float
        F1-score。
    """
    return float(f1_score(y_true, y_pred, average=average))


def compute_confusion_matrix(y_true, y_pred, labels=None):
    """计算混淆矩阵。

    参数
    ----------
    y_true : array-like
        真实标签。
    y_pred : array-like
        预测标签。
    labels : list, optional
        类别标签顺序。

    返回
    -------
    cm : np.ndarray, shape (n_classes, n_classes)
        混淆矩阵。
    """
    return confusion_matrix(y_true, y_pred, labels=labels)


def compute_classification_report(y_true, y_pred, target_names=None):
    """生成分类报告（精确率、召回率、F1-score）。

    参数
    ----------
    y_true : array-like
        真实标签。
    y_pred : array-like
        预测标签。
    target_names : list of str, optional
        类别名称。

    返回
    -------
    report : str
        格式化的分类报告。
    """
    return classification_report(y_true, y_pred, target_names=target_names)


def compute_roc_auc(y_true, y_score, multi_class="ovr"):
    """计算 ROC-AUC。

    参数
    ----------
    y_true : array-like
        真实标签。
    y_score : array-like
        预测概率（二分类时 shape 为 (N,)，多分类为 (N, C)）。
    multi_class : str
        多分类策略，'ovr' 或 'ovo'。

    返回
    -------
    auc : float
        ROC-AUC 得分。
    """
    return float(roc_auc_score(y_true, y_score, multi_class=multi_class))


def evaluate_predictions(y_true, y_pred, y_probs=None):
    """综合评估预测结果。

    参数
    ----------
    y_true : np.ndarray
        真实标签。
    y_pred : np.ndarray
        预测标签。
    y_probs : np.ndarray, optional
        预测概率，shape (N, num_classes) 或 (N,)。

    返回
    -------
    metrics : dict
        包含 accuracy, f1_weighted, confusion_matrix 和可选的 roc_auc。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(unique_classes)

    if n_classes == 2:
        f1_avg = "binary"
    else:
        f1_avg = "weighted"

    metrics = {
        "accuracy": compute_accuracy(y_true, y_pred),
        "f1_score": compute_f1(y_true, y_pred, average=f1_avg),
        "confusion_matrix": compute_confusion_matrix(y_true, y_pred).tolist(),
    }

    if 0 in unique_classes and 1 in unique_classes:
        precision, recall, fatigue_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            pos_label=1,
            average="binary",
            zero_division=0,
        )
        metrics.update(
            {
                "fatigue_precision": float(precision),
                "fatigue_recall": float(recall),
                "fatigue_f1": float(fatigue_f1),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            }
        )

    if y_probs is not None:
        y_probs = np.asarray(y_probs)
        if y_probs.ndim == 2 and y_probs.shape[1] == 2:
            fatigue_scores = y_probs[:, 1]
        elif y_probs.ndim == 1:
            fatigue_scores = y_probs
        else:
            fatigue_scores = None

        if fatigue_scores is not None and len(np.unique(y_true)) == 2:
            metrics["pr_auc"] = float(average_precision_score(y_true, fatigue_scores))

        try:
            metrics["roc_auc"] = compute_roc_auc(
                y_true, y_probs, multi_class="ovr" if n_classes > 2 else "raise"
            )
        except ValueError:
            # 二分类时 y_probs 应该 shape 为 (N,) 或 (N, 2)
            if y_probs.ndim == 2 and y_probs.shape[1] == 2:
                metrics["roc_auc"] = compute_roc_auc(
                    y_true, y_probs[:, 1], multi_class="raise"
                )
            elif y_probs.ndim == 1:
                metrics["roc_auc"] = compute_roc_auc(
                    y_true, y_probs, multi_class="raise"
                )

    return metrics
