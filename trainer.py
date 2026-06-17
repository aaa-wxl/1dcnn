"""
训练器模块。

提供训练循环、验证循环、早停机制、checkpoint 保存和学习率调度。
"""

import os
import copy
import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from config import (
    MAX_EPOCHS,
    EARLY_STOP_PATIENCE,
    LR_SCHEDULER_PATIENCE,
    LR_SCHEDULER_FACTOR,
    CHECKPOINT_DIR,
    NUM_CLASSES,
)


class Trainer:
    """多模态疲劳识别模型训练器。

    参数
    ----------
    model : nn.Module
        MultimodalFatigueNet 实例。
    device : torch.device
        训练设备（cpu 或 cuda）。
    learning_rate : float
        初始学习率。
    weight_decay : float
        Adam 权重衰减。
    max_epochs : int
        最大训练轮次。
    early_stop_patience : int
        早停耐心值（epoch 数）。
    checkpoint_dir : str
        checkpoint 保存目录。
    """

    def __init__(
        self,
        model,
        device=None,
        learning_rate=1e-3,
        weight_decay=1e-5,
        max_epochs=MAX_EPOCHS,
        early_stop_patience=EARLY_STOP_PATIENCE,
        checkpoint_dir=CHECKPOINT_DIR,
        tensorboard_log_dir=None,
        class_weights=None,
    ):
        self.model = model
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        self.class_weights = self._prepare_class_weights(class_weights)
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE,
        )

        self.max_epochs = max_epochs
        self.early_stop_patience = early_stop_patience
        self.checkpoint_dir = checkpoint_dir
        self.tensorboard_log_dir = tensorboard_log_dir
        self.tensorboard_writer = self._create_tensorboard_writer(
            tensorboard_log_dir
        )

        # 训练状态
        self.best_val_loss = float("inf")
        self.best_val_f1 = float("-inf")
        self.best_val_auc = float("-inf")
        self.best_model_state = None
        self.epochs_without_improvement = 0
        self.current_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_metrics = []

    def _prepare_class_weights(self, class_weights):
        if class_weights is None:
            return None
        return torch.as_tensor(
            class_weights,
            dtype=torch.float32,
            device=self.device,
        )

    def _create_tensorboard_writer(self, log_dir):
        if log_dir is None:
            return None
        if SummaryWriter is None:
            raise ImportError(
                "TensorBoard is not installed. 请运行: "
                "& D:\\Python39\\python.exe -m pip install tensorboard"
            )
        return SummaryWriter(log_dir)

    def _log_tensorboard_epoch(self, epoch, train_loss, val_loss, val_acc, metrics):
        if self.tensorboard_writer is None:
            return
        lr = self.optimizer.param_groups[0]["lr"]
        self.tensorboard_writer.add_scalar("Loss/train", train_loss, epoch)
        self.tensorboard_writer.add_scalar("Loss/val", val_loss, epoch)
        self.tensorboard_writer.add_scalar("Accuracy/val", val_acc, epoch)
        for key in (
            "fatigue_precision",
            "fatigue_recall",
            "fatigue_f1",
            "balanced_accuracy",
            "pr_auc",
            "roc_auc",
        ):
            value = metrics.get(key)
            if value is not None and not math.isnan(value):
                self.tensorboard_writer.add_scalar(f"Metrics/{key}", value, epoch)
        self.tensorboard_writer.add_scalar("LearningRate", lr, epoch)

    def _close_tensorboard_writer(self):
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()

    def _compute_validation_metrics(self, y_true, y_pred, y_score):
        if len(y_true) == 0:
            return {
                "fatigue_precision": 0.0,
                "fatigue_recall": 0.0,
                "fatigue_f1": 0.0,
                "balanced_accuracy": 0.0,
                "pr_auc": float("nan"),
                "roc_auc": float("nan"),
            }

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[1],
            average="binary",
            zero_division=0,
        )
        metrics = {
            "fatigue_precision": float(precision),
            "fatigue_recall": float(recall),
            "fatigue_f1": float(f1),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
        }
        if len(np.unique(y_true)) == 2:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        return metrics

    def train_epoch(self, train_loader):
        """执行一个训练轮次。

        参数
        ----------
        train_loader : DataLoader
            训练数据加载器，每个 batch 返回 (*modalities, labels)。

        返回
        -------
        avg_loss : float
            该 epoch 的平均训练 loss。
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            inputs, labels = self._to_device(batch)

            # 前向传播
            logits = self.model(*inputs)
            loss = self.criterion(logits, labels)

            # 反向传播
            self.optimizer.zero_grad()
            #计算梯度 参数应该往哪个方向改，才能让 loss 变小
            loss.backward()
            #更新参数 根据计算的梯度调整参数值，使 loss 变小
            #参数 = 参数 - 学习率 * 梯度
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.train_losses.append(avg_loss)
        return avg_loss

    @torch.no_grad()
    def validate(self, val_loader):
        """在验证集上评估模型。

        参数
        ----------
        val_loader : DataLoader
            验证数据加载器。

        返回
        -------
        avg_loss : float
            验证集平均 loss。
        accuracy : float
            验证集准确率。
        """
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        n_batches = 0
        all_labels = []
        all_preds = []
        all_scores = []

        for batch in val_loader:
            inputs, labels = self._to_device(batch)
            logits = self.model(*inputs)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            n_batches += 1

            # 准确率
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            scores = torch.softmax(logits, dim=1)[:, 1]
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_preds.extend(preds.detach().cpu().numpy().tolist())
            all_scores.extend(scores.detach().cpu().numpy().tolist())

        avg_loss = total_loss / max(n_batches, 1)
        accuracy = total_correct / max(total_samples, 1)
        metrics = self._compute_validation_metrics(
            np.asarray(all_labels),
            np.asarray(all_preds),
            np.asarray(all_scores),
        )
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        self.val_metrics.append(metrics)
        return avg_loss, accuracy, metrics

    def fit(self, train_loader, val_loader):
        """完整训练流程。

        执行 max_epochs 轮训练，每轮后验证。
        如果 val_loss 未改善超过 early_stop_patience 轮，则提前停止。

        参数
        ----------
        train_loader : DataLoader
            训练数据加载器。
        val_loader : DataLoader
            验证数据加载器。

        返回
        -------
        history : dict
            包含 train_losses, val_losses, val_accuracies 的字典。
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        for epoch in range(self.max_epochs):
            self.current_epoch = epoch

            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc, val_metrics = self.validate(val_loader)

            # 学习率调度
            self.scheduler.step(val_loss)

            print(
                f"Epoch {epoch + 1:3d}/{self.max_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Val F1: {val_metrics['fatigue_f1']:.4f} | "
                f"Val Bal Acc: {val_metrics['balanced_accuracy']:.4f} | "
                f"Val PR-AUC: {val_metrics['pr_auc']:.4f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            self._log_tensorboard_epoch(
                epoch, train_loss, val_loss, val_acc, val_metrics
            )

            # ---- 早停与 checkpoint ----
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self._save_checkpoint(epoch)
            else:
                self.epochs_without_improvement += 1

            val_f1 = val_metrics["fatigue_f1"]
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self._save_checkpoint(
                    epoch,
                    filename="best_val_f1_model.pt",
                    model_state=copy.deepcopy(self.model.state_dict()),
                    extra={"best_val_f1": self.best_val_f1},
                )

            val_auc = val_metrics["pr_auc"]
            if not math.isnan(val_auc) and val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self._save_checkpoint(
                    epoch,
                    filename="best_val_auc_model.pt",
                    model_state=copy.deepcopy(self.model.state_dict()),
                    extra={"best_val_auc": self.best_val_auc},
                )

            if self.epochs_without_improvement >= self.early_stop_patience:
                print(
                    f"早停触发：{self.early_stop_patience} 个 epoch 无改善。"
                )
                break

        # 恢复最佳权重
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        self._close_tensorboard_writer()

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies,
            "val_metrics": self.val_metrics,
            "best_val_loss": self.best_val_loss,
            "best_val_f1": self.best_val_f1,
            "best_val_auc": self.best_val_auc,
            "stopped_early": self.epochs_without_improvement >= self.early_stop_patience,
        }

    def _save_checkpoint(
        self,
        epoch,
        filename="best_model.pt",
        model_state=None,
        extra=None,
    ):
        """保存模型 checkpoint。

        包含 model_state_dict、optimizer_state_dict、epoch、best_val_loss。
        """
        path = os.path.join(self.checkpoint_dir, filename)
        state = self.best_model_state if model_state is None else model_state
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        """从 checkpoint 恢复训练状态。

        参数
        ----------
        path : str
            checkpoint 文件路径。

        异常
        ------
        FileNotFoundError
            如果文件不存在。
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint 文件不存在: {path}")

        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.best_val_f1 = checkpoint.get("best_val_f1", self.best_val_f1)
        self.best_val_auc = checkpoint.get("best_val_auc", self.best_val_auc)
        self.current_epoch = checkpoint.get("epoch", 0)
        return checkpoint

    def _to_device(self, batch):
        """将 batch 数据转移到指定设备。

        支持旧三模态 batch: (eeg, ecg, resp, labels)，也支持
        MPD-DF 四模态 batch: (eeg, ecg, eog, res, labels)。
        """
        *inputs, labels = batch
        return tuple(x.to(self.device) for x in inputs), labels.to(self.device)
