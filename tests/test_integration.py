"""
端到端集成测试。

完整管线：
    合成数据 → 预处理 → 窗口切片 → 训练 → 推理 → 输出疲劳概率
"""

import os
import tempfile

import numpy as np
import torch

from config import (
    EEG_CHANNELS,
    ECG_CHANNELS,
    RESP_CHANNELS,
    WINDOW_SAMPLES,
    FS,
    NUM_CLASSES,
)
from model import MultimodalFatigueNet
from preprocessing import preprocess_pipeline, segment_windows, zscore_normalize
from trainer import Trainer
from inference import load_model, predict_single, predict_batch
from utils import evaluate_predictions


def _make_synthetic_eeg(duration_sec=30, channels=EEG_CHANNELS, fs=FS):
    """生成合成 EEG 数据。"""
    t = np.arange(0, duration_sec, 1 / fs)
    rng = np.random.RandomState(42)
    data = np.zeros((channels, len(t)), dtype=np.float32)
    for c in range(channels):
        # 每个通道不同频率的正弦波 + 噪声
        freq = 5 + (c % 5) * 2
        data[c] = (
            0.5 * np.sin(2 * np.pi * freq * t)
            + 0.1 * np.sin(2 * np.pi * 25 * t)
            + 0.05 * rng.randn(len(t))
        )
    return data


def _make_synthetic_ecg(duration_sec=30, fs=FS):
    """生成合成 ECG 数据（模拟心跳）。"""
    t = np.arange(0, duration_sec, 1 / fs)
    hr = 70  # 心率
    rng = np.random.RandomState(43)
    signal = np.zeros(len(t), dtype=np.float32)
    beat_interval = fs * 60 / hr
    # 模拟 QRS 波
    for i in range(int(duration_sec * hr / 60)):
        center = int(i * beat_interval + rng.randint(-5, 5))
        if center < len(signal):
            width = 30
            start = max(0, center - width // 2)
            end = min(len(signal), center + width // 2)
            x = np.linspace(-np.pi, np.pi, end - start)
            signal[start:end] += 0.5 * np.exp(-x ** 2 / 2) * np.cos(x * 3)
    return signal.reshape(1, -1)


def _make_synthetic_resp(duration_sec=30, fs=FS):
    """生成合成呼吸数据（模拟胸腔起伏）。"""
    t = np.arange(0, duration_sec, 1 / fs)
    resp_rate = 16  # 呼吸频率（次/分钟）
    signal = np.sin(2 * np.pi * resp_rate / 60 * t) + 0.05 * np.random.randn(len(t))
    return signal.reshape(1, -1).astype(np.float32)


class TestEndToEnd:
    """端到端集成测试。"""

    def test_full_pipeline(self):
        """完整管线：合成数据 → 预处理 → 训练 → 推理。"""
        duration = 60  # 60 秒
        labels = np.array([0, 0, 1, 1])  # 简单的二分类标签

        # Step 1: 生成合成数据
        eeg_raw = _make_synthetic_eeg(duration, channels=32)
        ecg_raw = _make_synthetic_ecg(duration)
        resp_raw = _make_synthetic_resp(duration)

        # Step 2: 预处理 → 窗口切片
        eeg_windows = preprocess_pipeline(
            eeg_raw, modality="eeg", apply_notch=True,
            window_sec=8, step_sec=2, fs=250,
        )  # shape: (N_w, 32, 2000)

        ecg_windows = preprocess_pipeline(
            ecg_raw, modality="ecg", apply_notch=False,
            window_sec=8, step_sec=2, fs=250,
        )  # shape: (N_w, 1, 2000)

        resp_windows = preprocess_pipeline(
            resp_raw, modality="resp", apply_notch=False,
            window_sec=8, step_sec=2, fs=250,
        )  # shape: (N_w, 1, 2000)

        n_windows = eeg_windows.shape[0]
        assert n_windows > 0, "应至少切出一个窗口"

        # Step 3: 对齐标签（重复标签以匹配窗口数，简化版）
        window_labels = np.array([i % 2 for i in range(n_windows)])

        # 转为 tensor
        eeg_t = torch.from_numpy(eeg_windows).float()
        ecg_t = torch.from_numpy(ecg_windows).float()
        resp_t = torch.from_numpy(resp_windows).float()
        labels_t = torch.tensor(window_labels, dtype=torch.long)

        # 构造 DataLoader
        ds = torch.utils.data.TensorDataset(eeg_t, ecg_t, resp_t, labels_t)
        train_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
        val_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

        # Step 4: 训练
        model = MultimodalFatigueNet(eeg_channels=32, num_classes=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model, max_epochs=10, early_stop_patience=5, checkpoint_dir=tmpdir,
            )
            history = trainer.fit(train_loader, val_loader)

            # 训练应成功
            assert len(history["train_losses"]) > 0
            assert history["best_val_loss"] < float("inf")

            # Step 5: 加载 checkpoint 并推理
            ckpt_path = os.path.join(tmpdir, "best_model.pt")
            assert os.path.isfile(ckpt_path), "checkpoint 应存在"

            loaded_model = load_model(ckpt_path, eeg_channels=32, num_classes=2)

            # Step 6: 单样本推理
            result = predict_single(
                loaded_model,
                eeg_t[:1], ecg_t[:1], resp_t[:1],
            )
            assert "fatigue_prob" in result
            assert 0.0 <= result["fatigue_prob"] <= 1.0
            assert result["predicted_class"] in (0, 1)

            # Step 7: 批量推理
            results = predict_batch(loaded_model, eeg_t, ecg_t, resp_t)
            assert len(results) == n_windows
            for r in results:
                assert "fatigue_prob" in r

            # Step 8: 评估
            batch_probs = predict_batch(loaded_model, eeg_t, ecg_t, resp_t)
            y_pred = np.array([r["predicted_class"] for r in batch_probs])
            y_probs = np.array([r["fatigue_prob"] for r in batch_probs])

            metrics = evaluate_predictions(window_labels, y_pred, y_probs)
            assert "accuracy" in metrics
            assert "f1_score" in metrics
            assert "confusion_matrix" in metrics
            assert "roc_auc" in metrics
            assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_minimal_overfit(self):
        """过拟合测试：极小固定数据上应接近 100% 准确率。"""
        n = 8
        eeg = torch.randn(n, 32, 2000)
        ecg = torch.randn(n, 1, 2000)
        resp = torch.randn(n, 1, 2000)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

        ds = torch.utils.data.TensorDataset(eeg, ecg, resp, labels)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)

        model = MultimodalFatigueNet(eeg_channels=32, num_classes=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model, max_epochs=50, early_stop_patience=15,
                checkpoint_dir=tmpdir, learning_rate=1e-2,
            )
            history = trainer.fit(loader, loader)

            # 应能过拟合小数据集
            final_acc = history["val_accuracies"][-1]
            # 小数据 + 高学习率 50 epoch 应近乎完美
            best_acc = max(history["val_accuracies"])
            assert best_acc >= 0.9, (
                f"过拟合测试失败，最佳准确率={best_acc:.2f}，应 >= 0.9"
            )
