"""
完整 Demo：模拟数据 → 预处理 → 训练 → 推理 → 评估。
无需任何外部数据集，直接运行即可查看多模态疲劳识别全流程。
"""

import sys
import numpy as np
import torch

# ---- 确保项目根目录在 path 中 ----
from config import (
    FS, WINDOW_SEC, STEP_SEC, WINDOW_SAMPLES,
    EEG_CHANNELS, ECG_CHANNELS, RESP_CHANNELS, NUM_CLASSES,
    EEG_BANDPASS_LOW, EEG_BANDPASS_HIGH,
    ECG_BANDPASS_LOW, ECG_BANDPASS_HIGH,
    RESP_BANDPASS_LOW, RESP_BANDPASS_HIGH,
    NOTCH_FREQ, BATCH_SIZE,
)
from preprocessing import preprocess_pipeline
from model import MultimodalFatigueNet
from trainer import Trainer
from inference import predict_single, predict_batch
from utils import evaluate_predictions


# ═══════════════════════════════════════════════════════════════
# 1. 生成模拟数据
# ═══════════════════════════════════════════════════════════════

def make_synthetic_data(duration_sec=60, fs=FS, label=0):
    """
    生成一组模拟的多模态生理信号。

    参数
    ----------
    duration_sec : int
        信号时长（秒）。
    fs : int
        采样率（Hz）。
    label : int
        疲劳标签：0 = 清醒，1 = 疲劳。

    返回
    -------
    eeg, ecg, resp : np.ndarray
        形状分别为 (32, N), (1, N), (1, N)
    """
    n_samples = duration_sec * fs
    t = np.arange(n_samples) / fs
    rng = np.random.RandomState(42 + label * 100)

    # ---- EEG：32 通道 ----
    eeg = np.zeros((EEG_CHANNELS, n_samples), dtype=np.float32)
    for ch in range(EEG_CHANNELS):
        if label == 1:  # 疲劳态：更多低频（theta）成分
            alpha_power = 0.3
            theta_power = 0.6
        else:            # 清醒态：更多 alpha 成分
            alpha_power = 0.6
            theta_power = 0.3

        alpha = alpha_power * np.sin(2 * np.pi * (10 + ch * 0.3) * t + rng.random() * np.pi)
        theta = theta_power * np.sin(2 * np.pi * (5 + ch * 0.2) * t + rng.random() * np.pi)
        noise = 0.15 * rng.randn(n_samples)
        eeg[ch] = alpha + theta + noise

    # ---- ECG：单通道 ----
    hr = 65 + label * 15 + rng.randint(-3, 3)  # 疲劳时心率略慢
    ecg = np.zeros(n_samples, dtype=np.float32)
    beat_interval = int(fs * 60 / hr)
    beat_centers = list(range(0, n_samples, beat_interval))
    for center in beat_centers:
        half = 15
        lo, hi = max(0, center - half), min(n_samples, center + half)
        x = np.linspace(-np.pi, np.pi, hi - lo)
        ecg[lo:hi] += 0.6 * np.exp(-x**2 / 3) * np.cos(x * 2.5)
    ecg += 0.02 * rng.randn(n_samples)
    ecg = ecg.reshape(1, -1)

    # ---- Resp：单通道 ----
    resp_rate = 16 + label * 2  # 疲劳时呼吸略快
    resp = 0.7 * np.sin(2 * np.pi * resp_rate / 60 * t
                        + 0.05 * rng.randn(n_samples).cumsum() * 0.1)
    resp += 0.05 * rng.randn(n_samples)
    resp = resp.reshape(1, -1).astype(np.float32)

    return eeg, ecg, resp


# ═══════════════════════════════════════════════════════════════
# 2. 生成训练 / 测试数据
# ═══════════════════════════════════════════════════════════════

print("=" * 64)
print("  多模态疲劳识别 Demo")
print("=" * 64)
print(f"\n  采样率: {FS} Hz | 窗口: {WINDOW_SEC}s | 步长: {STEP_SEC}s")
print(f"  EEG: {EEG_CHANNELS}ch | ECG: {ECG_CHANNELS}ch | Resp: {RESP_CHANNELS}ch")

print("\n[1/5] 生成模拟数据...")
NUM_SUBJECTS = 4
all_eeg, all_ecg, all_resp, all_labels = [], [], [], []

for subj in range(NUM_SUBJECTS):
    for label in (0, 1):
        eeg, ecg, resp = make_synthetic_data(duration_sec=45, label=label)
        windows = preprocess_pipeline(
            eeg, modality="eeg", apply_notch=True,
            window_sec=WINDOW_SEC, step_sec=STEP_SEC, fs=FS,
        )
        n_win = windows.shape[0]

        ecg_win = preprocess_pipeline(
            ecg, modality="ecg", apply_notch=False,
            window_sec=WINDOW_SEC, step_sec=STEP_SEC, fs=FS,
        )
        resp_win = preprocess_pipeline(
            resp, modality="resp", apply_notch=False,
            window_sec=WINDOW_SEC, step_sec=STEP_SEC, fs=FS,
        )

        all_eeg.append(windows)
        all_ecg.append(ecg_win)
        all_resp.append(resp_win)
        all_labels.append(np.full(n_win, label, dtype=np.int64))

eeg_data = np.concatenate(all_eeg, axis=0)
ecg_data = np.concatenate(all_ecg, axis=0)
resp_data = np.concatenate(all_resp, axis=0)
labels_data = np.concatenate(all_labels, axis=0)

print(f"  总窗口数: {len(labels_data)}")
print(f"  类别分布: 清醒={int(np.sum(labels_data == 0))}  疲劳={int(np.sum(labels_data == 1))}")

# 划分训练集 / 测试集（按 80/20）
n_total = len(labels_data)
indices = np.random.RandomState(123).permutation(n_total)
split = int(n_total * 0.8)

eeg_t  = torch.from_numpy(eeg_data[indices[:split]]).float()
ecg_t  = torch.from_numpy(ecg_data[indices[:split]]).float()
resp_t = torch.from_numpy(resp_data[indices[:split]]).float()
lab_t  = torch.tensor(labels_data[indices[:split]], dtype=torch.long)

eeg_test  = torch.from_numpy(eeg_data[indices[split:]]).float()
ecg_test  = torch.from_numpy(ecg_data[indices[split:]]).float()
resp_test = torch.from_numpy(resp_data[indices[split:]]).float()
lab_test  = torch.tensor(labels_data[indices[split:]], dtype=torch.long)

ds_train = torch.utils.data.TensorDataset(eeg_t, ecg_t, resp_t, lab_t)
ds_test  = torch.utils.data.TensorDataset(eeg_test, ecg_test, resp_test, lab_test)

train_loader = torch.utils.data.DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = torch.utils.data.DataLoader(ds_test,  batch_size=BATCH_SIZE, shuffle=False)

print(f"  训练集: {len(ds_train)} 窗口 | 测试集: {len(ds_test)} 窗口")

# ═══════════════════════════════════════════════════════════════
# 3. 训练模型
# ═══════════════════════════════════════════════════════════════

print("\n[2/5] 构建模型...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultimodalFatigueNet(eeg_channels=EEG_CHANNELS, num_classes=NUM_CLASSES)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  可训练参数: {n_params:,}")
print(f"  设备: {device}")

print("\n[3/5] 训练中...")
import tempfile, os
with tempfile.TemporaryDirectory() as tmpdir:
    trainer = Trainer(
        model,
        device=device,
        learning_rate=1e-3,
        max_epochs=40,
        early_stop_patience=10,
        checkpoint_dir=tmpdir,
    )
    history = trainer.fit(train_loader, test_loader)

    print(f"\n  最佳验证 Loss: {history['best_val_loss']:.4f}")
    print(f"  最终训练 Loss: {history['train_losses'][-1]:.4f}")
    print(f"  训练轮次: {len(history['train_losses'])}/{trainer.max_epochs}")
    if history.get("stopped_early"):
        print(f"  ⏹ 早停于 epoch {len(history['train_losses'])}")

    # ═══════════════════════════════════════════════════════════════
    # 4. 推理评估
    # ═══════════════════════════════════════════════════════════════

    print("\n[4/5] 推理评估...")
    ckpt_path = os.path.join(tmpdir, "best_model.pt")
    from inference import load_model
    loaded_model = load_model(ckpt_path, device=device,
                              eeg_channels=EEG_CHANNELS, num_classes=NUM_CLASSES)

    # 测试集批量推理
    results = predict_batch(loaded_model, eeg_test, ecg_test, resp_test)
    y_pred = np.array([r["predicted_class"] for r in results])
    y_probs = np.array([r["fatigue_prob"] for r in results])
    y_true = lab_test.numpy()

    metrics = evaluate_predictions(y_true, y_pred, y_probs)

    print(f"\n  ┌─────────────────────────────┐")
    print(f"  │  测试集评估结果              │")
    print(f"  ├─────────────────────────────┤")
    print(f"  │  准确率    : {metrics['accuracy']:.2%}          │")
    print(f"  │  F1 分数   : {metrics['f1_score']:.4f}          │")
    print(f"  │  ROC AUC   : {metrics['roc_auc']:.4f}          │")
    cm = np.array(metrics['confusion_matrix'])
    print(f"  │  混淆矩阵  : TN={int(cm[0,0])} FP={int(cm[0,1])} │")
    print(f"  │              FN={int(cm[1,0])} TP={int(cm[1,1])} │")
    print(f"  └─────────────────────────────┘")

    # ═══════════════════════════════════════════════════════════════
    # 5. 单样本演示
    # ═══════════════════════════════════════════════════════════════

    print("\n[5/5] 单样本推理演示...")

    for i in range(6):
        idx = np.random.randint(len(eeg_test))
        result = predict_single(
            loaded_model, eeg_test[idx:idx+1], ecg_test[idx:idx+1], resp_test[idx:idx+1]
        )
        true_label = lab_test[idx].item()
        pred_class = result["predicted_class"]
        fatigue_pct = result["fatigue_prob"] * 100
        status = "OK" if true_label == pred_class else "!!"
        label_names = ["清醒", "疲劳"]
        bar = "#" * int(fatigue_pct / 5) + "-" * (20 - int(fatigue_pct / 5))
        print(f"  {status} 样本 #{idx:3d} | 真实: {label_names[true_label]} "
              f"| 预测: {label_names[pred_class]} "
              f"| 疲劳概率: [{bar}] {fatigue_pct:.1f}%")

    print("\n" + "=" * 64)
    print("  Demo 完成！")
    print("=" * 64)
