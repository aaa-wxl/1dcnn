"""
推理接口模块。

提供模型加载、批量推理和单样本预测功能。
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

from model import MultimodalFatigueNet


def load_model(checkpoint_path, device=None, model_cls=MultimodalFatigueNet, **model_kwargs):
    """从 checkpoint 加载训练好的模型。

    参数
    ----------
    checkpoint_path : str
        checkpoint 文件路径。
    device : torch.device, optional
        推理设备，默认自动选择。
    **model_kwargs
        传递给 MultimodalFatigueNet 的构造参数。

    返回
    -------
    model : MultimodalFatigueNet
        加载权重后的模型（eval 模式）。

    异常
    ------
    FileNotFoundError
        如果 checkpoint 文件不存在。
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint 文件不存在: {checkpoint_path}"
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model_cls(**model_kwargs)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict_modalities(model, *inputs):
    """通用批量推理，支持三模态或四模态输入。"""
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        moved_inputs = tuple(x.to(device) for x in inputs)
        logits = model(*moved_inputs)
        probs = F.softmax(logits, dim=-1)
    return probs


def predict(model, eeg, ecg, resp):
    """批量推理，返回 softmax 概率。

    参数
    ----------
    model : MultimodalFatigueNet
        已加载的模型。
    eeg : torch.Tensor, shape (B, C_eeg, T)
        EEG 批量数据。
    ecg : torch.Tensor, shape (B, 1, T)
        ECG 批量数据。
    resp : torch.Tensor, shape (B, 1, T)
        Resp 批量数据。

    返回
    -------
    probs : torch.Tensor, shape (B, num_classes)
        softmax 概率分布。
    """
    return predict_modalities(model, eeg, ecg, resp)


def _format_single_result(probs_np):
    """将单样本概率数组格式化为推理结果。"""
    predicted_class = int(np.argmax(probs_np))

    if probs_np.shape[0] == 2:
        fatigue_prob = float(probs_np[1])
    else:
        fatigue_prob = float(probs_np[1:].sum())

    return {
        "fatigue_prob": round(fatigue_prob, 4),
        "predicted_class": predicted_class,
        "class_probs": [round(float(p), 4) for p in probs_np],
    }


def predict_single_modalities(model, *inputs):
    """通用单样本推理，支持三模态或四模态输入。"""
    probs = predict_modalities(model, *inputs)
    probs_np = probs.cpu().numpy().flatten()
    return _format_single_result(probs_np)


def predict_single(model, eeg, ecg, resp):
    """单样本推理。

    参数
    ----------
    model : MultimodalFatigueNet
        已加载的模型。
    eeg : torch.Tensor, shape (1, C_eeg, T)
        单个 EEG 窗口。
    ecg : torch.Tensor, shape (1, 1, T)
        单个 ECG 窗口。
    resp : torch.Tensor, shape (1, 1, T)
        单个 Resp 窗口。

    返回
    -------
    result : dict
        包含以下键：
        - "fatigue_prob": float，疲劳概率
        - "predicted_class": int，预测类别
        - "class_probs": list of float，各类别概率
    """
    return predict_single_modalities(model, eeg, ecg, resp)


def predict_batch_modalities(model, *inputs):
    """通用批量推理，返回每个样本的预测结果。"""
    probs = predict_modalities(model, *inputs)
    probs_np = probs.cpu().numpy()
    return [_format_single_result(probs_np[i]) for i in range(probs_np.shape[0])]


def predict_batch(model, eeg, ecg, resp):
    """批量推理，返回每个样本的预测结果。

    参数
    ----------
    model : MultimodalFatigueNet
        已加载的模型。
    eeg : torch.Tensor, shape (N, C_eeg, T)
        批量 EEG 数据。
    ecg : torch.Tensor, shape (N, 1, T)
        批量 ECG 数据。
    resp : torch.Tensor, shape (N, 1, T)
        批量 Resp 数据。

    返回
    -------
    results : list of dict
        每个样本的预测结果列表。
    """
    return predict_batch_modalities(model, eeg, ecg, resp)
