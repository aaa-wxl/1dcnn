"""模型结构单元测试。"""

import torch
import pytest

from model import SignalEncoder, MultimodalFatigueNet, MPDDFFatigueNet
from config import (
    EEG_CHANNELS,
    ECG_CHANNELS,
    RESP_CHANNELS,
    WINDOW_SAMPLES,
    NUM_CLASSES,
    EEG_ENCODER_OUT,
    ECG_ENCODER_OUT,
    RESP_ENCODER_OUT,
    FUSION_DIM,
    EOG_CHANNELS,
    RES_CHANNELS,
)

BATCH = 4


class TestSignalEncoder:
    """SignalEncoder 测试。"""

    def test_eeg_output_shape(self):
        """EEG 编码器：输入 [B, 32, 2000] → 输出 [B, 128]。"""
        encoder = SignalEncoder(in_channels=32, out_dim=128)
        x = torch.randn(BATCH, 32, 2000)
        out = encoder(x)
        assert out.shape == (BATCH, 128)

    def test_ecg_output_shape(self):
        """ECG 编码器：输入 [B, 1, 2000] → 输出 [B, 64]。"""
        encoder = SignalEncoder(in_channels=1, out_dim=64)
        x = torch.randn(BATCH, 1, 2000)
        out = encoder(x)
        assert out.shape == (BATCH, 64)

    def test_configurable_channels(self):
        """可配置输入通道数。"""
        encoder = SignalEncoder(in_channels=8, out_dim=64)
        x = torch.randn(BATCH, 8, 2000)
        out = encoder(x)
        assert out.shape == (BATCH, 64)

    def test_different_lengths(self):
        """支持不同输入长度（得益于 AdaptiveAvgPool1d）。"""
        encoder = SignalEncoder(in_channels=4, out_dim=64)
        for t in [500, 1000, 2000]:
            x = torch.randn(2, 4, t)
            out = encoder(x)
            assert out.shape == (2, 64)

    def test_immutability(self):
        """前向传播不修改输入张量。"""
        encoder = SignalEncoder(in_channels=4, out_dim=64)
        x = torch.randn(BATCH, 4, 2000)
        x_clone = x.clone()
        _ = encoder(x)
        assert torch.equal(x, x_clone)


class TestMultimodalFatigueNet:
    """MultimodalFatigueNet 测试。"""

    def test_default_output_shape_binary(self):
        """二分类输出形状。"""
        model = MultimodalFatigueNet(num_classes=2)
        eeg = torch.randn(BATCH, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(BATCH, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(BATCH, RESP_CHANNELS, WINDOW_SAMPLES)
        out = model(eeg, ecg, resp)
        assert out.shape == (BATCH, 2)

    def test_default_output_shape_multi(self):
        """三分类输出形状。"""
        model = MultimodalFatigueNet(num_classes=3)
        eeg = torch.randn(BATCH, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(BATCH, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(BATCH, RESP_CHANNELS, WINDOW_SAMPLES)
        out = model(eeg, ecg, resp)
        assert out.shape == (BATCH, 3)

    def test_custom_eeg_channels(self):
        """可配置 EEG 通道数。"""
        model = MultimodalFatigueNet(eeg_channels=16)
        eeg = torch.randn(BATCH, 16, WINDOW_SAMPLES)
        ecg = torch.randn(BATCH, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(BATCH, RESP_CHANNELS, WINDOW_SAMPLES)
        out = model(eeg, ecg, resp)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_immutability(self):
        """前向传播不修改输入张量。"""
        model = MultimodalFatigueNet()
        eeg = torch.randn(BATCH, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(BATCH, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(BATCH, RESP_CHANNELS, WINDOW_SAMPLES)
        eeg_c, ecg_c, resp_c = eeg.clone(), ecg.clone(), resp.clone()
        _ = model(eeg, ecg, resp)
        assert torch.equal(eeg, eeg_c)
        assert torch.equal(ecg, ecg_c)
        assert torch.equal(resp, resp_c)

    def test_gradient_flow(self):
        """梯度可正常反向传播。"""
        model = MultimodalFatigueNet()
        eeg = torch.randn(BATCH, EEG_CHANNELS, WINDOW_SAMPLES, requires_grad=True)
        ecg = torch.randn(BATCH, ECG_CHANNELS, WINDOW_SAMPLES, requires_grad=True)
        resp = torch.randn(BATCH, RESP_CHANNELS, WINDOW_SAMPLES, requires_grad=True)
        labels = torch.randint(0, NUM_CLASSES, (BATCH,))
        out = model(eeg, ecg, resp)
        loss = torch.nn.functional.cross_entropy(out, labels)
        loss.backward()
        assert eeg.grad is not None
        assert ecg.grad is not None
        assert resp.grad is not None

    def test_train_mode(self):
        """训练模式下 Dropout 生效（两次前向结果不同）。"""
        model = MultimodalFatigueNet()
        model.train()
        eeg = torch.randn(1, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(1, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(1, RESP_CHANNELS, WINDOW_SAMPLES)
        out1 = model(eeg, ecg, resp)
        out2 = model(eeg, ecg, resp)
        # 训练模式 + Dropout → 两次结果不同
        assert not torch.allclose(out1, out2)

    def test_eval_mode(self):
        """评估模式下 Dropout 失效（两次前向结果相同）。"""
        model = MultimodalFatigueNet()
        model.eval()
        eeg = torch.randn(1, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(1, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(1, RESP_CHANNELS, WINDOW_SAMPLES)
        out1 = model(eeg, ecg, resp)
        out2 = model(eeg, ecg, resp)
        assert torch.allclose(out1, out2)


class TestMPDDFFatigueNet:
    """MPDDFFatigueNet 四模态模型测试。"""

    def test_output_shape_binary(self):
        """四模态二分类输出形状。"""
        model = MPDDFFatigueNet(num_classes=2)
        eeg = torch.randn(BATCH, EEG_CHANNELS, 5000)
        ecg = torch.randn(BATCH, ECG_CHANNELS, 10240)
        eog = torch.randn(BATCH, EOG_CHANNELS, 2560)
        res = torch.randn(BATCH, RES_CHANNELS, 320)
        out = model(eeg, ecg, eog, res)
        assert out.shape == (BATCH, 2)

    def test_gradient_flow(self):
        """四模态模型梯度可正常反向传播。"""
        model = MPDDFFatigueNet(num_classes=2)
        eeg = torch.randn(BATCH, EEG_CHANNELS, 5000, requires_grad=True)
        ecg = torch.randn(BATCH, ECG_CHANNELS, 10240, requires_grad=True)
        eog = torch.randn(BATCH, EOG_CHANNELS, 2560, requires_grad=True)
        res = torch.randn(BATCH, RES_CHANNELS, 320, requires_grad=True)
        labels = torch.randint(0, 2, (BATCH,))
        out = model(eeg, ecg, eog, res)
        loss = torch.nn.functional.cross_entropy(out, labels)
        loss.backward()
        assert eeg.grad is not None
        assert ecg.grad is not None
        assert eog.grad is not None
        assert res.grad is not None
