"""推理接口单元测试。"""

import os
import tempfile

import numpy as np
import torch

from model import MultimodalFatigueNet, MPDDFFatigueNet
from inference import (
    load_model,
    predict,
    predict_single,
    predict_batch,
    predict_modalities,
    predict_single_modalities,
    predict_batch_modalities,
)
from config import (
    EEG_CHANNELS,
    ECG_CHANNELS,
    RESP_CHANNELS,
    WINDOW_SAMPLES,
    NUM_CLASSES,
)


class TestLoadModel:
    """模型加载测试。"""

    def test_load_from_checkpoint(self):
        """从 checkpoint 加载模型。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 保存模型
            model = MultimodalFatigueNet()
            path = os.path.join(tmpdir, "model.pt")
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": 1,
                "best_val_loss": 0.5,
            }
            torch.save(checkpoint, path)

            # 加载模型
            loaded = load_model(path)
            assert isinstance(loaded, MultimodalFatigueNet)
            assert not loaded.training  # 应处于 eval 模式

    def test_load_missing_raises(self):
        """加载不存在的文件应抛出 FileNotFoundError。"""
        try:
            load_model("/nonexistent/path.pt")
        except FileNotFoundError as e:
            assert "不存在" in str(e) or "exist" in str(e).lower()

    def test_loaded_model_inference(self):
        """加载后的模型应能正常推理。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = MultimodalFatigueNet()
            path = os.path.join(tmpdir, "model.pt")
            torch.save({"model_state_dict": model.state_dict()}, path)

            loaded = load_model(path)
            eeg = torch.randn(2, EEG_CHANNELS, WINDOW_SAMPLES)
            ecg = torch.randn(2, ECG_CHANNELS, WINDOW_SAMPLES)
            resp = torch.randn(2, RESP_CHANNELS, WINDOW_SAMPLES)
            out = predict(loaded, eeg, ecg, resp)
            assert out.shape == (2, NUM_CLASSES)

    def test_load_mpddf_model_cls(self):
        """应支持通过 model_cls 加载四模态模型。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = MPDDFFatigueNet()
            path = os.path.join(tmpdir, "mpddf.pt")
            torch.save({"model_state_dict": model.state_dict()}, path)

            loaded = load_model(path, model_cls=MPDDFFatigueNet)
            assert isinstance(loaded, MPDDFFatigueNet)
            assert not loaded.training


class TestPredict:
    """推理函数测试。"""

    def setup_method(self):
        self.model = MultimodalFatigueNet()
        self.model.eval()

    def test_predict_shape_binary(self):
        """二分类预测输出 shape 应为 (B, 2)。"""
        model = MultimodalFatigueNet(num_classes=2)
        model.eval()
        eeg = torch.randn(4, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(4, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(4, RESP_CHANNELS, WINDOW_SAMPLES)
        probs = predict(model, eeg, ecg, resp)
        assert probs.shape == (4, 2)
        # 概率和为 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)

    def test_predict_shape_multi(self):
        """三分类预测输出 shape 应为 (B, 3)。"""
        model = MultimodalFatigueNet(num_classes=3)
        model.eval()
        eeg = torch.randn(4, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(4, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(4, RESP_CHANNELS, WINDOW_SAMPLES)
        probs = predict(model, eeg, ecg, resp)
        assert probs.shape == (4, 3)

    def test_predict_single_binary(self):
        """单样本二分类推理。"""
        model = MultimodalFatigueNet(num_classes=2)
        model.eval()
        eeg = torch.randn(1, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(1, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(1, RESP_CHANNELS, WINDOW_SAMPLES)
        result = predict_single(model, eeg, ecg, resp)
        assert "fatigue_prob" in result
        assert "predicted_class" in result
        assert "class_probs" in result
        assert 0.0 <= result["fatigue_prob"] <= 1.0
        assert result["predicted_class"] in (0, 1)
        assert len(result["class_probs"]) == 2

    def test_predict_single_multi(self):
        """单样本三分类推理。"""
        model = MultimodalFatigueNet(num_classes=3)
        model.eval()
        eeg = torch.randn(1, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(1, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(1, RESP_CHANNELS, WINDOW_SAMPLES)
        result = predict_single(model, eeg, ecg, resp)
        # 三分类：index 1 和 2 都是疲劳
        assert result["fatigue_prob"] >= 0.0
        assert len(result["class_probs"]) == 3

    def test_predict_batch(self):
        """批量推理返回正确数量的结果。"""
        model = MultimodalFatigueNet()
        model.eval()
        batch_size = 16
        eeg = torch.randn(batch_size, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(batch_size, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(batch_size, RESP_CHANNELS, WINDOW_SAMPLES)
        results = predict_batch(model, eeg, ecg, resp)
        assert len(results) == batch_size
        for r in results:
            assert "fatigue_prob" in r
            assert "predicted_class" in r
            assert "class_probs" in r

    def test_predict_four_modalities(self):
        """通用推理接口应支持 MPD-DF 四模态。"""
        model = MPDDFFatigueNet(num_classes=2)
        model.eval()
        batch_size = 4
        eeg = torch.randn(batch_size, 32, 5000)
        ecg = torch.randn(batch_size, 1, 10240)
        eog = torch.randn(batch_size, 2, 2560)
        res = torch.randn(batch_size, 1, 320)

        probs = predict_modalities(model, eeg, ecg, eog, res)
        single = predict_single_modalities(model, eeg[:1], ecg[:1], eog[:1], res[:1])
        batch = predict_batch_modalities(model, eeg, ecg, eog, res)

        assert probs.shape == (batch_size, 2)
        assert "fatigue_prob" in single
        assert len(batch) == batch_size
