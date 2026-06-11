"""预处理模块单元测试。"""

import numpy as np
import pytest

from preprocessing import (
    bandpass_filter,
    notch_filter,
    zscore_normalize,
    segment_windows,
    preprocess_pipeline,
)

FS = 250
DURATION = 60  # 60 秒测试信号


def _make_sine(freq, duration=DURATION, fs=FS):
    """生成纯正弦波。"""
    t = np.arange(0, duration, 1 / fs)
    return np.sin(2 * np.pi * freq * t).reshape(1, -1).astype(np.float32)


def _make_mixed(channels=3, duration=DURATION, fs=FS):
    """生成多通道混合信号（含噪声）。"""
    t = np.arange(0, duration, 1 / fs)
    rng = np.random.RandomState(42)
    data = np.zeros((channels, len(t)), dtype=np.float32)
    for c in range(channels):
        freq = 5 + c * 3
        data[c] = np.sin(2 * np.pi * freq * t) + 0.3 * rng.randn(len(t))
    return data


class TestBandpassFilter:
    """带通滤波器测试。"""

    def test_output_shape(self):
        """输出形状应与输入一致。"""
        data = _make_mixed(channels=4)
        result = bandpass_filter(data, lowcut=1.0, highcut=45.0)
        assert result.shape == data.shape

    def test_immutability(self):
        """不修改原数组。"""
        data = _make_sine(10)
        original = data.copy()
        _ = bandpass_filter(data, lowcut=1.0, highcut=45.0)
        assert np.array_equal(data, original)

    def test_attenuate_high_freq(self):
        """高频成分应被衰减。"""
        data_low = _make_sine(10).flatten()
        data_high = _make_sine(120).flatten()
        merged = (data_low + data_high).reshape(1, -1)
        filtered = bandpass_filter(merged, lowcut=1.0, highcut=45.0)
        # 10 Hz 信号应该保留大部分能量
        original_power = np.var(data_low)
        filtered_power = np.var(filtered)
        assert filtered_power < original_power * 1.5  # 不会放大太多


class TestNotchFilter:
    """陷波滤波器测试。"""

    def test_output_shape(self):
        """输出形状应与输入一致。"""
        data = _make_mixed(channels=2)
        result = notch_filter(data, freq=50.0)
        assert result.shape == data.shape

    def test_immutability(self):
        """不修改原数组。"""
        data = _make_sine(50)
        original = data.copy()
        _ = notch_filter(data, freq=50.0)
        assert np.array_equal(data, original)

    def test_attenuate_notch_freq(self):
        """陷波频率应被显著衰减。"""
        fs = 250
        n = len(_make_sine(50, duration=1, fs=fs).flatten())
        # 生成含 50 Hz 和 10 Hz 的混合信号
        t = np.arange(n) / fs
        rng = np.random.RandomState(42)
        signal = (np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 10 * t)
                  + 0.1 * rng.randn(n)).reshape(1, -1).astype(np.float32)

        filtered = notch_filter(signal, freq=50.0, fs=fs)

        # 检查 FFT 在 50 Hz 频点的功率是否显著降低
        freqs = np.fft.rfftfreq(n, 1 / fs)
        bin_50hz = np.argmin(np.abs(freqs - 50.0))
        original_power_at_50 = np.abs(np.fft.rfft(signal[0]))[bin_50hz]
        filtered_power_at_50 = np.abs(np.fft.rfft(filtered[0]))[bin_50hz]
        # 50 Hz 处功率应显著衰减（IIR 陷波器约衰减 80% 以上）
        assert filtered_power_at_50 < original_power_at_50 * 0.2


class TestZScoreNormalize:
    """Z-score 标准化测试。"""

    def test_output_shape(self):
        """输出形状应与输入一致。"""
        data = _make_mixed(channels=4)
        result = zscore_normalize(data)
        assert result.shape == data.shape

    def test_zero_mean_unit_std(self):
        """标准化后每个通道均值 ≈ 0，标准差 ≈ 1。"""
        data = _make_mixed(channels=3)
        result = zscore_normalize(data)
        for c in range(data.shape[0]):
            assert abs(np.mean(result[c])) < 1e-5
            assert abs(np.std(result[c]) - 1.0) < 1e-5

    def test_immutability(self):
        """不修改原数组。"""
        data = _make_mixed(channels=2)
        original = data.copy()
        _ = zscore_normalize(data)
        assert np.array_equal(data, original)

    def test_handles_constant_channel(self):
        """常值通道不应导致除零。"""
        data = np.ones((2, 1000), dtype=np.float32)
        result = zscore_normalize(data)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


class TestSegmentWindows:
    """滑动窗口切片测试。"""

    def test_default_windowing(self):
        """默认 8 秒窗口 + 2 秒步长 @ 250 Hz。"""
        data = _make_mixed(channels=3, duration=30, fs=250)
        windows = segment_windows(data, window_sec=8, step_sec=2, fs=250)
        expected_samples = int(8 * 250)  # 2000
        expected_step = int(2 * 250)     # 500
        expected_n = (30 * 250 - expected_samples) // expected_step + 1

        assert windows.shape[1] == data.shape[0]   # 通道数
        assert windows.shape[2] == expected_samples  # 窗口采样数
        assert windows.shape[0] == expected_n        # 窗口数

    def test_output_dtype(self):
        """输出数据类型应与输入一致。"""
        data = _make_mixed(channels=2, duration=16)
        windows = segment_windows(data, window_sec=8, step_sec=2)
        assert windows.dtype == data.dtype

    def test_raises_on_short_signal(self):
        """信号太短时应抛出 ValueError。"""
        data = _make_mixed(channels=2, duration=2)
        with pytest.raises(ValueError, match="信号长度"):
            segment_windows(data, window_sec=8, step_sec=2)

    def test_no_overlap_case(self):
        """步长等于窗口长度时，窗口不重叠。"""
        data = _make_mixed(channels=2, duration=20)
        windows = segment_windows(data, window_sec=10, step_sec=10, fs=250)
        assert windows.shape[0] == 2  # 恰好 2 个窗口


class TestPreprocessPipeline:
    """完整预处理管线测试。"""

    def test_eeg_pipeline(self):
        """EEG 管线：带通 + 陷波 + zscore + 窗口。"""
        data = _make_mixed(channels=32, duration=30, fs=250)
        windows = preprocess_pipeline(data, modality="eeg", apply_notch=True,
                                      window_sec=8, step_sec=2)
        assert windows.shape[1] == 32
        assert windows.shape[2] == 2000

    def test_ecg_pipeline(self):
        """ECG 管线：仅带通 + zscore + 窗口。"""
        data = _make_mixed(channels=1, duration=30, fs=250)
        windows = preprocess_pipeline(data, modality="ecg", apply_notch=False,
                                      window_sec=8, step_sec=2)
        assert windows.shape[1] == 1

    def test_resp_pipeline(self):
        """Resp 管线。"""
        data = _make_mixed(channels=1, duration=30, fs=250)
        windows = preprocess_pipeline(data, modality="resp", apply_notch=False,
                                      window_sec=8, step_sec=2)
        assert windows.shape[1] == 1

    def test_unknown_modality_raises(self):
        """未知模态应抛出 ValueError。"""
        data = _make_mixed(channels=1, duration=30)
        with pytest.raises(ValueError, match="未知模态"):
            preprocess_pipeline(data, modality="unknown")
