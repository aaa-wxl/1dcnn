"""MPD-DF 预处理辅助函数测试。"""

import numpy as np

from preprocessing import canonicalize_signal_array, make_window_labels, segment_windows


def test_canonicalize_seconds_channels_fs():
    """(seconds, channels, fs) 应转为 (channels, seconds * fs)。"""
    data = np.arange(20 * 2 * 5).reshape(20, 2, 5)
    out = canonicalize_signal_array(data, fs=5, annotation_len=20)
    assert out.shape == (2, 100)
    assert np.array_equal(out[0, :5], data[0, 0, :])


def test_canonicalize_seconds_fs_channels():
    """(seconds, fs, channels) 应转为 (channels, seconds * fs)。"""
    data = np.arange(20 * 5 * 2).reshape(20, 5, 2)
    out = canonicalize_signal_array(data, fs=5, annotation_len=20)
    assert out.shape == (2, 100)
    assert np.array_equal(out[0, :5], data[0, :, 0])


def test_make_window_labels_binary_mapping():
    """0 映射清醒，1/2/3/4 映射疲劳，多数投票生成窗口标签。"""
    annotation = np.array([0] * 10 + [1] * 10 + [2] * 10)
    labels, mask = make_window_labels(annotation, window_sec=10, step_sec=10)
    assert mask.tolist() == [True, True, True]
    assert labels.tolist() == [0, 1, 1]


def test_make_window_labels_discards_artifacts():
    """包含 8/9 的窗口应被剔除。"""
    annotation = np.array([0] * 10 + [8] * 10 + [4] * 10)
    labels, mask = make_window_labels(annotation, window_sec=10, step_sec=10)
    assert mask.tolist() == [True, False, True]
    assert labels.tolist() == [0, 1]


def test_make_window_labels_discards_unknown_labels():
    """包含未知标签的窗口应被剔除，避免静默误标。"""
    annotation = np.array([0] * 10 + [7] * 10 + [2] * 10)
    labels, mask = make_window_labels(annotation, window_sec=10, step_sec=10)
    assert mask.tolist() == [True, False, True]
    assert labels.tolist() == [0, 1]


def test_canonicalize_handles_equal_seconds_and_fs():
    """seconds 与 fs 相等时不应混淆时间轴和采样轴。"""
    data = np.random.randn(500, 32, 500)
    out = canonicalize_signal_array(data, fs=500, annotation_len=500)
    assert out.shape == (32, 250000)


def test_ten_second_window_five_second_step_count():
    """10 秒窗口、5 秒步长窗口数应正确。"""
    data = np.random.randn(2, 20 * 100)
    windows = segment_windows(data, window_sec=10, step_sec=5, fs=100)
    assert windows.shape == (3, 2, 1000)
