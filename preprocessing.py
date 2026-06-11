"""
生理信号预处理管线。

功能：
    - 带通滤波 (scipy Butterworth)
    - 陷波滤波 (消除工频干扰)
    - 通道级 z-score 标准化
    - 滑动窗口切片
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

from config import (
    FS,
    EEG_BANDPASS_LOW, EEG_BANDPASS_HIGH,
    ECG_BANDPASS_LOW, ECG_BANDPASS_HIGH,
    EOG_BANDPASS_LOW, EOG_BANDPASS_HIGH,
    RESP_BANDPASS_LOW, RESP_BANDPASS_HIGH,
    NOTCH_FREQ, FILTER_ORDER,
    WINDOW_SEC, STEP_SEC,
    MPDDF_WINDOW_SEC, MPDDF_STEP_SEC,
    MPDDF_VALID_LABELS, MPDDF_DISCARD_LABELS, MPDDF_FATIGUE_LABELS,
)


def bandpass_filter(data, lowcut, highcut, fs=FS, order=FILTER_ORDER):
    """Butterworth 带通滤波器。

    参数
    ----------
    data : np.ndarray, shape (channels, samples)
        输入信号，每行一个通道。
    lowcut : float
        低截止频率 (Hz)。
    highcut : float
        高截止频率 (Hz)。
    fs : float
        采样率 (Hz)。
    order : int
        滤波器阶数。

    返回
    -------
    filtered : np.ndarray, shape (channels, samples)
        滤波后的信号（不修改原数组）。
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band")
    filtered = filtfilt(b, a, data, axis=-1).copy()
    return filtered


def notch_filter(data, freq=NOTCH_FREQ, fs=FS, quality_factor=30.0):
    """陷波滤波器，消除工频干扰。

    参数
    ----------
    data : np.ndarray, shape (channels, samples)
        输入信号。
    freq : float
        陷波频率 (Hz)，默认 50 Hz。
    fs : float
        采样率 (Hz)。
    quality_factor : float
        品质因子，决定陷波宽度。

    返回
    -------
    filtered : np.ndarray, shape (channels, samples)
        滤波后的信号（不修改原数组）。
    """
    nyquist = 0.5 * fs
    w0 = freq / nyquist
    b, a = iirnotch(w0, quality_factor)
    filtered = filtfilt(b, a, data, axis=-1).copy()
    return filtered


def zscore_normalize(data):
    """通道级 z-score 标准化：(x - mean) / std。

    每个通道独立计算均值和标准差。

    参数
    ----------
    data : np.ndarray, shape (channels, samples)
        输入信号。

    返回
    -------
    normalized : np.ndarray, shape (channels, samples)
        标准化后的信号（新数组，不修改原数组）。
    """
    mean = np.mean(data, axis=-1, keepdims=True)
    std = np.std(data, axis=-1, keepdims=True)
    # 防止除零
    std = np.where(std == 0, 1.0, std)
    normalized = (data - mean) / std
    return normalized.copy()


def segment_windows(data, window_sec=WINDOW_SEC, step_sec=STEP_SEC, fs=FS):
    """滑动窗口切片，将连续信号切分为固定长度的重叠窗口。

    参数
    ----------
    data : np.ndarray, shape (channels, total_samples)
        输入连续信号。
    window_sec : float
        窗口长度 (秒)。
    step_sec : float
        滑动步长 (秒)。
    fs : float
        采样率 (Hz)。

    返回
    -------
    windows : np.ndarray, shape (n_windows, channels, window_samples)
        切分后的窗口数组。

    异常
    ------
    ValueError
        如果信号长度小于窗口长度。
    """
    window_samples = int(window_sec * fs)
    step_samples = int(step_sec * fs)
    total_samples = data.shape[-1]

    if total_samples < window_samples:
        raise ValueError(
            f"信号长度 ({total_samples}) 小于窗口长度 ({window_samples})，"
            f"无法切分。请使用更长的信号或更小的窗口。"
        )

    n_windows = (total_samples - window_samples) // step_samples + 1
    channels = data.shape[0]

    windows = np.zeros((n_windows, channels, window_samples), dtype=data.dtype)
    for i in range(n_windows):
        start = i * step_samples
        end = start + window_samples
        windows[i] = data[:, start:end].copy()

    return windows


def canonicalize_signal_array(data, fs, annotation_len=None):
    """将 MPD-DF 信号数组统一为 (channels, samples)。

    MPD-DF 预处理数据通常为 (seconds, channels, fs)，但不同 MAT
    工具读取后可能出现 (seconds, fs, channels)、(channels, seconds, fs)
    或已经展开的二维数组。本函数只返回新数组，不修改输入。
    """
    array = np.asarray(data)
    # 保留 3D 单通道维度，例如 ECG/RES 的 (seconds, 1, fs)。
    if array.ndim != 3:
        array = np.squeeze(array)

    if array.ndim == 1:
        return array.reshape(1, -1).copy()

    if array.ndim == 2:
        if annotation_len is not None and array.shape[0] == annotation_len:
            return array.T.copy()
        if annotation_len is not None and array.shape[1] == annotation_len:
            return array.copy()
        if array.shape[0] <= array.shape[1]:
            return array.copy()
        return array.T.copy()

    if array.ndim != 3:
        raise ValueError(
            f"不支持的信号维度: {array.shape}，期望 1D/2D/3D 数组。"
        )

    candidates = []
    for seconds_axis in range(array.ndim):
        if annotation_len is not None and array.shape[seconds_axis] != annotation_len:
            continue
        for fs_axis in range(array.ndim):
            if fs_axis == seconds_axis or array.shape[fs_axis] != fs:
                continue
            channel_axes = [
                i for i in range(array.ndim) if i not in (seconds_axis, fs_axis)
            ]
            channel_axis = channel_axes[0]
            candidates.append((array.shape[channel_axis], seconds_axis, fs_axis, channel_axis))

    if not candidates and annotation_len is None:
        fs_axes = [i for i, size in enumerate(array.shape) if size == fs]
        for fs_axis in fs_axes:
            for seconds_axis in range(array.ndim):
                if seconds_axis == fs_axis:
                    continue
                channel_axis = [
                    i for i in range(array.ndim) if i not in (seconds_axis, fs_axis)
                ][0]
                candidates.append((array.shape[channel_axis], seconds_axis, fs_axis, channel_axis))

    if not candidates:
        raise ValueError(
            f"无法识别 MPD-DF 信号轴: shape={array.shape}, "
            f"fs={fs}, annotation_len={annotation_len}。"
        )

    _, seconds_axis, fs_axis, channel_axis = min(candidates, key=lambda item: item[0])

    ordered = np.transpose(array, (channel_axis, seconds_axis, fs_axis))
    channels, seconds, samples_per_second = ordered.shape
    return ordered.reshape(channels, seconds * samples_per_second).copy()


def make_window_labels(
    annotation,
    window_sec=MPDDF_WINDOW_SEC,
    step_sec=MPDDF_STEP_SEC,
    valid_labels=MPDDF_VALID_LABELS,
    discard_labels=MPDDF_DISCARD_LABELS,
    fatigue_labels=MPDDF_FATIGUE_LABELS,
):
    """根据每秒 annotation 生成窗口二分类标签和有效窗口 mask。

    标签规则：0 → 清醒；1/2/3/4 → 疲劳；包含 8/9 的窗口丢弃。
    返回 labels 与 valid_mask，valid_mask 长度等于全部候选窗口数量。
    """
    labels = np.asarray(annotation).squeeze().astype(int)
    if labels.ndim != 1:
        raise ValueError(f"annotation 应为一维数组，实际 shape={labels.shape}")

    if len(labels) < window_sec:
        raise ValueError(
            f"annotation 长度 ({len(labels)}) 小于窗口长度 ({window_sec})。"
        )

    n_windows = (len(labels) - window_sec) // step_sec + 1
    valid_mask = np.zeros(n_windows, dtype=bool)
    window_labels = []

    for i in range(n_windows):
        start = i * step_sec
        end = start + window_sec
        raw_window = labels[start:end]

        known_labels = set(valid_labels) | set(discard_labels)
        if any(label not in known_labels for label in raw_window):
            continue

        if np.isin(raw_window, list(discard_labels)).any():
            continue

        valid_window = raw_window[np.isin(raw_window, list(valid_labels))]
        if valid_window.size == 0:
            continue

        binary_window = np.where(
            np.isin(valid_window, list(fatigue_labels)), 1, 0
        )
        fatigue_count = int(np.sum(binary_window == 1))
        awake_count = int(np.sum(binary_window == 0))
        window_labels.append(1 if fatigue_count >= awake_count else 0)
        valid_mask[i] = True

    return np.asarray(window_labels, dtype=np.int64), valid_mask


def preprocess_pipeline(
    data,
    modality="eeg",
    apply_notch=True,
    window_sec=WINDOW_SEC,
    step_sec=STEP_SEC,
    fs=FS,
):
    """完整预处理管线：滤波 → 标准化 → 窗口切片。

    参数
    ----------
    data : np.ndarray, shape (channels, total_samples)
        原始信号。
    modality : str
        信号模态，"eeg"、"ecg" 或 "resp"。
    apply_notch : bool
        是否施加陷波滤波（EEG 建议开启）。
    window_sec : float
        窗口长度 (秒)。
    step_sec : float
        滑动步长 (秒)。
    fs : float
        采样率 (Hz)。

    返回
    -------
    windows : np.ndarray, shape (n_windows, channels, window_samples)
        预处理并切分后的窗口数组。
    """
    # 选择滤波参数
    if modality == "eeg":
        lowcut, highcut = EEG_BANDPASS_LOW, EEG_BANDPASS_HIGH
    elif modality == "ecg":
        lowcut, highcut = ECG_BANDPASS_LOW, ECG_BANDPASS_HIGH
    elif modality == "eog":
        lowcut, highcut = EOG_BANDPASS_LOW, EOG_BANDPASS_HIGH
    elif modality in ("resp", "res"):
        lowcut, highcut = RESP_BANDPASS_LOW, RESP_BANDPASS_HIGH
    else:
        raise ValueError(
            f"未知模态 '{modality}'，可选：eeg、ecg、eog、resp、res"
        )

    # Step 1: 带通滤波
    filtered = bandpass_filter(data, lowcut, highcut, fs)

    # Step 2: 陷波滤波（仅 EEG）
    if apply_notch and modality == "eeg":
        filtered = notch_filter(filtered, NOTCH_FREQ, fs)

    # Step 3: z-score 标准化
    normalized = zscore_normalize(filtered)

    # Step 4: 滑动窗口切片
    windows = segment_windows(normalized, window_sec, step_sec, fs)

    return windows
