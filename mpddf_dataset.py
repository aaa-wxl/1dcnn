"""
MPD-DF 预处理数据集加载器。

支持读取 MPD-DF Preprocessed Dataset 的 .mat 文件，生成：
    EEG + ECG + EOG + RES → 二分类疲劳标签

关键规则：
    - 10 秒窗口，5 秒步长
    - 标签 0 → 清醒；1/2/3/4 → 疲劳；8/9 → 丢弃
    - 按被试划分 train/val/test，避免数据泄漏
"""

from dataclasses import dataclass
from math import gcd
from pathlib import Path
import re

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly

from config import (
    BATCH_SIZE,
    MPDDF_EEG_BANDPASS_HIGH,
    MPDDF_EEG_BANDPASS_LOW,
    MPDDF_EEG_NOTCH_FREQ,
    MPDDF_SAMPLE_RATES,
    MPDDF_STEP_SEC,
    MPDDF_VARIABLES,
    MPDDF_WINDOW_SEC,
)
from preprocessing import (
    bandpass_filter,
    canonicalize_signal_array,
    make_window_labels,
    notch_filter,
    segment_windows,
    zscore_normalize,
)


MODALITIES = ("eeg", "ecg", "eog", "res")


@dataclass(frozen=True)
class MPDDFSubjectData:
    """单个被试切窗后的 MPD-DF 数据。"""

    subject_id: str
    eeg: np.ndarray
    ecg: np.ndarray
    eog: np.ndarray
    res: np.ndarray
    labels: np.ndarray
    discarded_windows: int = 0

    def __len__(self):
        return int(self.labels.shape[0])


class MPDDFDataset(torch.utils.data.Dataset):
    """MPD-DF PyTorch Dataset。

    每个样本返回：
        eeg, ecg, eog, res, label
    """

    def __init__(self, subjects):
        self.subjects = tuple(subjects)
        lengths = [len(subject) for subject in self.subjects]
        self.cumulative_lengths = np.cumsum(lengths)

    def __len__(self):
        if len(self.cumulative_lengths) == 0:
            return 0
        return int(self.cumulative_lengths[-1])

    def __getitem__(self, index):
        subject_idx = int(np.searchsorted(self.cumulative_lengths, index, side="right"))
        previous = 0 if subject_idx == 0 else int(self.cumulative_lengths[subject_idx - 1])
        local_idx = index - previous
        subject = self.subjects[subject_idx]

        return (
            torch.from_numpy(subject.eeg[local_idx]).float(),
            torch.from_numpy(subject.ecg[local_idx]).float(),
            torch.from_numpy(subject.eog[local_idx]).float(),
            torch.from_numpy(subject.res[local_idx]).float(),
            torch.tensor(subject.labels[local_idx], dtype=torch.long),
        )


def _load_mat(path):
    """读取 MAT 文件，并在 v7.3/HDF5 情况下给出清晰错误。"""
    try:
        return loadmat(path)
    except NotImplementedError as exc:
        raise ValueError(
            f"无法读取 {path}。该文件可能是 MATLAB v7.3/HDF5 格式，"
            "当前版本使用 scipy.io.loadmat；如确认为 v7.3，需要后续增加 h5py 支持。"
        ) from exc


def _require_variable(mat_data, variable_name, path):
    if variable_name not in mat_data:
        public_keys = sorted(k for k in mat_data.keys() if not k.startswith("__"))
        raise ValueError(
            f"{path} 缺少变量 '{variable_name}'。可用变量: {public_keys}"
        )
    return mat_data[variable_name]


def _find_modality_file(subject_dir, modality):
    candidates = sorted(
        path for path in Path(subject_dir).glob("*.mat")
        if modality.upper() in path.stem.upper().split("_")
        or path.stem.upper().endswith(modality.upper())
    )
    if not candidates:
        candidates = sorted(
            path for path in Path(subject_dir).glob("*.mat")
            if modality.upper() in path.name.upper()
        )
    if not candidates:
        raise FileNotFoundError(f"{subject_dir} 中找不到 {modality.upper()} .mat 文件")
    return candidates[0]


def _extract_subject_id(path):
    name = Path(path).name
    match = re.search(r"(\d{1,3})", name)
    if match:
        return match.group(1).zfill(2)
    return Path(path).stem


def _load_modality(subject_dir, modality):
    path = _find_modality_file(subject_dir, modality)
    mat_data = _load_mat(path)
    variable_name = MPDDF_VARIABLES[modality]
    data = _require_variable(mat_data, variable_name, path)
    annotation = _require_variable(mat_data, MPDDF_VARIABLES["annotation"], path)
    return data, annotation, path


def _normalize_windows(windows):
    """对每个窗口做通道级 z-score，避免使用窗口外/未来时间统计量。"""
    normalized = np.empty_like(windows, dtype=np.float32)
    for i in range(windows.shape[0]):
        normalized[i] = zscore_normalize(windows[i]).astype(np.float32, copy=False)
    return normalized


def _infer_sample_rate(signal, annotation_len, fallback_fs):
    """从 MPD-DF 三维数组推断每秒采样点数，失败时使用配置值。"""
    array = np.asarray(signal)
    if array.ndim == 3:
        second_axes = [
            i for i, size in enumerate(array.shape) if size == annotation_len
        ]
        if second_axes:
            second_axis = second_axes[0]
            other_sizes = [
                size for i, size in enumerate(array.shape) if i != second_axis
            ]
            sample_candidates = [size for size in other_sizes if size > 16]
            if sample_candidates:
                return int(max(sample_candidates))
    return int(fallback_fs)


def _resample_if_needed(signal, source_fs, target_fs):
    """必要时把连续信号重采样到配置采样率，保证同模态可批处理。"""
    if source_fs == target_fs:
        return signal.copy()
    factor = gcd(source_fs, target_fs)
    up = target_fs // factor
    down = source_fs // factor
    return resample_poly(signal, up=up, down=down, axis=-1).astype(
        np.float32, copy=False
    )


def _filter_continuous_signal(signal, modality, fs):
    if modality != "eeg":
        return signal
    filtered = notch_filter(signal, freq=MPDDF_EEG_NOTCH_FREQ, fs=fs)
    filtered = bandpass_filter(
        filtered,
        lowcut=MPDDF_EEG_BANDPASS_LOW,
        highcut=MPDDF_EEG_BANDPASS_HIGH,
        fs=fs,
    )
    return filtered.astype(np.float32, copy=False)


def _prepare_windows(signal, modality, fs, annotation_len, window_sec, step_sec):
    inferred_fs = _infer_sample_rate(signal, annotation_len, fs)
    canonical = canonicalize_signal_array(signal, fs=inferred_fs, annotation_len=annotation_len)
    available_seconds = canonical.shape[-1] // inferred_fs
    usable = canonical[:, : available_seconds * inferred_fs]
    filtered = _filter_continuous_signal(usable, modality=modality, fs=inferred_fs)
    resampled = _resample_if_needed(filtered, source_fs=inferred_fs, target_fs=fs)
    windows = segment_windows(
        resampled,
        window_sec=window_sec,
        step_sec=step_sec,
        fs=fs,
    )
    return _normalize_windows(windows), available_seconds


def _align_window_counts(windows_by_modality, valid_mask, labels):
    n_windows = min(
        [valid_mask.shape[0]] + [windows.shape[0] for windows in windows_by_modality.values()]
    )
    aligned_mask = valid_mask[:n_windows]
    aligned = {
        key: value[:n_windows][aligned_mask]
        for key, value in windows_by_modality.items()
    }
    aligned_labels = labels[: int(np.sum(aligned_mask))]
    return aligned, aligned_labels, n_windows - int(np.sum(aligned_mask))


def load_mpddf_subject(
    subject_dir,
    window_sec=MPDDF_WINDOW_SEC,
    step_sec=MPDDF_STEP_SEC,
):
    """读取单个 MPD-DF 被试目录并返回切窗后的数据。"""
    subject_dir = Path(subject_dir)
    raw_by_modality = {}
    annotations = {}
    paths = []

    for modality in MODALITIES:
        data, modality_annotation, path = _load_modality(subject_dir, modality)
        raw_by_modality[modality] = data
        annotations[modality] = np.asarray(modality_annotation).squeeze().astype(int)
        paths.append(path)

    for modality, modality_annotation in annotations.items():
        if modality_annotation.ndim != 1:
            raise ValueError(
                f"{modality} annotation 应为一维数组，"
                f"实际 shape={modality_annotation.shape}"
            )

    annotation = annotations["eeg"]
    for modality, modality_annotation in annotations.items():
        if len(modality_annotation) != len(annotation):
            raise ValueError(
                f"{subject_dir} 的 {modality} annotation 长度不一致："
                f"{len(modality_annotation)} != {len(annotation)}"
            )
        if not np.array_equal(modality_annotation, annotation):
            raise ValueError(
                f"{subject_dir} 的 {modality} annotation 与 EEG annotation 不一致。"
            )

    windows_by_modality = {}
    available_seconds = [len(annotation)]
    for modality, raw_signal in raw_by_modality.items():
        windows, seconds = _prepare_windows(
            raw_signal,
            modality=modality,
            fs=MPDDF_SAMPLE_RATES[modality],
            annotation_len=len(annotation),
            window_sec=window_sec,
            step_sec=step_sec,
        )
        windows_by_modality[modality] = windows
        available_seconds.append(seconds)

    common_seconds = min(available_seconds)
    labels, valid_mask = make_window_labels(
        annotation[:common_seconds],
        window_sec=window_sec,
        step_sec=step_sec,
    )
    aligned, aligned_labels, discarded = _align_window_counts(
        windows_by_modality, valid_mask, labels
    )

    subject_id = _extract_subject_id(subject_dir)
    if subject_id == subject_dir.stem:
        subject_id = _extract_subject_id(paths[0])

    return MPDDFSubjectData(
        subject_id=subject_id,
        eeg=aligned["eeg"],
        ecg=aligned["ecg"],
        eog=aligned["eog"],
        res=aligned["res"],
        labels=aligned_labels,
        discarded_windows=discarded,
    )


def _subject_directories(root_dir):
    root = Path(root_dir)
    dirs = [path for path in root.iterdir() if path.is_dir()]
    return sorted(path for path in dirs if list(path.glob("*.mat")))


def load_mpddf_directory(root_dir, max_subjects=None):
    """扫描并加载 MPD-DF 预处理数据目录。"""
    subject_dirs = _subject_directories(root_dir)
    if not subject_dirs:
        raise FileNotFoundError(
            f"{root_dir} 下未找到包含 .mat 文件的被试目录。"
            "请确认解压路径是否指向 preprocessed 根目录。"
        )

    if max_subjects is not None:
        subject_dirs = subject_dirs[:max_subjects]

    subjects = []
    for subject_dir in subject_dirs:
        subject = load_mpddf_subject(subject_dir)
        if len(subject) > 0:
            subjects.append(subject)

    if not subjects:
        raise ValueError("未生成任何有效窗口，请检查标签是否全为 8/9 或窗口参数是否过大。")

    return subjects


def split_subjects(subjects, train_ratio=0.7, val_ratio=0.15, seed=42):
    """按被试划分 train/val/test。"""
    subjects = tuple(subjects)
    if not subjects:
        raise ValueError("subjects 不能为空。")

    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(subjects))
    n_subjects = len(subjects)

    if n_subjects == 1:
        train_count, val_count = 1, 0
    elif n_subjects == 2:
        train_count, val_count = 1, 1
    else:
        train_count = int(n_subjects * train_ratio)
        val_count = int(n_subjects * val_ratio)
        train_count = max(1, min(train_count, n_subjects - 2))
        val_count = max(1, min(val_count, n_subjects - train_count - 1))

    train_end = train_count
    val_end = train_count + val_count

    train = [subjects[i] for i in indices[:train_end]]
    val = [subjects[i] for i in indices[train_end:val_end]]
    test = [subjects[i] for i in indices[val_end:]]
    return train, val, test


def make_mpddf_dataloaders(
    root_dir,
    batch_size=BATCH_SIZE,
    seed=42,
    max_subjects=None,
):
    """加载 MPD-DF 并返回 train/val/test DataLoader。"""
    subjects = load_mpddf_directory(root_dir, max_subjects=max_subjects)
    train_subjects, val_subjects, test_subjects = split_subjects(subjects, seed=seed)

    train_ds = MPDDFDataset(train_subjects)
    val_ds = MPDDFDataset(val_subjects)
    test_ds = MPDDFDataset(test_subjects)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, (train_subjects, val_subjects, test_subjects)


def label_distribution(subjects):
    """统计被试列表中的二分类标签分布。"""
    if not subjects:
        return {0: 0, 1: 0}
    labels = np.concatenate([subject.labels for subject in subjects])
    return {
        0: int(np.sum(labels == 0)),
        1: int(np.sum(labels == 1)),
    }
