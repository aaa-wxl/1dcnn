"""MPD-DF 数据集加载器测试。"""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import mpddf_dataset as mpddf_dataset_module
from mpddf_dataset import (
    MPDDFDataset,
    load_mpddf_subject,
    split_subjects,
)


def _write_subject(root, subject_id="01", include_all=True, res_fs=32):
    subject_dir = Path(root) / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    seconds = 20
    annotation = np.array([0] * 10 + [1] * 10)

    savemat(
        subject_dir / f"MPDDF_preprocessed_{subject_id}_EEG.mat",
        {
            "eeg_data": np.random.randn(seconds, 32, 500).astype(np.float32),
            "annotation": annotation,
        },
    )
    savemat(
        subject_dir / f"MPDDF_preprocessed_{subject_id}_ECG.mat",
        {
            "ecg_data": np.random.randn(seconds, 1, 1024).astype(np.float32),
            "annotation": annotation,
        },
    )
    savemat(
        subject_dir / f"MPDDF_preprocessed_{subject_id}_EOG.mat",
        {
            "eog_data": np.random.randn(seconds, 2, 256).astype(np.float32),
            "annotation": annotation,
        },
    )
    res_payload = {"annotation": annotation}
    if include_all:
        res_payload["thor_data"] = np.random.randn(seconds, 1, res_fs).astype(np.float32)
    savemat(subject_dir / f"MPDDF_preprocessed_{subject_id}_RES.mat", res_payload)
    return subject_dir


def test_load_mpddf_subject_returns_expected_shapes(tmp_path):
    """单被试加载后应返回四模态 10 秒窗口。"""
    subject_dir = _write_subject(tmp_path, "01")
    subject = load_mpddf_subject(subject_dir)

    assert subject.subject_id == "01"
    assert subject.eeg.shape[1:] == (32, 5000)
    assert subject.ecg.shape[1:] == (1, 10240)
    assert subject.eog.shape[1:] == (2, 2560)
    assert subject.res.shape[1:] == (1, 320)
    assert subject.labels.tolist() == [0, 1, 1]


def test_load_mpddf_subject_filters_eeg_as_continuous_signal(tmp_path, monkeypatch):
    """EEG filtering should run after stitching 1-second epochs into one signal."""
    subject_dir = _write_subject(tmp_path, "01")
    calls = []

    def fake_notch_filter(data, freq, fs):
        calls.append(("notch", data.shape, freq, fs))
        return data

    def fake_bandpass_filter(data, lowcut, highcut, fs):
        calls.append(("bandpass", data.shape, lowcut, highcut, fs))
        return data

    monkeypatch.setattr(mpddf_dataset_module, "notch_filter", fake_notch_filter)
    monkeypatch.setattr(mpddf_dataset_module, "bandpass_filter", fake_bandpass_filter)

    subject = load_mpddf_subject(subject_dir)

    assert subject.eeg.shape[1:] == (32, 5000)
    assert calls == [
        ("notch", (32, 20 * 500), 50.0, 500),
        ("bandpass", (32, 20 * 500), 0.3, 35.0, 500),
    ]


def test_load_mpddf_subject_normalizes_eeg_windows(tmp_path):
    """Each EEG window should keep per-channel z-score normalization."""
    subject = load_mpddf_subject(_write_subject(tmp_path, "01"))

    assert np.allclose(subject.eeg.mean(axis=-1), 0.0, atol=1e-5)
    assert np.allclose(subject.eeg.std(axis=-1), 1.0, atol=1e-5)


def test_load_mpddf_subject_missing_variable_raises(tmp_path):
    """缺少必要变量时应给出清晰错误。"""
    subject_dir = _write_subject(tmp_path, "01", include_all=False)
    with pytest.raises(ValueError, match="thor_data"):
        load_mpddf_subject(subject_dir)


def test_load_mpddf_subject_annotation_mismatch_raises(tmp_path):
    """四个模态 annotation 不一致时应报错，避免模态错配。"""
    subject_dir = _write_subject(tmp_path, "01")
    savemat(
        subject_dir / "MPDDF_preprocessed_01_ECG.mat",
        {
            "ecg_data": np.random.randn(20, 1, 1024).astype(np.float32),
            "annotation": np.array([1] * 20),
        },
    )
    with pytest.raises(ValueError, match="annotation.*不一致"):
        load_mpddf_subject(subject_dir)


def test_mpddf_dataset_getitem(tmp_path):
    """Dataset 应返回 eeg, ecg, eog, res, label。"""
    subject = load_mpddf_subject(_write_subject(tmp_path, "01"))
    dataset = MPDDFDataset([subject])
    eeg, ecg, eog, res, label = dataset[0]

    assert tuple(eeg.shape) == (32, 5000)
    assert tuple(ecg.shape) == (1, 10240)
    assert tuple(eog.shape) == (2, 2560)
    assert tuple(res.shape) == (1, 320)
    assert label.item() in (0, 1)


def test_res_high_sample_rate_is_resampled_to_config_rate(tmp_path):
    """RES 若实际为 256Hz，应下采样到配置的 32Hz 以便批处理。"""
    subject = load_mpddf_subject(_write_subject(tmp_path, "01", res_fs=256))
    assert subject.res.shape[1:] == (1, 320)


def test_split_subjects_has_no_overlap(tmp_path):
    """按被试划分时 train/val/test 不应有 subject_id 重叠。"""
    subjects = [
        load_mpddf_subject(_write_subject(tmp_path, subject_id))
        for subject_id in ["01", "02", "03", "04"]
    ]
    train, val, test = split_subjects(subjects, seed=7)

    train_ids = {subject.subject_id for subject in train}
    val_ids = {subject.subject_id for subject in val}
    test_ids = {subject.subject_id for subject in test}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
