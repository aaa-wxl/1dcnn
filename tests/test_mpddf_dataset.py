"""MPD-DF 数据集加载器测试。"""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from mpddf_dataset import (
    MPDDFDataset,
    load_mpddf_subject,
    split_subjects,
)


def _write_subject(root, subject_id="01", include_all=True):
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
        res_payload["thor_data"] = np.random.randn(seconds, 1, 32).astype(np.float32)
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


def test_load_mpddf_subject_missing_variable_raises(tmp_path):
    """缺少必要变量时应给出清晰错误。"""
    subject_dir = _write_subject(tmp_path, "01", include_all=False)
    with pytest.raises(ValueError, match="thor_data"):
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
