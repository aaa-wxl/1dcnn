import torch
from datetime import datetime

import train_mpddf


def test_print_device_info_includes_cuda_gpu_name(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")

    train_mpddf._print_device_info(torch.device("cuda"))

    output = capsys.readouterr().out
    assert "device=cuda" in output
    assert "gpu=Test GPU" in output


def test_make_tensorboard_log_dir_uses_run_settings(tmp_path):
    log_dir = train_mpddf._make_tensorboard_log_dir(
        tmp_path,
        seed=42,
        batch_size=8,
        epochs=10,
        run_started_at=datetime(2026, 6, 13, 11, 55, 39),
    )

    assert log_dir == tmp_path / "mpddf_seed42_bs8_ep10" / "20260613_115539"
