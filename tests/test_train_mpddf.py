import torch

import train_mpddf


def test_print_device_info_includes_cuda_gpu_name(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")

    train_mpddf._print_device_info(torch.device("cuda"))

    output = capsys.readouterr().out
    assert "device=cuda" in output
    assert "gpu=Test GPU" in output
