import torch

from src.utils import load_config, select_device


def test_synthetic_stays_on_cpu():
    config = load_config(mode="synthetic", work_root="/tmp/dimasr_device")
    assert select_device(config).type == "cpu"


def test_full_accepts_mps_when_cuda_is_absent(monkeypatch):
    config = load_config(mode="full", work_root="/tmp/dimasr_device")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device(config).type == "mps"


def test_full_prefers_cuda(monkeypatch):
    config = load_config(mode="full", work_root="/tmp/dimasr_device")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device(config).type == "cuda"


def test_full_stops_without_cuda_or_mps(monkeypatch):
    config = load_config(mode="full", work_root="/tmp/dimasr_device")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    try:
        select_device(config)
    except RuntimeError as exc:
        assert "MPS" in str(exc)
    else:
        raise AssertionError("Full mode selected a device without CUDA or MPS.")
