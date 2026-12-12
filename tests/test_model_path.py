import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from xdfdet import model, video
from xdfdet.cli import main


@pytest.mark.parametrize("directory", [False, True])
def test_invalid_local_model_fails_before_build(tmp_path, monkeypatch, directory):
    path = tmp_path / "missing.keras"
    if directory:
        path.mkdir()
    build = Mock()
    monkeypatch.setattr(model, "build_model", build)
    with pytest.raises(ValueError, match="model file not found") as exc:
        model.load_model(str(path))
    assert str(path) in str(exc.value)
    assert all(name in str(exc.value) for name in model.RELEASED)
    build.assert_not_called()


def test_existing_local_model_loads_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "model.keras"
    path.touch()
    network = object()
    build = Mock(return_value=network)
    load = Mock(return_value=network)
    monkeypatch.setattr(model, "build_model", build)
    monkeypatch.setattr(model, "load_weights", load)
    assert model.load_model(str(path)) is network
    build.assert_called_once_with(backbone_weights=None)
    load.assert_called_once_with(network, str(path))


def test_released_model_loads_unchanged(tmp_path, monkeypatch):
    name = "aug-cutout-random"
    path = tmp_path / "checkpoint.keras"
    network = object()
    download = Mock(return_value=str(path))
    build = Mock(return_value=network)
    load = Mock(return_value=network)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(model, "build_model", build)
    monkeypatch.setattr(model, "load_weights", load)
    assert model.load_model(name) is network
    download.assert_called_once_with(model.HUB_REPO, f"{name}.keras")
    build.assert_called_once_with(backbone_weights=None, dropout=model.CONFIGS[name].dropout)
    load.assert_called_once_with(network, str(path))


def test_unreleased_model_still_reports_training_hint(monkeypatch):
    build = Mock()
    monkeypatch.setattr(model, "build_model", build)
    with pytest.raises(ValueError, match="no released checkpoint.*xdfdet train"):
        model.load_model("aug-intense")
    build.assert_not_called()


def test_predict_missing_model_reports_cleanly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "mdoel.keras"
    clip = tmp_path / "video.mp4"
    clip.touch()
    build = Mock()
    monkeypatch.setattr(model, "build_model", build)
    monkeypatch.setattr(video, "crop_faces", lambda path: [np.zeros((16, 16, 3), dtype=np.uint8)])
    monkeypatch.setitem(sys.modules, "xdfdet.explain", SimpleNamespace(
        overlay=None, region_scores=None, video_gradcam=None,
    ))
    monkeypatch.setitem(sys.modules, "xdfdet.landmarks", SimpleNamespace(landmarks=None))
    with pytest.raises(SystemExit) as exc:
        main(["predict", str(clip), "--model", str(path)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert f"predict: model file not found: {path}" in err
    assert "Traceback" not in err
    build.assert_not_called()
