import bz2
import io
from unittest.mock import Mock

import pytest

from xdfdet.landmarks import PREDICTOR_URL, predictor_path


@pytest.mark.parametrize("response", [b"<!DOCTYPE html><html>Unavailable</html>",
                                      bz2.compress(b"model fixture")[:-6], b""])
def test_invalid_predictor_download_is_actionable(tmp_path, monkeypatch, response):
    monkeypatch.setenv("XDFDET_CACHE", str(tmp_path))
    download = Mock(return_value=io.BytesIO(response))
    monkeypatch.setattr("urllib.request.urlopen", download)

    with pytest.raises(ValueError, match="invalid BZip2 landmark model") as exc:
        predictor_path()

    assert PREDICTOR_URL in str(exc.value)
    assert "XDFDET_CACHE" in str(exc.value)
    assert not list(tmp_path.iterdir())
    download.assert_called_once_with(PREDICTOR_URL)


def test_valid_download_and_cached_predictor(tmp_path, monkeypatch):
    monkeypatch.setenv("XDFDET_CACHE", str(tmp_path))
    model = b"model fixture"
    download = Mock(return_value=io.BytesIO(bz2.compress(model)))
    monkeypatch.setattr("urllib.request.urlopen", download)

    path = predictor_path()
    assert path.read_bytes() == model
    assert predictor_path() == path
    download.assert_called_once_with(PREDICTOR_URL)
