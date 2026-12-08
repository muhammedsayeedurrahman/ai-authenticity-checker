"""Tests for utils/ — image loading, directory helper, audio model export."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from core_models.audio_deepfake_model import AudioDeepfakeCNN
from utils import audio_export
from utils.image_utils import load_rgb_image
from utils.io_utils import ensure_dir


class TestLoadRgbImage:
    @pytest.mark.parametrize("mode", ["RGBA", "L", "P", "CMYK", "RGB"])
    def test_converts_any_mode_to_rgb(self, tmp_path, mode):
        path = tmp_path / "img.png" if mode != "CMYK" else tmp_path / "img.tiff"
        Image.new(mode, (4, 3)).save(path)
        img = load_rgb_image(path)
        assert img.mode == "RGB"
        assert img.size == (4, 3)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_rgb_image(tmp_path / "nope.png")

    def test_non_image_file_raises(self, tmp_path):
        bad = tmp_path / "bad.png"
        bad.write_text("not an image")
        with pytest.raises(Image.UnidentifiedImageError):
            load_rgb_image(bad)


class TestEnsureDir:
    def test_creates_nested_directories(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        ensure_dir(target)
        assert target.is_dir()

    def test_is_idempotent(self, tmp_path):
        ensure_dir(tmp_path)
        ensure_dir(tmp_path)
        assert tmp_path.is_dir()

    def test_existing_file_raises(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("x")
        with pytest.raises(FileExistsError):
            ensure_dir(blocker)


@pytest.fixture(scope="module")
def weights_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "audio_model.pth"
    torch.save(AudioDeepfakeCNN().state_dict(), path)
    return path


class TestReportModelSize:
    def test_prints_parameter_counts_and_file_size(self, weights_path, capsys):
        audio_export.report_model_size(str(weights_path))
        out = capsys.readouterr().out
        expected = sum(p.numel() for p in AudioDeepfakeCNN().parameters())
        assert f"{expected:,}" in out
        assert "Model file size" in out

    def test_reports_missing_file(self, tmp_path, capsys):
        audio_export.report_model_size(str(tmp_path / "missing.pth"))
        assert "Not found" in capsys.readouterr().out


class TestQuantizeDynamic:
    def test_writes_smaller_loadable_state_dict(self, weights_path, tmp_path, capsys):
        out_path = tmp_path / "int8.pth"
        result = audio_export.quantize_dynamic(str(weights_path), str(out_path))
        assert result == str(out_path)
        assert out_path.stat().st_size < weights_path.stat().st_size
        assert "reduction" in capsys.readouterr().out
        assert torch.load(out_path, map_location="cpu", weights_only=True)

    def test_missing_weights_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            audio_export.quantize_dynamic(str(tmp_path / "missing.pth"), str(tmp_path / "out.pth"))


class TestExportOnnx:
    def test_passes_mobile_contract_to_torch_onnx(self, weights_path, tmp_path, monkeypatch, capsys):
        calls = {}

        def fake_export(model, dummy_input, output_path, **kwargs):
            calls.update(model=model, shape=tuple(dummy_input.shape), kwargs=kwargs)
            with open(output_path, "wb") as f:
                f.write(b"onnx")

        monkeypatch.setattr(torch.onnx, "export", fake_export)
        out_path = tmp_path / "model.onnx"

        result = audio_export.export_onnx(str(weights_path), str(out_path))

        assert result == str(out_path)
        assert calls["shape"] == (1, 1, 91, 150)
        assert not calls["model"].training
        assert calls["kwargs"]["input_names"] == ["mel_spectrogram"]
        assert calls["kwargs"]["output_names"] == ["probabilities"]
        assert calls["kwargs"]["dynamic_axes"]["mel_spectrogram"] == {0: "batch_size"}
        assert "ONNX model exported to" in capsys.readouterr().out

    def test_missing_weights_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            audio_export.export_onnx(str(tmp_path / "missing.pth"), str(tmp_path / "out.onnx"))
