"""Tests for core/config.py — configs/models.json loader."""

from __future__ import annotations

import dataclasses
import json
import sys
import types

import pytest

import core.config as config_module
from core.config import (
    DEFAULT_CONFIG_PATH,
    MODELS_DIR_DEFAULT,
    ROOT_DIR,
    AppConfig,
    CalibrationConfig,
    ModelEntry,
    get_config,
    load_config,
)


def _write(tmp_path, payload) -> str:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


class TestModelEntry:
    def test_full_path_is_none_without_path(self):
        entry = ModelEntry(name="vit", type="huggingface")
        assert entry.full_path is None
        assert entry.exists is False

    def test_full_path_is_under_models_dir(self):
        entry = ModelEntry(name="x", type="local", path="x.pth")
        assert entry.full_path == MODELS_DIR_DEFAULT / "x.pth"

    def test_full_path_honours_entry_models_dir(self, tmp_path):
        entry = ModelEntry(name="x", type="local", path="x.pth", models_dir=tmp_path)
        assert entry.full_path == tmp_path / "x.pth"

    def test_exists_reflects_filesystem(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config_module, "MODELS_DIR_DEFAULT", tmp_path)
        (tmp_path / "present.pth").write_bytes(b"w")
        assert ModelEntry(name="a", type="local", path="present.pth").exists is True
        assert ModelEntry(name="b", type="local", path="absent.pth").exists is False

    def test_entries_are_immutable(self):
        entry = ModelEntry(name="vit", type="local")
        with pytest.raises(dataclasses.FrozenInstanceError):
            entry.enabled = False  # type: ignore[misc]


class TestAppConfig:
    def _cfg(self) -> AppConfig:
        return AppConfig(
            models={
                "on": ModelEntry(name="on", type="local"),
                "off": ModelEntry(name="off", type="local", enabled=False),
            },
            ensemble_weights={"default": {"on": 1.0}, "face_boosted": {"on": 2.0}},
        )

    def test_get_model(self):
        cfg = self._cfg()
        assert cfg.get_model("on").name == "on"
        assert cfg.get_model("missing") is None

    def test_enabled_models_filters_disabled(self):
        assert list(self._cfg().enabled_models()) == ["on"]

    def test_get_weights_selects_profile(self):
        cfg = self._cfg()
        assert cfg.get_weights() == {"on": 1.0}
        assert cfg.get_weights(face_boosted=True) == {"on": 2.0}

    def test_get_weights_returns_a_copy(self):
        cfg = self._cfg()
        cfg.get_weights()["on"] = 99.0
        assert cfg.get_weights() == {"on": 1.0}

    def test_get_weights_missing_profile_is_empty(self):
        assert AppConfig().get_weights(face_boosted=True) == {}


class TestLoadConfig:
    def test_missing_file_returns_defaults(self, tmp_path):
        cfg = load_config(str(tmp_path / "nope.json"))
        assert cfg == AppConfig()
        assert cfg.device == "cpu"
        assert cfg.threshold == 0.5

    def test_empty_object_uses_defaults(self, tmp_path):
        cfg = load_config(_write(tmp_path, {}))
        assert cfg.threshold == 0.5
        assert cfg.idle_unload_seconds == 600
        assert cfg.models == {}
        assert cfg.calibration == CalibrationConfig()

    def test_scalar_settings_are_read(self, tmp_path):
        cfg = load_config(_write(tmp_path, {
            "threshold": 0.7, "idle_unload_seconds": 30, "device": "cpu", "models_dir": "weights",
        }))
        assert cfg.threshold == 0.7
        assert cfg.idle_unload_seconds == 30
        assert cfg.models_dir == ROOT_DIR / "weights"

    def test_model_entry_fields_and_class_rename(self, tmp_path):
        cfg = load_config(_write(tmp_path, {
            "vit": {
                "type": "huggingface", "model_id": "org/vit", "class": "ViT",
                "weight": 0.4, "requires_face": True, "fast_mode": True,
                "n_inputs": 3, "description": "d", "enabled": False, "path": "vit.pth",
            },
        }))
        vit = cfg.models["vit"]
        assert (vit.name, vit.type, vit.model_id, vit.model_class) == ("vit", "huggingface", "org/vit", "ViT")
        assert (vit.weight, vit.requires_face, vit.fast_mode, vit.n_inputs) == (0.4, True, True, 3)
        assert (vit.description, vit.enabled, vit.path) == ("d", False, "vit.pth")

    def test_model_entry_defaults(self, tmp_path):
        vit = load_config(_write(tmp_path, {"vit": {}})).models["vit"]
        assert (vit.type, vit.enabled, vit.requires_face, vit.fast_mode) == ("local", True, False, False)
        assert vit.path is None and vit.model_id is None and vit.weight is None

    def test_custom_models_dir_reaches_entry_paths(self, tmp_path):
        cfg = load_config(_write(tmp_path, {
            "models_dir": "custom_weights",
            "texture": {"type": "local", "path": "efficient.pth"},
        }))
        assert cfg.models_dir == ROOT_DIR / "custom_weights"
        assert cfg.models["texture"].full_path == ROOT_DIR / "custom_weights" / "efficient.pth"

    def test_unknown_model_keys_are_ignored(self, tmp_path):
        cfg = load_config(_write(tmp_path, {"vit": {}, "not_a_model": {"type": "local"}}))
        assert list(cfg.models) == ["vit"]

    def test_calibration_is_read(self, tmp_path):
        cfg = load_config(_write(tmp_path, {
            "calibration": {
                "temperature": 2.0, "high_confidence_override": 0.8,
                "per_model_temperatures": {"vit": 1.5},
            },
        }))
        assert cfg.calibration == CalibrationConfig(2.0, 0.8, {"vit": 1.5})

    def test_ensemble_weights_are_read(self, tmp_path):
        cfg = load_config(_write(tmp_path, {"ensemble_weights": {"default": {"vit": 1.0}}}))
        assert cfg.get_weights() == {"vit": 1.0}

    @pytest.mark.parametrize("cuda_available, expected", [(True, "cuda"), (False, "cpu")])
    def test_device_auto_resolves_via_torch(self, tmp_path, monkeypatch, cuda_available, expected):
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda_available))
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        assert load_config(_write(tmp_path, {"device": "auto"})).device == expected

    def test_invalid_json_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            load_config(str(path))

    def test_shipped_config_loads_and_is_consistent(self):
        cfg = load_config(str(DEFAULT_CONFIG_PATH))
        assert cfg.models, "shipped models.json should define models"
        assert cfg.threshold == pytest.approx(0.5)
        # "forensic" is a heuristic signal, not a model entry (see models.json _note)
        heuristic_signals = {"forensic"}
        for face_boosted in (False, True):
            weights = cfg.get_weights(face_boosted=face_boosted)
            assert sum(weights.values()) == pytest.approx(1.0)
            unknown = set(weights) - set(cfg.models) - heuristic_signals
            assert not unknown, f"ensemble weights for unknown models: {unknown}"


class TestGetConfig:
    def test_singleton_is_loaded_once(self, monkeypatch):
        monkeypatch.setattr(config_module, "_config", None)
        calls = []
        sentinel = AppConfig(threshold=0.9)
        monkeypatch.setattr(config_module, "load_config", lambda: calls.append(1) or sentinel)
        assert get_config() is sentinel
        assert get_config() is sentinel
        assert len(calls) == 1
