import hashlib
import io
from pathlib import Path

import pytest

from gesture_controller import models
from gesture_controller.actions import ACTIONS, DryRunBackend
from gesture_controller.calibration import compute_region, load_region, save_region
from gesture_controller.cli import main
from gesture_controller.config import (
    DEFAULT_BINDINGS,
    AppConfig,
    ConfigError,
    calibration_path,
    config_from_dict,
    load_config,
)
from gesture_controller.cursor import Region
from gesture_controller.gestures import Gesture
from gesture_controller.timing import FpsMeter, StageTimer

ROOT = Path(__file__).resolve().parents[1]


class TestConfig:
    def test_default_toml_matches_builtin_defaults(self):
        assert load_config(ROOT / "config" / "default.toml") == AppConfig()

    def test_partial_override(self, tmp_path):
        f = tmp_path / "c.toml"
        f.write_text('[cursor]\nsensitivity = 2\n[bindings]\nfist = "mute"\n')
        cfg = load_config(f)
        assert cfg.cursor.sensitivity == 2.0
        assert cfg.bindings["fist"] == "mute"
        assert cfg.bindings["point"] == "move_cursor"

    @pytest.mark.parametrize(
        "data, message",
        [
            ({"cursor": {"sensitivty": 2}}, "unknown option cursor.sensitivty"),
            ({"camera": {"index": "zero"}}, "expected an integer"),
            ({"camera": {"mirror": 1}}, "expected true/false"),
            ({"classifier": {"backend": "cnn"}}, "classifier.backend"),
            ({"cursor": {"x_min": 0.9, "x_max": 0.1}}, "x_min"),
            ({"bindings": {"wave": "play_pause"}}, "unknown gesture"),
            ({"bindings": {"fist": "explode"}}, "unknown action"),
            ({"bindings": {"fist": "move_cursor"}}, "only one gesture"),
            ({"nonsense": {}}, "unknown section"),
            ({"camera": 3}, "must be a table"),
            ({"tracking": {"min_detection_confidence": 1.5}}, "between 0 and 1"),
        ],
    )
    def test_invalid(self, data, message):
        with pytest.raises(ConfigError, match=message):
            config_from_dict(data)

    def test_missing_and_broken_files(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "missing.toml")
        bad = tmp_path / "bad.toml"
        bad.write_text("[camera\n")
        with pytest.raises(ConfigError, match="invalid TOML"):
            load_config(bad)

    def test_default_bindings_cover_every_gesture(self):
        assert set(DEFAULT_BINDINGS) == {g.value for g in Gesture if g is not Gesture.NONE}
        assert all(a in ACTIONS for a in DEFAULT_BINDINGS.values())

    def test_calibration_path(self, tmp_path):
        assert calibration_path(AppConfig(calibration_file=str(tmp_path / "x.json"))) == tmp_path / "x.json"
        assert calibration_path(AppConfig()).name == "calibration.json"


class TestCalibration:
    def test_region_from_sweep_ignores_outliers(self):
        pts = [(0.3 + 0.4 * i / 99, 0.25 + 0.5 * (i % 10) / 9) for i in range(100)]
        pts += [(0.99, 0.01)]  # one glitch
        r = compute_region(pts, padding=0.0, trim=0.02)
        assert r.x_min == pytest.approx(0.308, abs=0.01)
        assert r.x_max < 0.75

    def test_too_few_or_too_small(self):
        with pytest.raises(ValueError):
            compute_region([(0.5, 0.5)] * 5)
        with pytest.raises(ValueError, match="too small"):
            compute_region([(0.5 + i * 0.0001, 0.5) for i in range(50)])

    def test_save_and_load(self, tmp_path):
        path = tmp_path / "sub" / "cal.json"
        assert load_region(path) is None
        save_region(Region(0.1, 0.2, 0.7, 0.8), path)
        assert load_region(path) == Region(0.1, 0.2, 0.7, 0.8)


class TestModels:
    def test_downloads_and_verifies(self, tmp_path, monkeypatch):
        payload = b"model-bytes"
        spec = models.ModelSpec("m.task", "https://example.invalid/m.task", hashlib.sha256(payload).hexdigest())
        monkeypatch.setitem(models.MODELS, "m", spec)
        monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(payload))
        path = models.ensure_model("m", tmp_path)
        assert path.read_bytes() == payload
        # second call uses the cached file without downloading
        monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded twice"))
        assert models.ensure_model("m", tmp_path) == path

    def test_checksum_mismatch(self, tmp_path, monkeypatch):
        spec = models.ModelSpec("m.task", "https://example.invalid/m.task", "0" * 64)
        monkeypatch.setitem(models.MODELS, "m", spec)
        monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"x"))
        with pytest.raises(models.ModelError, match="checksum"):
            models.ensure_model("m", tmp_path)
        assert not list(tmp_path.iterdir())

    def test_unknown_model(self):
        with pytest.raises(models.ModelError):
            models.ensure_model("nope")

    def test_env_model_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GESTURE_CONTROLLER_MODEL_DIR", str(tmp_path))
        assert models.default_model_dir() == tmp_path


class TestMisc:
    def test_fps_meter(self):
        m = FpsMeter(window=5)
        for i in range(5):
            m.tick(i / 30)
        assert m.fps == pytest.approx(30.0)
        with pytest.raises(ValueError):
            FpsMeter(1)

    def test_stage_timer(self):
        t = StageTimer()
        t.start()
        t.lap("a")
        assert t.ms["a"] >= 0

    def test_dry_run_backend(self):
        b = DryRunBackend((800, 600))
        assert b.screen_size() == (800, 600)
        b.move_to(1, 2)
        b.mouse_down()
        b.mouse_up()
        b.click()
        b.scroll(1)
        b.press("a")

    def test_cli_list_actions_and_print_config(self, capsys):
        assert main(["--list-actions"]) == 0
        assert "play_pause" in capsys.readouterr().out
        assert main(["--print-config", "--sensitivity", "2", "--backend", "mediapipe"]) == 0
        out = capsys.readouterr().out
        assert "'sensitivity': 2.0" in out and "'backend': 'mediapipe'" in out

    def test_cli_bad_config(self, tmp_path, capsys):
        f = tmp_path / "c.toml"
        f.write_text("[cursor]\nsensitivity = -1\n")
        assert main(["--config", str(f), "--print-config"]) == 2
        assert "sensitivity" in capsys.readouterr().err
