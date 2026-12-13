"""Downloads MediaPipe model bundles once and verifies them with SHA-256."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str


# Versioned URLs (".../float16/1/...") so the files never change under us.
MODELS: dict[str, ModelSpec] = {
    "hand_landmarker": ModelSpec(
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "gesture_recognizer": ModelSpec(
        "gesture_recognizer.task",
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
    ),
}


class ModelError(RuntimeError):
    pass


def default_model_dir() -> Path:
    env = os.environ.get("GESTURE_CONTROLLER_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "gesture-controller" / "models"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(name: str, model_dir: str | Path | None = None) -> Path:
    """Return the local path of a verified model, downloading it if needed."""
    if name not in MODELS:
        raise ModelError(f"unknown model {name!r}")
    spec = MODELS[name]
    directory = Path(model_dir).expanduser() if model_dir else default_model_dir()
    path = directory / spec.filename
    if path.is_file() and sha256_of(path) == spec.sha256:
        return path

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urllib.request.urlopen(spec.url, timeout=60) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256_of(tmp_path)
        if actual != spec.sha256:
            raise ModelError(f"checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}")
        tmp_path.replace(path)
    except OSError as exc:
        raise ModelError(
            f"could not download {spec.filename} from {spec.url} ({exc}). Download it manually and place it at {path}"
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return path
