"""Labelled image-folder datasets for evaluation.

Layout: ``<root>/<class_folder>/<image>``. Each dataset maps its folder names to
our gesture names; folders whose gestures are not in the controller's vocabulary
map to ``other``.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    url: str
    sha256: str
    subdir: str  # folder inside the archive that holds the class folders
    classes: dict[str, str]  # folder name -> evaluation label
    description: str
    licence_note: str


DATASETS: dict[str, DatasetSpec] = {
    "rps_sample": DatasetSpec(
        name="rps_sample",
        url="https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip",
        sha256="869156b6e40854d508b016c0da22b7899f08d3cefb115c4de0d12a07b7a3afd6",
        subdir="rps_data_sample",
        classes={"rock": "fist", "paper": "open_palm", "scissors": "victory", "none": "other"},
        description=(
            "Google's MediaPipe Model Maker sample: 500 real photos (125 per class: rock, "
            "paper, scissors, none) of several people, backgrounds and hand angles."
        ),
        licence_note=(
            "Published by Google as tutorial data for MediaPipe Model Maker; no separate "
            "licence is stated with the archive, so it is downloaded at evaluation time and "
            "never committed to this repository."
        ),
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_archive_paths(members: list[str], target: Path) -> None:
    """Refuse archives whose entries would be written outside ``target`` ("zip slip")."""
    base = target.resolve()
    for member in members:
        if not (target / member).resolve().is_relative_to(base):
            raise RuntimeError(f"unsafe path in archive: {member}")


def download_dataset(name: str, root: Path) -> Path:
    """Download and extract a dataset under ``root``; returns the class-folder root."""
    spec = DATASETS[name]
    target = root / name
    data_root = target / spec.subdir
    if data_root.is_dir():
        return data_root
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target, suffix=".zip", delete=False) as tmp:
        archive = Path(tmp.name)
    try:
        with urllib.request.urlopen(spec.url, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        if spec.sha256 and _sha256(archive) != spec.sha256:
            raise RuntimeError(f"checksum mismatch for {spec.url}")
        with zipfile.ZipFile(archive) as zf:
            check_archive_paths(zf.namelist(), target)
            zf.extractall(target)
    finally:
        archive.unlink(missing_ok=True)
    return data_root


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    split: str  # "dev" or "test"


def split_of(relative_path: str) -> str:
    """Deterministic 50/50 split from a hash of the file path (stable across machines)."""
    return "dev" if hashlib.sha1(relative_path.encode()).digest()[0] % 2 == 0 else "test"


def load_samples(data_root: Path, classes: dict[str, str], split: str = "all") -> list[Sample]:
    if split not in ("all", "dev", "test"):
        raise ValueError("split must be all, dev or test")
    samples = []
    for folder, label in sorted(classes.items()):
        directory = data_root / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"missing class folder {directory}")
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            part = split_of(f"{folder}/{path.name}")
            if split in ("all", part):
                samples.append(Sample(path, label, part))
    return samples
