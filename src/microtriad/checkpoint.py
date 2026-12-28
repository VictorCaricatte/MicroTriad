from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import joblib

from microtriad import __version__
from microtriad.config import Config

T = TypeVar("T")

FOLDER = ".microtriad_checkpoints"


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_files(cfg: Config) -> list[Path]:
    inputs = cfg.inputs
    files = (
        list(inputs.abundance.values())
        if isinstance(inputs.abundance, dict)
        else [inputs.abundance]
    )
    files += [inputs.metadata, inputs.dictionary]
    files += [p for p in (inputs.taxonomy, inputs.tree, inputs.functions) if p is not None]
    return [Path(p) for p in files]


def fingerprint(cfg: Config) -> str:
    settings = cfg.model_dump(mode="json", exclude={"output", "resources", "report"})
    hashes = [_file_hash(p) for p in input_files(cfg) if p.is_file()]
    blob = json.dumps({"v": __version__, "cfg": settings, "inputs": hashes}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class Checkpoints:
    def __init__(self, cfg: Config, *, resume: bool, enabled: bool = True) -> None:
        self.enabled = enabled
        self.resume = resume and enabled
        self.folder = Path(cfg.output) / FOLDER
        self.key = fingerprint(cfg) if enabled else ""
        self.reused: list[str] = []

    def path(self, stage: str) -> Path:
        return self.folder / f"{stage}_{self.key}.joblib"

    def stage(self, name: str, action: Callable[[], T]) -> T:
        if not self.enabled:
            return action()
        path = self.path(name)
        if self.resume and path.is_file():
            self.reused.append(name)
            return joblib.load(path)
        value = action()
        self.folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(value, path, compress=3)
        return value

    def clear(self) -> None:
        if self.folder.is_dir():
            for path in self.folder.glob(f"*_{self.key}.joblib"):
                path.unlink()
