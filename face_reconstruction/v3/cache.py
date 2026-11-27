"""On-disk cache layout shared by every v3 step.

<cache>/
  index.json            ids aligned to the manifest rows + manifest hash
  landmarks.npy         (N,5,2) float32, normalised to [0,1] by original image width/height
  detect_ok.npy         (N,) bool, face found by the shared detector
  crops112.npy          (N,112,112,3) uint8 RGB, aligned crops (ArcFace template)
  images_<S>.npy        (N,S,S,3) uint8 RGB, the exact training targets at size S
  codes/<name>.npy      (N,D) float32 ; codes/<name>.ok.npy (N,) bool
  appearance.npy        (N,F) float32 ; appearance.columns.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common import file_hash, read_manifest, write_json


class Cache:
    def __init__(self, path, manifest=None, create=False):
        self.path = Path(path)
        self.manifest = Path(manifest) if manifest else None
        if create:
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / "codes").mkdir(exist_ok=True)

    # ---- index -------------------------------------------------------------
    def write_index(self, rows):
        write_json(self.path / "index.json", {"ids": [r["id"] for r in rows], "n": len(rows),
                   "manifest_sha256": file_hash(self.manifest)})

    def index(self):
        info = json.loads((self.path / "index.json").read_text())
        if self.manifest is not None and info["manifest_sha256"] != file_hash(self.manifest):
            raise ValueError(f"Cache {self.path} was built from a different manifest")
        return info

    def rows(self):
        return read_manifest(self.manifest)

    # ---- arrays ------------------------------------------------------------
    def file(self, name):
        return self.path / name

    def has(self, name):
        return (self.path / name).exists()

    def open(self, name, mode="r"):
        return np.load(self.path / name, mmap_mode=mode)

    def create(self, name, dtype, shape):
        return np.lib.format.open_memmap(self.path / name, mode="w+", dtype=dtype, shape=shape)

    def code_names(self):
        return sorted(p.stem for p in (self.path / "codes").glob("*.npy") if not p.stem.endswith(".ok"))
