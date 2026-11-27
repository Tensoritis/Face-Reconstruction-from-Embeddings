"""Dataset over the v3 cache: concatenated frozen code blocks, optional PCA, target images from uint8 memmaps."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from ..common import read_manifest
from ..manifest import validate_splits
from .cache import Cache

ALL_CODES = ["dlib128", "arcface", "adaface", "facenet", "clip", "dino"]


def load_block(cache, name, attributes=False):
    """Returns (matrix (N,D) float32, ok (N,) bool) for one named code block."""
    if name == "appearance":
        info = json.loads(cache.file("appearance.columns.json").read_text())
        keep = [i for i, c in enumerate(info["columns"]) if attributes or not c.startswith("attr_")]
        return np.asarray(cache.open("appearance.npy"))[:, keep], np.asarray(cache.open("codes/appearance.ok.npy"))
    if not cache.has(f"codes/{name}.ok.npy"):
        raise FileNotFoundError(f"Code '{name}' missing in {cache.path}. Run encode-codes / encode-dlib first.")
    return np.asarray(cache.open(f"codes/{name}.npy")), np.asarray(cache.open(f"codes/{name}.ok.npy"))


class CodeTransform:
    """z-score (and optional PCA) fitted on training codes only; saved inside every checkpoint."""

    def __init__(self, mean=None, std=None, components=None):
        self.mean, self.std, self.components = mean, std, components

    @classmethod
    def fit(cls, x, pca_dim=None, seed=0):
        x = np.asarray(x, np.float64)
        mean = x.mean(0)
        components = None
        if pca_dim:
            sample = x[np.random.default_rng(seed).choice(len(x), min(len(x), 50000), replace=False)] - mean
            _, _, vt = np.linalg.svd(sample, full_matrices=False)
            components = vt[:pca_dim].T.astype(np.float32)
        centred = x - mean
        projected = centred @ components if components is not None else centred
        return cls(mean.astype(np.float32), projected.std(0).clip(1e-6).astype(np.float32), components)

    @property
    def out_dim(self):
        return len(self.std)

    def state(self):
        return {"mean": torch.from_numpy(self.mean), "std": torch.from_numpy(self.std),
                "components": None if self.components is None else torch.from_numpy(self.components)}

    @classmethod
    def from_state(cls, s):
        return cls(s["mean"].numpy(), s["std"].numpy(), None if s["components"] is None else s["components"].numpy())

    def apply_np(self, x):
        x = np.asarray(x, np.float32) - self.mean
        if self.components is not None:
            x = x @ self.components
        return x / self.std


class V3Split(Dataset):
    """One split of a cache. Rows without every required code are dropped (common image set)."""

    def __init__(self, root, cache_dir, manifest, split, codes, appearance=False, attributes=False,
                 common=None, image_size=64, limit=None, flip=False, require=None):
        self.cache = Cache(cache_dir, manifest)
        info = self.cache.index()
        rows = read_manifest(self.cache.manifest)
        validate_splits(rows)
        assert [r["id"] for r in rows][:len(info["ids"])] == info["ids"][:len(rows)], "cache/manifest order mismatch"
        blocks = list(codes) + (["appearance"] if appearance else [])
        needed = set(blocks) | set(common or []) | set(require or [])
        keep = np.array([r["split"] == split for r in rows[:len(info["ids"])]])
        self.coverage = {}
        for name in needed:
            if not (self.cache.has(f"codes/{name}.ok.npy")):
                continue  # optional encoder not available: the common set is computed over those that exist
            _, ok = load_block(self.cache, name, attributes)
            self.coverage[name] = float(ok[keep].mean()) if keep.any() else 0.
            keep &= ok[:len(keep)]
        missing = [b for b in blocks if not self.cache.has(f"codes/{b}.ok.npy")]
        if missing:
            raise FileNotFoundError(f"Required code blocks missing: {missing}")
        if limit:
            where = np.flatnonzero(keep)[:limit]
            keep = np.zeros_like(keep)
            keep[where] = True
        self.indices = np.flatnonzero(keep)
        if not len(self.indices):
            raise ValueError(f"No rows in split '{split}' after the common-set filter")
        self.rows = [rows[i] for i in self.indices]
        self.matrix = (np.concatenate([load_block(self.cache, b, attributes)[0][self.indices] for b in blocks], 1)
                       if blocks else np.zeros((len(self.indices), 1), np.float32))
        self.blocks = blocks
        self.size = image_size
        self.flip = flip
        self.images = self.cache.open(f"images_{image_size}.npy")
        self.landmarks = np.asarray(self.cache.open("landmarks.npy"))[self.indices] if self.cache.has("landmarks.npy") else None
        self.transform = None

    def set_transform(self, transform):
        self.transform = transform
        self.codes = torch.from_numpy(transform.apply_np(self.matrix)) if transform else torch.from_numpy(self.matrix)

    def __len__(self):
        return len(self.indices)

    def image_uint8(self, i):
        return np.asarray(self.images[self.indices[i]])

    def __getitem__(self, i):
        image = torch.from_numpy(self.image_uint8(i).copy()).permute(2, 0, 1).float() / 127.5 - 1
        return self.codes[i], image, i


class ExtraReal(Dataset):
    """Unlabelled real faces (e.g. FFHQ) used only as extra 'real' samples for an unconditional discriminator."""

    def __init__(self, cache_dir, manifest, size, split="train"):
        cache = Cache(cache_dir, manifest)
        rows = read_manifest(cache.manifest)
        self.images = cache.open(f"images_{size}.npy")
        self.indices = np.array([i for i, r in enumerate(rows) if r["split"] == split])

    def __len__(self):
        return len(self.indices)

    def sample(self, n, rng):
        idx = np.sort(rng.choice(self.indices, n, replace=len(self.indices) < n))
        return torch.from_numpy(np.asarray(self.images[idx]).copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
