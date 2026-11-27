from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .common import file_hash, read_manifest, resolve_image, stable_order, write_json, write_manifest

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def inspect_image(path: Path, root: Path, dataset: str) -> dict:
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    with Image.open(path) as source:
        source.load()  # full pixel decode, including WebP
        mode = source.mode
        image = ImageOps.exif_transpose(source).convert("RGB")
        pixels = np.asarray(image)
        small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
        dhash = sum(int(bit) << i for i, bit in enumerate(bits))
        return {"id": hashlib.sha256(f"{dataset}:{relative}".encode()).hexdigest()[:24], "dataset": dataset,
                "path": relative, "sha256": file_hash(path),
                "pixel_sha256": hashlib.sha256(str(image.size).encode() + pixels.tobytes()).hexdigest(),
                "dhash": f"{dhash:016x}", "width": image.width, "height": image.height,
                "original_mode": mode, "preprocessing": "exif-transpose_rgb_resize-v1"}


def identity_labels(path: Path | None) -> dict:
    if path is None:
        return {}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return {r["path"].replace("\\", "/"): r["identity"] for r in csv.DictReader(handle)}
    # CelebA's official filename + numeric identity format.
    return dict(line.split() for line in path.read_text().splitlines() if line.strip())


def split_rows(rows, seed=42, external=False, near_distance=None):
    """Keep identities, decoded duplicates, and optional near-duplicate groups together."""
    if not rows:
        raise ValueError("No valid images found")
    union = UnionFind(len(rows))
    seen = {}
    for i, row in enumerate(rows):
        keys = [("pixels", row["pixel_sha256"]), ("bytes", row["sha256"])]
        if row.get("identity"):
            keys.append(("identity", row["identity"]))
        for key in keys:
            if key in seen:
                union.union(i, seen[key])
            else:
                seen[key] = i
    candidates = []
    # Four exact 16-bit bands find all <=3-bit Hamming neighbors. For larger distances
    # this is a candidate heuristic, not exhaustive. Grouping is deliberately opt-in.
    if near_distance is not None:
        buckets = defaultdict(list)
        for i, row in enumerate(rows):
            h = int(row["dhash"], 16)
            neighbors = set()
            for band in range(4):
                key = (band, (h >> (16 * band)) & 65535)
                neighbors.update(buckets[key])
                buckets[key].append(i)
            for j in sorted(neighbors):
                distance = (h ^ int(rows[j]["dhash"], 16)).bit_count()
                if distance <= near_distance:
                    union.union(i, j)
                    candidates.append({"a": row["id"], "b": rows[j]["id"], "distance": distance})
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[union.find(i)].append(i)
    for indices in groups.values():
        group = min(rows[i].get("identity") or rows[i]["pixel_sha256"] for i in indices)
        fraction = int(stable_order(group, seed)[:16], 16) / 2**64
        split = "external" if external else ("train" if fraction < .8 else "val" if fraction < .9 else "test")
        for i in indices:
            rows[i]["group"] = group
            rows[i]["split"] = split
            rows[i]["split_seed"] = seed
    return rows, candidates


def prepare(args):
    root = Path(args.root).resolve()
    source = (root / args.images).resolve()
    if not source.is_relative_to(root):
        raise ValueError("Put source images inside the project tree for portable manifests")
    labels = identity_labels(Path(args.identity_file) if args.identity_file else None)
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit:
        files = sorted(files, key=lambda p: stable_order(p.relative_to(source).as_posix(), args.seed))[:args.limit]
    errors = []

    def work(path):
        try:
            row = inspect_image(path, root, args.dataset)
            name = path.relative_to(source).as_posix()
            label = labels.get(name, labels.get(path.name))
            if args.identity_parent:
                label = path.parent.relative_to(source).as_posix()
                if label == ".":
                    raise ValueError("Identity-parent mode requires identity subdirectories")
            row["identity"] = f"{args.dataset}:{label}" if label else None
            row["identity_evidence"] = "provided-label" if label else "unknown"
            row["synthetic"] = args.synthetic
            return row, None
        except Exception as exc:
            return None, {"path": str(path), "error": str(exc)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(work, files))
    rows = [r for r, _ in results if r]
    errors = [e for _, e in results if e]
    if labels and any(not r["identity"] for r in rows):
        raise ValueError("Identity annotation supplied but some images have no identity; refusing partial identity split")
    rows, candidates = split_rows(rows, args.seed, args.external, args.near_distance)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Manifest already exists; choose a new output: {output}")
    write_manifest(output, rows)
    report = {"images": len(rows), "decode_errors": errors, "split_counts": dict(Counter(r["split"] for r in rows)),
              "identity_labelled": sum(bool(r["identity"]) for r in rows), "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
              "duplicate_pixel_extra": len(rows) - len({r["pixel_sha256"] for r in rows}),
              "near_duplicate_candidates": candidates, "warning": "Unknown identities imply an image/group split, NOT proven unseen-person evaluation.",
              "manifest_sha256": file_hash(output)}
    write_json(output.with_suffix(".audit.json"), report)
    print({k: v for k, v in report.items() if k not in {"decode_errors", "near_duplicate_candidates"}})


def validate_splits(rows):
    seen = {}
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError(f"Duplicate manifest ID: {row['id']}")
        ids.add(row["id"])
        for field in ("sha256", "pixel_sha256", "group", "identity"):
            value = row.get(field)
            if not value:
                continue
            key = (field, value)
            if key in seen and seen[key] != row["split"]:
                raise ValueError(f"Cross-split leakage in {field}: {value}")
            seen[key] = row["split"]


def mix(args):
    rows = [row for path in args.manifests for row in read_manifest(Path(path))]
    # Never reassign an established holdout merely to make a mixture pass validation.
    validate_splits(rows)
    if args.train_limit:
        train = [r for r in rows if r["split"] == "train"]
        if args.balanced:
            sources = defaultdict(list)
            for row in train:
                sources[row["dataset"]].append(row)
            n, extra = divmod(args.train_limit, len(sources))
            selected = []
            for i, name in enumerate(sorted(sources)):
                candidates = sorted(sources[name], key=lambda r: stable_order(r["id"], args.seed))
                quota = n + (i < extra)
                if len(candidates) < quota:
                    raise ValueError(f"Insufficient {name} training images for balanced quota {quota}")
                selected.extend(candidates[:quota])
        else:
            if len(train) < args.train_limit:
                raise ValueError("Requested more training images than available")
            selected = sorted(train, key=lambda r: stable_order(r["id"], args.seed))[:args.train_limit]
        rows = [r for r in rows if r["split"] != "train"] + selected
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    write_manifest(Path(args.output), sorted(rows, key=lambda r: r["id"]))
    write_json(Path(args.output).with_suffix(".mix.json"), {"sources": args.manifests,
        "split_counts": dict(Counter(r["split"] for r in rows)), "counts": dict(Counter(f"{r['dataset']}:{r['split']}" for r in rows)),
        "warning": "Cross-dataset same-person overlap still needs global identity reconciliation; namespaced labels do not establish it."})
