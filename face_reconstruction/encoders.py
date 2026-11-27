from __future__ import annotations

from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from .common import file_hash, read_manifest, resolve_image, write_json


def _encode_one(item):
    import face_recognition
    root, row, box = item
    try:
        with Image.open(resolve_image(root, row)) as source:
            image = np.array(ImageOps.exif_transpose(source).convert("RGB"), copy=True)
        if box == "whole":
            h, w = image.shape[:2]
            boxes = [(0, w, h, 0)]
        else:
            boxes = face_recognition.face_locations(image, number_of_times_to_upsample=1, model="hog")
            if len(boxes) != 1:
                raise ValueError(f"Expected one face; detected {len(boxes)}")
        encoded = face_recognition.face_encodings(image, known_face_locations=boxes, num_jitters=1, model="small")
        if len(encoded) != 1 or not np.isfinite(encoded[0]).all():
            raise ValueError("Invalid encoding")
        return encoded[0], None
    except Exception as exc:
        return None, {"id": row["id"], "path": row["path"], "error": str(exc)}


def encode(args):
    import face_recognition
    root = Path(args.root).resolve()
    manifest = Path(args.manifest)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Use a fresh embedding directory: {output}")
    rows = read_manifest(manifest)
    if not rows:
        raise ValueError("Empty manifest")
    output.mkdir(parents=True)
    # Fixed-size mapped cache limits memory and can be inspected after failures.
    vectors = np.lib.format.open_memmap(output / "vectors.npy", mode="w+", dtype=np.float32, shape=(len(rows), 128))
    vectors[:] = np.nan
    ids, failures = [], []
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    items = ((root, row, args.box) for row in rows)
    results = pool.map(_encode_one, items, chunksize=16) if pool else map(_encode_one, items)
    try:
        for i, (encoded, error) in enumerate(tqdm(results, total=len(rows), desc="dlib encodings")):
            if error:
                failures.append(error)
            else:
                vectors[i] = encoded
                ids.append(rows[i]["id"])
    finally:
        if pool:
            pool.shutdown()
    vectors.flush()
    # Keep index IDs aligned to all slots; any extraction failure blocks training.
    write_json(output / "index.json", {"ids": [r["id"] for r in rows], "manifest_sha256": file_hash(manifest),
               "encoder": "dlib-128", "box": args.box, "face_recognition": version("face-recognition"),
               "dlib": version("dlib"), "dimension": 128, "failures": failures, "successful": len(ids),
               "signature": f"dlib-{version('dlib')}_face-recognition-{version('face-recognition')}_128_{args.box}_small_jitter1_rgb"})
    if failures:
        raise SystemExit(f"{len(failures)} encoding failures logged in {output}/index.json; training will refuse nonfinite vectors.")
    print(f"Encoded {len(ids)} images to {output}")


def filter_encodings(args):
    """Explicitly create a new benchmark population; retain full exclusion records."""
    from .common import write_manifest
    manifest, cache = Path(args.manifest), Path(args.embeddings)
    info = __import__("json").loads((cache / "index.json").read_text())
    if info["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Source cache/manifest mismatch")
    output, out_cache = Path(args.output_manifest), Path(args.output_cache)
    if output.exists() or out_cache.exists():
        raise FileExistsError("Choose fresh manifest and cache destinations")
    rows = read_manifest(manifest)
    lookup = {key: i for i, key in enumerate(info["ids"])}
    vectors = np.load(cache / "vectors.npy", mmap_mode="r")
    kept, indices, excluded = [], [], []
    for row in rows:
        index = lookup.get(row["id"])
        if index is None or not np.isfinite(vectors[index]).all():
            excluded.append(row)
        else:
            kept.append(row)
            indices.append(index)
    if not kept:
        raise ValueError("No successful encodings")
    write_manifest(output, kept)
    out_cache.mkdir(parents=True)
    np.save(out_cache / "vectors.npy", np.asarray(vectors[indices], dtype=np.float32))
    write_json(out_cache / "index.json", {**info, "ids": [r["id"] for r in kept], "failures": [],
               "successful": len(kept), "manifest_sha256": file_hash(output), "source_manifest_sha256": file_hash(manifest),
               "exclusion_count": len(excluded)})
    write_json(output.with_suffix(".exclusions.json"), {"excluded": excluded, "encoder_failures": info.get("failures", []),
               "warning": "Scores describe the successfully encoded subset. Report exclusion/detection rates on the original population."})
    print(f"Kept {len(kept)}; explicitly excluded {len(excluded)} (see exclusions report)")
