"""Official-source downloads with visible status, validation and resumable partials."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import gdown
import requests

from .common import file_hash, write_json

CELEBA_SOURCE = "https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/celeba.py"
REGISTRY = {
    "celeba": [
        {"file": "img_align_celeba.zip", "id": "0B7EVK8r0v71pZjFTYXZWM3FlRnM", "md5": "00d2c5bc6d35e252742224ab0c1e8fcb"},
        {"file": "identity_CelebA.txt", "id": "1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS", "md5": "32bd1bd63d3c78cd57e08160ec5ed1e2"},
        {"file": "list_eval_partition.txt", "id": "0B7EVK8r0v71pY0NSMzRuSXJEVkk", "md5": "d32c9cbf5e040fd4025c592c306e6668"},
    ],
    "fairface": [
        {"file": "fairface-img-margin025-trainval.zip", "id": "1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86"},
        {"file": "fairface_label_train.csv", "id": "1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH"},
        {"file": "fairface_label_val.csv", "id": "1wOdja-ezstMEp81tX1a-EYkFebev4h7D"},
    ],
    "ffhq": [
        {"file": "ffhq-dataset-v2.json", "id": "16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA", "md5": "425ae20f06a4da1d4dc0f46d40ba5fd6"},
        {"file": "thumbnails128x128.zip", "id": "1Wrr6qZA1Tr6r9edNL2nSxnwopMW1n6pR"},
    ],
    "digiface": [
        {"file": f"subjects_{bounds}_{views}_imgs.zip", "url": f"https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_{bounds}_{views}_imgs.zip"}
        for bounds, views in [("0-1999", 72), ("2000-3999", 72), ("4000-5999", 72), ("6000-7999", 72), ("8000-9999", 72), ("100000-133332", 5), ("133333-166665", 5), ("166666-199998", 5)]
    ],
    "dcface": [
        {"file": "dcface_0.5m_oversample_xid.zip", "id": "1z8pN_UrERxOZ-k86ZHWCFwCB0EYdTw4P"},
    ],
}
SOURCES = {
    "celeba": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
    "fairface": "https://raw.githubusercontent.com/dchen236/FairFace/master/README.md",
    "ffhq": "https://raw.githubusercontent.com/NVlabs/ffhq-dataset/master/README.md",
    "digiface": "https://raw.githubusercontent.com/microsoft/DigiFace1M/main/README.md",
    "dcface": "https://raw.githubusercontent.com/mk-minchul/dcface/master/README.md",
}


def validate(path: Path, spec: dict) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Empty or missing download")
    if spec.get("size") and path.stat().st_size != spec["size"]:
        raise ValueError("Download size mismatch")
    if spec.get("md5") and file_hash(path, "md5") != spec["md5"]:
        raise ValueError("Published MD5 mismatch")
    # Zip central directory is checked here; full CRC checking is done before extraction.
    if spec["file"].endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError("Archive contains no files")
    elif spec["file"].endswith(".json"):
        with path.open(encoding="utf-8") as handle:
            json.load(handle)
    else:
        with path.open("rb") as handle:
            head = handle.read(4096).lower()
        if b"<html" in head or b"<!doctype html" in head:
            raise ValueError("Received HTML rather than dataset content")


def fetch(spec: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / spec["file"]
    if dest.exists():
        validate(dest, spec)
        return dest
    part = dest.with_name(dest.name + ".part")
    if "id" in spec:
        result = gdown.download(id=spec["id"], output=str(part), quiet=False, resume=True)
        if result is None:
            raise RuntimeError("Google Drive did not provide the file; see provider error")
    else:
        # curl handles Range resume and retry; never treat an HTML/error page as success.
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if curl:
            subprocess.run([curl, "--location", "--fail", "--retry", "3", "--retry-delay", "5", "--continue-at", "-", "--output", str(part), spec["url"]], check=True)
        else:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(spec["url"], headers=headers, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with part.open(mode) as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
    validate(part, spec)
    part.replace(dest)
    return dest


def download(args) -> None:
    root = Path(args.root).resolve()
    output = root / "data/raw"
    source_dir = root / "data/sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        response = requests.get(SOURCES[name], timeout=30)
        response.raise_for_status()
        (source_dir / f"{name}_source.txt").write_text(response.text, encoding="utf-8")
    jobs = [(name, spec) for name in args.datasets for spec in REGISTRY[name][:args.parts if name == "digiface" else None]]
    status_path = root / "data/downloads/status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def work(name, spec):
        try:
            path = fetch(spec, output / name)
            return f"{name}/{spec['file']}", {"status": "verified", "bytes": path.stat().st_size, "sha256": file_hash(path), "source": SOURCES[name], "url": spec.get("url", f"https://drive.google.com/uc?id={spec.get('id')}"), "checked_utc": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:
            return f"{name}/{spec['file']}", {"status": "failed", "error": str(exc), "source": SOURCES[name], "checked_utc": datetime.now(timezone.utc).isoformat()}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, name, spec) for name, spec in jobs]
        for future in as_completed(futures):
            key, result = future.result()
            status[key] = result
            write_json(status_path.parent / (key.replace("/", "__") + ".status.json"), {"file": key, **result})
            # Per-file records survive concurrent dataset download processes.
            for record in status_path.parent.glob("*.status.json"):
                item = json.loads(record.read_text())
                status[item.pop("file")] = item
            write_json(status_path, status)
            print(key, result["status"], flush=True)
    if any(status[f"{n}/{s['file']}"]["status"] != "verified" for n, s in jobs):
        raise SystemExit("Some downloads failed; see data/downloads/status.json. Successful files are retained.")


def extract_zip(path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe archive entry: {member.filename}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Archive CRC failed: {bad}")
        archive.extractall(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--datasets", nargs="+", choices=REGISTRY, default=["celeba", "fairface", "ffhq", "digiface"])
    dl.add_argument("--parts", type=int, default=1, choices=range(1, 9), help="DigiFace parts, 1 initially or 8 for all")
    dl.add_argument("--workers", type=int, default=2)
    dl.add_argument("--root", default=".")
    ex = sub.add_parser("extract")
    ex.add_argument("archive", type=Path)
    ex.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "download":
        download(args)
    else:
        extract_zip(args.archive, args.destination)


if __name__ == "__main__":
    main()
