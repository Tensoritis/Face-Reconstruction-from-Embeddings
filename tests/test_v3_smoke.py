"""Offline smoke tests for the v3 pipeline. Uses tiny random data and fake frozen networks (V3_FAKE_NETS=1).

Run:  V3_FAKE_NETS=1 python -m pytest tests/test_v3_smoke.py -x -q
These prove the code paths run end to end; they say nothing about model quality.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["V3_FAKE_NETS"] = "1"
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_reconstruction.common import write_manifest  # noqa: E402
from face_reconstruction.v3.appearance import COLUMNS, appearance_vector, colour_error  # noqa: E402
from face_reconstruction.v3.cache import Cache  # noqa: E402


def make_project(tmp, n_ident=24, per=10, size=(64, 128)):
    rng = np.random.default_rng(0)
    rows, n = [], n_ident * per
    for i in range(n):
        ident = i // per
        group = f"celeba:{ident}"
        split = "train" if ident < 16 else "val" if ident < 20 else "test"
        rows.append({"id": f"id{i:05d}", "dataset": "celeba", "path": f"img/{i}.jpg", "identity": group, "group": group,
                     "split": split, "sha256": f"s{i}", "pixel_sha256": f"p{i}"})
    manifest = tmp / "data/manifests/fake.jsonl"
    write_manifest(manifest, rows)
    cache = Cache(tmp / "data/cache_v3/fake", manifest, create=True)
    cache.write_index(rows)
    base = rng.uniform(.2, .9, (n_ident, 3))
    lm = np.array([[.32, .38], [.68, .38], [.5, .55], [.37, .72], [.63, .72]], np.float32)
    landmarks = cache.create("landmarks.npy", np.float32, (n, 5, 2))
    for s in size:
        arr = cache.create(f"images_{s}.npy", np.uint8, (n, s, s, 3))
        for i in range(n):
            img = base[i // per] + .05 * rng.standard_normal((s, s, 3))
            arr[i] = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        arr.flush()
    landmarks[:] = lm + .01 * rng.standard_normal((n, 5, 2)).astype(np.float32)
    landmarks.flush()
    np.save(cache.file("detect_ok.npy"), np.ones(n, bool))
    ident_vec = rng.standard_normal((n_ident, 512))
    for name, dim in (("dlib128", 128), ("arcface", 512), ("facenet", 512), ("clip", 512)):
        vec = np.stack([ident_vec[i // per][:dim] + .3 * rng.standard_normal(dim) for i in range(n)]).astype(np.float32)
        np.save(cache.file(f"codes/{name}.npy"), vec)
        ok = np.ones(n, bool)
        ok[3] = False  # one failed row to exercise the common-set filter
        np.save(cache.file(f"codes/{name}.ok.npy"), ok)
    return manifest, cache


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("proj")
    manifest, cache = make_project(tmp)
    cli = [sys.executable, "-m", "face_reconstruction.v3"]
    env = {**os.environ, "V3_FAKE_NETS": "1", "PYTHONPATH": str(ROOT), "V3_THREADS": "2"}
    rel = dict(manifest="data/manifests/fake.jsonl", cache="data/cache_v3/fake")

    def run(*args):
        out = subprocess.run([*cli, *args], cwd=tmp, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
        return out.stdout

    run("appearance", "--root", ".", "--manifest", rel["manifest"], "--cache", rel["cache"], "--image-size", "128")
    return tmp, run, rel


def test_appearance_vector_and_colour_error():
    img = np.full((128, 128, 3), 180, np.uint8)
    lm = np.array([[.32, .38], [.68, .38], [.5, .55], [.37, .72], [.63, .72]], np.float32)
    vec = appearance_vector(img, lm)
    assert vec.shape == (len(COLUMNS),) and np.isfinite(vec).all()
    assert all(v < 1e-6 for v in colour_error(img, img, lm).values())
    shifted = np.clip(img.astype(int) + 40, 0, 255).astype(np.uint8)
    assert colour_error(img, shifted, lm)["skin"] > 5


def test_stage_flow(project):
    tmp, run, rel = project
    run("sweep-stage1", "--root", ".", "--manifest", rel["manifest"], "--cache", rel["cache"], "--out", "configs/v3", "--epochs", "2", "--workers", "0")
    assert len(list((tmp / "configs/v3/stage1").glob("*.yaml"))) == 33
    run("baselines", "--root", ".", "--config", "configs/v3/stage1/s1_E1_s42.yaml", "--output", "runs/v3/baselines.json", "--cpu")
    base = json.loads((tmp / "runs/v3/baselines.json").read_text())
    assert base["mean_face"]["lpips"] >= 0

    for arm in ("E0", "E1", "E6", "E9", "E10"):
        cfg_path = tmp / f"configs/v3/stage1/s1_{arm}_s42.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg.update({"epochs": 2, "batch_size": 16, "workers": 0, "val_limit": 40, "decoder": {"base_channels": 32}, "common": ["dlib128", "arcface"]})
        cfg_path.write_text(yaml.safe_dump(cfg))
        run("train", "--root", ".", "--config", str(cfg_path.relative_to(tmp)), "--cpu")
        assert (tmp / cfg["run_dir"] / "best.pt").exists() and (tmp / cfg["run_dir"] / "train.exit").exists()
        run("evaluate", "--root", ".", "--run", cfg["run_dir"], "--split", "val", "--no-fid", "--cpu")
        m = json.loads((tmp / cfg["run_dir"] / "metrics_val.json").read_text())
        assert {"l1", "psnr", "ssim", "lpips", "identity", "colour_delta_e"} <= set(m)
        assert (tmp / cfg["run_dir"] / "eval_val/gallery.png").exists()
    run("select", "--runs", "runs/v3/stage1", "--baseline", "E0", "--arms", r"E\d+", "--output", "runs/v3/stage1_winner.json")
    assert "winner" in json.loads((tmp / "runs/v3/stage1_winner.json").read_text())


@pytest.mark.parametrize("gan", ["patch", "proj"])
def test_gan_resume_and_sealed_test(project, gan):
    tmp, run, rel = project
    cfg = {"name": f"gan_{gan}", "arm": f"G_{gan}", "stage": 2, "manifest": rel["manifest"], "cache": rel["cache"],
           "run_dir": f"runs/v3/gan_{gan}", "codes": ["arcface"], "appearance": True, "image_size": 128,
           "decoder": {"base_channels": 32, "film": gan == "proj", "attention_at": 32 if gan == "patch" else None},
           "loss": {"l1": 1., "lpips": 1., "identity": .5, "gan": .5, "fm": 1.0, "identity_net": "facenet"},
           "gan": {"kind": gan, "start_frac": .0, "d_channels": 16}, "epochs": 2, "batch_size": 16, "workers": 0, "val_limit": 40}
    path = tmp / f"configs/gan_{gan}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run("train", "--root", ".", "--config", str(path.relative_to(tmp)), "--cpu")
    hist = json.loads((tmp / cfg["run_dir"] / "history.json").read_text())
    assert hist[-1]["gan_active"] and "train_d_loss" in hist[-1]
    # resume after completion: extend epochs; mutable key only
    cfg["epochs"] = 3
    path.write_text(yaml.safe_dump(cfg))
    (tmp / cfg["run_dir"] / "train.exit").unlink()
    run("train", "--root", ".", "--config", str(path.relative_to(tmp)), "--cpu", "--auto-resume")
    assert len(json.loads((tmp / cfg["run_dir"] / "history.json").read_text())) == 3
    refused = subprocess.run([sys.executable, "-m", "face_reconstruction.v3", "evaluate", "--root", ".", "--run", cfg["run_dir"], "--split", "test", "--cpu"],
                             cwd=tmp, env={**os.environ, "V3_FAKE_NETS": "1", "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert refused.returncode != 0 and "sealed" in (refused.stdout + refused.stderr)
    run("evaluate", "--root", ".", "--run", cfg["run_dir"], "--split", "test", "--sealed-ok", "--no-fid", "--cpu")
    assert (tmp / "reports/v3_test_access.log").exists()
