"""Evaluate a finished run (best EMA checkpoint) or the mean-face / nearest-neighbour baselines on a split."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from ..common import write_json
from .data import CodeTransform, V3Split
from .metrics import evaluate_split
from .models import LearnedEncoder, build_decoder
from .train import make_datasets, pick_scorer


def _log_test_access(root, run, split):
    if split == "test":
        log = root / "reports" / "v3_test_access.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {run}\n")


def load_run(root, run_dir, device):
    ckpt = torch.load(root / run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    g = build_decoder(cfg, ckpt["code_dim"], cfg["image_size"]).to(device)
    g.load_state_dict(ckpt["ema"])
    g.eval()
    enc = None
    if ckpt["enc"] is not None:
        enc = LearnedEncoder(cfg["image_size"], 512).to(device)
        enc.load_state_dict(ckpt["enc"])
        enc.eval()
    transform = CodeTransform.from_state(ckpt["transform"]) if ckpt["transform"] else None
    return cfg, g, enc, transform


def evaluate_run(args):
    root = Path(args.root).resolve()
    if args.split == "test" and not args.sealed_ok:
        raise SystemExit("The test split is sealed. Pass --sealed-ok only for the final evaluation (access is logged).")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cfg, g, enc, transform = load_run(root, args.run, device)
    cfg = {**cfg, "val_limit": args.limit}
    dataset = make_datasets(cfg, root, (args.split,))[args.split] if args.split != "val" else make_datasets(cfg, root, ("val",))["val"]
    if enc:
        dataset.matrix = np.zeros((len(dataset), 1), np.float32)
    dataset.set_transform(None if enc else transform)
    scorer_name, scorer = pick_scorer(cfg, device)
    predict = (lambda code, target: g(enc(target))) if enc else (lambda code, target: g(code))
    _log_test_access(root, args.run, args.split)
    out = root / args.run / f"eval_{args.split}"
    out.mkdir(exist_ok=True)
    metrics = evaluate_split(predict, dataset, device, {}, scorer, gallery_out=out / "gallery.png", with_fid=not args.no_fid)
    metrics.update({"scorer": scorer_name, "split": args.split, "run": args.run, "coverage": dataset.coverage,
                    "arm": cfg.get("arm"), "stage": cfg.get("stage"), "seed": cfg["seed"], "epoch": None})
    write_json(root / args.run / f"metrics_{args.split}.json", metrics)
    print(json.dumps({k: metrics[k] for k in ("images", "l1", "psnr", "ssim", "lpips")}), flush=True)
    return metrics


def baselines(args):
    """Floor: the mean training face, and the training face whose code is nearest (cosine on z-scored code)."""
    from .train import read_config
    root = Path(args.root).resolve()
    cfg = read_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data = make_datasets({**cfg, "train_limit": None}, root, ("train", args.split))
    train_set, target_set = data["train"], data[args.split]
    transform = CodeTransform.fit(train_set.matrix, cfg["pca_dim"], cfg["seed"])
    train_set.set_transform(transform)
    target_set.set_transform(transform)
    images = train_set.images
    mean_image = torch.from_numpy(np.asarray(images[train_set.indices[:20000]], np.float32).mean(0)).permute(2, 0, 1) / 127.5 - 1
    scorer_name, scorer = pick_scorer(cfg, device)
    mean_pred = lambda code, target: mean_image.to(device).expand(len(code), -1, -1, -1)
    train_codes = torch.nn.functional.normalize(train_set.codes, dim=1).to(device)

    def nearest(code, target):
        best = (torch.nn.functional.normalize(code, dim=1) @ train_codes.T).argmax(1).cpu().numpy()
        return torch.from_numpy(np.stack([train_set.image_uint8(int(i)) for i in best])).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)

    out = {}
    for name, fn in (("mean_face", mean_pred), ("nearest_neighbour_in_code", nearest)):
        out[name] = evaluate_split(fn, target_set, device, {}, scorer, with_fid=False)
    out["scorer"] = scorer_name
    path = root / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    print(json.dumps({k: {m: v[m] for m in ("l1", "psnr", "lpips")} for k, v in out.items() if isinstance(v, dict)}, indent=1))
