"""v3 trainer: frozen-code or learned-encoder decoders with L1 / LPIPS / identity / hinge-GAN losses.

Resume-safe (last.pt each epoch), early stopping on validation LPIPS, EMA weights for evaluation,
a `train.exit` marker written when a run ends so a queue can skip or resume it.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import yaml

from ..common import write_json
from .data import CodeTransform, ExtraReal, V3Split
from .losses import (Recognizer, adaptive_weight, available_recognizers, feature_matching, hinge_d, hinge_g,
                     make_lpips)
from .metrics import evaluate_split
from .models import LearnedEncoder, PatchDiscriminator, build_decoder

DEFAULTS = {
    "name": None, "manifest": None, "cache": None, "run_dir": None, "codes": [], "appearance": False, "attributes": False,
    "common": [], "pca_dim": None, "learned_encoder": False, "image_size": 64,
    "decoder": {"base_channels": 256, "residual": True, "film": False, "attention_at": None},
    "loss": {"l1": 1.0, "lpips": 0.0, "lpips_net": "vgg", "identity": 0.0, "identity_net": "facenet", "gan": 0.0, "fm": 0.0},
    "gan": {"kind": "none", "start_frac": .2, "lr_d": 3e-4, "d_channels": 64, "extra_real": None},
    "epochs": 30, "batch_size": 64, "lr": 3e-4, "betas": [.9, .99], "ema": .999, "amp": "bf16", "seed": 42,
    "workers": 4, "patience": 3, "eval_every": 1, "init_from": None, "augment_flip": False, "train_limit": None,
    "val_limit": 4000, "grad_clip": 10.0, "stage": None, "arm": None,
}
MUTABLE = {"epochs", "workers", "run_dir", "name", "patience", "init_from"}


def deep_update(base, new):
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = deep_update(DEFAULTS, raw)
    for key in ("manifest", "cache", "run_dir"):
        if not cfg[key]:
            raise ValueError(f"Missing config field {key}")
    if not cfg["codes"] and not cfg["appearance"] and not cfg["learned_encoder"]:
        raise ValueError("Config has no input: set codes, appearance or learned_encoder")
    if cfg["augment_flip"] and cfg["appearance"]:
        raise ValueError("augment_flip would mirror pose/landmark features inconsistently; disable it with appearance codes")
    if cfg["gan"]["kind"] not in {"none", "patch", "proj"}:
        raise ValueError("gan.kind must be none, patch or proj")
    if cfg["gan"]["kind"] == "proj" and cfg["gan"]["extra_real"]:
        raise ValueError("Extra unlabelled real images only work with the unconditional (patch) discriminator")
    return cfg


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_scorer(cfg, device):
    """An identity network that is neither an input code nor the training identity loss."""
    banned = set(cfg["codes"]) | ({cfg["loss"]["identity_net"]} if cfg["loss"]["identity"] > 0 else set())
    recognizers = available_recognizers(device)
    for name in ("adaface", "facenet"):
        if name in recognizers and name not in banned:
            return name, recognizers[name]
    fallback = next(iter(recognizers.items()), (None, None))
    if fallback[0]:
        print(f"WARNING: every available recogniser overlaps an input/loss network; using {fallback[0]} (identity scores are optimistic)")
    return fallback[0], fallback[1]


def make_datasets(cfg, root, which=("train", "val")):
    kw = dict(root=root, cache_dir=root / cfg["cache"], manifest=root / cfg["manifest"], codes=cfg["codes"],
              appearance=cfg["appearance"], attributes=cfg["attributes"], common=cfg["common"], image_size=cfg["image_size"])
    out = {}
    for split in which:
        limit = cfg["train_limit"] if split == "train" else cfg["val_limit"]
        out[split] = V3Split(split=split, limit=limit, **kw)
    return out


def build_models(cfg, code_dim, device):
    g = build_decoder(cfg, code_dim, cfg["image_size"]).to(device)
    enc = LearnedEncoder(cfg["image_size"], 512).to(device) if cfg["learned_encoder"] else None
    d = None
    if cfg["gan"]["kind"] != "none":
        d = PatchDiscriminator(cfg["image_size"], cfg["gan"]["d_channels"], code_dim if cfg["gan"]["kind"] == "proj" else None).to(device)
    return g, enc, d


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


def load_shape_compatible(module, state):
    own = module.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    module.load_state_dict(ok, strict=False)
    return len(ok), len(own)


def train(args):
    root = Path(args.root).resolve()
    cfg = read_config(args.config)
    run = root / cfg["run_dir"]
    if (run / "train.exit").exists() and not args.force:
        print(f"{run} already finished; skipping")
        return
    if (run / "last.pt").exists() and not (args.resume or args.auto_resume):
        raise FileExistsError(f"{run} exists; use --resume/--auto-resume or a new run_dir")
    resume = args.resume or ((run / "last.pt") if args.auto_resume and (run / "last.pt").exists() else None)
    run.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    torch.set_num_threads(int(os.environ.get("V3_THREADS", 8)))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = cfg["amp"] == "bf16" and device.type == "cuda"
    autocast = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)

    data = make_datasets(cfg, root)
    train_set, val_set = data["train"], data["val"]
    if cfg["learned_encoder"]:
        transform = None
        train_set.matrix = np.zeros((len(train_set), 1), np.float32)
        val_set.matrix = np.zeros((len(val_set), 1), np.float32)
        train_set.set_transform(None)
        val_set.set_transform(None)
        code_dim = 512
    else:
        transform = CodeTransform.fit(train_set.matrix, cfg["pca_dim"], cfg["seed"])
        train_set.set_transform(transform)
        val_set.set_transform(transform)
        code_dim = transform.out_dim
    print(f"train {len(train_set)} val {len(val_set)} code_dim {code_dim} coverage {train_set.coverage}", flush=True)

    g, enc, d = build_models(cfg, code_dim, device)
    ema = copy.deepcopy(g).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    g_params = list(g.parameters()) + (list(enc.parameters()) if enc else [])
    opt_g = torch.optim.Adam(g_params, lr=cfg["lr"], betas=tuple(cfg["betas"]))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg["gan"]["lr_d"], betas=(.5, .99)) if d else None

    L = cfg["loss"]
    lp = make_lpips(L["lpips_net"], device) if L["lpips"] > 0 else None
    ident = Recognizer(L["identity_net"], device) if L["identity"] > 0 else None
    scorer_name, scorer = pick_scorer(cfg, device)
    extra = ExtraReal(root / cfg["gan"]["extra_real"]["cache"], root / cfg["gan"]["extra_real"]["manifest"], cfg["image_size"]) \
        if cfg["gan"]["extra_real"] else None

    start_epoch, best, bad, history, step = 0, float("inf"), 0, [], 0
    if cfg["init_from"] and not resume:
        ckpt = torch.load(root / cfg["init_from"], map_location="cpu", weights_only=False)
        print("warm start G:", load_shape_compatible(g, ckpt["ema"]), flush=True)
        ema.load_state_dict(g.state_dict())
    if resume:
        ckpt = torch.load(Path(resume) if Path(resume).is_absolute() else root / resume, map_location="cpu", weights_only=False)
        if any(cfg[k] != ckpt["config"][k] for k in cfg if k not in MUTABLE):
            raise ValueError("Resume config differs from the checkpoint's scientific settings")
        g.load_state_dict(ckpt["g"])
        ema.load_state_dict(ckpt["ema"])
        opt_g.load_state_dict(ckpt["opt_g"])
        if enc:
            enc.load_state_dict(ckpt["enc"])
        if d:
            d.load_state_dict(ckpt["d"])
            opt_d.load_state_dict(ckpt["opt_d"])
        start_epoch, best, bad, history, step = ckpt["epoch"] + 1, ckpt["best"], ckpt["bad"], ckpt["history"], ckpt["step"]
        transform = CodeTransform.from_state(ckpt["transform"]) if ckpt["transform"] else None
        train_set.set_transform(transform)
        val_set.set_transform(transform)
        print(f"resumed at epoch {start_epoch}", flush=True)

    write_json(run / "config.json", cfg)
    write_json(run / "metadata.json", {"code_dim": code_dim, "train_images": len(train_set), "val_images": len(val_set),
               "coverage": train_set.coverage, "scorer": scorer_name, "params_decoder": sum(p.numel() for p in g.parameters()),
               "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None})

    steps_per_epoch = max(1, len(train_set) // cfg["batch_size"])
    gan_start = int(cfg["gan"]["start_frac"] * cfg["epochs"] * steps_per_epoch)
    rng = np.random.default_rng(cfg["seed"] + 7)
    predict_ema = lambda code, target: ema(enc(target)) if enc else ema(code)

    def run_validation():
        ema.eval()
        if enc:
            enc.eval()
        return evaluate_split(predict_ema, val_set, device, {}, scorer, with_fid=False, batch=cfg["batch_size"])

    for epoch in range(start_epoch, cfg["epochs"]):
        started = time.monotonic()
        generator = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
        loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, generator=generator,
                            num_workers=cfg["workers"], pin_memory=device.type == "cuda", persistent_workers=False)
        g.train()
        if enc:
            enc.train()
        sums = {}
        for code, image, _ in loader:
            code, image = code.to(device, non_blocking=True), image.to(device, non_blocking=True)
            if cfg["augment_flip"]:
                flip = torch.rand(len(image), device=device) < .5
                image = torch.where(flip[:, None, None, None], image.flip(3), image)
            logs = {}
            with autocast():
                if enc:
                    code = enc(image)
                fake = g(code).float()
                rec = L["l1"] * F.l1_loss(fake, image)
                logs["l1"] = float(rec.detach()) / max(L["l1"], 1e-9)
                if lp is not None:
                    pl = lp(fake, image).mean()
                    rec = rec + L["lpips"] * pl
                    logs["lpips"] = float(pl.detach())
                if ident is not None:
                    with torch.no_grad():
                        target_emb = ident(image)
                    il = 1 - (ident(fake) * target_emb).sum(1).mean()
                    rec = rec + L["identity"] * il
                    logs["id_loss"] = float(il.detach())
                total, use_gan = rec, d is not None and step >= gan_start
                if use_gan:
                    cond = code.detach() if cfg["gan"]["kind"] == "proj" else None
                    logits_fake, feats_fake = d(fake, cond, features=True)
                    g_adv = hinge_g(logits_fake.float())
                    weight = adaptive_weight(rec, g_adv, g.last_weight) * L["gan"]
                    total = rec + weight * g_adv
                    logs["g_adv"], logs["gan_w"] = float(g_adv.detach()), float(weight)
                    if L["fm"] > 0:
                        with torch.no_grad():
                            _, feats_real = d(image, cond, features=True)
                        total = total + L["fm"] * feature_matching(feats_real, feats_fake)
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite training loss")
            opt_g.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(g_params, cfg["grad_clip"])
            opt_g.step()
            ema_update(ema, g, cfg["ema"])
            if use_gan:
                with autocast():
                    cond = code.detach() if cfg["gan"]["kind"] == "proj" else None
                    real_in = image
                    if extra is not None:
                        real_in = torch.cat([image, extra.sample(len(image), rng).to(device)])
                    logits_real = d(real_in, cond if extra is None else None)
                    logits_fake = d(fake.detach(), cond)
                    d_loss = hinge_d(logits_real.float(), logits_fake.float())
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
                logs["d_loss"] = float(d_loss.detach())
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.) + v
            step += 1
        entry = {"epoch": epoch, "step": step, "seconds": time.monotonic() - started, "gan_active": bool(d and step >= gan_start),
                 **{f"train_{k}": v / steps_per_epoch for k, v in sums.items()}}
        improved = False
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]:
            metrics = run_validation()
            entry["val"] = {k: metrics[k] for k in ("l1", "psnr", "ssim", "lpips", "sharp_ratio") if k in metrics}
            entry["val_id"] = metrics.get("identity")
            entry["val_colour"] = metrics.get("colour_delta_e")
            improved = metrics["lpips"] < best
            best = min(best, metrics["lpips"])
            bad = 0 if improved else bad + 1
        history.append(entry)
        write_json(run / "history.json", history)
        payload = {"config": cfg, "g": g.state_dict(), "ema": ema.state_dict(), "opt_g": opt_g.state_dict(),
                   "enc": enc.state_dict() if enc else None, "d": d.state_dict() if d else None,
                   "opt_d": opt_d.state_dict() if opt_d else None, "epoch": epoch, "best": best, "bad": bad,
                   "history": history, "step": step, "transform": transform.state() if transform else None,
                   "code_dim": code_dim}
        tmp = run / "last.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, run / "last.pt")
        if improved:
            small = {k: payload[k] for k in ("config", "ema", "transform", "code_dim", "epoch", "history")}
            small["enc"] = payload["enc"]
            torch.save(small, run / "best.tmp")
            os.replace(run / "best.tmp", run / "best.pt")
        print(json.dumps(entry), flush=True)
        if bad >= cfg["patience"]:
            print(f"early stop: no validation LPIPS gain for {bad} rounds", flush=True)
            break
    (run / "train.exit").write_text("0\n")
