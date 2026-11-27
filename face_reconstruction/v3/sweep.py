"""Generates every experiment config (stages 1-3) and picks winners between stages.

Arm names match the plan: E0..E10 (codes), D<dim> (dimension sweep), L0..L8 (losses/decoders), S* (data mixes).
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import yaml

from ..common import write_json
from .train import DEFAULTS, deep_update

COMMON = ["dlib128", "arcface", "adaface", "facenet", "clip", "dino"]  # common-image-set filter (those that exist)
SEEDS = [42, 43, 44]

STAGE1 = {  # arm -> input spec
    "E0": {"codes": ["dlib128"]},
    "E1": {"codes": ["arcface"]},
    "E2": {"codes": ["adaface"]},
    "E3": {"codes": ["facenet"]},
    "E4": {"codes": ["clip"]},
    "E5": {"codes": ["dino"]},
    "E6": {"codes": ["arcface"], "appearance": True},
    "E7": {"codes": ["arcface", "clip"]},
    "E8": {"codes": ["dlib128"], "appearance": True},
    "E9": {"codes": [], "appearance": True},
    "E10": {"learned_encoder": True},
}
STAGE1_LOSS = {"l1": 1.0, "lpips": 1.0, "lpips_net": "vgg"}


def _base(args, name, arm, stage, seed, run_dir, size):
    return {"name": name, "arm": arm, "stage": stage, "seed": seed, "manifest": args.manifest, "cache": args.cache,
            "run_dir": run_dir, "common": COMMON, "image_size": size, "workers": args.workers, "attributes": args.attributes}


def _write(args, cfg, folder):
    path = Path(args.out) / folder / f"{cfg['name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def stage1(args):
    paths = []
    for arm, spec in STAGE1.items():
        for seed in SEEDS:
            name = f"s1_{arm}_s{seed}"
            cfg = {**_base(args, name, arm, 1, seed, f"runs/v3/stage1/{name}", 64), **spec, "loss": STAGE1_LOSS,
                   "epochs": args.epochs or 12, "batch_size": 128, "lr": 3e-4}
            paths.append(_write(args, cfg, "stage1"))
    winner_spec = args.sweep_from or "E1"
    for dim in (16, 32, 64, 128, 256, 512):  # dimension sweep on a chosen code (default E1) - re-run with --sweep-from after stage 1
        spec = STAGE1[winner_spec]
        name = f"s1_D{dim}_{winner_spec}_s42"
        cfg = {**_base(args, name, f"D{dim}", 1, 42, f"runs/v3/stage1/{name}", 64), **spec, "pca_dim": dim, "loss": STAGE1_LOSS,
               "epochs": args.epochs or 12, "batch_size": 128}
        paths.append(_write(args, cfg, "stage1_dim"))
    print(f"wrote {len(paths)} stage-1 configs under {args.out}")


STAGE2 = {  # arm -> (loss, gan, decoder overrides)
    "L0": ({"l1": 1.0}, {"kind": "none"}, {}),
    "L1": ({"l1": 1.0, "lpips": 1.0}, {"kind": "none"}, {}),
    "L2": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5}, {"kind": "none"}, {}),
    "L3": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5, "gan": 0.5}, {"kind": "patch"}, {}),
    "L4": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5, "gan": 0.5}, {"kind": "proj"}, {}),
    "L5": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5, "gan": 0.5, "fm": 5.0}, {"kind": "proj"}, {}),
    "L6": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5, "gan": 0.5}, {"kind": "proj"}, {"base_channels": 384, "attention_at": 32}),
    "L7": ({"l1": 1.0, "lpips": 1.0, "identity": 0.5, "gan": 0.5}, {"kind": "proj"}, {"film": True}),
}


def stage2(args):
    """Needs the stage-1 winner: --code arcface [--appearance]. L5-L7 build on the best of L3/L4 once known (--gan-kind)."""
    if args.from_winner:
        arm = json.loads(Path(args.from_winner).read_text())["winner"]
        chosen = STAGE1.get(arm, {})
        if chosen.get("learned_encoder"):
            raise SystemExit("Stage-1 winner is the learned-encoder control (E10), which is not a frozen code. Pick the best frozen arm by hand.")
        args.code, args.appearance = ",".join(chosen.get("codes", [])), bool(chosen.get("appearance"))
    spec = {"codes": args.code.split(",") if args.code else [], "appearance": args.appearance, "learned_encoder": False}
    identity_net = "facenet" if "facenet" not in spec["codes"] else "adaface"
    paths = []
    only = set(args.arms.split(",")) if args.arms else set(STAGE2)
    for arm, (loss, gan, decoder) in STAGE2.items():
        if arm not in only:
            continue
        if arm in {"L5", "L6", "L7"} and args.gan_kind:
            gan = {"kind": args.gan_kind}
        seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [42]
        for seed in seeds:
            name = f"s2_{arm}_s{seed}"
            cfg = {**_base(args, name, arm, 2, seed, f"runs/v3/stage2/{name}", 128), **spec,
                   "loss": {**{"lpips_net": "vgg", "identity_net": identity_net}, **loss}, "gan": gan,
                   "decoder": {"base_channels": 256, "residual": True, **decoder},
                   "epochs": args.epochs or 30, "batch_size": 32 if gan["kind"] != "none" else 64, "betas": [.5, .99] if gan["kind"] != "none" else [.9, .99]}
            paths.append(_write(args, cfg, "stage2"))
    print(f"wrote {len(paths)} stage-2 configs")


def stage3(args):
    """Data mixes at equal step budget + the final 3-seed run. --recipe path to the winning stage-2 config."""
    recipe = yaml.safe_load(Path(args.recipe).read_text())
    ffhq = {"cache": args.ffhq_cache, "manifest": args.ffhq_manifest} if args.ffhq_cache else None
    mixes = {"M0_celeba": None, "M1_ffhq_disc": ffhq}
    paths = []
    for mix, extra in mixes.items():
        if mix == "M1_ffhq_disc" and not extra:
            continue
        if args.final_only:
            break
        name = f"s3_{mix}_s42"
        cfg = deep_update(recipe, {"name": name, "arm": mix, "stage": 3, "seed": 42, "run_dir": f"runs/v3/stage3/{name}",
                                   "epochs": args.epochs or 40, "gan": {"extra_real": extra} if extra else {}})
        if extra and cfg["gan"]["kind"] == "proj":
            cfg["gan"]["kind"] = "patch"  # extra unlabelled reals need the unconditional discriminator
        paths.append(_write(args, cfg, "stage3"))
    for seed in SEEDS:
        name = f"s3_final_s{seed}"
        cfg = deep_update(recipe, {"name": name, "arm": "final", "stage": 3, "seed": seed, "run_dir": f"runs/v3/stage3/{name}",
                                   "epochs": args.epochs or 50, "augment_flip": not recipe.get("appearance", False)})
        if args.final_mix == "M1_ffhq_disc" and ffhq:
            cfg["gan"] = {**cfg["gan"], "extra_real": ffhq, "kind": "patch" if cfg["gan"]["kind"] == "proj" else cfg["gan"]["kind"]}
        if args.size and args.size != recipe["image_size"]:
            cfg.update({"image_size": args.size, "init_from": args.init_from, "batch_size": 16})
        paths.append(_write(args, cfg, "stage3"))
    print(f"wrote {len(paths)} stage-3 configs")


def select(args):
    """Apply the decision rules to metrics_<split>.json files: LPIPS wins unless identity retrieval drops by > 1 seed std."""
    import re
    runs = {}
    for path in sorted(Path(args.runs).rglob(f"metrics_{args.split}.json")):
        m = json.loads(path.read_text())
        if args.arms and not re.fullmatch(args.arms, m["arm"] or ""):
            continue
        runs.setdefault(m["arm"], []).append(m)
    if not runs:
        raise SystemExit("no metrics found; run `evaluate` on each finished run first")
    summary = {}
    for arm, items in runs.items():
        lp = [i["lpips"] for i in items]
        top1 = [i.get("identity", {}).get("top1") for i in items if i.get("identity", {}).get("top1") is not None]
        summary[arm] = {"n": len(items), "lpips": statistics.mean(lp), "lpips_std": statistics.pstdev(lp) if len(lp) > 1 else 0.,
                        "top1": statistics.mean(top1) if top1 else None, "top1_std": statistics.pstdev(top1) if len(top1) > 1 else 0.,
                        "psnr": statistics.mean(i["psnr"] for i in items), "ssim": statistics.mean(i["ssim"] for i in items)}
    base = summary.get(args.baseline)
    ranked = sorted(summary, key=lambda a: summary[a]["lpips"])
    advancing = []
    for arm in ranked:
        s = summary[arm]
        if base and arm != args.baseline:
            if s["top1"] is not None and base["top1"] is not None and s["top1"] < base["top1"] - max(base["top1_std"], s["top1_std"]):
                s["rejected"] = "identity retrieval dropped by more than one seed std"
                continue
            if base["lpips"] - s["lpips"] <= max(base["lpips_std"], s["lpips_std"]):
                s["tie_with_baseline"] = True
        advancing.append(arm)
    winner = advancing[0] if advancing else args.baseline
    if base and summary[winner].get("tie_with_baseline"):
        winner = args.baseline  # a tie goes to the simpler/baseline arm
    result = {"winner": winner, "top2": advancing[:2], "baseline": args.baseline, "summary": summary}
    write_json(Path(args.output), result)
    print(json.dumps({"winner": winner, "top2": advancing[:2]}, indent=1))
    for arm in ranked:
        s = summary[arm]
        print(f"{arm:>10}  lpips {s['lpips']:.4f} +- {s['lpips_std']:.4f}  top1 {s['top1']}  n={s['n']}" + ("  REJECTED" if s.get("rejected") else ""))
