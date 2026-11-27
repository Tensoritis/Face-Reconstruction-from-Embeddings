"""python -m face_reconstruction.v3 <command>   (run from the project root)

Stage 0 : extract-base, cache-images, encode-dlib, encode-codes, appearance, baselines
Training: train, evaluate
Planning: sweep-stage1, sweep-stage2, sweep-stage3, select
"""
import argparse


def main():
    p = argparse.ArgumentParser(prog="face_reconstruction.v3")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, manifest=True):
        sp.add_argument("--root", default=".")
        if manifest:
            sp.add_argument("--manifest", required=True)
            sp.add_argument("--cache", required=True)
        return sp

    s = common(sub.add_parser("extract-base", help="detect, align, ArcFace code, 5 landmarks"))
    s.add_argument("--workers", type=int, default=8); s.add_argument("--limit", type=int); s.add_argument("--gpu", action="store_true")
    s = common(sub.add_parser("cache-images", help="uint8 memmaps of the training targets"))
    s.add_argument("--sizes", type=int, nargs="+", default=[64, 128]); s.add_argument("--workers", type=int, default=8); s.add_argument("--limit", type=int)
    s = common(sub.add_parser("encode-dlib"))
    s.add_argument("--workers", type=int, default=8); s.add_argument("--limit", type=int)
    s = common(sub.add_parser("encode-codes", help="facenet / adaface / clip / dino"))
    s.add_argument("--names", nargs="+", default=["facenet", "adaface", "clip", "dino"]); s.add_argument("--batch", type=int, default=256)
    s.add_argument("--image-size", type=int, default=128); s.add_argument("--cpu", action="store_true"); s.add_argument("--force", action="store_true")
    s = common(sub.add_parser("appearance"))
    s.add_argument("--image-size", type=int, default=128); s.add_argument("--attr-file", help="CelebA list_attr_celeba.txt (optional)")

    s = common(sub.add_parser("train"), manifest=False)
    s.add_argument("--config", required=True); s.add_argument("--resume"); s.add_argument("--auto-resume", action="store_true")
    s.add_argument("--force", action="store_true"); s.add_argument("--cpu", action="store_true")
    s = common(sub.add_parser("evaluate"), manifest=False)
    s.add_argument("--run", required=True); s.add_argument("--split", choices=["val", "test"], default="val")
    s.add_argument("--sealed-ok", action="store_true"); s.add_argument("--limit", type=int); s.add_argument("--cpu", action="store_true")
    s.add_argument("--no-fid", action="store_true")
    s = common(sub.add_parser("baselines"), manifest=False)
    s.add_argument("--config", required=True); s.add_argument("--split", default="val"); s.add_argument("--output", required=True); s.add_argument("--cpu", action="store_true")

    for name in ("sweep-stage1", "sweep-stage2", "sweep-stage3"):
        s = common(sub.add_parser(name), manifest=False)
        s.add_argument("--manifest", required=True); s.add_argument("--cache", required=True)
        s.add_argument("--out", default="configs/v3"); s.add_argument("--epochs", type=int); s.add_argument("--workers", type=int, default=4)
        s.add_argument("--attributes", action="store_true")
    s1 = sub.choices["sweep-stage1"]; s1.add_argument("--sweep-from", default="E1")
    s2 = sub.choices["sweep-stage2"]; s2.add_argument("--code", help="comma list, e.g. arcface"); s2.add_argument("--appearance", action="store_true")
    s2.add_argument("--from-winner", help="stage-1 winner json from `select`"); s2.add_argument("--arms", help="e.g. L3,L4"); s2.add_argument("--seeds", help="e.g. 43,44")
    s2.add_argument("--gan-kind", choices=["patch", "proj"])
    s3 = sub.choices["sweep-stage3"]; s3.add_argument("--recipe", required=True); s3.add_argument("--ffhq-cache"); s3.add_argument("--ffhq-manifest")
    s3.add_argument("--size", type=int); s3.add_argument("--init-from")
    s3.add_argument("--final-only", action="store_true"); s3.add_argument("--final-mix", default="M0_celeba")
    s = sub.add_parser("select")
    s.add_argument("--runs", required=True); s.add_argument("--split", default="val"); s.add_argument("--baseline", default="E0")
    s.add_argument("--arms", help="regex of arm names to consider"); s.add_argument("--output", required=True)

    a = p.parse_args()
    if a.cmd in {"extract-base", "cache-images", "encode-dlib", "encode-codes", "appearance"}:
        from . import codes
        {"extract-base": codes.extract_base, "cache-images": codes.cache_images, "encode-dlib": codes.encode_dlib,
         "encode-codes": codes.encode_codes, "appearance": codes.build_appearance}[a.cmd](a)
    elif a.cmd == "train":
        from .train import train; train(a)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate_run; evaluate_run(a)
    elif a.cmd == "baselines":
        from .evaluate import baselines; baselines(a)
    elif a.cmd == "select":
        from .sweep import select; select(a)
    else:
        from . import sweep
        {"sweep-stage1": sweep.stage1, "sweep-stage2": sweep.stage2, "sweep-stage3": sweep.stage3}[a.cmd](a)


if __name__ == "__main__":
    main()
