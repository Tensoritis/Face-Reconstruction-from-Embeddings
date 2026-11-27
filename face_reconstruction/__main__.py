"""Data preparation commands used to build the v3 manifest: python -m face_reconstruction <command>.

Training and evaluation live in `python -m face_reconstruction.v3`.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="CelebA manifest preparation")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--root", default=".")
    prep.add_argument("--images", required=True)
    prep.add_argument("--dataset", required=True)
    prep.add_argument("--output", required=True)
    labels = prep.add_mutually_exclusive_group()
    labels.add_argument("--identity-file")
    labels.add_argument("--identity-parent", action="store_true")
    prep.add_argument("--external", action="store_true")
    prep.add_argument("--synthetic", action="store_true")
    prep.add_argument("--near-distance", type=int, choices=range(0, 9), help="Opt-in conservative near-duplicate grouping; review candidates")
    prep.add_argument("--limit", type=int)
    prep.add_argument("--workers", type=int, default=8)
    prep.add_argument("--seed", type=int, default=42)
    mix = sub.add_parser("mix")
    mix.add_argument("--manifests", nargs="+", required=True)
    mix.add_argument("--output", required=True)
    mix.add_argument("--train-limit", type=int)
    mix.add_argument("--balanced", action="store_true")
    mix.add_argument("--seed", type=int, default=42)
    enc = sub.add_parser("encode")
    enc.add_argument("--root", default=".")
    enc.add_argument("--manifest", required=True)
    enc.add_argument("--output", required=True)
    enc.add_argument("--box", choices=["detect", "whole"], default="detect")
    enc.add_argument("--workers", type=int, default=1)
    filt = sub.add_parser("filter-encodings")
    filt.add_argument("--manifest", required=True)
    filt.add_argument("--embeddings", required=True)
    filt.add_argument("--output-manifest", required=True)
    filt.add_argument("--output-cache", required=True)
    args = parser.parse_args()
    if args.command in {"prepare", "mix"}:
        from .manifest import prepare, mix
        {"prepare": prepare, "mix": mix}[args.command](args)
    else:
        from .encoders import encode, filter_encodings
        {"encode": encode, "filter-encodings": filter_encodings}[args.command](args)


if __name__ == "__main__":
    main()
