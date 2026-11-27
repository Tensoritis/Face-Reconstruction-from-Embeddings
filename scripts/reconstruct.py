#!/usr/bin/env python
"""Rebuild faces from photos.

    python scripts/reconstruct.py me.jpg
    python scripts/reconstruct.py photos/ --out outputs
    python scripts/reconstruct.py outputs/me.npy          # rebuild from the 158 saved numbers only

For each photo this writes <name>_compare.png (crop | reconstruction), <name>_recon.png
and <name>.npy (the 158 numbers). The weights download from Hugging Face on first use.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from face_reconstruction.inference import FaceEncoder, FaceError, Reconstructor, load_photo

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_inputs(paths):
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_TYPES)
        elif path.is_file():
            found.append(path)
        else:
            raise SystemExit(f"Not found: {path}")
    if not found:
        raise SystemExit("No photos found.")
    return found


def side_by_side(crop, reconstruction):
    """Both pictures squashed to the model's square, as in the training targets, then enlarged."""
    original = Image.fromarray(crop).resize((128, 128), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (264, 128), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(Image.fromarray(reconstruction), (136, 0))
    return canvas.resize((792, 384), Image.Resampling.LANCZOS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="photos, folders of photos, or .npy files made by this script")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    parser.add_argument("--weights", help="local .safetensors file (default: download from Hugging Face)")
    parser.add_argument("--aligned", action="store_true", help="inputs are already CelebA img_align_celeba images")
    parser.add_argument("--cpu", action="store_true", help="run on the CPU even if a GPU is available")
    args = parser.parse_args(argv)

    inputs = find_inputs(args.inputs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = Reconstructor(args.weights, device="cpu" if args.cpu else None)
    encoder, failed, used = None, 0, set()
    for path in inputs:
        name, number = path.stem, 2
        while name in used:  # do not overwrite results for me.jpg with me.png
            name, number = f"{path.stem}_{number}", number + 1
        used.add(name)
        try:
            if path.suffix.lower() == ".npy":
                Image.fromarray(model(np.load(path, allow_pickle=False))).save(out / f"{name}_recon.png")
            else:
                encoder = encoder or FaceEncoder(gpu=model.device.type == "cuda")
                vector, crop = encoder(load_photo(path), aligned=args.aligned)
                image = model(vector)
                np.save(out / f"{name}.npy", vector)
                Image.fromarray(image).save(out / f"{name}_recon.png")
                side_by_side(crop, image).save(out / f"{name}_compare.png")
            print(f"ok      {path}")
        except (FaceError, OSError, ValueError) as error:
            failed += 1
            print(f"FAILED  {path}: {error}")
    print(f"Done: {len(inputs) - failed} of {len(inputs)}. Results in {out.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
