"""Stage 0: detect+align once, cache images, extract every encoder's code, appearance vectors.

Commands (see __main__): extract-base, cache-images, encode-codes, encode-dlib, appearance.
Heavy dependencies are imported lazily with clear errors; any encoder can be skipped.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from ..common import resolve_image, write_json
from .appearance import COLUMNS, appearance_vector, parse_celeba_attributes
from .cache import Cache

ENCODERS = {  # name: (dimension, input kind)
    "dlib128": (128, "dlib"), "arcface": (512, "base"), "adaface": (512, "crops"), "facenet": (512, "crops"),
    "clip": (512, "images"), "dino": (384, "images"),
}


def _need(module, hint):
    raise SystemExit(f"Missing dependency '{module}'. {hint}")


def _load_rgb(path):
    with Image.open(path) as source:
        return np.array(ImageOps.exif_transpose(source).convert("RGB"), copy=True)


# ---------------------------------------------------------------- shared detector + ArcFace
def extract_base(args):
    """One detection pass: largest face, 5 landmarks, 112px aligned crop and the ArcFace code."""
    try:
        from insightface.app import FaceAnalysis
        from insightface.utils import face_align
    except ImportError:
        _need("insightface", "pip install insightface onnxruntime-gpu (or onnxruntime)")
    root = Path(args.root).resolve()
    cache = Cache(args.cache, args.manifest, create=True)
    rows = cache.rows()
    if args.limit:
        rows = rows[:args.limit]
    cache.write_index(rows)
    n = len(rows)
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0 if args.gpu else -1, det_size=(320, 320))
    crops = cache.create("crops112.npy", np.uint8, (n, 112, 112, 3))
    lms = cache.create("landmarks.npy", np.float32, (n, 5, 2))
    ok = np.zeros(n, bool)
    arc = cache.create("codes/arcface.npy", np.float32, (n, 512))
    arc[:] = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        images = pool.map(lambda r: _load_rgb(resolve_image(root, r)), rows)
        for i, rgb in enumerate(tqdm(images, total=n, desc="detect+arcface")):
            faces = app.get(rgb[:, :, ::-1].copy())
            if not faces:
                continue
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            h, w = rgb.shape[:2]
            lms[i] = face.kps / np.array([w, h], np.float32)
            crops[i] = face_align.norm_crop(rgb[:, :, ::-1].copy(), face.kps, 112)[:, :, ::-1]
            arc[i] = face.normed_embedding
            ok[i] = True
    for array in (crops, lms, arc):
        array.flush()
    np.save(cache.file("detect_ok.npy"), ok)
    np.save(cache.file("codes/arcface.ok.npy"), ok)
    print(f"detected {int(ok.sum())}/{n} ({ok.mean():.1%})")


# ---------------------------------------------------------------- cached targets
def cache_images(args):
    root = Path(args.root).resolve()
    cache = Cache(args.cache, args.manifest, create=True)
    rows = cache.rows()
    if args.limit:
        rows = rows[:args.limit]
    if not cache.has("index.json"):
        cache.write_index(rows)
    for size in args.sizes:
        out = cache.create(f"images_{size}.npy", np.uint8, (len(rows), size, size, 3))

        def load(row, size=size):  # identical preprocessing to v2's image_tensor
            with Image.open(resolve_image(root, row)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
                return np.asarray(image, np.uint8)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, array in enumerate(tqdm(pool.map(load, rows, chunksize=32), total=len(rows), desc=f"images_{size}")):
                out[i] = array
        out.flush()


# ---------------------------------------------------------------- other encoders
class _Backend:
    kind = "crops"

    def __init__(self, device):
        self.device = device

    def __call__(self, batch_uint8):  # (B,H,W,3) RGB uint8 -> (B,D) float32
        raise NotImplementedError


class FaceNet(_Backend):
    def __init__(self, device):
        super().__init__(device)
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            _need("facenet-pytorch", "pip install facenet-pytorch")
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def __call__(self, batch):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=160, mode="bilinear", align_corners=False)
        with torch.no_grad():
            return torch.nn.functional.normalize(self.net((x - 127.5) / 128.), dim=1).cpu().numpy()


class AdaFace(_Backend):
    """Needs the official repo (env ADAFACE_REPO) and a checkpoint (env ADAFACE_CKPT, e.g. IR-101 WebFace4M)."""

    def __init__(self, device):
        super().__init__(device)
        import sys
        import torch
        repo, ckpt = os.environ.get("ADAFACE_REPO"), os.environ.get("ADAFACE_CKPT")
        if not repo or not ckpt:
            raise RuntimeError("Set ADAFACE_REPO (clone of mk-minchul/AdaFace) and ADAFACE_CKPT (pretrained .ckpt)")
        sys.path.insert(0, repo)
        import net
        arch = os.environ.get("ADAFACE_ARCH", "ir_101")
        model = net.build_model(arch)
        state = torch.load(ckpt, map_location="cpu")["state_dict"]
        model.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("model.")})
        self.net = model.eval().to(device)

    def __call__(self, batch):
        import torch
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.
        x = ((x - .5) / .5).flip(1)  # AdaFace weights expect BGR in [-1,1]
        with torch.no_grad():
            feature, _ = self.net(x)
            return torch.nn.functional.normalize(feature, dim=1).cpu().numpy()


class Clip(_Backend):
    kind = "images"

    def __init__(self, device):
        super().__init__(device)
        try:
            import open_clip
        except ImportError:
            _need("open_clip_torch", "pip install open_clip_torch")
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        self.net = model.eval().to(device)

    def __call__(self, batch):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        mean = torch.tensor([.48145466, .4578275, .40821073], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([.26862954, .26130258, .27577711], device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            return torch.nn.functional.normalize(self.net.encode_image((x - mean) / std).float(), dim=1).cpu().numpy()


class Dino(_Backend):
    kind = "images"

    def __init__(self, device):
        super().__init__(device)
        import torch
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)

    def __call__(self, batch):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            return self.net((x - mean) / std).float().cpu().numpy()


BACKENDS = {"facenet": FaceNet, "adaface": AdaFace, "clip": Clip, "dino": Dino}


def encode_codes(args):
    import torch
    cache = Cache(args.cache, args.manifest)
    cache.index()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    detect_ok = cache.open("detect_ok.npy")
    for name in args.names:
        if name in {"arcface", "dlib128"}:
            raise SystemExit(f"{name} is produced by extract-base / encode-dlib, not encode-codes")
        if cache.has(f"codes/{name}.ok.npy") and not args.force:
            print(f"{name}: exists, skipping (use --force)")
            continue
        try:
            backend = BACKENDS[name](device)
        except (Exception, SystemExit) as exc:  # optional encoders must not abort the whole stage
            print(f"{name}: UNAVAILABLE ({exc})")
            write_json(cache.file(f"codes/{name}.unavailable.json"), {"error": str(exc)})
            continue
        source = cache.open("crops112.npy") if backend.kind == "crops" else cache.open(f"images_{args.image_size}.npy")
        out = cache.create(f"codes/{name}.npy", np.float32, (len(source), ENCODERS[name][0]))
        out[:] = 0
        ok = detect_ok.copy() if backend.kind == "crops" else np.ones(len(source), bool)
        if backend.kind == "images":  # whole-image codes still need a detected face to be comparable
            ok = ok & detect_ok
        for start in tqdm(range(0, len(source), args.batch), desc=name):
            sl = slice(start, start + args.batch)
            out[sl] = backend(np.asarray(source[sl]))
        ok &= np.isfinite(out[:]).all(1)
        out.flush()
        np.save(cache.file(f"codes/{name}.ok.npy"), ok)
        print(f"{name}: coverage {ok.mean():.1%}")


def encode_dlib(args):
    """dlib-128 on the original images, aligned to the same manifest rows. Failures become ok=False."""
    from concurrent.futures import ProcessPoolExecutor
    from ..encoders import _encode_one
    root = Path(args.root).resolve()
    cache = Cache(args.cache, args.manifest, create=True)
    rows = cache.rows()
    if args.limit:
        rows = rows[:args.limit]
    if not cache.has("index.json"):
        cache.write_index(rows)
    out = cache.create("codes/dlib128.npy", np.float32, (len(rows), 128))
    out[:] = 0
    ok = np.zeros(len(rows), bool)
    items = ((root, r, "detect") for r in rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (vec, err) in enumerate(tqdm(pool.map(_encode_one, items, chunksize=16), total=len(rows), desc="dlib128")):
            if err is None:
                out[i], ok[i] = vec, True
    out.flush()
    np.save(cache.file("codes/dlib128.ok.npy"), ok)
    print(f"dlib128: coverage {ok.mean():.1%}")


def build_appearance(args):
    cache = Cache(args.cache, args.manifest)
    cache.index()
    rows = cache.rows()
    images, lms, ok = cache.open(f"images_{args.image_size}.npy"), cache.open("landmarks.npy"), cache.open("detect_ok.npy")
    n = len(images)
    attrs, attr_names = ({}, [])
    if args.attr_file:
        attrs, attr_names = parse_celeba_attributes(args.attr_file)
    columns = list(COLUMNS) + [f"attr_{a}" for a in attr_names]
    out = cache.create("appearance.npy", np.float32, (n, len(columns)))
    out[:] = 0
    for i in tqdm(range(n), desc="appearance"):
        if not ok[i]:
            continue
        vec = appearance_vector(np.asarray(images[i]), np.asarray(lms[i]))
        if attr_names:
            vec = np.concatenate([vec, attrs.get(Path(rows[i]["path"]).name, np.zeros(len(attr_names), np.float32))])
        out[i] = vec
    out.flush()
    write_json(cache.file("appearance.columns.json"), {"columns": columns, "image_size": args.image_size,
                                                          "attributes": bool(attr_names)})
    np.save(cache.file("codes/appearance.ok.npy"), np.asarray(ok))
