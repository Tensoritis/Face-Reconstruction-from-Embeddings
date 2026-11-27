"""Photo in, reconstruction out, using the released Facembed-1.5m weights.

Steps (matching how the training data was prepared):
  1. find the face and crop it to the CelebA aligned layout (178x218)
  2. dlib 128-D embedding from that crop
  3. 30 appearance / pose / landmark values from the same crop
  4. normalise the 158 numbers with the training statistics and run the decoder

Heavy packages are imported only when needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .v3.appearance import appearance_vector

HF_REPO = "TensoritisOrg/Facembed-1.5m"
WEIGHTS_FILE = "model.safetensors"
IMAGE_SIZE = 128
CROP_W, CROP_H = 178, 218  # CelebA aligned image size

# Average landmark positions (pixels in the 178x218 crop) over the training set, taken from the
# released checkpoint's input statistics. Order: left eye, right eye, nose, left mouth, right mouth
# ("left" means left side of the picture).
TEMPLATE = np.array([[69.64, 111.89], [108.31, 111.97], [88.82, 135.99],
                     [72.26, 152.60], [105.83, 152.64]], np.float64)


class FaceError(RuntimeError):
    """The photo could not be turned into model input."""


def similarity_transform(src, dst):
    """Least-squares rotation + uniform scale + shift mapping src (N,2) onto dst (N,2). Returns 2x3."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    s, d = src - src_mean, dst - dst_mean
    u, singular, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.array([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    rotation = u @ np.diag(sign) @ vt
    scale = (singular * sign).sum() / (s ** 2).sum(1).mean()
    matrix = scale * rotation
    return np.column_stack([matrix, dst_mean - matrix @ src_mean])


def align_to_celeba(rgb, landmarks):
    """Crop a photo (H,W,3 uint8) to the 178x218 layout, repeating edge pixels where the photo ends."""
    import cv2
    landmarks = np.asarray(landmarks, np.float64)
    scale = np.hypot(*similarity_transform(landmarks, TEMPLATE)[:, 0])
    if scale < 0.5:  # shrink large photos first so the warp does not alias
        h, w = rgb.shape[:2]
        size = (max(1, round(w * scale * 2)), max(1, round(h * scale * 2)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        landmarks = landmarks * np.array([size[0] / w, size[1] / h])
    matrix = similarity_transform(landmarks, TEMPLATE)
    return cv2.warpAffine(rgb, matrix, (CROP_W, CROP_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def load_photo(path):
    with Image.open(path) as source:
        return np.array(ImageOps.exif_transpose(source).convert("RGB"), copy=True)


class FaceEncoder:
    """Turns a photo into the 158 raw (un-normalised) input numbers."""

    def __init__(self, gpu=False):
        from insightface.app import FaceAnalysis
        providers = (["CUDAExecutionProvider"] if gpu else []) + ["CPUExecutionProvider"]
        self.detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                                     providers=providers)
        self.detector.prepare(ctx_id=0 if gpu else -1, det_size=(320, 320))

    def landmarks(self, rgb):
        """Five landmarks (pixels) of the largest face."""
        faces = self.detector.get(rgb[:, :, ::-1].copy())
        if not faces:
            raise FaceError("No face found. Try a clearer, front-facing photo with some space around the head.")
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return np.asarray(face.kps, np.float32)

    def __call__(self, rgb, aligned=False):
        """Returns (vector (158,) float32, crop (H,W,3) uint8). aligned=True for img_align_celeba files."""
        import face_recognition
        crop = rgb if aligned else align_to_celeba(rgb, self.landmarks(rgb))
        crop = np.ascontiguousarray(crop)
        height, width = crop.shape[:2]
        landmarks = self.landmarks(crop) / np.array([width, height], np.float32)
        boxes = face_recognition.face_locations(crop, number_of_times_to_upsample=1, model="hog")
        if len(boxes) != 1:
            raise FaceError(f"dlib needs exactly one face in the crop, but found {len(boxes)}.")
        embedding = face_recognition.face_encodings(crop, known_face_locations=boxes, num_jitters=1,
                                                    model="small")[0]
        small = np.asarray(Image.fromarray(crop).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS))
        vector = np.concatenate([embedding, appearance_vector(small, landmarks)]).astype(np.float32)
        return vector, crop


def resolve_weights(weights=None):
    """A local .safetensors file, or download the released one from Hugging Face."""
    if weights:
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Weights file not found: {weights}")
        return str(weights)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, WEIGHTS_FILE)


class Reconstructor:
    """The 1.48M-parameter decoder plus its input normalisation."""

    def __init__(self, weights=None, device=None):
        import torch
        from safetensors.torch import load_file
        from .v3.models import Decoder
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        tensors = load_file(resolve_weights(weights))
        self.mean, self.std = tensors.pop("input.mean").numpy(), tensors.pop("input.std").numpy()
        self.model = Decoder(len(self.mean), IMAGE_SIZE, base_channels=256, residual=True)
        self.model.load_state_dict({k.removeprefix("decoder."): v for k, v in tensors.items()})
        self.model.to(self.device).eval()

    def __call__(self, vector):
        """158 raw numbers -> (128,128,3) uint8 RGB image."""
        vector = np.asarray(vector, np.float32)
        if vector.shape != self.mean.shape or not np.isfinite(vector).all():
            raise ValueError(f"Expected {len(self.mean)} finite numbers, got shape {vector.shape}")
        code = self.torch.from_numpy((vector - self.mean) / self.std)[None].to(self.device)
        with self.torch.inference_mode():
            image = self.model(code)[0]
        return ((image + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
