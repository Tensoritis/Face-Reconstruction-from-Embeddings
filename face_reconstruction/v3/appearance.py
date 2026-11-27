"""Explicit appearance side-channel: colours, pose and layout, computed from a training image.

Everything is derived from the 5 shared landmarks (eyes, nose, mouth corners) so no extra model is
needed. Region colours are medians in CIELAB over small boxes placed relative to the eye distance.
The same sampler scores colour error on reconstructions (metrics.py), so train and eval agree.

Honest limits: boxes are axis-aligned and ignore head roll; the iris box is only a few pixels at
128 px; "hair" is the colour just above the forehead, which is background or a hat for bald or
covered heads. CelebAMask-HQ masks would be more exact but cover only 30k images.
"""
from __future__ import annotations

import numpy as np

REGIONS = ("skin", "hair", "iris", "background")


def rgb_to_lab(rgb):
    """rgb: float array (...,3) in [0,1] -> CIELAB (D65)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    m = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    xyz = lin @ m.T / np.array([.95047, 1., 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _box(cx, cy, half, size):
    x0, x1 = int(round((cx - half) * size)), int(round((cx + half) * size))
    y0, y1 = int(round((cy - half) * size)), int(round((cy + half) * size))
    x0, y0 = max(0, min(size - 2, x0)), max(0, min(size - 2, y0))
    return x0, y0, max(x0 + 1, min(size, x1)), max(y0 + 1, min(size, y1))


def region_boxes(lm, size):
    """lm (5,2) normalised [0,1]: left eye, right eye, nose, left mouth, right mouth."""
    le, re, nose, ml, mr = lm
    d = max(float(np.hypot(*(re - le))), 1e-3)
    mid = (le + re) / 2
    skin = [_box(*(.5 * (le + ml) + [0, 0]), .12 * d, size), _box(*(.5 * (re + mr)), .12 * d, size),
            _box(mid[0], mid[1] - .55 * d, .12 * d, size)]
    hair = [_box(mid[0], mid[1] - 1.15 * d, .22 * d, size)]
    iris = [_box(le[0], le[1], .07 * d, size), _box(re[0], re[1], .07 * d, size)]
    bg = [_box(.07, .07, .06, size), _box(.93, .07, .06, size), _box(.07, .93, .06, size), _box(.93, .93, .06, size)]
    return {"skin": skin, "hair": hair, "iris": iris, "background": bg}


def region_colour(lab, boxes, region):
    """Median Lab (3,) and lightness spread over the union of a region's boxes."""
    pixels = np.concatenate([lab[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in boxes[region]])
    if region == "iris":  # darkest half: pupil/iris rather than sclera and skin
        pixels = pixels[pixels[:, 0] <= np.median(pixels[:, 0])]
    return np.median(pixels, 0), float(pixels[:, 0].std())


def pose_layout(lm):
    le, re, nose, ml, mr = lm
    d = max(float(np.hypot(*(re - le))), 1e-3)
    mid, mouth = (le + re) / 2, (ml + mr) / 2
    roll = float(np.arctan2(re[1] - le[1], re[0] - le[0]))
    yaw = float((nose[0] - mid[0]) / d)
    pitch = float((nose[1] - mid[1]) / max(mouth[1] - mid[1], 1e-3))
    return np.array([roll, yaw, pitch], np.float32)


COLUMNS = ([f"{r}_{c}" for r in REGIONS for c in "Lab"] + ["skin_L_std", "hair_L_std", "global_L", "global_a", "global_b"]
           + ["roll", "yaw", "pitch"] + [f"lm{i}_{a}" for i in range(5) for a in "xy"])


def appearance_vector(image_uint8, lm):
    """image (S,S,3) uint8, lm (5,2) normalised -> float32 vector aligned with COLUMNS."""
    size = image_uint8.shape[0]
    lab = rgb_to_lab(image_uint8.astype(np.float64) / 255.)
    boxes = region_boxes(np.asarray(lm, np.float64), size)
    parts, spread = [], {}
    for region in REGIONS:
        colour, std = region_colour(lab, boxes, region)
        parts.append(colour)
        spread[region] = std
    glob = lab.reshape(-1, 3).mean(0)
    return np.concatenate([np.concatenate(parts), [spread["skin"], spread["hair"]], glob, pose_layout(lm),
                           np.asarray(lm, np.float32).reshape(-1)]).astype(np.float32)


def colour_error(image_a, image_b, lm):
    """CIE76 delta E between region colours of two (S,S,3) uint8 images sampled at the same boxes."""
    size = image_a.shape[0]
    boxes = region_boxes(np.asarray(lm, np.float64), size)
    lab_a, lab_b = (rgb_to_lab(i.astype(np.float64) / 255.) for i in (image_a, image_b))
    return {r: float(np.linalg.norm(region_colour(lab_a, boxes, r)[0] - region_colour(lab_b, boxes, r)[0]))
            for r in ("skin", "hair", "iris")}


def parse_celeba_attributes(path):
    """list_attr_celeba.txt -> ({filename: (40,) float32 in {-1,1}}, names)."""
    lines = [l.split() for l in open(path, encoding="utf-8") if l.strip()]
    names = lines[1]
    return {l[0]: np.asarray(l[1:], np.float32) for l in lines[2:]}, names
