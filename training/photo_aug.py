"""Random image-QUALITY augmentation shared by qwen_train.py and train_sapiens_regions.py
(--photo-aug P): exposure, contrast, gamma, mild saturation, blur, motion blur, low
resolution, JPEG, sensor noise and specular glare ("shininess").

Deliberately NO hue shift and only mild saturation: colour is the cue that separates Burn
(charred orange/black) from Open (red), and a hue jitter would teach the model to ignore
it. Geometry is untouched, so gold polygons stay valid. Apply it to the FULL crop before
the dimmed region view is made, so both images Qwen sees carry the same degradation.

  python photo_aug.py --demo img.jpg --out demo.jpg      # 4x3 grid of random draws
"""
from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _motion(img, rng):
    k = rng.choice([5, 7, 9, 11, 15])
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(ker.sum(), 1e-6)
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, ker))


def _lowres(img, rng):
    w, h = img.size
    s = rng.uniform(0.3, 0.7)
    return img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR) \
              .resize((w, h), Image.BICUBIC)


def _jpeg(img, rng):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=rng.randint(15, 60))
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _gamma(img, rng):
    g = rng.uniform(0.6, 1.6)
    lut = [min(255, int(255 * (i / 255.0) ** g + 0.5)) for i in range(256)] * 3
    return img.point(lut)


def _noise(img, rng):
    a = np.asarray(img).astype(np.float32)
    a += np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(3, 10), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _glare(img, rng):
    """1-3 soft white elliptical highlights (wet skin / sun on moulage)."""
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    m = np.zeros((h, w), np.float32)
    for _ in range(rng.randint(1, 3)):
        c = (rng.randint(0, w - 1), rng.randint(0, h - 1))
        ax = (max(2, int(w * rng.uniform(0.03, 0.15))), max(2, int(h * rng.uniform(0.03, 0.15))))
        cv2.ellipse(m, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(2.0, 0.02 * max(h, w)))
    m = (m / max(m.max(), 1e-6)) * rng.uniform(0.3, 0.7)
    a = a * (1 - m[..., None]) + 255.0 * m[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# (probability, op) -- applied in this order, each independently
OPS = [
    (0.5, lambda im, r: ImageEnhance.Brightness(im).enhance(r.uniform(0.55, 1.5))),
    (0.5, lambda im, r: ImageEnhance.Contrast(im).enhance(r.uniform(0.5, 1.4))),
    (0.3, _gamma),
    (0.3, lambda im, r: ImageEnhance.Color(im).enhance(r.uniform(0.75, 1.25))),
    (0.15, _glare),
    (0.3, lambda im, r: im.filter(ImageFilter.GaussianBlur(r.uniform(0.5, 2.5)))),
    (0.15, _motion),
    (0.25, _lowres),
    (0.15, _noise),
    (0.25, _jpeg),
]


def augment(img: Image.Image, p: float, rng=random, max_ops: int = 0) -> Image.Image:
    """With probability p, apply a random subset of OPS; else return img unchanged.
    max_ops > 0 keeps at most that many of the drawn ops (mild mode: 1)."""
    if p <= 0 or rng.random() >= p:
        return img
    img = img.convert("RGB")
    drawn = [op for prob, op in OPS if rng.random() < prob]
    if max_ops > 0 and len(drawn) > max_ops:
        keep = set(rng.sample(range(len(drawn)), max_ops))
        drawn = [op for i, op in enumerate(drawn) if i in keep]
    for op in drawn:
        img = op(img, rng)
    return img


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Image.open(a.demo).convert("RGB")
    src.thumbnail((400, 400))
    w, h = src.size
    grid = Image.new("RGB", (w * 4, h * 3), "white")
    rng = random.Random(0)
    for k in range(12):
        grid.paste(src if k == 0 else augment(src, 1.0, rng), ((k % 4) * w, (k // 4) * h))
    grid.save(a.out)
