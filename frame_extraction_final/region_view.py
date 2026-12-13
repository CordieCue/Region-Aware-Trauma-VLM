"""The region view: the crop with everything outside one region polygon dimmed."""

import numpy as np
from PIL import Image, ImageDraw


DARKEN_FACTOR = 0.15


def darken_outside_polygon(img, poly_norm, factor: float = DARKEN_FACTOR):
    """Copy of `img` with pixels OUTSIDE the normalized polygon dimmed by `factor`."""
    rgb = img.convert("RGB")
    if not poly_norm or len(poly_norm) < 3:
        return rgb
    w, h = rgb.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(float(x) * w, float(y) * h) for x, y in poly_norm], fill=255)
    arr = np.asarray(rgb).astype(np.float32)
    m = (np.asarray(mask).astype(np.float32) / 255.0)[:, :, None]   # 1 inside, 0 outside
    out = arr * m + arr * factor * (1.0 - m)
    return Image.fromarray(out.clip(0, 255).astype("uint8"), "RGB")


def poly_area(poly):
    """Shoelace area of a normalized polygon == its share of the crop."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0
