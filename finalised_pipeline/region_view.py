"""The region view: the crop with everything outside one region polygon dimmed."""

import numpy as np
from PIL import Image, ImageDraw


DARKEN_FACTOR = 0.15


def rings(poly):
    """A region's polygon -> its pieces, each [[x, y], ...] with >= 3 points. A polygon is one
    piece [[x, y], ...] or, when the segmenter kept a region's two biggest pieces (an arm
    across the knee cuts the leg into thigh and shin), a list of them [[[x, y], ...], ...]."""
    if not poly:
        return []
    ps = poly if isinstance(poly[0][0], (list, tuple)) else [poly]
    return [p for p in ps if len(p) >= 3]


def darken_outside_polygon(img, poly_norm, factor: float = DARKEN_FACTOR):
    """Copy of `img` with pixels OUTSIDE the normalized polygon (all its pieces) dimmed by `factor`."""
    rgb = img.convert("RGB")
    ps = rings(poly_norm)
    if not ps:
        return rgb
    w, h = rgb.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for p in ps:
        draw.polygon([(float(x) * w, float(y) * h) for x, y in p], fill=255)
    arr = np.asarray(rgb).astype(np.float32)
    m = (np.asarray(mask).astype(np.float32) / 255.0)[:, :, None]   # 1 inside, 0 outside
    out = arr * m + arr * factor * (1.0 - m)
    return Image.fromarray(out.clip(0, 255).astype("uint8"), "RGB")


def poly_area(poly):
    """Shoelace area of a normalized polygon (summed over its pieces) == its share of the crop."""
    a = 0.0
    for p in rings(poly):
        s = 0.0
        for (x1, y1), (x2, y2) in zip(p, p[1:] + p[:1]):
            s += x1 * y2 - x2 * y1
        a += abs(s) / 2.0
    return a
