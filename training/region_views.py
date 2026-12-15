"""Region geometry + two-view rendering — shared by training and inference.

The self-contained retrain adds two things the old bbox-only model never had:

  1. POLYGON output: the model predicts each region's outline (fixed-N points),
     not just a box. We keep the box too (additive). Polygons come from the gold
     DensePose polygon in the label jsonl at TRAIN time, and from the model's own
     prediction at INFERENCE time — the whole point is dropping DensePose's region
     role so the VLM is self-contained.

  2. TWO-VIEW injury pass: given a region polygon, render a `darkened` crop where
     everything OUTSIDE the polygon (but inside the full person crop) is dimmed,
     while the region stays lit. We feed BOTH the full crop (context) and the
     darkened crop (region-isolated) so no information is lost but attention is
     pulled onto the region. Train uses the gold polygon; inference uses the
     polygon the model just predicted in pass 1.

Coordinates everywhere here are fractions of the crop in [0,1] (same convention as
prompts.py bboxes), so a polygon is [[x,y], ...] with x,y in [0,1].
"""
from __future__ import annotations

from typing import List, Optional, Sequence

# Fixed number of polygon vertices the model emits / is trained on. A fixed count
# keeps the JSON target bounded and learnable (variable-length point lists are much
# harder to autoregress). Gold polygons are arc-length resampled to this many pts.
POLY_N = 12

# How dark the outside-polygon region gets in the darkened view. 0 = pure black
# (full blackout), 1 = unchanged. A small non-zero value retains faint context so
# nothing is fully lost, per the design ("retain both, don't lose useful info").
DARKEN_FACTOR = 0.15


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def resample_polygon(poly: Sequence[Sequence[float]], n: int = POLY_N,
                     decimals: int = 3) -> Optional[List[List[float]]]:
    """Arc-length resample a normalized polygon to EXACTLY n points.

    Uniform spacing along the closed perimeter -> the vertex count is fixed no
    matter the source polygon's density, so every region target has the same shape.
    Returns None if the polygon is empty/degenerate.
    """
    if not poly or len(poly) < 3:
        return None
    pts = [(float(p[0]), float(p[1])) for p in poly]
    # close the loop
    loop = pts + [pts[0]]
    seg = [_dist(loop[i], loop[i + 1]) for i in range(len(loop) - 1)]
    total = sum(seg)
    if total <= 1e-9:
        return None
    # cumulative arc length at each original vertex
    cum = [0.0]
    for s in seg:
        cum.append(cum[-1] + s)
    out = []
    for k in range(n):
        target = total * k / n
        # find the segment containing `target`
        j = 0
        while j < len(seg) and cum[j + 1] < target:
            j += 1
        if j >= len(seg):
            j = len(seg) - 1
        seg_len = seg[j] or 1e-9
        t = (target - cum[j]) / seg_len
        x = loop[j][0] + t * (loop[j + 1][0] - loop[j][0])
        y = loop[j][1] + t * (loop[j + 1][1] - loop[j][1])
        out.append([round(min(1.0, max(0.0, x)), decimals),
                    round(min(1.0, max(0.0, y)), decimals)])
    return out


def darken_outside_polygon(img, poly_norm: Sequence[Sequence[float]],
                           factor: float = DARKEN_FACTOR):
    """Return a copy of `img` (PIL) with pixels OUTSIDE the polygon dimmed by
    `factor` and pixels inside kept. `poly_norm` is [[x,y],...] in [0,1] of the
    image. If the polygon is missing/degenerate the image is returned unchanged
    (so a failed pass-1 polygon still yields a usable, if un-focused, view)."""
    from PIL import Image, ImageDraw
    import numpy as np

    rgb = img.convert("RGB")
    if not poly_norm or len(poly_norm) < 3:
        return rgb
    w, h = rgb.size
    mask = Image.new("L", (w, h), 0)
    px = [(float(x) * w, float(y) * h) for x, y in poly_norm]
    ImageDraw.Draw(mask).polygon(px, fill=255)
    arr = np.asarray(rgb).astype(np.float32)
    m = (np.asarray(mask).astype(np.float32) / 255.0)[:, :, None]   # 1 inside, 0 outside
    out = arr * m + arr * factor * (1.0 - m)
    return Image.fromarray(out.clip(0, 255).astype("uint8"), "RGB")


def region_views(full_img, poly_norm, factor: float = DARKEN_FACTOR):
    """(full_rgb, darkened_rgb) for the two-view injury pass."""
    full = full_img.convert("RGB")
    return full, darken_outside_polygon(full, poly_norm, factor)


def polygon_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]],
                grid: int = 64) -> float:
    """Rasterized IoU of two normalized polygons (for eval). Cheap and adequate
    at grid=64; avoids a shapely dependency on the cloud box."""
    from PIL import Image, ImageDraw
    import numpy as np
    if not a or not b or len(a) < 3 or len(b) < 3:
        return 0.0

    def raster(poly):
        im = Image.new("L", (grid, grid), 0)
        ImageDraw.Draw(im).polygon([(float(x) * grid, float(y) * grid) for x, y in poly],
                                   fill=1)
        return np.asarray(im, dtype=bool)
    ra, rb = raster(a), raster(b)
    inter = (ra & rb).sum()
    union = (ra | rb).sum()
    return float(inter) / float(union) if union else 0.0
