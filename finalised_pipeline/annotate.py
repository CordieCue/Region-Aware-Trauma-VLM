"""Annotated overlay: region polygons, boxes and Region:Injury labels on the crop, plus the
torso's orientation (facing + a head -> feet arrow)."""

import math

from PIL import ImageDraw, ImageFont

from region_view import rings
from segmenter import torso_text
from vocab import INJURED, NOT_ASSESSABLE


INJURY_COLORS = {
    "Open": (225, 35, 35), "Closed": (240, 165, 20), "Burn": (200, 25, 200),
    "Amputation": (30, 90, 255), "None": (60, 185, 70), NOT_ASSESSABLE: (140, 140, 140),
}
TORSO_COLOR = (0, 210, 255)


def _font(sz):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_torso(d, torso, w, h, f):
    """Head -> feet arrow through the torso centre (kept inside the image) + the torso_text at the
    bottom left (the orientation % on its own line)."""
    if torso.get("angle_deg") is not None:
        a = math.radians(torso["angle_deg"])
        ux, uy = math.cos(a), math.sin(a)
        cx, cy = torso["center"][0] * w, torso["center"][1] * h
        diag = math.hypot(w, h)
        room = min([(w - 4 - cx) / abs(ux) if ux else diag, (cx - 4) / abs(ux) if ux else diag,
                    (h - 4 - cy) / abs(uy) if uy else diag, (cy - 4) / abs(uy) if uy else diag])
        r = max(4.0, min(max(0.6 * (torso.get("axis_len") or 0), 0.08) * diag, room))
        x0, y0 = cx - r * ux, cy - r * uy
        x1, y1 = cx + r * ux, cy + r * uy
        lw = max(2, w // 200)
        d.line([(x0, y0), (x1, y1)], fill=TORSO_COLOR + (255,), width=lw)
        hl = 0.25 * r                                   # arrow head at the feet end
        for s in (1, -1):
            b = a + math.pi + s * math.radians(28)
            d.line([(x1, y1), (x1 + hl * math.cos(b), y1 + hl * math.sin(b))],
                   fill=TORSO_COLOR + (255,), width=lw)
    pad, bottom = 4, h - 6
    for txt in reversed(torso_text(torso).split(" | ", 1)):
        x0, y0, x1, y1 = d.textbbox((0, 0), txt, font=f)
        ty = bottom - (y1 - y0) - pad
        d.rectangle([2, ty - pad, 2 + (x1 - x0) + 2 * pad, bottom], fill=(0, 0, 0, 160))
        d.text((2 + pad - x0, ty - y0), txt, fill=TORSO_COLOR + (255,), font=f)
        bottom = ty - pad - 2


def draw_annotations(crop, regions, torso=None):
    """Region polygons + boxes + "Region:Injury" labels on a copy of the crop; injured
    regions get a translucent fill. With `torso` (SapiensRegions.torso_orientation) also
    the torso's facing and body axis."""
    img = crop.convert("RGB").copy()
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    f = _font(max(12, w // 45))
    for name, rec in regions.items():
        inj = rec.get("injury")
        col = INJURY_COLORS.get(inj, (150, 150, 150))
        for p in rings(rec.get("polygon")):
            pts = [(float(x) * w, float(y) * h) for x, y in p]
            fill = (col + (70,)) if inj in INJURED else None
            d.polygon(pts, outline=col + (255,), fill=fill, width=2)
        bb = rec.get("bbox")
        if bb and len(bb) == 4:
            x1, y1, x2, y2 = bb[0] * w, bb[1] * h, bb[2] * w, bb[3] * h
            d.rectangle([x1, y1, x2, y2], outline=col + (255,), width=2)
            ty = max(0, y1 - (f.size + 2 if hasattr(f, "size") else 14))
            d.text((x1 + 2, ty), name if inj is None else f"{name}:{inj}", fill=col + (255,), font=f)
    if torso:
        _draw_torso(d, torso, w, h, f)
    return img
