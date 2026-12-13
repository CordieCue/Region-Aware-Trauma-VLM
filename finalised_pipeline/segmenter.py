"""Sapiens2 region segmenter (fine-tuned 8-class head: background + the 7 regions)."""

import math

import numpy as np
from PIL import Image

from gallery import SIDES
from vocab import REGIONS


CANVAS_H, CANVAS_W = 1024, 768          # Sapiens2's fixed portrait canvas
FACING_MIN = 0.65                       # torso: Torso-Front share >= this -> "front", <= 1 - this -> "back"
AXIS_MIN = 0.05                         # torso: axis shorter than this share of the crop diagonal -> no angle
LR_MIN = 0.3                            # torso: left/right limbs at least this far off the body axis
                                        # (sine of the angle) for lr_facing


class SapiensRegions:
    """crop (PIL) -> {region: [[x, y], ...]} normalized polygons, one per region found (a
    region cut in two keeps its two biggest pieces: [[[x, y], ...], [[x, y], ...]]).

    Sapiens2 runs on a fixed 1024x768 portrait canvas. Casualties lie down, so crops are
    mostly landscape: those are rotated to portrait (+90 and -90 are both tried, the more
    confident wins), letterboxed without distortion, and the labels rotated back. A
    rotation is not a mirror, so the casualty's left stays their left."""

    def __init__(self, model_id, device="cuda", rotate="auto", min_conf=0.0,
                 min_region_frac=0.0, min_area_frac=0.001, max_points=28, approx_frac=0.01):
        import torch
        from transformers import AutoImageProcessor, Sapiens2ForSemanticSegmentation
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = Sapiens2ForSemanticSegmentation.from_pretrained(
            model_id, dtype=torch.bfloat16).to(device).eval()
        if self.model.config.num_labels != len(REGIONS) + 1:
            raise SystemExit(f"{model_id}: expected the fine-tuned 8-class region model "
                             f"(got {self.model.config.num_labels} classes)")
        self.rotate = rotate
        self.min_conf, self.min_region_frac = min_conf, min_region_frac
        self.min_area_frac, self.max_points, self.approx_frac = min_area_frac, max_points, approx_frac
        self.mean = tuple(int(255 * m) for m in self.proc.image_mean)

    def _labels(self, img):
        """One (already oriented) image -> (label map at the letterboxed valid size, mean
        foreground confidence, per-pixel top-class probability)."""
        torch = self.torch
        w, h = img.size
        s = min(CANVAS_W / w, CANVAS_H / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), self.mean)
        ox, oy = (CANVAS_W - nw) // 2, (CANVAS_H - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        x = self.proc(images=canvas, return_tensors="pt")["pixel_values"]
        p0 = next(self.model.parameters())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(pixel_values=x.to(p0.device, p0.dtype)).logits.float()
        prob = logits.softmax(1)[0, :, oy:oy + nh, ox:ox + nw]
        conf, lab = prob.max(0)
        fg = lab != 0
        mconf = float(conf[fg].mean()) if fg.any() else 0.0
        return lab.cpu().numpy().astype(np.uint8), mconf, conf.cpu().numpy()

    def _raw_labels(self, img):
        """Class map + confidence map in the ORIGINAL orientation."""
        w, h = img.size
        cands = [0]
        if self.rotate == "auto" and w > 1.15 * h:
            cands = [90, 270]
        best = None
        for k in cands:
            lab, conf, cmap = self._labels(img.rotate(k, expand=True) if k else img)
            if best is None or conf > best[1]:
                best = (lab, conf, k, cmap)
        lab, _, k, cmap = best
        if k:                         # undo the rotation (PIL rotates counter-clockwise)
            lab = np.rot90(lab, k=-(k // 90))
            cmap = np.rot90(cmap, k=-(k // 90))
        return np.ascontiguousarray(lab), np.ascontiguousarray(cmap)

    def _approx(self, c):
        import cv2
        eps = self.approx_frac * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        while len(c) > self.max_points:
            eps *= 1.5
            c = cv2.approxPolyDP(c, eps, True)
        return c.reshape(-1, 2) if len(c) >= 3 else None

    def _poly(self, mask, min_piece=0.0):
        """mask -> its pieces as polygons: the largest, plus the second largest when that has at
        least min_piece px (a limb cut in two by another lying across it: an arm resting on the
        knee splits the leg into thigh and shin). Two separate pieces, nothing drawn between."""
        import cv2
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        cs = sorted(cs, key=cv2.contourArea, reverse=True)[:2]
        if len(cs) == 2 and cv2.contourArea(cs[1]) < max(min_piece, 1.0):
            cs = cs[:1]
        return [p for p in map(self._approx, cs) if p is not None]

    def _centroid(self, lab, names):
        """(x, y) pixel centroid of the named regions in the label map, or None if too small."""
        m = np.isin(lab, [REGIONS.index(n) + 1 for n in names])
        if m.sum() < self.min_area_frac * lab.size:
            return None
        ys, xs = np.nonzero(m)
        return float(xs.mean()), float(ys.mean())

    def torso_orientation(self, lab):
        """Label map -> how the torso lies, or None when too little torso was segmented:
          view_pct   which side of the body the camera sees, -100..+100: 0 = straight on (front
                     or back), + = the body's right side, - = its left side, +-100 = only that
                     side's limbs visible. From the right vs left arm + leg pixel areas (the near
                     side hides the far one), so it follows the model's L/R labels; a limb hidden
                     for another reason (under the body, amputated) also pulls it. None without
                     arms / legs
          facing     front | back | mixed: the Torso-Front share of the torso pixels
                     (front_share) against FACING_MIN
          angle_deg  the torso's axis in the image, head -> feet (0 = feet to the right of the
                     head, 90 = feet below it; as gallery.body_side): head centroid -> torso
                     centroid, else torso -> legs (centroids, not the torso's shape: seen from the
                     head or the feet the torso is wider than long); None without head and legs
          side       angle_deg in 4 bins (gallery.SIDES)
          axis_len   that axis as a share of the crop diagonal; short = foreshortened view
          lr_facing  front | back from where the left and right limbs lie around the axis. The
                     model labels left / right by how the body looks, so this mostly repeats
                     facing; when it differs, the facing or this frame's L/R labels are wrong.
                     None when the limbs do not tell
          center     torso centroid (normalized x, y)"""
        H, W = lab.shape
        tf = lab == REGIONS.index("Torso-Front") + 1
        tb = lab == REGIONS.index("Torso-Back") + 1
        n_f, n_b = int(tf.sum()), int(tb.sum())
        if n_f + n_b < self.min_area_frac * H * W:
            return None
        share = n_f / (n_f + n_b)
        facing = "front" if share >= FACING_MIN else "back" if share <= 1 - FACING_MIN else "mixed"
        ys, xs = np.nonzero(tf | tb)
        cx, cy = float(xs.mean()), float(ys.mean())
        head = self._centroid(lab, ["Head"])
        legs = self._centroid(lab, ["Leg-Left", "Leg-Right"])
        a, b = (head, (cx, cy)) if head else ((cx, cy), legs) if legs else (None, None)
        angle = side = lr = axis_len = None
        if a is not None:
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            axis_len = round(length / math.hypot(W, H), 3)
        if a is not None and length >= AXIS_MIN * math.hypot(W, H):
            ax = (dx / length, dy / length)
            angle = math.degrees(math.atan2(ax[1], ax[0]))
            side = SIDES[int(round(angle / 90.0)) % 4]
            right = self._centroid(lab, ["Arm-Right", "Leg-Right"])
            left = self._centroid(lab, ["Arm-Left", "Leg-Left"])
            if right and left:
                rx, ry = right[0] - left[0], right[1] - left[1]
                n = math.hypot(rx, ry)
                # facing the camera, head up: the casualty's right is on the image's left
                cross = (ax[0] * ry - ax[1] * rx) / n if n else 0.0
                if abs(cross) >= LR_MIN:
                    lr = "front" if cross > 0 else "back"
        n_r = int(np.isin(lab, [REGIONS.index(n) + 1 for n in ("Arm-Right", "Leg-Right")]).sum())
        n_l = int(np.isin(lab, [REGIONS.index(n) + 1 for n in ("Arm-Left", "Leg-Left")]).sum())
        view = (round(100 * (n_r - n_l) / (n_r + n_l))
                if n_r + n_l >= self.min_area_frac * H * W else None)
        return {"view_pct": view, "facing": facing, "front_share": round(share, 3),
                "angle_deg": None if angle is None else round(angle, 1), "side": side,
                "axis_len": axis_len, "lr_facing": lr,
                "center": [round(cx / W, 4), round(cy / H, 4)]}

    def predict(self, img, orientation=False):
        """crop -> {region: polygon}; orientation=True -> (that, torso_orientation or None)."""
        import cv2
        img = img.convert("RGB")
        lab, conf = self._raw_labels(img)
        lab = lab.copy()
        if self.min_conf > 0:
            lab[conf < self.min_conf] = 0
        H, W = lab.shape
        min_px = self.min_area_frac * H * W
        min_piece = max(min_px, self.min_region_frac * H * W)   # a 2nd piece: as big as a region
        out = {}
        for i, name in enumerate(REGIONS, 1):
            m = lab == i
            if m.sum() < min_px:
                continue
            ps = self._poly(m, min_piece)
            if not ps:
                continue
            if self.min_region_frac > 0 and \
                    cv2.contourArea(ps[0].astype(np.float32)) < self.min_region_frac * H * W:
                continue
            ps = [[[float(x) / W, float(y) / H] for x, y in p] for p in ps]
            out[name] = ps[0] if len(ps) == 1 else ps     # region_view.rings() reads both
        return (out, self.torso_orientation(lab)) if orientation else out


def torso_text(t, facing=True):
    """A torso_orientation as one line: the annotated image's (with the front / back facing) or,
    facing=False, the console's."""
    if not t:
        return "torso orientation = n/a | torso not seen"
    v = t.get("view_pct")
    s = "torso orientation = " + ("n/a (no arms / legs)" if v is None else f"{v:+d}%" if v else "0%")
    if facing:
        s += f" | {t['facing'].upper()} ({t['front_share']:.2f} front)"
    s += (f" | {t['side']} {t['angle_deg']:.0f} deg" if t.get("angle_deg") is not None
          else " | axis: no head / legs")
    if facing and t.get("lr_facing") and t["lr_facing"] != t["facing"]:
        s += f" | L/R limbs say {t['lr_facing']}"
    return s


def main():
    """One or more images, folders of them or pre-built galleries -> regions + torso orientation,
    printed as each image is done (a gallery adds one summary line per casualty); --out also
    writes the annotated copies."""
    import argparse
    import glob
    import json
    import os
    import time
    from annotate import draw_annotations
    from config import TraumaConfig
    from gallery import load_gallery
    from verdict import torso_summary
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("images", nargs="+",
                    help="person crops (jpg / png), folders of them, or a pre-built gallery "
                         "(its folder or its gallery_manifest.jsonl)")
    ap.add_argument("--out", default="", help="write <out>/[<casualty>/]<name>_torso.jpg "
                                              "(regions + torso arrow)")
    ap.add_argument("--json", action="store_true", help="one JSON line per image instead of text")
    a = ap.parse_args()
    items = []                                  # (casualty id, "" outside a gallery; image path)
    for p in a.images:
        man = p if p.endswith(".jsonl") else os.path.join(p, "gallery_manifest.jsonl")
        if os.path.isfile(man):
            for vid, g in load_gallery(man).items():
                items += [(vid, e["image"]) for e in
                          sorted(g["entries"], key=lambda e: e.get("frame_index", 0))]
        elif os.path.isdir(p):
            items += [("", f) for f in sorted(f for e in ("jpg", "jpeg", "png")
                                              for f in glob.glob(os.path.join(p, f"*.{e}")))]
        else:
            items.append(("", p))
    c = TraumaConfig()
    t0 = time.perf_counter()
    seg = SapiensRegions(c.sapiens_model, rotate=c.sapiens_rotate, min_conf=c.sapiens_min_conf,
                         min_region_frac=c.sapiens_min_region)
    if not a.json:
        n_cas = len({v for v, _ in items if v})
        print(f"[torso] Sapiens2 loaded in {time.perf_counter() - t0:.1f}s; {len(items)} image(s)"
              + (f", {n_cas} casualties" if n_cas else ""), flush=True)
    frames = []                                 # this casualty's {"torso"} so far
    for i, (vid, p) in enumerate(items):
        if vid and not a.json and (i == 0 or items[i - 1][0] != vid):
            print(f"== {vid}", flush=True)
            frames = []
        if not os.path.isfile(p):
            print(f"{p}  MISSING, skipped", flush=True)
        else:
            t = time.perf_counter()
            img = Image.open(p).convert("RGB")
            polys, torso = seg.predict(img, orientation=True)
            dt = time.perf_counter() - t
            frames.append({"torso": torso})
            if a.json:
                print(json.dumps({**({"casualty": vid} if vid else {}), "image": p, "torso": torso,
                                  "regions": sorted(polys), "s": round(dt, 3)}), flush=True)
            else:
                print(f"{os.path.basename(p)}  {torso_text(torso, facing=False)}  "
                      f"({dt:.2f}s; {len(polys)} regions)",
                      flush=True)
        if a.out and os.path.isfile(p):
            regions = {r: {"polygon": q, "bbox": None, "injury": None} for r, q in polys.items()}
            name = os.path.splitext(os.path.basename(p))[0]
            od = os.path.join(a.out, vid) if vid else a.out
            os.makedirs(od, exist_ok=True)
            draw_annotations(img, regions, torso).save(os.path.join(od, f"{name}_torso.jpg"), quality=90)
        if vid and not a.json and (i + 1 == len(items) or items[i + 1][0] != vid):
            ts = torso_summary(frames)
            print(f"   {vid} torso: {ts['facing'] or 'not seen'}  ("
                  + ", ".join(f"{k} {v}" for k, v in sorted(ts["frames"].items())) + ")", flush=True)


if __name__ == "__main__":
    main()
