"""Gallery: scan a video, segment each person crop, keep 2 frames from every ~90 deg side
of the casualty (at most frames_per_video); save / load the gallery manifest."""

from __future__ import annotations

import json
import math
import os

import numpy as np

from config import TraumaConfig
from person_detector import finish_crop, person_box
from region_view import poly_area, rings
from vocab import REGIONS


SIDES = ["head-left", "head-up", "head-right", "head-down"]


def _sharpness(rgb) -> float:
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def _gallery_thumb(crop):
    import cv2
    g = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)


def _sim(a, b):
    import cv2
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def _candidates(vp, yolo, cfg: TraumaConfig):
    """Every Nth frame with a detected person -> [(frame index, seconds, box, crop)]."""
    import cv2
    cap = cv2.VideoCapture(vp)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        cap.release()
        raise RuntimeError(f"{vp}: cannot read the frame count (unreadable or streamed video)")
    stride = max(1, total // 60)
    if cfg.cov_stride > 0:
        stride = cfg.cov_stride
        if cfg.cov_scan_max and total // stride > cfg.cov_scan_max:
            stride = -(-total // cfg.cov_scan_max)
    out, n_scan = [], 0
    for idx in range(0, total, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        n_scan += 1
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bbox = yolo.box(rgb)
        if bbox is None:
            continue
        box = person_box(rgb, bbox)
        crop = finish_crop(rgb, box)
        if crop is None:
            continue
        out.append((idx, idx / fps, box, crop))
    cap.release()
    print(f"  scanned {n_scan} frames (every {stride}th of {total}, ~{total / fps:.0f}s), "
          f"person in {len(out)}")
    return out


def _centroid(polys, names, W, H):
    pts = [(x * W, y * H) for n in names for p in rings(polys.get(n)) for x, y in p]
    if not pts:
        return None
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


def body_side(polys, W, H):
    """-> (index into SIDES, axis angle deg) from the head->feet direction in the crop, or
    (None, None). The camera walks around a lying casualty, so this axis rotates with the
    camera's position: four directions = four sides ~90 deg apart."""
    head = _centroid(polys, ["Head"], W, H)
    legs = _centroid(polys, ["Leg-Left", "Leg-Right"], W, H)
    torso = _centroid(polys, ["Torso-Front", "Torso-Back"], W, H)
    a, b = (head, legs) if head and legs else (head, torso) if head and torso \
        else (torso, legs) if torso and legs else (None, None)
    if a is None:
        return None, None
    dx, dy = b[0] - a[0], b[1] - a[1]
    if math.hypot(dx, dy) < 0.05 * math.hypot(W, H):        # too short to trust
        return None, None
    ang = math.degrees(math.atan2(dy, dx))                  # 0 = feet to the right of head
    return int(round(ang / 90.0)) % 4, ang


def select_gallery(info, target, per_side, quota_rel, dedup, dedup_relax):
    """info: {i: {"area": {region: frac}, "side", "t", "sharp", "thumb"}} -> chosen ids
    (time-ordered, <= target) and a stats dict.
      1. round-robin over the sides, up to per_side each; inside a side the frame adding
         the most well-seen regions wins (rare regions weigh more), ties by time gap and
         sharpness
      2. sides with too few frames leave their slots to the rest
      3. still short: the near-duplicate threshold is relaxed step by step"""
    ids = sorted(info, key=lambda i: info[i]["t"])
    rmax = {}
    for i in ids:
        for r, a in info[i]["area"].items():
            rmax[r] = max(rmax.get(r, 0.0), a)
    good = {r: {i for i in ids if info[i]["area"].get(r, 0.0) >= quota_rel * rmax[r]}
            for r in rmax}
    covers = {i: {r for r in rmax if i in good[r]} for i in ids}
    chosen = []
    seen = {r: 0 for r in rmax}

    def dup(i, th):
        return any(_sim(info[i]["thumb"], info[c]["thumb"]) > th for c in chosen)

    def gain(i):
        return sum(1.0 / (len(good[r]) * (1 + seen[r])) for r in covers[i])

    def t_gap(i):
        return min((abs(info[i]["t"] - info[c]["t"]) for c in chosen), default=1e9)

    def take(i):
        chosen.append(i)
        for r in covers[i]:
            seen[r] += 1

    by_side = {s: [i for i in ids if info[i]["side"] == s] for s in range(len(SIDES))}
    per = {s: 0 for s in by_side}
    thr = dedup
    for th in [dedup] + [x for x in dedup_relax if x > dedup]:
        thr = th
        for _ in range(per_side):
            for s in sorted(by_side, key=lambda s: len(by_side[s])):   # scarce sides first
                if len(chosen) >= target or per[s] >= per_side:
                    continue
                cand = [i for i in by_side[s] if i not in chosen and not dup(i, th)]
                if cand:
                    take(max(cand, key=lambda i: (round(gain(i), 3), t_gap(i), info[i]["sharp"])))
                    per[s] += 1
        while len(chosen) < target:
            cand = [i for i in ids if i not in chosen and not dup(i, th)]
            if not cand:
                break
            i = max(cand, key=lambda i: (round(gain(i), 3), t_gap(i), info[i]["sharp"]))
            take(i)
            if info[i]["side"] is not None:
                per[info[i]["side"]] += 1
        if len(chosen) >= target:
            break

    return (sorted(chosen, key=lambda i: info[i]["t"]),
            {"per_side": {SIDES[s]: n for s, n in per.items()},
             "side_cands": {SIDES[s]: len(v) for s, v in by_side.items()},
             "per_region_good": {r: sum(1 for c in chosen if c in good[r])
                                 for r in REGIONS if r in rmax},
             "dedup_used": thr,
             "never_seen": [r for r in REGIONS if r not in rmax]})


def build_gallery(cfg: TraumaConfig, vp, yolo, region_fn, gal_dir,
                  dedup_relax=(0.97, 0.99), shadow_min=0.2):
    """Scan one video, segment every candidate crop, select, save the crops.
    -> manifest entries (one dict per chosen frame)."""
    vid = os.path.splitext(os.path.basename(vp))[0]
    print(f"\n[gallery] {vid}  (Sapiens2 selection, {cfg.gallery_per_side} per side)")
    cands = _candidates(vp, yolo, cfg)
    info, n_shadow, n_empty = {}, 0, 0
    for k, (idx, ts, box, crop) in enumerate(cands):
        polys = region_fn(crop.convert("RGB"))
        polys = {r: p for r, p in polys.items() if rings(p)}
        area = {r: poly_area(p) for r, p in polys.items()}
        if not area:
            n_empty += 1
            continue
        # off-body / shadow gate: the segmented body must fill a real share of the crop
        xs = [x for q in polys.values() for p in rings(q) for x, _ in p]
        ys = [y for q in polys.values() for p in rings(q) for _, y in p]
        if (max(xs) - min(xs)) * (max(ys) - min(ys)) < shadow_min:
            n_shadow += 1
            continue
        side, ang = body_side(polys, *crop.size)
        info[k] = {"area": area, "side": side, "axis_deg": ang, "t": idx,
                   "sharp": _sharpness(np.asarray(crop.convert("RGB"))),
                   "thumb": _gallery_thumb(crop)}
    if not info:
        print("  gallery: no candidate with a segmented body")
        return []
    # blur gate, only if it leaves something
    vals = sorted(v["sharp"] for v in info.values())
    floor = max(cfg.min_sharpness, cfg.blur_rel * vals[len(vals) // 2])
    sharp_ok = {k: v for k, v in info.items() if v["sharp"] >= floor}
    if sharp_ok:
        info = sharp_ok
    target = cfg.frames_per_video or 8
    chosen, st = select_gallery(info, target, cfg.gallery_per_side, cfg.gallery_quota_rel,
                                cfg.gallery_dedup, dedup_relax)
    print(f"  gallery: {len(chosen)}/{target} frames | per side (picked/candidates): "
          + ", ".join(f"{s} {st['per_side'][s]}/{st['side_cands'][s]}" for s in SIDES)
          + " | good frames per region: "
          + ", ".join(f"{r} {n}" for r, n in st["per_region_good"].items())
          + (f" | dedup relaxed to {st['dedup_used']}" if st["dedup_used"] > cfg.gallery_dedup else "")
          + (f" | dropped: {n_shadow} off-body, {n_empty} no-body" if n_shadow or n_empty else "")
          + (f" | never seen: {st['never_seen']}" if st["never_seen"] else ""))
    vdir = os.path.join(gal_dir, vid)
    os.makedirs(vdir, exist_ok=True)
    entries = []
    for k in chosen:
        idx, ts, box, crop = cands[k]
        img_path = os.path.join(vdir, f"{vid}_f{idx:06d}.jpg")
        crop.save(img_path, quality=95)
        s = info[k]["side"]
        entries.append({"video": vp, "video_id": vid, "frame_index": idx,
                        "timestamp_s": round(ts, 2),
                        "person_box_px": [round(v, 1) for v in box],
                        "crop_size": list(crop.size), "image": img_path,
                        "region_area": {r: round(a, 4) for r, a in info[k]["area"].items()},
                        "side": SIDES[s] if s is not None else None,
                        "gallery_select": "sapiens"})
    return entries


def load_gallery(manifest_path):
    """A saved gallery -> {video_id: {"video", "entries"}}. Crops live at
    <gallery_dir>/<video_id>/<basename>; a stale recorded path is re-anchored there."""
    base = os.path.dirname(os.path.abspath(manifest_path))
    galleries = {}
    for line in open(manifest_path):
        e = json.loads(line)
        img = e.get("image", "")
        if not os.path.exists(img):
            cand = os.path.join(base, e["video_id"], os.path.basename(img))
            if os.path.exists(cand):
                e["image"] = cand
        g = galleries.setdefault(e["video_id"], {"video": e.get("video"), "entries": []})
        g["entries"].append(e)
    return galleries


def write_manifest(gal_dir, entries):
    tmp = os.path.join(gal_dir, "gallery_manifest.jsonl.tmp")
    with open(tmp, "w") as mf:
        for e in entries:
            mf.write(json.dumps(e) + "\n")
    os.replace(tmp, os.path.join(gal_dir, "gallery_manifest.jsonl"))
