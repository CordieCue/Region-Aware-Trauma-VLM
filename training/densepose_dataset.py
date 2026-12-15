"""DensePose region localizer -> drop-in box source for the triage pipeline.

WHY: the VLM's per-region boxes are unreliable (degenerate 12px boxes, one hand
labeled as both arms). DensePose gives clean, unambiguous per-region masks. We
convert each region mask to a TIGHT BBOX ON THE ORIGINAL FRAME (not a black-
background crop -> no new domain shift) and emit them in the SAME schema as
infer_out_pr_trimmed/video_predictions.jsonl, so every existing tool can swap
box source with one path change:

  ensemble_eval.py   PRED = "densepose_predictions.jsonl"
  make_gold_worklist.py  PRED = "densepose_predictions.jsonl"   (better hints)
  build_gold_rows.py via a gold set seeded from those boxes

INPUT (default): the existing extracted frames pred_frames_trimmed/<vid>/<vid>_f<idx6>.jpg
  -> DensePose boxes land on the SAME frames the VLM was scored on, so they are
     directly comparable. Use --videos-dir to instead extract from raw .mp4s.

OUTPUT: densepose_predictions.jsonl, one line per video:
  {"video_id": "casualty8",
   "frames": [{"frame_index": 270,
               "regions_frame_px": {"Leg-Right": [x1,y1,x2,y2], ...},
               "person_box_px": [..]}]}

Run (needs detectron2 + DensePose + GPU; reuses aditya/detectron2_repo):
  CUDA_VISIBLE_DEVICES=1 python densepose_dataset.py --frames-dir pred_frames_trimmed \
      --out densepose_predictions.jsonl

CAVEAT — laterality: DensePose left/right is the person's ANATOMICAL side. The
map below (from densepose2.py) treats casualty_left_* = the casualty's own left =
our *-Left. Spot-check a few known cases (e.g. the amputation casualties) against
the frames/CSV before trusting L/R; flip REGION_LR if it is mirrored.
"""
import os, sys, glob, re, json, argparse
import numpy as np

# Focus-casualty selection: how hard to discount an off-centre detection when
# choosing which person is the subject. 0 = pure biggest-box (old behaviour);
# 1 = a corner box loses its whole area-score, a mid-frame box keeps half. At 1.0
# the centred casualty beats an edge shadow / side bystander unless the latter is
# >~3x its area — the "biggest AND roughly centred" rule.
CENTER_WEIGHT = 1.0

# --- detectron2 / DensePose repo (local checkout under distill_dataset) ---
# Path repointed for the DGX Spark; override with DISTILL_DATASET if it moves.
AD = os.environ.get("DISTILL_DATASET", "../data")
REPO_PATH = os.path.join(AD, "detectron2_repo")
DENSEPOSE_PATH = os.path.join(REPO_PATH, "projects/DensePose")
for p in (REPO_PATH, DENSEPOSE_PATH):
    if p not in sys.path:
        sys.path.insert(0, p)

# 24-part DensePose surface -> our 7 regions (same mapping as densepose2.py)
DENSEPOSE_PART_MAP = {
    "casualty_head": [23, 24],
    "casualty_torso_front": [2],
    "casualty_torso_back": [1],
    "casualty_left_arm": [4, 15, 17, 19, 21],
    "casualty_right_arm": [3, 16, 18, 20, 22],
    "casualty_left_leg": [6, 8, 10, 12, 14],
    "casualty_right_leg": [5, 7, 9, 11, 13],
}
# densepose part-name -> pipeline region name (prompts.REGIONS)
REGION_LR = {
    "casualty_head": "Head",
    "casualty_torso_front": "Torso-Front",
    "casualty_torso_back": "Torso-Back",
    "casualty_left_arm": "Arm-Left",
    "casualty_right_arm": "Arm-Right",
    "casualty_left_leg": "Leg-Left",
    "casualty_right_leg": "Leg-Right",
}

FRAME_RE = re.compile(r"_f(\d+)\.jpg$", re.IGNORECASE)


def load_model(conf):
    import torch
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from densepose import add_densepose_config
    from densepose.vis.extractor import DensePoseResultExtractor
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(os.path.join(DENSEPOSE_PATH,
        "configs/densepose_rcnn_R_50_FPN_s1x.yaml"))
    cfg.MODEL.WEIGHTS = ("https://dl.fbaipublicfiles.com/densepose/"
        "densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DefaultPredictor(cfg), DensePoseResultExtractor()


def region_boxes(predictor, extractor, frame, min_area, min_ratio, pad, conf):
    """Return {region_name: [x1,y1,x2,y2]} + person box, on the FULL frame (px)."""
    import torch, cv2
    with torch.no_grad():
        outputs = predictor(frame)["instances"]
    if len(outputs) == 0:
        return {}, None
    # Pick the FOCUS casualty, not merely the biggest blob. A medic's cast shadow
    # or a bystander casualty off to the side can out-size the subject, and pure
    # argmax(area) then locks onto the wrong instance. Rank each above-confidence
    # person by bbox area DISCOUNTED for how far its centre sits from the frame
    # centre, so the central casualty wins unless an off-centre blob is
    # overwhelmingly larger. dist is normalised 0 (dead centre) .. 1 (a corner);
    # score = area * (1 - CENTER_WEIGHT * dist).
    areas = outputs.pred_boxes.area()
    scores = outputs.scores
    boxes_t = outputs.pred_boxes.tensor
    H, W = frame.shape[:2]
    fcx, fcy = W / 2.0, H / 2.0
    corner = ((W / 2.0) ** 2 + (H / 2.0) ** 2) ** 0.5 or 1.0
    idx, best = None, -1.0
    for i in range(len(outputs)):
        if float(scores[i].item()) < conf:
            continue
        bx1, by1, bx2, by2 = (float(v) for v in boxes_t[i].cpu().numpy())
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        dist = (((cx - fcx) ** 2 + (cy - fcy) ** 2) ** 0.5) / corner
        s = float(areas[i].item()) * (1.0 - CENTER_WEIGHT * dist)
        if s > best:
            best, idx = s, i
    if idx is None:
        return {}, None
    dp_res, _ = extractor(outputs)
    if dp_res is None or len(dp_res) <= idx or dp_res[idx] is None:
        return {}, None

    dp_i = dp_res[idx].labels.cpu().numpy()
    x1, y1, x2, y2 = map(int, outputs.pred_boxes[idx].tensor.cpu().numpy()[0])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return {}, None
    person_area = w * h
    dp_resized = cv2.resize(dp_i, (w, h), interpolation=cv2.INTER_NEAREST)
    full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = dp_resized

    kernel = np.ones((7, 7), np.uint8)
    out = {}
    for part, ids in DENSEPOSE_PART_MAP.items():
        m = np.isin(full_mask, ids).astype(np.uint8)
        thr = max(min_area, person_area * min_ratio)
        if m.sum() <= thr:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)   # sever shadow bleed
        if m.sum() < thr:
            continue
        ys, xs = np.where(m > 0)
        bx1, bx2 = int(xs.min()), int(xs.max())
        by1, by2 = int(ys.min()), int(ys.max())
        pw, ph = int((bx2 - bx1) * pad), int((by2 - by1) * pad)
        box = [max(0, bx1 - pw), max(0, by1 - ph),
               min(frame.shape[1], bx2 + pw), min(frame.shape[0], by2 + ph)]
        out[REGION_LR[part]] = [round(float(v), 1) for v in box]
    return out, [x1, y1, x2, y2]


def region_polygons(predictor, extractor, frame, min_area, min_ratio, conf,
                    max_points=28, approx_frac=0.01):
    """Return {region_name: [[x,y],...]} (EXACT non-rectangular outline, full-frame px)
    + person box. Same DensePose mask as region_boxes, but the mask is contoured into
    an editable polygon instead of collapsed to a bbox. The largest external contour of
    each region mask is simplified with approxPolyDP to <= ~max_points vertices so it is
    light enough to hand-adjust in the review UI, then trained on as the extract shape."""
    import torch, cv2
    with torch.no_grad():
        outputs = predictor(frame)["instances"]
    if len(outputs) == 0:
        return {}, None
    areas = outputs.pred_boxes.area()
    scores = outputs.scores
    boxes_t = outputs.pred_boxes.tensor
    H, W = frame.shape[:2]
    fcx, fcy = W / 2.0, H / 2.0
    corner = ((W / 2.0) ** 2 + (H / 2.0) ** 2) ** 0.5 or 1.0
    idx, best = None, -1.0
    for i in range(len(outputs)):
        if float(scores[i].item()) < conf:
            continue
        bx1, by1, bx2, by2 = (float(v) for v in boxes_t[i].cpu().numpy())
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        dist = (((cx - fcx) ** 2 + (cy - fcy) ** 2) ** 0.5) / corner
        s = float(areas[i].item()) * (1.0 - CENTER_WEIGHT * dist)
        if s > best:
            best, idx = s, i
    if idx is None:
        return {}, None
    dp_res, _ = extractor(outputs)
    if dp_res is None or len(dp_res) <= idx or dp_res[idx] is None:
        return {}, None

    dp_i = dp_res[idx].labels.cpu().numpy()
    x1, y1, x2, y2 = map(int, outputs.pred_boxes[idx].tensor.cpu().numpy()[0])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return {}, None
    person_area = w * h
    dp_resized = cv2.resize(dp_i, (w, h), interpolation=cv2.INTER_NEAREST)
    full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = dp_resized

    kernel = np.ones((7, 7), np.uint8)
    out = {}
    for part, ids in DENSEPOSE_PART_MAP.items():
        m = np.isin(full_mask, ids).astype(np.uint8)
        thr = max(min_area, person_area * min_ratio)
        if m.sum() <= thr:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)   # sever shadow bleed
        if m.sum() < thr:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)              # the region's main blob
        eps = approx_frac * cv2.arcLength(cnt, True)
        poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        # cap vertex count so the polygon stays hand-editable
        while len(poly) > max_points:
            eps *= 1.3
            poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        out[REGION_LR[part]] = [[round(float(px), 1), round(float(py), 1)] for px, py in poly]
    return out, [x1, y1, x2, y2]


def person_mask(predictor, extractor, frame, conf=0.75):
    """Full-frame boolean silhouette of the chosen person (union of all DensePose parts).
    Same person-selection as region_polygons. Used as the gate mask for the fine-tuned
    region segmenter (drop region dets that fall off the body)."""
    import torch, cv2
    with torch.no_grad():
        outputs = predictor(frame)["instances"]
    if len(outputs) == 0:
        return None
    areas = outputs.pred_boxes.area()
    scores = outputs.scores
    boxes_t = outputs.pred_boxes.tensor
    H, W = frame.shape[:2]
    fcx, fcy = W / 2.0, H / 2.0
    corner = ((W / 2.0) ** 2 + (H / 2.0) ** 2) ** 0.5 or 1.0
    idx, best = None, -1.0
    for i in range(len(outputs)):
        if float(scores[i].item()) < conf:
            continue
        bx1, by1, bx2, by2 = (float(v) for v in boxes_t[i].cpu().numpy())
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        dist = (((cx - fcx) ** 2 + (cy - fcy) ** 2) ** 0.5) / corner
        s = float(areas[i].item()) * (1.0 - CENTER_WEIGHT * dist)
        if s > best:
            best, idx = s, i
    if idx is None:
        return None
    dp_res, _ = extractor(outputs)
    if dp_res is None or len(dp_res) <= idx or dp_res[idx] is None:
        return None
    dp_i = dp_res[idx].labels.cpu().numpy()
    x1, y1, x2, y2 = map(int, outputs.pred_boxes[idx].tensor.cpu().numpy()[0])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    dp_resized = cv2.resize(dp_i, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((H, W), dtype=bool)
    mask[y1:y2, x1:x2] = dp_resized > 0
    # dilate a touch so a slightly-inflated region poly at the body edge isn't over-clipped
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return mask


def iter_frames_from_dir(frames_dir):
    """Yield (video_id, [(frame_index, path), ...]) for each <vid>/ subdir."""
    for vid in sorted(os.listdir(frames_dir)):
        vdir = os.path.join(frames_dir, vid)
        if not os.path.isdir(vdir):
            continue
        items = []
        for fp in sorted(glob.glob(os.path.join(vdir, "*.jpg"))):
            mo = FRAME_RE.search(os.path.basename(fp))
            items.append((int(mo.group(1)) if mo else len(items), fp))
        if items:
            yield vid, items


DIGITS_RE = re.compile(r"(\d+)")


def iter_frames_flat(frames_dir):
    """FLAT dir of <session>__<image_id>.jpg (e.g. export/frames). Group by the
    session prefix (before '__'); frame_index = digits of the image_id suffix.
    video_id = session_id so boxes match export rows by session + image_id."""
    groups = {}
    for fp in sorted(glob.glob(os.path.join(frames_dir, "*.jpg"))):
        base = os.path.basename(fp)[:-4]
        sess, _, img_id = base.partition("__")
        mo = DIGITS_RE.search(img_id or base)
        idx = int(mo.group(1)) if mo else 0
        groups.setdefault(sess, []).append((idx, fp))
    for sess in sorted(groups):
        yield sess, sorted(groups[sess])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="pred_frames_trimmed",
                    help="dir of <video_id>/<video_id>_f<idx>.jpg (default: the "
                         "same frames the VLM was scored on).")
    ap.add_argument("--flat", action="store_true",
                    help="frames-dir is a FLAT dir of <session>__<imgid>.jpg "
                         "(e.g. export/frames); group by session prefix.")
    ap.add_argument("--out", default="densepose_predictions.jsonl")
    ap.add_argument("--conf", type=float, default=0.75, help="person confidence floor")
    ap.add_argument("--min-area", type=int, default=800, help="min region px area")
    ap.add_argument("--min-ratio", type=float, default=0.025,
                    help="min region area as fraction of person box")
    ap.add_argument("--pad", type=float, default=0.10,
                    help="bbox padding fraction (0.10 matches the crop pad used "
                         "in ensemble_eval/eval_resnet; densepose2.py used 0.20)")
    args = ap.parse_args()

    import cv2
    predictor, extractor = load_model(args.conf)
    print(f"[densepose] frames from {args.frames_dir} -> {args.out}")

    frame_iter = iter_frames_flat if args.flat else iter_frames_from_dir
    n_frames = n_boxes = 0
    with open(args.out, "w") as out:
        for vid, items in frame_iter(args.frames_dir):
            rec = {"video_id": vid, "frames": []}
            hit = 0
            for idx, fp in items:
                frame = cv2.imread(fp)
                if frame is None:
                    continue
                boxes, person = region_boxes(predictor, extractor, frame,
                                             args.min_area, args.min_ratio, args.pad, args.conf)
                n_frames += 1
                n_boxes += len(boxes)
                if boxes:
                    hit += 1
                rec["frames"].append({
                    "frame_index": idx,
                    "regions_frame_px": boxes,
                    "person_box_px": person,
                })
            out.write(json.dumps(rec) + "\n")
            print(f"  {vid}: {len(items)} frames, {hit} with >=1 region")
    print(f"[densepose] done: {n_frames} frames, {n_boxes} region-boxes -> {args.out}")


if __name__ == "__main__":
    main()
