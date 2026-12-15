"""Sapiens2 body-part segmentation -> our 7 triage regions (drop-in segmenter).

Sapiens2-seg predicts 29 classes with LEFT/RIGHT built into every limb class, which
is exactly what the fine-tuned DensePose head gets wrong (L/R flip ~15%). Two
adapters make it usable on casualty crops:

  1. ORIENTATION. Sapiens2 runs at a fixed 1024x768 (H x W) PORTRAIT canvas, and its
     processor squashes any input to that. Casualties lie down, so our crops are
     mostly LANDSCAPE (median ~1486x384) -> a ~4x aspect distortion. Instead:
     rotate landscape crops to portrait (both +90 and -90 are tried, the more
     confident wins), letterbox without distortion, and rotate the labels back.
     A rotation is not a mirror, so the casualty's left stays their left.

  2. CLOTHING. Sapiens2 labels clothing as its own classes (Upper_Clothing,
     Lower_Clothing, Apparel), which on a dressed casualty swallow most of the
     torso/limbs. Clothing pixels are re-assigned to the nearest real body part:
       Upper_Clothing -> Torso / Arm-L / Arm-R  (sleeves go to the adjacent arm;
                         pixels far from any arm are torso even if no bare torso shows)
       Lower_Clothing -> Leg-L / Leg-R          (by nearest leg; if no leg skin is
                         visible, by the nearest LEFT/RIGHT arm -> same-side leg)
       Apparel        -> nearest body part within a short distance, else dropped

Torso-Front vs Torso-Back is not a Sapiens2 class; it is inferred from the face:
face features visible (lips/teeth/eyeglass) or face area >= hair area -> Front,
hair-dominated head with no face features -> Back. Heuristic -- Torso-Back is also
7x rarer than Torso-Front in the gold labels, so Front is the default.

FINE-TUNED checkpoints (train_sapiens_regions.py, 8 classes = background + our 7
regions) skip both the clothing re-assignment and the face heuristic: their classes
ARE our regions, clothing included. Detected from config.num_labels == 8.

Output matches finetune_densepose_regions.predict_regions:
    {region: [[x, y], ...]}  normalized [0, 1] polygons, one per region found.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

# Sapiens2 class ids (docs/SEG.md -- note Eyeglass=2 shifts everything vs Sapiens v1)
BG, APPAREL, EYEGLASS, FACE_NECK, HAIR = 0, 1, 2, 3, 4
L_FOOT, L_HAND, L_LOWER_ARM, L_LOWER_LEG, L_SHOE, L_SOCK, L_UPPER_ARM, L_UPPER_LEG = 5, 6, 7, 8, 9, 10, 11, 12
LOWER_CLOTH = 13
R_FOOT, R_HAND, R_LOWER_ARM, R_LOWER_LEG, R_SHOE, R_SOCK, R_UPPER_ARM, R_UPPER_LEG = 14, 15, 16, 17, 18, 19, 20, 21
TORSO, UPPER_CLOTH = 22, 23
LOWER_LIP, UPPER_LIP, LOWER_TEETH, UPPER_TEETH, TONGUE = 24, 25, 26, 27, 28

# our region -> Sapiens2 skin/part classes (clothing handled separately)
GROUPS = {
    "Head":      [EYEGLASS, FACE_NECK, HAIR, LOWER_LIP, UPPER_LIP, LOWER_TEETH, UPPER_TEETH, TONGUE],
    "Torso":     [TORSO],
    "Arm-Left":  [L_UPPER_ARM, L_LOWER_ARM, L_HAND],
    "Arm-Right": [R_UPPER_ARM, R_LOWER_ARM, R_HAND],
    "Leg-Left":  [L_UPPER_LEG, L_LOWER_LEG, L_FOOT, L_SHOE, L_SOCK],
    "Leg-Right": [R_UPPER_LEG, R_LOWER_LEG, R_FOOT, R_SHOE, R_SOCK],
}
FACE_FEATURES = [EYEGLASS, LOWER_LIP, UPPER_LIP, LOWER_TEETH, UPPER_TEETH, TONGUE]
_G = list(GROUPS)                       # group index order for the label map
_GID = {g: i + 1 for i, g in enumerate(_G)}   # 0 = none

CANVAS_H, CANVAS_W = 1024, 768
# fine-tuned head: class i (1..7) == prompts.REGIONS[i-1]; 0 = background
FT_REGIONS = ["Head", "Torso-Front", "Torso-Back", "Arm-Right", "Arm-Left", "Leg-Right", "Leg-Left"]


class SapiensRegions:
    def __init__(self, model_id="facebook/sapiens2-seg-0.8b", device="cuda",
                 dtype=torch.bfloat16, rotate="auto", min_area_frac=0.001,
                 sleeve_frac=0.06, apparel_frac=0.04, max_points=28, approx_frac=0.01,
                 min_conf=0.0, keep_body=False, body_gap_frac=0.03, gate_dilate_frac=0.03,
                 min_region_frac=0.0, label_fix=None):
        """Off-body false-positive filters (fine-tuned 8-class model only), all off by
        default:
          min_conf        pixels whose top-class probability is below this -> background
          keep_body       keep only foreground blobs within body_gap_frac * diagonal of
                          the main body blob (largest connected foreground component)
          predict(person_mask=...)  keep only pixels inside the person silhouette,
                          dilated by gate_dilate_frac * diagonal (DensePose masks hug
                          the skin and miss loose clothing)
          min_region_frac a region whose polygon (largest piece) covers less than this
                          share of the crop is dropped: slivers that barely contain the
                          region otherwise get a full vote (usually None) downstream
          label_fix       callable(label_map, pil_img) -> label_map applied before the
                          polygons are drawn (hook; unused by the pipeline)"""
        from transformers import AutoImageProcessor, Sapiens2ForSemanticSegmentation
        if isinstance(model_id, tuple):                  # (model, processor) already loaded
            self.model, self.proc = model_id
        else:
            self.proc = AutoImageProcessor.from_pretrained(model_id)
            self.model = Sapiens2ForSemanticSegmentation.from_pretrained(
                model_id, dtype=dtype).to(device).eval()
        self.finetuned = self.model.config.num_labels == len(FT_REGIONS) + 1
        self.device, self.dtype = device, dtype
        self.rotate, self.min_area_frac = rotate, min_area_frac
        self.sleeve_frac, self.apparel_frac = sleeve_frac, apparel_frac
        self.max_points, self.approx_frac = max_points, approx_frac
        self.mean = tuple(int(255 * m) for m in self.proc.image_mean)
        self.min_conf, self.keep_body = min_conf, keep_body
        self.body_gap_frac, self.gate_dilate_frac = body_gap_frac, gate_dilate_frac
        self.min_region_frac, self.label_fix = min_region_frac, label_fix

    # ---- model call on one (already oriented) image, no distortion ---------------
    @torch.no_grad()
    def _labels(self, img: Image.Image):
        """-> (label map at the letterboxed valid size, mean foreground confidence,
        per-pixel top-class probability)."""
        w, h = img.size
        s = min(CANVAS_W / w, CANVAS_H / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), self.mean)
        ox, oy = (CANVAS_W - nw) // 2, (CANVAS_H - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        x = self.proc(images=canvas, return_tensors="pt")["pixel_values"]
        p0 = next(self.model.parameters())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(pixel_values=x.to(p0.device, p0.dtype)).logits.float()
        prob = logits.softmax(1)[0, :, oy:oy + nh, ox:ox + nw]
        conf, lab = prob.max(0)
        fg = lab != BG
        mconf = float(conf[fg].mean()) if fg.any() else 0.0
        return lab.cpu().numpy().astype(np.uint8), mconf, conf.cpu().numpy()

    def raw_labels(self, img: Image.Image, with_conf=False):
        """Sapiens2 class map in the ORIGINAL orientation, plus the rotation used
        (and the per-pixel confidence map with with_conf=True)."""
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
        if with_conf:
            return np.ascontiguousarray(lab), k, np.ascontiguousarray(cmap)
        return np.ascontiguousarray(lab), k

    # ---- off-body false-positive filters (fine-tuned model) --------------------
    def _filter(self, lab, conf, person_mask):
        H, W = lab.shape
        diag = float(np.hypot(H, W))
        lab = lab.copy()
        if self.min_conf > 0:
            lab[conf < self.min_conf] = 0
        if person_mask is not None and person_mask.any():
            pm = person_mask.astype(np.uint8)
            if pm.shape != lab.shape:
                pm = cv2.resize(pm, (W, H), interpolation=cv2.INTER_NEAREST)
            r = max(1, int(self.gate_dilate_frac * diag))
            pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                          (2 * r + 1, 2 * r + 1)))
            lab[pm == 0] = 0
        if self.keep_body:
            fg = (lab > 0).astype(np.uint8)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            if n > 2:                                   # >1 foreground blob
                main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                r = max(1, int(self.body_gap_frac * diag))
                near = cv2.dilate((cc == main).astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                            (2 * r + 1, 2 * r + 1)))
                keep = np.unique(cc[(near > 0) & (fg > 0)])
                lab[~np.isin(cc, keep)] = 0
        return lab

    # ---- clothing -> body part --------------------------------------------------
    @staticmethod
    def _dist(mask):
        if not mask.any():
            return None
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)

    def regions_map(self, lab):
        """Sapiens2 class map -> our group map (0 none, 1..6 = _G order) with clothing
        re-assigned."""
        H, W = lab.shape
        diag = float(np.hypot(H, W))
        out = np.zeros((H, W), np.uint8)
        for g, ids in GROUPS.items():
            out[np.isin(lab, ids)] = _GID[g]
        big = np.full((H, W), np.float32(1e9))
        d = {g: self._dist(out == _GID[g]) for g in _G}

        def assign(pix, choices, fallback_dist=None):
            """pixels -> nearest of `choices` groups (groups absent from the crop skip)."""
            stack, ids = [], []
            for g in choices:
                dm = d[g]
                if dm is None and g == "Torso" and fallback_dist is not None:
                    dm = np.full((H, W), np.float32(fallback_dist))
                if dm is not None:
                    stack.append(dm); ids.append(_GID[g])
            if not stack:
                return
            arg = np.argmin(np.stack(stack), 0)
            sel = np.array(ids, np.uint8)[arg]
            out[pix] = sel[pix]

        # sleeves -> adjacent arm, the rest of the top -> torso (even with no bare torso)
        assign(lab == UPPER_CLOTH, ["Torso", "Arm-Left", "Arm-Right"],
               fallback_dist=self.sleeve_frac * diag)
        # trousers -> nearest leg; if no leg skin at all, borrow laterality from the arms
        lc = lab == LOWER_CLOTH
        if lc.any():
            if d["Leg-Left"] is not None or d["Leg-Right"] is not None:
                assign(lc, ["Leg-Left", "Leg-Right"])
            elif d["Arm-Left"] is not None or d["Arm-Right"] is not None:
                dl = d["Arm-Left"] if d["Arm-Left"] is not None else big
                dr = d["Arm-Right"] if d["Arm-Right"] is not None else big
                out[lc & (dl <= dr)] = _GID["Leg-Left"]
                out[lc & (dl > dr)] = _GID["Leg-Right"]
        # other apparel -> nearest part, only if it is right next to the body
        ap = lab == APPAREL
        if ap.any():
            stack = [d[g] if d[g] is not None else big for g in _G]
            dist = np.stack(stack)
            near = dist.min(0) <= self.apparel_frac * diag
            sel = (np.argmin(dist, 0) + 1).astype(np.uint8)
            out[ap & near] = sel[ap & near]
        return out

    # ---- front / back ---------------------------------------------------------------
    @staticmethod
    def torso_side(lab):
        face = int(np.isin(lab, [FACE_NECK] + FACE_FEATURES).sum())
        feats = int(np.isin(lab, FACE_FEATURES).sum())
        hair = int((lab == HAIR).sum())
        if feats == 0 and hair > 0 and hair > 1.5 * face:
            return "Torso-Back"
        return "Torso-Front"

    # ---- public API -----------------------------------------------------------------
    def _poly(self, mask):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        eps = self.approx_frac * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        while len(c) > self.max_points:
            eps *= 1.5
            c = cv2.approxPolyDP(c, eps, True)
        return c.reshape(-1, 2) if len(c) >= 3 else None

    def predict(self, img: Image.Image, return_maps=False, person_mask=None):
        img = img.convert("RGB")
        lab, rot, conf = self.raw_labels(img, with_conf=True)
        if self.finetuned:
            lab = self._filter(lab, conf, person_mask)
            if self.label_fix is not None:
                lab = self.label_fix(lab, img)
            H, W = lab.shape
            min_px = self.min_area_frac * H * W
            out = {}
            for i, name in enumerate(FT_REGIONS, 1):
                m = lab == i
                if m.sum() < min_px:
                    continue
                p = self._poly(m)
                if p is None:
                    continue
                if self.min_region_frac > 0 and \
                        cv2.contourArea(p.astype(np.float32)) < self.min_region_frac * H * W:
                    continue
                out[name] = [[float(x) / W, float(y) / H] for x, y in p]
            if return_maps:
                return out, {"sapiens_labels": lab, "regions": lab, "rotation": rot}
            return out
        reg = self.regions_map(lab)
        H, W = reg.shape
        min_px = self.min_area_frac * H * W
        side = self.torso_side(lab)
        out = {}
        for g in _G:
            m = reg == _GID[g]
            if m.sum() < min_px:
                continue
            p = self._poly(m)
            if p is None:
                continue
            name = side if g == "Torso" else g
            out[name] = [[float(x) / W, float(y) / H] for x, y in p]
        if return_maps:
            return out, {"sapiens_labels": lab, "regions": reg, "rotation": rot}
        return out

    def predict_bgr(self, bgr, person_mask=None):
        return self.predict(Image.fromarray(bgr[:, :, ::-1]), person_mask=person_mask)
