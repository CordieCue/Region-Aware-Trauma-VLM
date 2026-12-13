"""Sapiens2 region segmenter (fine-tuned 8-class head: background + the 7 regions).

The model folder is either the bf16 checkpoint or its FP4 copy (a quant_config.json in it,
made by sapiens_fp4.py). SapiensRegions.person_box() finds the casualty on a whole frame with
the same model (no YOLOE)."""

import os

import numpy as np
from PIL import Image

from vocab import REGIONS


CANVAS_H, CANVAS_W = 1024, 768          # Sapiens2's fixed portrait canvas


class SapiensRegions:
    """crop (PIL) -> {region: [[x, y], ...]} normalized polygons, one per region found.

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
        self.fp4 = os.path.exists(os.path.join(model_id, "quant_config.json"))
        if self.fp4:                  # FP4 weights (sapiens_fp4.py), expanded per layer at run time
            from sapiens_fp4 import load_fp4
            self.model = load_fp4(model_id, device)
        else:
            self.model = Sapiens2ForSemanticSegmentation.from_pretrained(
                model_id, dtype=torch.bfloat16).to(device).eval()
        if self.model.config.num_labels != len(REGIONS) + 1:
            raise SystemExit(f"{model_id}: expected the fine-tuned 8-class region model "
                             f"(got {self.model.config.num_labels} classes)")
        self.rotate = rotate
        self.min_conf, self.min_region_frac = min_conf, min_region_frac
        self.min_area_frac, self.max_points, self.approx_frac = min_area_frac, max_points, approx_frac
        self.mean = tuple(int(255 * m) for m in self.proc.image_mean)

    def _labels(self, img, scale=1.0):
        """One (already oriented) image -> (label map at the letterboxed valid size, mean
        foreground confidence, per-pixel top-class probability). scale < 1: a smaller canvas
        (fewer tokens, ~1/scale^2 faster; RoPE takes any size), for the coarse person pass."""
        torch = self.torch
        cw, ch = int(CANVAS_W * scale) // 16 * 16, int(CANVAS_H * scale) // 16 * 16
        w, h = img.size
        s = min(cw / w, ch / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (cw, ch), self.mean)
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        if scale == 1.0:
            x = self.proc(images=canvas, return_tensors="pt")["pixel_values"]
        else:                         # the processor would resize to 1024x768: normalise here
            a = (np.asarray(canvas, np.float32) / 255.0 - np.array(self.proc.image_mean, np.float32)) \
                / np.array(self.proc.image_std, np.float32)
            x = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0)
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

    def person_box(self, frame_rgb, min_conf=0.5, min_area_frac=0.002, center_weight=1.0, scale=0.75):
        """Whole frame (H x W x 3 RGB array) -> [x1, y1, x2, y2] px of the casualty, or None.
        One pass on a smaller canvas (scale 0.75 = 768x576; a box needs no fine detail, ~2x faster
        than the full-size region pass): a landscape frame is turned to portrait first (the
        canvas is portrait, so the body gets ~1.3x the pixels). Foreground = any region class at >= min_conf; nearby pieces
        (limbs split by clothing or occlusion) are joined, specks below min_area_frac dropped,
        and the casualty is picked like YOLOE's boxes: biggest, discounted by distance from
        the frame centre."""
        import cv2
        img = Image.fromarray(frame_rgb)
        w, h = img.size
        k = 90 if w > h else 0
        lab, _, cmap = self._labels(img.rotate(k, expand=True) if k else img, scale)
        if k:
            lab, cmap = np.rot90(lab, k=-1), np.rot90(cmap, k=-1)
        fg = np.ascontiguousarray((lab != 0) & (cmap >= min_conf)).astype(np.uint8)
        H, W = fg.shape                                    # the letterboxed size, not the frame's
        if fg.sum() < min_area_frac * H * W:
            return None
        r = max(3, int(0.03 * max(H, W)))
        joined = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
        n, comp = cv2.connectedComponents(joined)
        boxes, areas = [], []
        for c in range(1, n):
            ys, xs = np.nonzero(fg & (comp == c))
            if len(xs) < min_area_frac * H * W:
                continue
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            areas.append(len(xs))
        if not boxes:
            return None
        b = np.array(boxes, dtype=float)
        cx, cy = (b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0
        corner = ((W / 2.0) ** 2 + (H / 2.0) ** 2) ** 0.5
        dist = np.sqrt((cx - W / 2.0) ** 2 + (cy - H / 2.0) ** 2) / corner
        x1, y1, x2, y2 = b[int(np.argmax(np.array(areas) * (1.0 - center_weight * dist)))]
        sx, sy = w / float(W), h / float(H)
        return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]

    def _poly(self, mask):
        import cv2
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

    def predict(self, img):
        import cv2
        img = img.convert("RGB")
        lab, conf = self._raw_labels(img)
        lab = lab.copy()
        if self.min_conf > 0:
            lab[conf < self.min_conf] = 0
        H, W = lab.shape
        min_px = self.min_area_frac * H * W
        out = {}
        for i, name in enumerate(REGIONS, 1):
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
        return out
