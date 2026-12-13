"""Person detector + casualty crop (YOLOE, text-prompted "person"; no pose model)."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


PERSON_PAD_FRAC = 0.12
CROP_MIN_SIDE = 384
CROP_MAX_UPSCALE = 2.0
CENTER_WEIGHT = 1.0
VIDEO_EXTS = (".mp4", ".MP4", ".mov", ".MOV", ".avi", ".mkv", ".webm")


def _focus_box_idx(xyxy, frame_hw) -> int:
    """The casualty among the detected persons: biggest box, discounted by how far its
    centre is from the frame centre (a shadow or bystander at the edge can out-size it)."""
    h, w = frame_hw[0], frame_hw[1]
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    corner = ((w / 2.0) ** 2 + (h / 2.0) ** 2) ** 0.5 or 1.0
    dist = np.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) / corner
    return int(np.argmax(areas * (1.0 - CENTER_WEIGHT * dist)))


class YoloePerson:
    def __init__(self, weights, device="cpu", conf=0.25):
        from ultralytics import YOLOE
        # the text encoder (mobileclip_blt.ts) is looked up in the working directory;
        # it sits next to the YOLOE weights, so resolve it from there
        cwd, wdir = os.getcwd(), os.path.dirname(os.path.abspath(weights))
        try:
            os.chdir(wdir)
            self._model = YOLOE(weights)
            self._model.set_classes(["person"], self._model.get_text_pe(["person"]))
        finally:
            os.chdir(cwd)
        self.device, self.conf = device, conf

    def box(self, frame_rgb) -> Optional[list]:
        """-> [x1, y1, x2, y2] px of the focus casualty, or None."""
        res = self._model.predict(frame_rgb[:, :, ::-1], conf=self.conf,
                                  device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        return xyxy[_focus_box_idx(xyxy, frame_rgb.shape[:2])].tolist()


def person_box(frame_rgb, bbox, pad_frac: float = PERSON_PAD_FRAC):
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    pw, ph = (x2 - x1), (y2 - y1)
    return (max(0.0, x1 - pw * pad_frac), max(0.0, y1 - ph * pad_frac),
            min(float(w), x2 + pw * pad_frac), min(float(h), y2 + ph * pad_frac))


def finish_crop(frame_rgb, box, min_side: int = CROP_MIN_SIDE,
                max_upscale: float = CROP_MAX_UPSCALE):
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = Image.fromarray(frame_rgb).crop((x1, y1, x2, y2))
    if crop.width < 2 or crop.height < 2:
        return None
    m = min(crop.size)
    if 0 < m < min_side:
        s = min(min_side / float(m), max_upscale)
        if s > 1.01:
            crop = crop.resize((int(crop.width * s), int(crop.height * s)), Image.LANCZOS)
    return crop


def list_videos(paths):
    vids = []
    for d in paths:
        p = Path(d)
        if p.is_file() and p.suffix in VIDEO_EXTS:
            vids.append(str(p))
            continue
        for ext in VIDEO_EXTS:
            vids += glob.glob(str(p / f"*{ext}"))
    return sorted(set(vids))
