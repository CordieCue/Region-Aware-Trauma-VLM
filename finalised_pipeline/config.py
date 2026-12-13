"""Paths and TraumaConfig: every knob of the trauma pipeline (defaults = the current run)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
RFT_DATA = WEIGHTS
HOLDOUT = ROOT / "data"


@dataclass
class TraumaConfig:
    # --- Qwen engine (vLLM) ---
    vllm_urls: List[str] = field(default_factory=lambda: ["http://127.0.0.1:8100/v1"])
    vllm_workers: int = 24
    vllm_timeout: float = 120.0
    max_new_tokens: int = 64
    prompt: str = "v1"                  # MUST match the prompt the served model was trained with
    # --- Sapiens2 region segmenter ---
    sapiens_model: str = str(WEIGHTS / "sapiens2_regions_all" / "best")
    sapiens_rotate: str = "auto"        # landscape crops are rotated to portrait; "none" = off
    sapiens_min_conf: float = 0.85      # pixels below this top-class probability -> background
    sapiens_min_region: float = 0.005   # drop regions smaller than this share of the crop
    # --- gallery (only when starting from a video) ---
    yoloe_weights: str = str(RFT_DATA / "yoloe-11l-seg.pt")
    yolo_device: str = "cpu"
    person_conf: float = 0.25
    cov_stride: int = 30                # scan every Nth video frame; 0 = 60 frames per clip
    cov_scan_max: int = 0               # cap on scanned frames per clip (0 = none)
    frames_per_video: int = 8
    gallery_per_side: int = 2
    gallery_quota_rel: float = 0.3
    gallery_dedup: float = 0.95
    blur_rel: float = 0.2
    min_sharpness: float = 0.0
    # --- verdict ---
    none_weight: float = 0.6            # a None frame counts this much of an injury frame
    min_injury_frames: int = 1          # an injury needs this many frames to win
    # conf = the class with the highest mean probability over the frames; vote = the frame
    # vote above. conf is the default since 2026-10-11: on the 34 held-out casualties
    # (control SFT epoch 1) it scored 26/42 = 0.619 against 26/48 = 0.542 for the vote.
    decide: str = "conf"
    conf: bool = True                   # read answer logprobs -> per-class confidence
    conf_temp: float = 3.0              # calibration temperature of those confidences
    strict_na: bool = False             # report not_assessable instead of None
    # --- output ---
    out: str = str(Path(__file__).resolve().parent / "results_trauma")
    save_annotated: bool = True
