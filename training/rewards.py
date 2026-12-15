"""
GRPO reward functions for the Qwen3-VL triage region model.

Model input : one body crop (person crop == body box for this dataset).
Model output: JSON describing each of the 7 regions it can assess, with a
              normalized bbox (crop space, 0-1), an injury class, and a
              visibility class.

Three rewards (+ a format gate):
  1. localization  — IoU of predicted region boxes vs ground-truth boxes
  2. injury        — class-weighted injury-classification accuracy
  3. visibility    — class-weighted visibility accuracy

Design notes
------------
* Injury vocabulary keeps ALL labels, including the currently-rare
  Closed / Indeterminate. Per-class weights are computed from the training
  split at load time with Laplace smoothing and a cap, so a class with 2
  samples today gets a high (but bounded) weight, and that weight falls on
  its own as more data for that class arrives. No code change needed when
  Closed grows.  ->  make_reward_funcs(train_rows)

* `not_assessable` is a SENTINEL for "region not visible in this crop", not
  an injury class. Regions whose GT injury is `not_assessable` are skipped
  by the injury reward (you cannot grade an injury you cannot see). They are
  still graded by the visibility reward (the correct answer there is
  "occluded").

* Torso-Back visibility is degenerate in this dataset (94% occluded), so it
  is excluded from the visibility reward by default to stop the model from
  farming a constant "occluded" shortcut. Localization/injury still use it
  whenever it is actually boxed.

GRPO caveat: a reward only produces gradient when samples in a group differ.
Each reward returns a graded scalar in [0, 1] (not a step function) so that
near-misses separate from far-misses within a group.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

REGIONS = [
    "Head",
    "Torso-Front",
    "Torso-Back",
    "Arm-Right",
    "Arm-Left",
    "Leg-Right",
    "Leg-Left",
]
REGION_SET = set(REGIONS)

# Scored injury vocabulary. Closed is kept (rare now, weight self-corrects as
# data grows). Indeterminate and not_assessable are NOT scored classes -- they
# are skipped just like an unseen region: you cannot grade an injury the
# annotator themselves could not determine.
INJURY_CLASSES = ["None", "Open", "Closed", "Burn", "Amputation"]
INJURY_SET = set(INJURY_CLASSES)
NOT_ASSESSABLE = "not_assessable"                  # sentinel, not a scored class
INJURY_SKIP = {NOT_ASSESSABLE, "Indeterminate"}    # GT labels skipped by injury reward
# tokens the MODEL is allowed to emit: the 5 scored classes plus the
# "I can't see this region" sentinel it must use for occluded regions.
OUTPUT_INJURY_SET = INJURY_SET | {"not_assessable"}

VISIBILITY_CLASSES = ["visible", "partial", "occluded"]
VISIBILITY_SET = set(VISIBILITY_CLASSES)

# regions dropped from the visibility reward (degenerate label distribution)
VISIBILITY_EXCLUDE_DEFAULT = {"Torso-Back"}

# Localization grading. GIoU is the default because the old IoU window had a
# dead zone that made the reward unable to bootstrap — see _grade_box.
# Set USE_GIOU=False (or RFT_USE_GIOU=0) to restore the pre-2026-07-20 window.
USE_GIOU = os.environ.get("RFT_USE_GIOU", "1") != "0"

# Legacy IoU rescale: below LO -> 0, above HI -> 1, linear between.
IOU_LO = 0.30
IOU_HI = 0.90

# tolerance for normalized bbox coords slightly outside [0,1] (rounding)
_BBOX_TOL = 0.02

# weight computation
WEIGHT_SMOOTH = 1.0   # Laplace add-k on class counts
WEIGHT_CAP = 8.0      # max weight relative to the most common class (=1.0)


# ---------------------------------------------------------------------------
# Class weights (inverse frequency, smoothed + capped, self-correcting)
# ---------------------------------------------------------------------------

def compute_class_weights(
    counts: Dict[str, int],
    classes: Sequence[str],
    smooth: float = WEIGHT_SMOOTH,
    cap: float = WEIGHT_CAP,
) -> Dict[str, float]:
    """Inverse-frequency weights, normalized so the most COMMON class == 1.0.

    A rare class (e.g. Closed with 2 samples) gets a high weight, bounded by
    `cap`. As its count grows the weight decreases automatically -> this is
    what makes the reward "assume more data comes" without special-casing.
    """
    freq = {c: counts.get(c, 0) + smooth for c in classes}
    inv = {c: 1.0 / f for c, f in freq.items()}
    base = min(inv.values())            # inverse-freq of the most common class
    weights = {c: min(cap, v / base) for c, v in inv.items()}
    return weights


def injury_counts_from_rows(rows: List[dict]) -> Counter:
    """Count injury labels across annotated, assessable regions only."""
    c: Counter = Counter()
    for r in rows:
        for rg in r["regions"]:
            inj = rg.get("injury")
            if rg.get("annotated") and inj in INJURY_SET:
                c[inj] += 1
    return c


def visibility_counts_from_rows(
    rows: List[dict], exclude_regions: Optional[set] = None
) -> Counter:
    exclude = exclude_regions if exclude_regions is not None else VISIBILITY_EXCLUDE_DEFAULT
    c: Counter = Counter()
    for r in rows:
        for rg in r["regions"]:
            if rg.get("region") in exclude:
                continue
            vis = rg.get("visibility")
            if vis in VISIBILITY_SET:
                c[vis] += 1
    return c


# ---------------------------------------------------------------------------
# Parsing model output
# ---------------------------------------------------------------------------

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _completion_text(completion: Any) -> str:
    """TRL passes completions as either str or [{'role','content'}, ...]."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return last.get("content", "")
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)


def parse_prediction(text: str) -> Optional[Dict[str, dict]]:
    """Extract {region_name: {bbox, injury, visibility}} from model output.

    Returns None if no valid JSON with a `regions` list is found. Unknown
    region names are ignored; duplicates keep the first occurrence.
    """
    # drop any optional <think>...</think> reasoning first
    text = _THINK_BLOCK.sub("", text)
    # prefer a fenced ```json {...} ``` block; fall back to outermost braces
    fence = _FENCE.search(text)
    blob = fence.group(1) if fence else None
    if blob is None:
        m = _JSON_BLOCK.search(text)
        if not m:
            return None
        blob = m.group(0)
    try:
        obj = json.loads(blob)
    except (json.JSONDecodeError, ValueError):
        return None
    regions = obj.get("regions")
    if not isinstance(regions, list):
        return None
    out: Dict[str, dict] = {}
    for rg in regions:
        if not isinstance(rg, dict):
            continue
        name = rg.get("region")
        if name in REGION_SET and name not in out:
            # canonicalize labels once, here, so every reward sees clean values
            inj = canon_injury(rg.get("injury"))
            vis = canon_visibility(rg.get("visibility"))
            out[name] = {
                "region": name,
                "bbox": rg.get("bbox"),
                "injury": inj if inj is not None else rg.get("injury"),
                "visibility": vis if vis is not None else rg.get("visibility"),
            }

    def _iou(a, b):
        if not (isinstance(a, (list, tuple)) and len(a) == 4): return 0.0
        if not (isinstance(b, (list, tuple)) and len(b) == 4): return 0.0
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0: return 0.0
        return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

    vis_score = {"visible": 2, "partial": 1, "occluded": 0}
    for r_right, r_left in [("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]:
        if r_right in out and r_left in out:
            box_r = out[r_right].get("bbox")
            box_l = out[r_left].get("bbox")
            if box_r and box_l and _iou(box_r, box_l) > 0.5:
                v_r = vis_score.get(out[r_right].get("visibility", "occluded"), 0)
                v_l = vis_score.get(out[r_left].get("visibility", "occluded"), 0)
                if v_l > v_r:
                    out[r_right]["injury"] = NOT_ASSESSABLE
                    out[r_right]["visibility"] = "occluded"
                else:
                    out[r_left]["injury"] = NOT_ASSESSABLE
                    out[r_left]["visibility"] = "occluded"

    return out


# --- label canonicalization ------------------------------------------------
# The model emits semantically-right but textually-wrong labels ("Not Assesable",
# "burn", "NotAssessable", "none"). Scoring those as wrong measures spelling,
# not triage skill. Canonicalize case/separators + known variants so the reward
# reflects semantics. Genuinely unknown tokens ("scratch", "muscle tear") stay
# invalid -- this is normalization, not blanket leniency.
_INJURY_ALIASES = {
    "none": "None", "nothing": "None", "no injury": "None", "normal": "None",
    "open": "Open", "open wound": "Open", "laceration": "Open", "bleeding": "Open",
    "closed": "Closed", "closed injury": "Closed", "bruise": "Closed", "bruising": "Closed",
    "burn": "Burn", "burns": "Burn", "burned": "Burn",
    "amputation": "Amputation", "amputated": "Amputation", "amputee": "Amputation",
    # every spelling of the not-assessable sentinel we have actually observed
    "not assessable": NOT_ASSESSABLE, "not assesable": NOT_ASSESSABLE,
    "notassessable": NOT_ASSESSABLE, "not assessed": NOT_ASSESSABLE,
    "not visible": NOT_ASSESSABLE, "no view": NOT_ASSESSABLE,
    "never assessable": NOT_ASSESSABLE, "unassessable": NOT_ASSESSABLE,
    "unknown": NOT_ASSESSABLE, "indeterminate": NOT_ASSESSABLE,
    "n a": NOT_ASSESSABLE, "na": NOT_ASSESSABLE, "null": NOT_ASSESSABLE,
}
_VISIBILITY_ALIASES = {
    "visible": "visible", "fully visible": "visible", "clear": "visible",
    "visable": "visible", "viewable": "visible",          # observed typos
    "partially obscured": "partial", "partially hidden": "partial",
    "partially blocked": "partial",
    "partial": "partial", "partially visible": "partial",
    "partially occluded": "partial", "partly visible": "partial",
    "partly occluded": "partial", "incomplete": "partial",
    "occluded": "occluded", "hidden": "occluded", "not visible": "occluded",
    "obscured": "occluded", "out of frame": "occluded",
    # model sometimes puts the injury sentinel in the visibility field
    "not assessable": "occluded", "not assesable": "occluded",
    "notassessable": "occluded", "not_assessable": "occluded",
}


def _norm_key(v: Any) -> str:
    """lowercase, strip punctuation/separators -> a lookup key."""
    if not isinstance(v, str):
        return ""
    s = v.strip().lower().rstrip(".,;:")
    for ch in ("_", "-", "/"):
        s = s.replace(ch, " ")
    return " ".join(s.split())


def canon_injury(v: Any) -> Optional[str]:
    """Canonical injury label, NOT_ASSESSABLE, or None if unrecognized."""
    if isinstance(v, str) and v in INJURY_SET:
        return v
    k = _norm_key(v)
    if not k:
        return None
    for c in INJURY_CLASSES:                 # exact match ignoring case
        if k == c.lower():
            return c
    if k == _norm_key(NOT_ASSESSABLE):
        return NOT_ASSESSABLE
    return _INJURY_ALIASES.get(k)


def canon_visibility(v: Any) -> Optional[str]:
    if isinstance(v, str) and v in VISIBILITY_SET:
        return v
    k = _norm_key(v)
    if not k:
        return None
    return _VISIBILITY_ALIASES.get(k)


def _coerce_bbox(b: Any) -> Optional[List[float]]:
    """Return [x1,y1,x2,y2] as REAL floats, or None if unusable.

    The model routinely emits quoted numbers ("0.35"), ints, or nulls. Callers
    must use the COERCED value -- validating with float() but then passing the
    original list into arithmetic raises
    TypeError: '>' not supported between 'float' and 'str' inside _iou, which
    kills the whole training run.
    """
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    if not (x2 > x1 and y2 > y1):
        return None
    if any(v != v or v in (float("inf"), float("-inf")) for v in (x1, y1, x2, y2)):
        return None  # NaN / inf
    # REJECT boxes outside the normalized [0,1] crop space. The model leaks
    # Qwen2-VL's [0,1000] convention from pretraining (observed: 154/163
    # out-of-range boxes were <=1000). Rescaling them here would silently
    # reward the wrong convention; rejecting makes the format/localization
    # rewards penalize it so the model converges on ONE coordinate space.
    # A small tolerance absorbs rounding (1.0004), then we clamp.
    if any(v < -_BBOX_TOL or v > 1.0 + _BBOX_TOL for v in (x1, y1, x2, y2)):
        return None
    return [min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2)]


def _valid_bbox(b: Any) -> bool:
    return _coerce_bbox(b) is not None


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _giou(a: Sequence[float], b: Sequence[float]) -> float:
    """Generalized IoU, in [-1, 1].

    GIoU = IoU - |C \\ (A u B)| / |C|, where C is the smallest box enclosing
    both. The second term keeps the metric MOVING when the boxes do not
    overlap at all: plain IoU is flat 0 everywhere outside contact, so it
    cannot tell a near-miss from a box on the wrong limb. GIoU falls toward -1
    as they separate, which is the gradient localization was missing.
    """
    inter_iou = _iou(a, b)
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if c_area <= 0:
        return inter_iou
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area_a + area_b - inter
    return inter_iou - (c_area - union) / c_area


def _rescale_iou(iou: float) -> float:
    """Legacy hard-window rescale. Kept for USE_GIOU=False and for the tests
    that pin the old behaviour; see _grade_box for why it is not the default."""
    if iou <= IOU_LO:
        return 0.0
    if iou >= IOU_HI:
        return 1.0
    return (iou - IOU_LO) / (IOU_HI - IOU_LO)


def _grade_box(pred: Sequence[float], gt: Sequence[float]) -> float:
    """Score one predicted box against its GT box, in [0, 1].

    WHY GIOU AND NOT THE IOU WINDOW (the fold-0 post-mortem):
    the old grade was 0 for every IoU <= 0.30. Fold 0 measured 70% of
    completions scoring exactly 0 with a within-group std of 0.02-0.04 — and
    in GRPO a group whose completions all score the same has std -> 0 and
    contributes NO GRADIENT. So while the model's boxes sat below 0.30, the
    localization reward taught it nothing, and it could only start learning
    once it was already good: a reward that cannot bootstrap.

    GIoU is defined and strictly ordered even at zero overlap, so a box on the
    right limb beats a box on the wrong one and the group separates. Mapped
    from [-1,1] to [0,1] so it composes with the other rewards.
    """
    if USE_GIOU:
        return (_giou(pred, gt) + 1.0) / 2.0
    return _rescale_iou(_iou(pred, gt))


# ---------------------------------------------------------------------------
# GT accessor: the dataset column TRL forwards through kwargs
# ---------------------------------------------------------------------------

def _gt_regions(sample_regions: Any) -> Dict[str, dict]:
    """Index a sample's GT `regions` by region name.

    Accepts either a list (in-process use) or a JSON string (how the dataset
    column arrives through TRL, to survive schema inference)."""
    out: Dict[str, dict] = {}
    if isinstance(sample_regions, str):
        try:
            sample_regions = json.loads(sample_regions)
        except (json.JSONDecodeError, ValueError):
            return out
    if isinstance(sample_regions, list):
        for rg in sample_regions:
            if isinstance(rg, dict) and rg.get("region") in REGION_SET:
                out[rg["region"]] = rg
    return out


# ---------------------------------------------------------------------------
# Reward factory
# ---------------------------------------------------------------------------

def make_reward_funcs(
    train_rows: List[dict],
    visibility_exclude: Optional[set] = None,
    verbose: bool = True,
):
    """Build the four reward callables, with class weights fit to train_rows.

    Returns (reward_funcs, meta) where reward_funcs is the list to hand to
    TRL's GRPOTrainer(reward_funcs=...) and meta holds the fitted weights.
    """
    vis_exclude = visibility_exclude if visibility_exclude is not None else set(VISIBILITY_EXCLUDE_DEFAULT)

    inj_w = compute_class_weights(injury_counts_from_rows(train_rows), INJURY_CLASSES)
    vis_w = compute_class_weights(
        visibility_counts_from_rows(train_rows, vis_exclude), VISIBILITY_CLASSES
    )

    # GT sanity: _coerce_bbox guards BOTH predictions and ground truth, so a
    # malformed GT box would be silently dropped from the localization reward
    # rather than raising. Surface it loudly instead of losing supervision.
    bad_gt = [(r.get("session_id"), rg.get("region"), rg.get("bbox"))
              for r in train_rows for rg in r.get("regions", [])
              if rg.get("annotated") and rg.get("bbox") is not None
              and _coerce_bbox(rg.get("bbox")) is None]
    if bad_gt:
        print(f"[rewards] !! WARNING: {len(bad_gt)} GROUND-TRUTH boxes are unusable "
              f"(out of [0,1], degenerate, or non-numeric) and will be skipped by "
              f"the localization reward. Fix the export -- this is silent lost "
              f"supervision. First few: {bad_gt[:5]}")

    if verbose:
        print("[rewards] injury weights   :",
              {k: round(v, 2) for k, v in inj_w.items()})
        print("[rewards] visibility weights:",
              {k: round(v, 2) for k, v in vis_w.items()})
        print("[rewards] visibility excludes:", sorted(vis_exclude))

    # --- format gate -------------------------------------------------------
    def format_reward(completions, **kwargs) -> List[float]:
        scored = []
        for comp in completions:
            pred = parse_prediction(_completion_text(comp))
            if pred is None:
                scored.append(0.0)
                continue
            # fraction of predicted regions that are well-formed
            n = len(pred)
            if n == 0:
                scored.append(0.1)  # valid JSON, empty -> tiny credit
                continue
            ok = 0
            for rg in pred.values():
                inj_ok = rg.get("injury") in OUTPUT_INJURY_SET
                vis_ok = rg.get("visibility") in VISIBILITY_SET
                if inj_ok and vis_ok:
                    ok += 1
            scored.append(0.2 + 0.8 * (ok / n))
        return scored

    # --- localization ------------------------------------------------------
    def localization_reward(completions, regions=None, **kwargs) -> List[float]:
        regions = regions or [None] * len(completions)
        scored = []
        for comp, gt_raw in zip(completions, regions):
            pred = parse_prediction(_completion_text(comp))
            gt = _gt_regions(gt_raw)
            # only regions that are actually boxed in GT are scorable
            targets = {name: rg for name, rg in gt.items()
                       if rg.get("annotated") and _valid_bbox(rg.get("bbox"))}
            if not targets:
                scored.append(0.0)
                continue
            if pred is None:
                scored.append(0.0)
                continue
            total = 0.0
            for name, grg in targets.items():
                prg = pred.get(name)
                if not isinstance(prg, dict):
                    continue
                pb = _coerce_bbox(prg.get("bbox"))    # MUST use coerced floats
                gb = _coerce_bbox(grg.get("bbox"))
                if pb is None or gb is None:
                    continue
                total += _grade_box(pb, gb)
            scored.append(total / len(targets))
        return scored

    # --- injury ------------------------------------------------------------
    def injury_reward(completions, regions=None, **kwargs) -> List[float]:
        regions = regions or [None] * len(completions)
        scored = []
        for comp, gt_raw in zip(completions, regions):
            pred = parse_prediction(_completion_text(comp))
            gt = _gt_regions(gt_raw)
            # scorable = annotated regions with a real injury label
            targets = {name: rg for name, rg in gt.items()
                       if rg.get("annotated") and rg.get("injury") in INJURY_SET}
            if not targets:
                scored.append(0.0)
                continue
            num = den = 0.0
            for name, grg in targets.items():
                g_inj = grg["injury"]
                p_inj = pred.get(name, {}).get("injury") if pred else None
                # symmetric weight: penalize missing a rare class AND
                # predicting a rare class where it isn't warranted
                w = inj_w[g_inj]
                if p_inj in INJURY_SET:
                    w = max(w, inj_w[p_inj])
                den += w
                if p_inj == g_inj:
                    num += w
            scored.append(num / den if den > 0 else 0.0)
        return scored

    # --- visibility --------------------------------------------------------
    def visibility_reward(completions, regions=None, **kwargs) -> List[float]:
        regions = regions or [None] * len(completions)
        scored = []
        for comp, gt_raw in zip(completions, regions):
            pred = parse_prediction(_completion_text(comp))
            gt = _gt_regions(gt_raw)
            targets = {name: rg for name, rg in gt.items()
                       if name not in vis_exclude and rg.get("visibility") in VISIBILITY_SET}
            if not targets:
                scored.append(0.0)
                continue
            num = den = 0.0
            for name, grg in targets.items():
                g_vis = grg["visibility"]
                p_vis = pred.get(name, {}).get("visibility") if pred else None
                w = vis_w[g_vis]
                if p_vis in VISIBILITY_SET:
                    w = max(w, vis_w[p_vis])
                den += w
                if p_vis == g_vis:
                    num += w
            scored.append(num / den if den > 0 else 0.0)
        return scored

    # --- safety net --------------------------------------------------------
    # A reward function must NEVER raise: TRL calls it inside the training
    # step, so one exception on one weird completion kills the entire run
    # (this is how fold 1 died on a bbox containing a quoted number). Score 0
    # for the batch and log loudly instead of crashing.
    def _never_crash(fn):
        import functools

        @functools.wraps(fn)
        def wrapper(completions, **kwargs):
            try:
                return fn(completions, **kwargs)
            except Exception as e:  # noqa: BLE001 - deliberate catch-all
                print(f"[rewards] {fn.__name__} raised {type(e).__name__}: {e} "
                      f"-- scoring 0 for this batch (training continues)")
                return [0.0] * len(completions)
        return wrapper

    # names show up in TRL's per-reward logging
    format_reward.__name__ = "format"
    localization_reward.__name__ = "localization"
    injury_reward.__name__ = "injury"
    visibility_reward.__name__ = "visibility"

    reward_funcs = [_never_crash(f) for f in
                    (format_reward, localization_reward, injury_reward, visibility_reward)]
    meta = {"injury_weights": inj_w, "visibility_weights": vis_w,
            "visibility_exclude": sorted(vis_exclude)}
    return reward_funcs, meta


# ---------------------------------------------------------------------------
# self-test / weight preview
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="export/region_reward_dataset.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    funcs, meta = make_reward_funcs(rows)

    # sanity: feed the GT back as a "perfect" completion for row 0
    r0 = rows[0]
    perfect = {"regions": [
        {"region": rg["region"], "bbox": rg["bbox"],
         "injury": rg["injury"] if rg["injury"] in INJURY_SET else "None",
         "visibility": rg["visibility"]}
        for rg in r0["regions"] if rg.get("annotated")
    ]}
    comp = [json.dumps(perfect)]
    gt = [r0["regions"]]
    print("\n[self-test on row 0 — GT echoed back]")
    for f in funcs:
        try:
            print(f"  {f.__name__:14s}: {f(comp, regions=gt)[0]:.3f}")
        except TypeError:
            print(f"  {f.__name__:14s}: {f(comp)[0]:.3f}")
