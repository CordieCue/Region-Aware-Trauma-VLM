"""
Locked prompt / output schema for the Qwen3-VL triage region model.

This module is the single source of truth for what the model reads and what it
must emit. SFT targets (build_target) and the GRPO parser (rewards.parse_prediction)
BOTH conform to the schema defined here, so training and reward never drift.

CONTRACT
--------
Input : one RGB image = a tight crop of a single casualty's whole body.
Output: exactly one JSON object, all 7 regions, fixed order:

  {"regions": [
    {"region": "Head", "bbox": [x1, y1, x2, y2], "injury": "None", "visibility": "visible"},
    ... 6 more ...
  ]}

Coordinates
  * normalized to the CROP, floats in [0, 1], 3 decimals
  * [x1, y1, x2, y2] = top-left, bottom-right; x right, y down
  * bbox is null for any region the model cannot locate (occluded / not in view)

Labels
  * injury     : None | Open | Closed | Burn | Amputation | not_assessable
                 (not_assessable = region not visible enough to judge injury)
  * visibility : visible | partial | occluded

Reasoning
  * an optional <think> ... </think> block may precede the JSON; the parser
    strips it. Keep the JSON itself as the last thing emitted.
"""

from __future__ import annotations

import json
from typing import List

# Polygon vertex count + resampler live in region_views (shared with the renderer
# and inference). region_views does NOT import prompts, so this is import-safe.
from region_views import POLY_N, resample_polygon

# --- vocabulary (mirrors rewards.py) ---------------------------------------
REGIONS = [
    "Head", "Torso-Front", "Torso-Back",
    "Arm-Right", "Arm-Left", "Leg-Right", "Leg-Left",
]
INJURY_SET = {"None", "Open", "Closed", "Burn", "Amputation"}
NOT_ASSESSABLE = "not_assessable"

# region descriptions come straight from the annotation tool's crop_dir text
REGION_DEFS = {
    "Head":        "head and neck",
    "Torso-Front": "front of torso (anterior trunk, abdomen, shoulders, hips)",
    "Torso-Back":  "back of torso (posterior trunk, shoulders, hips)",
    "Arm-Right":   "right arm and hand (excluding shoulder)",
    "Arm-Left":    "left arm and hand (excluding shoulder)",
    "Leg-Right":   "right leg and foot (excluding hip)",
    "Leg-Left":    "left leg and foot (excluding hip)",
}

INJURY_DEFS = {
    "None":       "no visible injury on this region",
    "Open":       "open wound: broken skin, laceration, penetrating trauma, active bleeding",
    "Closed":     "closed injury: bruising, swelling, or deformity with intact skin",
    "Burn":       "thermal, chemical, or electrical burn",
    "Amputation": "partial or complete loss of a limb or extremity",
    "not_assessable": "the region is not visible enough to judge whether it is injured",
}

VISIBILITY_DEFS = {
    "visible":  "the whole region is in view and can be assessed",
    "partial":  "the region is partly occluded or partly out of frame",
    "occluded": "the region is hidden, turned away, or out of frame and cannot be assessed",
}

# left/right are the CASUALTY's own left/right, not the viewer's.
SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model. You are shown a cropped image "
    "of one casualty's whole body. Assess seven anatomical regions of that casualty "
    "for injury and visibility. 'Left' and 'right' always refer to the casualty's own "
    "left and right, not the viewer's. Report only what is visible in the image; do "
    "not guess about regions you cannot see."
)


def _region_block() -> str:
    return "\n".join(f"  - {r}: {REGION_DEFS[r]}" for r in REGIONS)


def _injury_block() -> str:
    order = ["None", "Open", "Closed", "Burn", "Amputation", "not_assessable"]
    return "\n".join(f"  - {k}: {INJURY_DEFS[k]}" for k in order)


def _visibility_block() -> str:
    return "\n".join(f"  - {k}: {VISIBILITY_DEFS[k]}" for k in ["visible", "partial", "occluded"])


_EXAMPLE = {
    "regions": [
        {"region": "Head", "bbox": [0.41, 0.05, 0.62, 0.24], "injury": "None", "visibility": "visible"},
        {"region": "Torso-Front", "bbox": [0.35, 0.24, 0.68, 0.55], "injury": "Open", "visibility": "visible"},
        {"region": "Torso-Back", "bbox": None, "injury": "not_assessable", "visibility": "occluded"},
        {"region": "Arm-Right", "bbox": [0.20, 0.26, 0.40, 0.60], "injury": "None", "visibility": "partial"},
        {"region": "Arm-Left", "bbox": [0.64, 0.26, 0.85, 0.60], "injury": "None", "visibility": "visible"},
        {"region": "Leg-Right", "bbox": [0.30, 0.55, 0.52, 0.95], "injury": "Amputation", "visibility": "visible"},
        {"region": "Leg-Left", "bbox": [0.50, 0.55, 0.72, 0.95], "injury": "None", "visibility": "visible"},
    ]
}


USER_PROMPT = f"""Assess the casualty in this image. Examine each of these seven regions:
{_region_block()}

For every region report:
  bbox        : [x1, y1, x2, y2] as fractions of the crop width/height in [0, 1],
                3 decimals, top-left then bottom-right. Use null if you cannot
                locate the region (occluded or out of frame).
  injury      : one of
{_injury_block()}
  visibility  : one of
{_visibility_block()}

Output ONE JSON object and nothing after it, with a "regions" array holding all
seven regions in this exact order: {", ".join(REGIONS)}.
You may reason first inside a single <think>...</think> block before the JSON.

Example of the required JSON shape (values are illustrative only):
{json.dumps(_EXAMPLE, indent=1)}"""


# --- message assembly (Qwen3-VL chat format) -------------------------------

def build_messages() -> list:
    """Chat messages for one sample, TEXT ONLY (used for TRAINING).

    The image is NOT embedded here. TRL's GRPO/SFT trainer takes the image from
    the dataset's separate `image` column and injects it into the first user
    turn via prepare_multimodal_messages(prompt, images=[img]). Embedding it
    here too would double the image. Keep user content a plain string so the
    trainer's placeholder injection fires.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]


def build_inference_messages(image_ref) -> list:
    """Chat messages for INFERENCE — identical text to training, image embedded.

    `image_ref` is a PIL image, a file path, or a URL (whatever the Qwen
    processor accepts). Use this when calling the merged model directly with
    transformers/vLLM; the prompt text is exactly the same SYSTEM/USER prompt
    the model was trained on, so there is no train/inference drift.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image_ref},
            {"type": "text", "text": USER_PROMPT},
        ]},
    ]


# --- PER-REGION task (single-label) ----------------------------------------
# The framing sweep showed the region-crop model's win over the whole-body
# model came NOT from cropping but from three things the whole-body task cannot
# have: a single-label target, ~all of the loss landing on the one injury
# token instead of ~1/7 of it, and per-CLASS balancing (impossible when one
# example carries seven labels and a within-frame None majority). Asking about
# ONE region per example delivers all three while KEEPING the box, so
# localization stays load-bearing. Output schema is still {"regions":[...]} with
# a single element, so rewards.parse_prediction and every reward func are
# unchanged — they already match region-by-region.

SINGLE_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model. You are shown a cropped image "
    "of one casualty's whole body. You will be asked about ONE anatomical region of "
    "that casualty. Assess only that region for injury and visibility. 'Left' and "
    "'right' always refer to the casualty's own left and right, not the viewer's. "
    "Report only what is visible in the image; do not guess about a region you "
    "cannot see."
)


def _single_user_prompt(region: str) -> str:
    return f"""Assess ONLY the following region of the casualty in this image:
  - {region}: {REGION_DEFS[region]}

Report:
  bbox        : [x1, y1, x2, y2] as fractions of the crop width/height in [0, 1],
                3 decimals, top-left then bottom-right. Use null if you cannot
                locate the region (occluded or out of frame).
  injury      : one of
{_injury_block()}
  visibility  : one of
{_visibility_block()}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "bbox": [x1, y1, x2, y2], "injury": "...", "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""


def build_messages_region(region: str) -> list:
    """Text-only chat messages for TRAINING one single-region example.

    Same image-injection contract as build_messages(): the image comes from the
    dataset's separate `image` column, not embedded here."""
    return [
        {"role": "system", "content": SINGLE_SYSTEM_PROMPT},
        {"role": "user", "content": _single_user_prompt(region)},
    ]


def build_inference_messages_region(image_ref, region: str) -> list:
    """INFERENCE messages for one region — identical text to training, image in."""
    return [
        {"role": "system", "content": SINGLE_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image_ref},
            {"type": "text", "text": _single_user_prompt(region)},
        ]},
    ]


def build_target_region(row: dict, region: str, decimals: int = 3) -> str:
    """Gold JSON completion for ONE region — same schema, single-element array.

    Unseen / indeterminate regions collapse to null-bbox + not_assessable +
    occluded, exactly as build_target does for the whole-body form."""
    by_name = {rg.get("region"): rg for rg in row["regions"]}
    rg = by_name.get(region, {})
    bbox = ([round(float(v), decimals) for v in rg["bbox"]]
            if (rg.get("annotated") and rg.get("bbox")) else None)
    inj = rg.get("injury")
    if inj not in INJURY_SET:
        inj = NOT_ASSESSABLE
    vis = rg.get("visibility") if rg.get("visibility") in {"visible", "partial", "occluded"} else "occluded"
    return json.dumps({"regions": [
        {"region": region, "bbox": bbox, "injury": inj, "visibility": vis}]})


# ===========================================================================
# SELF-CONTAINED TWO-PASS SCHEME (polygon + two-view injury)
# ===========================================================================
# The retrain drops DensePose's REGION role: the VLM predicts its own region
# bbox AND polygon, then re-reads a region-isolated (darkened-outside-polygon)
# view to judge injury. Two tasks, two stages:
#   * GEOMETRY (pass 1, single image): per region -> {region, bbox, polygon,
#     visibility}. No injury. Trained in L1 (ViT+projector) where localization
#     lives.
#   * INJURY   (pass 2, TWO images: full crop + region-isolated darkened crop):
#     per region -> {region, injury, visibility}. Trained in L2 (decoder LoRA,
#     scoped to the late lexicalization layers) where the class word is formed.
# The final per-region record downstream is the MERGE of the two.

POLYGON_HELP = (
    f"polygon     : the region's outline as EXACTLY {POLY_N} [x, y] points, each a "
    "fraction of the\n                crop width/height in [0, 1], 3 decimals, traced "
    "in order around\n                the region. Use null if you cannot locate the region."
)


def _poly_from_region(rg: dict, decimals: int = 3):
    """Gold polygon for a region -> fixed-POLY_N resampled points, or None."""
    if not (rg.get("annotated") and rg.get("polygon")):
        return None
    return resample_polygon(rg["polygon"], POLY_N, decimals)


# --- GEOMETRY task (pass 1): bbox + polygon + visibility, NO injury ---------

GEOM_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model. You are shown a cropped image "
    "of one casualty's whole body. You will be asked to LOCATE one anatomical region "
    "of that casualty: give its bounding box and its outline polygon, and say how "
    "visible it is. 'Left' and 'right' always refer to the casualty's own left and "
    "right, not the viewer's. Do not judge injury here. Report only what is visible; "
    "use null for a region you cannot see."
)


def _geom_user_prompt(region: str) -> str:
    return f"""Locate ONLY the following region of the casualty in this image:
  - {region}: {REGION_DEFS[region]}

Report:
  bbox        : [x1, y1, x2, y2] as fractions of the crop width/height in [0, 1],
                3 decimals, top-left then bottom-right. Use null if you cannot
                locate the region (occluded or out of frame).
  {POLYGON_HELP}
  visibility  : one of
{_visibility_block()}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "bbox": [x1, y1, x2, y2], "polygon": [[x, y], ... {POLY_N} pts], "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""


def build_messages_geometry(region: str) -> list:
    return [
        {"role": "system", "content": GEOM_SYSTEM_PROMPT},
        {"role": "user", "content": _geom_user_prompt(region)},
    ]


def build_target_geometry(row: dict, region: str, decimals: int = 3) -> str:
    """Gold pass-1 completion for ONE region: bbox + polygon + visibility."""
    by_name = {rg.get("region"): rg for rg in row["regions"]}
    rg = by_name.get(region, {})
    bbox = ([round(float(v), decimals) for v in rg["bbox"]]
            if (rg.get("annotated") and rg.get("bbox")) else None)
    poly = _poly_from_region(rg, decimals)
    vis = rg.get("visibility") if rg.get("visibility") in {"visible", "partial", "occluded"} else "occluded"
    return json.dumps({"regions": [
        {"region": region, "bbox": bbox, "polygon": poly, "visibility": vis}]})


# --- INJURY task (pass 2): TWO images (full + region-isolated) -> injury ----

INJURY_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model. You are shown TWO images of the "
    "SAME casualty: first the full body crop for context, then the same crop with "
    "everything OUTSIDE one anatomical region dimmed so that region is isolated. Judge "
    "the injury of that isolated region, using the full crop only for context. 'Left' "
    "and 'right' always refer to the casualty's own left and right, not the viewer's."
)


def _injury_user_prompt(region: str) -> str:
    return f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

Assess the injury of ONLY that region:
  injury      : one of
{_injury_block()}
  visibility  : one of
{_visibility_block()}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "injury": "...", "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""


# --- INJURY prompt v2 (2026-10-03, for the NEXT training run) ----------------
# v1 above is what every existing checkpoint (live gold_all, augmild) was trained on and
# stays the default, so their inference is unchanged. v2 keeps the v1 wording and output
# schema and ADDS visual cues aimed at the failure modes seen on the fcb_laptop / test30
# runs: Burn read as Open (and missed burns that are just reddish/pinkish dry skin),
# Closed never detected (0/6), amputations missed when the limb simply ends, healthy
# regions flagged from red clothing / gear / glare, and sensitivity to lighting & blur.
# Select with set_prompt_version("v2") (qwen_train --prompt v2, deploy_qwen --prompt v2;
# eval_casualty_qwen reads it from the adapter run's args.json).
PROMPT_VERSIONS = ("v1", "v2")
PROMPT_VERSION = "v1"


def set_prompt_version(v: str) -> None:
    global PROMPT_VERSION
    if v not in PROMPT_VERSIONS:
        raise ValueError(f"prompt version {v!r} not in {PROMPT_VERSIONS}")
    PROMPT_VERSION = v


INJURY_DEFS_V2 = {
    "None": "no visible injury on this region: normal, intact skin (or intact clothing) with "
            "its usual colour",
    "Open": "open wound: the skin is BROKEN -- laceration, cut, gash, puncture, penetrating or "
            "gunshot wound, exposed tissue or bone; dark-red or bright-red blood at the "
            "wound edges, blood flowing, pooling or soaking clothing / a dressing",
    "Closed": "closed injury with the skin INTACT: bruising (purple, blue, dark red or "
              "yellow-green patches), visible swelling, or deformity -- a limb bent at the "
              "wrong angle or out of its normal shape -- with no break in the skin. "
              "Something that clearly looks like an injury but does not fit Open, Burn "
              "or Amputation is most likely Closed",
    "Burn": "thermal, chemical, or electrical burn: a patch of DISCOLOURED skin rather than a "
            "cut -- reddish or pinkish, dry or matte skin, often with blisters, peeling or "
            "flaking skin, waxy white, leathery, or charred brown/black areas; edges follow "
            "an irregular patch, with no deep gash and little or no flowing blood",
    "Amputation": "partial or complete loss of a limb or extremity: the limb ENDS ABRUPTLY "
                  "where it should continue -- a missing hand, foot, forearm or lower leg, a "
                  "short limb compared with the other side, a rounded or bandaged stump, "
                  "often with a tourniquet or blood-soaked dressing at the end",
    "not_assessable": "the region is not visible enough to judge whether it is injured",
}

INJURY_GUIDE_V2 = """How to decide:
  - Injuries in these images are realistic makeup / moulage on a person; judge them as
    if real.
  - Judge Open and Burn by COLOUR and TEXTURE, not by shine. A burn is DISCOLOURED
    skin (red/pink, dry, blistered, peeling or charred) over an area; an open wound is
    a BREAK in the skin -- a cut, hole or torn edge with blood. Shininess can hint at
    wet blood, but it is only a weak clue: glare and sweat make healthy or burned skin
    shine too, and a dry-looking wound can still be Open. Reddish or pinkish dry skin
    without a cut is a Burn, not Open and not None.
  - Closed: look for bruise-coloured skin, swelling, or a limb shape that is wrong,
    with the skin still intact. If something clearly looks like an injury but does
    not fit Open, Burn or Amputation, it is most likely Closed.
  - Amputation: follow the limb to its end; if it stops short (no hand / no foot, a
    stump, a dressing or tourniquet where the limb ends) it is an Amputation, even
    when there is little blood.
  - Not injuries: red, orange or brown clothing, straps, gloves, equipment, the
    ground, shadows, light glare or shine on skin, and blood that has only dripped or
    smeared onto this region from a wound elsewhere.
  - Image quality: the photo may be dark, overexposed, low-contrast, blurry or
    compressed. Look past lighting and blur and judge the colour and texture of the
    skin itself; do not call an injury None only because the image is poor.
  - Use the second (isolated) image to decide WHICH region the injury is on, and the
    first (full) image to see the injury clearly and in context."""

INJURY_SYSTEM_PROMPT_V2 = (
    INJURY_SYSTEM_PROMPT + " Look carefully for subtle injuries: burns can be just a "
    "reddish or pinkish dry patch of skin, and an amputation can be a limb that simply "
    "ends too early."
)


def _injury_block_v2() -> str:
    order = ["None", "Open", "Closed", "Burn", "Amputation", "not_assessable"]
    return "\n".join(f"  - {k}: {INJURY_DEFS_V2[k]}" for k in order)


def _injury_user_prompt_v2(region: str) -> str:
    return f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

Assess the injury of ONLY that region:
  injury      : one of
{_injury_block_v2()}
  visibility  : one of
{_visibility_block()}

{INJURY_GUIDE_V2}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "injury": "...", "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""


def build_messages_injury(region: str, version: str | None = None) -> list:
    if (version or PROMPT_VERSION) == "v2":
        return [
            {"role": "system", "content": INJURY_SYSTEM_PROMPT_V2},
            {"role": "user", "content": _injury_user_prompt_v2(region)},
        ]
    return [
        {"role": "system", "content": INJURY_SYSTEM_PROMPT},
        {"role": "user", "content": _injury_user_prompt(region)},
    ]


def build_target_injury(row: dict, region: str) -> str:
    """Gold pass-2 completion for ONE region: injury + visibility only."""
    by_name = {rg.get("region"): rg for rg in row["regions"]}
    rg = by_name.get(region, {})
    inj = rg.get("injury")
    if inj not in INJURY_SET:
        inj = NOT_ASSESSABLE
    vis = rg.get("visibility") if rg.get("visibility") in {"visible", "partial", "occluded"} else "occluded"
    return json.dumps({"regions": [
        {"region": region, "injury": inj, "visibility": vis}]})


# --- SFT target: the gold completion, same schema the reward parses --------

def build_target(row: dict, decimals: int = 3) -> str:
    """Deterministic gold JSON string for one dataset row, for SFT.

    Unseen regions (annotated == False, or Indeterminate injury) collapse to
    the not_assessable / occluded / null-bbox form the model should imitate.
    """
    out = []
    by_name = {rg.get("region"): rg for rg in row["regions"]}
    for name in REGIONS:
        rg = by_name.get(name, {})
        annotated = rg.get("annotated") and rg.get("bbox")
        if annotated:
            bbox = [round(float(v), decimals) for v in rg["bbox"]]
        else:
            bbox = None
        inj = rg.get("injury")
        if inj not in INJURY_SET:          # not_assessable / Indeterminate / missing
            inj = NOT_ASSESSABLE
        vis = rg.get("visibility") if rg.get("visibility") in {"visible", "partial", "occluded"} else "occluded"
        out.append({"region": name, "bbox": bbox, "injury": inj, "visibility": vis})
    return json.dumps({"regions": out})


# --- dataset record for TRL --------------------------------------------------

def build_record(row: dict, image_key: str = "image_local") -> dict:
    """One TRL-ready record.

    `image` holds the file PATH; the training script casts that column to
    datasets.Image() so it loads lazily to PIL. `regions` is JSON-encoded so
    the (null-or-list) bboxes don't trip datasets' schema inference; the reward
    parser decodes it. `prompt` is text-only (see build_messages).
    """
    return {
        "prompt": build_messages(),
        "image": row[image_key],
        "regions": json.dumps(row["regions"]),
        "target": build_target(row),
        "session_id": row.get("session_id"),
        "fold": row.get("fold"),
    }


# --- VERIFY task (frame checker): yes/no on ONE claimed injury --------------
# Same two images as the injury task. The classifier says "this region is <injury>";
# the checker answers whether the isolated region really shows it. Used to veto
# unsupported injury claims before the vote (deploy_qwen.py --verify-urls).

VERIFY_CLAIMS = ["Open", "Closed", "Burn", "Amputation"]

VERIFY_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model that CHECKS one injury claim. You "
    "are shown TWO images of the SAME casualty: first the full body crop for context, "
    "then the same crop with everything OUTSIDE one anatomical region dimmed so that "
    "region is isolated. Answer yes only if the isolated region itself clearly shows "
    "the claimed injury; answer no if the region looks uninjured, shows a different "
    "kind of injury, or the evidence is outside the region. 'Left' and 'right' always "
    "refer to the casualty's own left and right, not the viewer's."
)


def _verify_user_prompt(region: str, injury: str, version: str) -> str:
    defs = INJURY_DEFS_V2 if version == "v2" else INJURY_DEFS
    return f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

Claim: the casualty's {region} shows a {injury} injury ({defs[injury]}).

Is the claim correct for the isolated region?
Output ONE JSON object and nothing after it: {{"answer": "yes"}} or {{"answer": "no"}}"""


def build_messages_verify(region: str, injury: str, version: str | None = None) -> list:
    if injury not in VERIFY_CLAIMS:
        raise ValueError(f"verify claim must be one of {VERIFY_CLAIMS}, got {injury!r}")
    return [
        {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
        {"role": "user", "content": _verify_user_prompt(region, injury,
                                                        version or PROMPT_VERSION)},
    ]


def build_target_verify(yes: bool) -> str:
    return json.dumps({"answer": "yes" if yes else "no"})


# --- TYPE task (auxiliary SFT task): WHICH injury, given that there is one ----
# Same two images as the injury task, asked only on regions whose gold label is an
# injury. The classifier already separates injured from healthy regions well; its
# errors are between injury types (Closed read as Burn, Burn read as Open). This task
# supervises that choice alone, sampled evenly over the four types and over casualties
# (qwen_train.py --type-per-class). Its answer key differs from the injury task's, so
# inference prompts and parsing are unchanged.

TYPE_CLASSES = ["Open", "Closed", "Burn", "Amputation"]

TYPE_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model that names the TYPE of an injury. "
    "You are shown TWO images of the SAME casualty: first the full body crop for "
    "context, then the same crop with everything OUTSIDE one anatomical region dimmed "
    "so that region is isolated. The isolated region is injured. 'Left' and 'right' "
    "always refer to the casualty's own left and right, not the viewer's."
)


def _type_user_prompt(region: str, version: str) -> str:
    defs = INJURY_DEFS_V2 if version == "v2" else INJURY_DEFS
    block = "\n".join(f"  - {k}: {defs[k]}" for k in TYPE_CLASSES)
    return f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

The casualty's {region} is injured. Which type of injury does it show? One of
{block}

Output ONE JSON object and nothing after it: {{"injury_type": "..."}}"""


def build_messages_type(region: str, version: str | None = None) -> list:
    return [
        {"role": "system", "content": TYPE_SYSTEM_PROMPT},
        {"role": "user", "content": _type_user_prompt(region, version or PROMPT_VERSION)},
    ]


def build_target_type(injury: str) -> str:
    if injury not in TYPE_CLASSES:
        raise ValueError(f"type target must be one of {TYPE_CLASSES}, got {injury!r}")
    return json.dumps({"injury_type": injury})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="export/region_reward_dataset.folds.jsonl")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()

    if args.show_prompt:
        print("===== SYSTEM =====\n" + SYSTEM_PROMPT)
        print("\n===== USER =====\n" + USER_PROMPT)

    try:
        row = json.loads(open(args.data).readline())
        print("\n===== TARGET (row 0) =====")
        print(build_target(row))
    except FileNotFoundError:
        print(f"\n(no {args.data}; run make_splits.py to generate it)")
