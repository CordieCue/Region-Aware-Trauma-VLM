"""The injury question: the exact prompt text the model was trained on (v1) and v2, plus
the answer parser."""

import re

from vocab import CLASSES, NOT_ASSESSABLE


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

INJURY_SYSTEM_PROMPT = (
    "You are a combat-casualty triage vision model. You are shown TWO images of the "
    "SAME casualty: first the full body crop for context, then the same crop with "
    "everything OUTSIDE one anatomical region dimmed so that region is isolated. Judge "
    "the injury of that isolated region, using the full crop only for context. 'Left' "
    "and 'right' always refer to the casualty's own left and right, not the viewer's."
)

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

_INJURY_ORDER_TXT = ["None", "Open", "Closed", "Burn", "Amputation", "not_assessable"]


def _visibility_block() -> str:
    return "\n".join(f"  - {k}: {VISIBILITY_DEFS[k]}" for k in ["visible", "partial", "occluded"])


def _injury_block(defs) -> str:
    return "\n".join(f"  - {k}: {defs[k]}" for k in _INJURY_ORDER_TXT)


def injury_messages(region: str, version: str = "v1"):
    """-> (system text, user text) of the injury question for one region."""
    if version == "v2":
        user = f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

Assess the injury of ONLY that region:
  injury      : one of
{_injury_block(INJURY_DEFS_V2)}
  visibility  : one of
{_visibility_block()}

{INJURY_GUIDE_V2}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "injury": "...", "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""
        return INJURY_SYSTEM_PROMPT_V2, user
    if version != "v1":
        raise ValueError(f"prompt version {version!r} not in ('v1', 'v2')")
    user = f"""The first image is the full crop. The second image is the same crop with
everything outside the casualty's {region} ({REGION_DEFS[region]}) dimmed to isolate it.

Assess the injury of ONLY that region:
  injury      : one of
{_injury_block(INJURY_DEFS)}
  visibility  : one of
{_visibility_block()}

Output ONE JSON object and nothing after it, a "regions" array holding exactly
this one region:
{{"regions": [{{"region": "{region}", "injury": "...", "visibility": "..."}}]}}
You may reason first inside a single <think>...</think> block before the JSON."""
    return INJURY_SYSTEM_PROMPT, user


_INJ_RE = re.compile(r'"injury"\s*:\s*"([^"]+)"')


def parse_injury(text: str):
    m = _INJ_RE.search(text or "")
    if not m:
        return None
    v = m.group(1).strip()
    for c in CLASSES:
        if v.lower() == c.lower():
            return c
    return NOT_ASSESSABLE if "assess" in v.lower() else None
