"""Frames -> verdict: the frame vote, per-class confidence and --decide conf."""

import collections

from vocab import (ASSESSABLE_VIS, CLASSES, INJURY_SET, NOT_ASSESSABLE,
                   PARTIAL_NONE_WEIGHT, REGIONS, SEVERITY)


def _vote_weight(injury: str, visibility: str) -> float:
    if visibility not in ASSESSABLE_VIS:
        return 0.0
    if visibility == "partial" and injury == "None":
        return PARTIAL_NONE_WEIGHT
    return 1.0


def aggregate(per_frame, none_weight: float = 1.0, min_injury_frames: int = 1) -> dict:
    """Collapse a casualty's frames to one verdict per region.

    The most-voted label wins, counting only frames that could see the region. A None
    reading counts `none_weight` of an injury reading (< 1: an injury seen from only some
    angles is not outvoted by the frames that did not see it), and an injury needs
    `min_injury_frames` frames to be eligible. A tie goes to the more severe label. If no
    frame could see the region the verdict is not_assessable."""
    out = {}
    for name in REGIONS:
        pairs = [(f["regions"][name], (f.get("region_area") or {}).get(name),
                  bool(f.get("region_area")))
                 for f in per_frame if f.get("regions") and name in f["regions"]]
        seen = [r for r, _, _ in pairs]
        votes: collections.Counter = collections.Counter()   # label -> frames
        tally: dict = collections.defaultdict(float)         # label -> weight
        n_occluded = n_contradictory = n_dp_absent = 0
        for r, darea, area_known in pairs:
            scored = r.get("injury") in SEVERITY
            if r.get("visibility") not in ASSESSABLE_VIS:
                n_occluded += 1
                if scored:
                    n_contradictory += 1
                continue
            if not scored:            # saw it but declined to judge
                continue
            # the gallery picker recorded region areas for this frame but not this region
            if area_known and darea is None:
                n_dp_absent += 1
            votes[r["injury"]] += 1
            tally[r["injury"]] += _vote_weight(r["injury"], r.get("visibility")) * (
                none_weight if r["injury"] == "None" else 1.0)

        if not votes:
            out[name] = {"injury": NOT_ASSESSABLE, "visibility": "occluded",
                         "n_frames": len(seen), "n_assessable": 0,
                         "n_occluded": n_occluded, "n_contradictory": n_contradictory,
                         "votes": {}, "basis": "no frame could assess this region"}
            continue

        elig = {lab: v for lab, v in tally.items()
                if lab == "None" or votes[lab] >= min_injury_frames}
        if not elig:
            elig = {"None": 0.0}
        top = max(elig.values())
        tied = [lab for lab, v in elig.items() if v == top]
        winner = max(tied, key=lambda lab: SEVERITY.index(lab))
        basis = "plurality over frames that could see it" + (
            " (tie broken by severity)" if len(tied) > 1 else "") + (
            f" (None x{none_weight:g})" if none_weight != 1.0 else "") + (
            f" (injury needs >={min_injury_frames} frames)" if min_injury_frames > 1 else "")
        vis = next((r.get("visibility") for r in seen
                    if r.get("injury") == winner and r.get("visibility") == "visible"),
                   next((r.get("visibility") for r in seen
                         if r.get("injury") == winner
                         and r.get("visibility") in ASSESSABLE_VIS), None))
        rec = {"injury": winner, "visibility": vis,
               "n_frames": len(seen), "n_assessable": sum(votes.values()),
               "n_occluded": n_occluded, "n_contradictory": n_contradictory,
               "n_dp_absent": n_dp_absent,
               "votes": dict(votes.most_common()), "basis": basis}
        if any(abs(tally[k] - votes[k]) > 1e-9 for k in votes):
            rec["weighted"] = {k: round(v, 2) for k, v in
                               sorted(tally.items(), key=lambda kv: -kv[1])}
        out[name] = rec
    return out


def add_confidence(agg, per_frame):
    """agg[region]["conf"] = mean per-class probability over the frames that VOTED on the
    region: how strongly Qwen leaned to each class."""
    for region, a in agg.items():
        ps = [f["regions"][region]["probs"] for f in per_frame
              if f["regions"].get(region, {}).get("probs")
              and f["regions"][region].get("injury") in INJURY_SET]
        if ps:
            a["conf"] = {c: round(sum(p[c] for p in ps) / len(ps), 3) for c in CLASSES}


def decide_by_conf(agg):
    """--decide conf: each region's verdict = the class with the highest MEAN probability
    over the frames that voted. The vote's answer is kept as "plurality_injury"."""
    for a in agg.values():
        c = a.get("conf")
        if c:
            a["plurality_injury"] = a.get("injury")
            a["injury"] = max(CLASSES, key=lambda k: c.get(k, 0.0))
            a["decided_by"] = "conf"
    return agg


def reported_injury(injury: str, strict_na: bool = False) -> str:
    """The label in the FINAL output: not_assessable is reported as None (the ground-truth
    vocabulary has no code for "could not assess") unless strict_na."""
    if injury == NOT_ASSESSABLE and not strict_na:
        return "None"
    return injury


def torso_summary(per_frame) -> dict:
    """A casualty's frames -> how its torso lay: the facing most frames saw ("mixed" on a tie,
    None when no frame segmented a torso) + the count per facing ("unknown" = no torso)."""
    n = collections.Counter((f.get("torso") or {}).get("facing") or "unknown" for f in per_frame)
    known = [kv for kv in n.most_common() if kv[0] != "unknown"]
    facing = None
    if known:
        facing = "mixed" if len(known) > 1 and known[0][1] == known[1][1] else known[0][0]
    return {"facing": facing, "frames": dict(n)}
