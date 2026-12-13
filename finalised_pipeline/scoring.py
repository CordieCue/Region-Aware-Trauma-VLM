"""Ground truth + scoring: the acceptable Final Score T/(T+F+M), per-class P/R/F1,
per-region accuracy, laterality and the confusion matrix."""

from __future__ import annotations

import collections
import csv
from pathlib import Path
from typing import Optional

from verdict import reported_injury
from vocab import (AREAS, CODE_TO_INJURY, INJURY_ORDER, INJURY_SET, INJURY_TO_CODE,
                   LATERAL_PAIRS, NON_LATERAL, NOT_ASSESSABLE, REGION_TO_GT_COL, REGIONS)


_ID_FIELDS = ("video_id", "casualty_id", "id")


def _norm_id(raw: str) -> str:
    s = (raw or "").strip().strip('"').strip()
    return s.replace(",mp4", ".mp4").replace(",MP4", ".MP4")


def load_gt(csv_path: str) -> dict:
    """Keyed by the id AND its stem, so "9.mp4" and "9" both match."""
    gt: dict = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        id_field = next((c for c in _ID_FIELDS if c in fields), fields[0] if fields else None)
        if id_field is None:
            print(f"!! {csv_path} has no header/columns: no GT loaded")
            return gt
        if id_field != "video_id":
            print(f"   GT id column: '{id_field}' (not 'video_id')")
        for row in reader:
            vid = _norm_id(row.get(id_field, ""))
            if not vid:
                continue
            gt[vid] = row
            gt[Path(vid).stem] = row
    print(f"loaded GT for {len({id(v) for v in gt.values()})} videos from {csv_path}")
    return gt


def gt_code(gt_row, region: str) -> Optional[int]:
    """Injury code of a region; accepts 'trauma_<x>' and bare '<x>' column names."""
    if not gt_row:
        return None
    col = REGION_TO_GT_COL[region]
    bare = col[len("trauma_"):] if col.startswith("trauma_") else col
    for c in (col, bare):
        if c in gt_row:
            try:
                return int(gt_row[c])
            except (TypeError, ValueError):
                return None
    return None


def acceptable_score(agg, gt_row):
    """-> {"T", "F", "M"} for one casualty (agg may be None). Per body area: an injury of
    the right type on either side is True; a wrong type is one False; an injury flagged
    with nothing there is False; an injury not flagged is Missed."""
    T = F = M = 0
    for area in AREAS:
        g, p = [], []
        for r in area:
            c = gt_code(gt_row, r)
            if c is None:
                continue
            gi = CODE_TO_INJURY.get(c, "None")
            pi = reported_injury(agg[r]["injury"]) if agg and r in agg else "None"
            if gi != "None":
                g.append((r, gi))
            if pi in INJURY_SET and pi != "None":
                p.append((r, pi))
        for same_side in (True, False):          # same side + type, then other side + type
            for gx in list(g):
                for px in p:
                    if px[1] == gx[1] and (px[0] == gx[0]) == same_side:
                        g.remove(gx); p.remove(px); T += 1
                        break
        for same_side in (True, False):          # wrong type in the area: one F for both
            for gx in list(g):
                for px in p:
                    if (px[0] == gx[0]) == same_side:
                        g.remove(gx); p.remove(px); F += 1
                        break
        F += len(p)
        M += len(g)
    return {"T": T, "F": F, "M": M}


def acceptable_str(s):
    d = s["T"] + s["F"] + s["M"]
    return (f"Acceptable True {s['T']} | False {s['F']} | Missed {s['M']} | "
            + (f"Score {s['T']}/{d} = {s['T'] / d:.3f}" if d else
               "Score - (no injury in GT and none flagged: correct, adds nothing to the total)"))


def acceptable_total(aggs, gt):
    """aggs: {video_id: agg or None}; only casualties present in gt are scored."""
    per, tot = {}, {"T": 0, "F": 0, "M": 0}
    for vid, agg in aggs.items():
        g = gt.get(vid) or gt.get(_norm_id(vid))
        if not g:
            continue
        per[vid] = acceptable_score(agg, g)
        for k in tot:
            tot[k] += per[vid][k]
    d = tot["T"] + tot["F"] + tot["M"]
    tot["score"] = round(tot["T"] / d, 4) if d else None
    return tot, per


def _cells(results, gt, strict_na):
    for res in results:
        g = gt.get(res["video_id"]) or gt.get(Path(res["video_id"]).stem)
        if not g or not res["aggregate"]:
            continue
        for r in REGIONS:
            true = gt_code(g, r)
            if true is None:
                continue
            pred = INJURY_TO_CODE.get(reported_injury(res["aggregate"][r]["injury"], strict_na))
            yield res["video_id"], r, true, pred


def _per_region_report(results, gt, strict_na):
    stats = collections.defaultdict(lambda: [0, 0])
    for _, r, true, pred in _cells(results, gt, strict_na):
        stats[r][1] += 1
        stats[r][0] += int(pred is not None and pred == true)
    if not stats:
        return
    print("\n  per-region accuracy")
    for r in REGIONS:
        c, n = stats[r]
        if n:
            print(f"    {r:12s} {c}/{n} = {c/n:.3f}")


def _laterality_report(results, gt, strict_na):
    """Only left/right pairs whose GT labels DIFFER can expose a side swap."""
    by_video: dict = collections.defaultdict(dict)
    for vid, r, true, pred in _cells(results, gt, strict_na):
        by_video[vid][r] = (true, pred)
    informative = same_label = side_correct = side_swapped = other = 0
    lat = [0, 0]
    for regions in by_video.values():
        for right, left in LATERAL_PAIRS:
            if right not in regions or left not in regions:
                continue
            (tr, pr), (tl, pl) = regions[right], regions[left]
            for t, p in ((tr, pr), (tl, pl)):
                lat[1] += 1
                lat[0] += int(p is not None and p == t)
            if tr == tl:
                same_label += 1
                continue
            informative += 1
            as_given = (pr == tr) + (pl == tl)
            swapped = (pr == tl) + (pl == tr)
            if as_given == 2:
                side_correct += 1
            elif swapped == 2:
                side_swapped += 1
            else:
                other += 1
    nl = [0, 0]
    for regions in by_video.values():
        for r in NON_LATERAL:
            if r in regions:
                t, p = regions[r]
                nl[1] += 1
                nl[0] += int(p is not None and p == t)
    print("\n  laterality")
    if lat[1]:
        print(f"    lateral-region cells      : {lat[0]}/{lat[1]} = {lat[0]/lat[1]:.3f}")
    if nl[1]:
        print(f"    non-lateral cells         : {nl[0]}/{nl[1]} = {nl[0]/nl[1]:.3f}")
    print(f"    pairs with same GT label  : {same_label}  (a swap here is invisible)")
    if not informative:
        print("    pairs with DIFFERING GT   : 0  — this set cannot test laterality")
        return
    print(f"    pairs with DIFFERING GT   : {informative}  (only these can expose a swap)")
    print(f"      side-correct            : {side_correct} ({100*side_correct/informative:.0f}%)")
    print(f"      SIDE-SWAPPED            : {side_swapped} ({100*side_swapped/informative:.0f}%)")
    print(f"      wrong either way        : {other} ({100*other/informative:.0f}%)")


def score(results, gt, strict_na: bool = False):
    """Per-class precision/recall/F1, macro-F1 over the injury classes, per-region accuracy,
    laterality and the confusion matrix. not_assessable is scored as None unless strict_na.
    -> {"cells", "accuracy", "macro_f1"} (None when nothing overlaps the GT)."""
    confusion = collections.defaultdict(lambda: collections.defaultdict(int))
    n_cells = n_correct = n_unassessed = 0
    fn_unassessed = collections.defaultdict(int)
    for res in results:
        g = gt.get(res["video_id"]) or gt.get(Path(res["video_id"]).stem)
        if not g or not res["aggregate"]:
            continue
        for r in REGIONS:
            true = gt_code(g, r)
            if true is None:
                continue
            n_cells += 1
            raw = res["aggregate"][r]["injury"]
            if raw == NOT_ASSESSABLE:
                n_unassessed += 1
            pred = INJURY_TO_CODE.get(reported_injury(raw, strict_na))
            if pred is None:                 # strict_na only
                fn_unassessed[true] += 1
                continue
            confusion[true][pred] += 1
            n_correct += int(true == pred)
    if n_cells == 0:
        print("\nno overlapping (video, region) cells to score — check --gt keys")
        return None

    n_scored = n_cells - sum(fn_unassessed.values())
    print("\n==== scored against ground truth ====")
    print(f"  cells                 : {n_cells}")
    if strict_na:
        print(f"  assessed by the model : {n_scored} "
              f"({100*n_scored/n_cells:.0f}% coverage, {n_unassessed} not_assessable "
              f"scored as misses)")
        if n_scored:
            print(f"  accuracy (assessed)   : {n_correct}/{n_scored} = {n_correct/n_scored:.3f}")
        print(f"  accuracy (all cells)  : {n_correct}/{n_cells} = {n_correct/n_cells:.3f}")
    else:
        print(f"  accuracy              : {n_correct}/{n_cells} = {n_correct/n_cells:.3f}")
        if n_unassessed:
            print(f"  NOTE: {n_unassessed}/{n_cells} cells were not_assessable and are "
                  f"counted as `none` (--strict-na to score them as misses)")

    print("\n  per-class precision / recall / F1")
    f1s = []
    for c in INJURY_ORDER:
        tp = confusion[c][c]
        fp = sum(confusion[t][c] for t in INJURY_ORDER if t != c)
        fn = sum(confusion[c][p] for p in INJURY_ORDER if p != c) + fn_unassessed[c]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"    {CODE_TO_INJURY[c]:11s} P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}  "
              f"(support={tp + fn})")
        if c != 4:                      # macro excludes `none`
            f1s.append(f1)
    macro = sum(f1s) / len(f1s) if f1s else 0.0
    print(f"\n  macro-F1 over injury classes (excl. none): {macro:.3f}")

    _per_region_report(results, gt, strict_na)
    _laterality_report(results, gt, strict_na)

    print("\n  confusion (rows=true, cols=pred)")
    header = "".join(f"{CODE_TO_INJURY[c][:4]:>7s}" for c in INJURY_ORDER)
    print(f"    {'':11s}{header}" + (f"{'na':>7s}" if strict_na else ""))
    for t in INJURY_ORDER:
        cells = "".join(f"{confusion[t][p]:>7d}" for p in INJURY_ORDER)
        print(f"    {CODE_TO_INJURY[t]:11s}{cells}"
              + (f"{fn_unassessed[t]:>7d}" if strict_na else ""))
    return {"cells": n_cells, "accuracy": n_correct / n_cells, "macro_f1": macro}
