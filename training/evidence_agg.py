"""Stage 2 of the EVIDENCE-AGGREGATION experiment: re-aggregate the per-frame
evidence saved by qwen_evidence.py. Offline and cheap -- no model is loaded.
The current verdict (infer.aggregate, plurality) is reproduced as `plurality` and
must match the run's own video_predictions.jsonl; nothing in the current
architecture is modified.

WHY: a plurality vote counts "this frame shows no injury" as evidence AGAINST the
injury, even when the frame is looking at the other side of the limb. So the verdict
follows how many frames came from each angle. The methods below make a frame that
could not see the injured surface unable to outvote one that could:

  noisyor        P(region injured) = 1 - prod_frames P_frame(None)   (any-view evidence)
  views          same, but frames are first merged into VIEWS (viewing azimuth within
                 --view-deg of each other, single-link); one vote per view, so six
                 near-identical frames of the healthy side count once
  noisyor_cov    noisyor with each frame's evidence tempered by how much of the region
                 it saw: w = sqrt(area / best area of that region in the casualty)
  views_cov      views + coverage weights (the full proposal)
  max_view       ablation: P(injured) = max over views (no accumulation across views)

In every method a region is injured when P(injured) >= tau; the injury CLASS is the
coverage-weighted argmax of the summed injury-class probabilities. Frames whose greedy
answer is not_assessable abstain, exactly as in the plurality vote.

Per-frame probabilities come from the answer token's log-probs, temperature-scaled:
q = softmax(logp / T). The fine-tuned model is extremely peaked (runner-up classes at
~e^-13), so T is FITTED -- on out-of-fold TRAINING evidence against the frame-level gold
labels (NLL). tau (and the view width) are then chosen on the out-of-fold training
CASUALTIES against their casualty-level ground truth. The test set is never used to
fit anything: `apply` only loads params.json.

  # 1. fit on out-of-fold training evidence
  python evidence_agg.py fit --evidence ev_train_oof \\
      --gt ../data/train_videos/ground_truth.csv --params ev_params.json
  # 2. apply the frozen params to the test evidence
  python evidence_agg.py apply --evidence ev_test_sapiens2ft --params ev_params.json \\
      --gt ../data/test_videos/ground_truth.csv --out ev_test_sapiens2ft/agg
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path

import prompts as P
import infer

CLASSES = ["None", "Open", "Closed", "Burn", "Amputation"]
INJ = CLASSES[1:]
NA = P.NOT_ASSESSABLE
METHODS = ["noisyor", "views", "noisyor_cov", "views_cov", "max_view"]
DEFAULT_PARAMS = Path(__file__).resolve().parent / "ev_params.json"
_NAMES = {c.lower(): c for c in CLASSES}
_NAMES["not_assessable"] = NA


# ---------------------------------------------------------------------------
# reading the evidence out of one vLLM answer (shared by qwen_evidence.py and
# deploy_qwen.py --vote)
# ---------------------------------------------------------------------------
def token_class(tok: str):
    """Map a candidate value token to a class: the token (stripped of quotes/space)
    must be a prefix (>=2 chars) of exactly ONE class name, else it is ambiguous
    ('no' -> None or not_assessable) and ignored."""
    t = tok.strip().strip('"').strip().lower()
    if len(t) < 2:
        return None
    hits = [v for k, v in _NAMES.items() if k.startswith(t)]
    return hits[0] if len(hits) == 1 else None


def value_logprobs(lp_content):
    """-> ({class: logp}, floor, value_token) at the token that starts the injury
    value, i.e. the first token after the text `"injury": "`. None if not found."""
    text = ""
    for i, t in enumerate(lp_content):
        if text.rstrip().endswith('"injury":') and t["token"].strip() == '"':
            nxt = lp_content[i + 1] if i + 1 < len(lp_content) else None
            if nxt is None:
                return None
            out, floor = {}, min(a["logprob"] for a in nxt["top_logprobs"])
            for a in nxt["top_logprobs"]:
                c = token_class(a["token"])
                if c is None:
                    continue
                # several spellings of one class ("None", " None", "none") -> sum
                out[c] = (math.log(math.exp(out[c]) + math.exp(a["logprob"]))
                          if c in out else a["logprob"])
            return out, floor, nxt["token"]
        text += t["token"]
    return None


def poly_area(poly):
    """Shoelace area of a normalized polygon == its share of the crop."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def azimuth_from_areas(area):
    """Viewing azimuth from region areas (front/back x left/right balance, the same
    formula as infer._azimuth)."""
    a = lambda k: area.get(k, 0.0)
    fb = (a("Torso-Front") - a("Torso-Back")) / (a("Torso-Front") + a("Torso-Back") + 1e-6)
    R, L = a("Arm-Right") + a("Leg-Right"), a("Arm-Left") + a("Leg-Left")
    lr = (R - L) / (R + L + 1e-6)
    return math.atan2(lr, fb)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_run(d):
    ev = [json.loads(l) for l in open(os.path.join(d, "evidence.jsonl"))]
    vp = {r["video_id"]: r for r in map(json.loads, open(os.path.join(d, "video_predictions.jsonl")))}
    return ev, vp


# ---------------------------------------------------------------------------
# per-frame probabilities
# ---------------------------------------------------------------------------
def frame_probs(r, T):
    """-> 5-class distribution for one region reading, or None if the frame abstains
    (greedy answer not_assessable / unparsable), mirroring the plurality vote."""
    if r["label"] not in CLASSES or not r.get("logp"):
        return None
    lp = dict(r["logp"])
    fl = r["floor"] if r.get("floor") is not None else min(lp.values())
    z = {c: lp.get(c, fl) / T for c in CLASSES}
    z[NA] = lp.get(NA, fl) / T
    m = max(z.values())
    e = {c: math.exp(v - m) for c, v in z.items()}
    s = sum(e[c] for c in CLASSES)             # renormalize over the 5 classes
    return {c: e[c] / s for c in CLASSES}


def answer_probs(lp_content, T):
    """vLLM-style answer logprobs -> calibrated 5-class distribution at the injury value
    token (softmax(logp / T), renormalized over CLASSES), or None if the value token is
    not found. Used for the per-region confidence display and --full-view-weight."""
    vl = value_logprobs(lp_content) if lp_content else None
    if not vl or not vl[0]:
        return None
    lp, fl = vl[0], vl[1]
    z = {c: lp.get(c, fl) / T for c in CLASSES}
    m = max(z.values())
    e = {c: math.exp(v - m) for c, v in z.items()}
    s = sum(e.values())
    return {c: e[c] / s for c in CLASSES}


# ---------------------------------------------------------------------------
# grouping frames into views
# ---------------------------------------------------------------------------
def _angd(a, b):
    d = abs(a - b) % (2 * math.pi)
    return d if d <= math.pi else 2 * math.pi - d


def group_views(frames, deg):
    """Single-link clusters of frames whose viewing azimuths are within `deg`.
    Frames without an azimuth are their own view."""
    idx = list(range(len(frames)))
    parent = idx[:]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    lim = math.radians(deg)
    for i in idx:
        for j in idx[i + 1:]:
            a, b = frames[i]["az"], frames[j]["az"]
            if a is not None and b is not None and _angd(a, b) <= lim:
                parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in idx:
        groups[find(i)].append(frames[i])
    return list(groups.values())


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def aggregate_region(readings, method, tau, deg):
    """readings: [{"q": dist, "az": azimuth, "area": area}] for one region of one casualty."""
    if not readings:
        return {"injury": NA, "p_injured": None, "n_units": 0}
    cov = method.endswith("_cov")
    best = max(r["area"] for r in readings) or 1e-9
    for r in readings:
        r["w"] = math.sqrt(max(r["area"], 0.0) / best) if cov else 1.0
    if method.startswith("views") or method == "max_view":
        units = []
        for g in group_views(readings, deg):
            wsum = sum(r["w"] for r in g) or 1e-9
            q = {c: sum(r["w"] * r["q"][c] for r in g) / wsum for c in CLASSES}
            units.append({"q": q, "w": max(r["w"] for r in g)})
    else:
        units = [{"q": r["q"], "w": r["w"]} for r in readings]
    if method == "max_view":
        p_inj = max(1.0 - u["q"]["None"] for u in units)
    else:
        log_none = sum(u["w"] * math.log(max(u["q"]["None"], 1e-12)) for u in units)
        p_inj = 1.0 - math.exp(log_none)
    mass = {c: sum(u["w"] * u["q"][c] for u in units) for c in INJ}
    cls = max(mass, key=mass.get)
    return {"injury": cls if p_inj >= tau else "None", "p_injured": round(p_inj, 4),
            "n_units": len(units), "injury_mass": {c: round(v, 3) for c, v in mass.items()}}


def aggregate_casualty(ev_row, method, T, tau, deg):
    per_region = collections.defaultdict(list)
    for f in ev_row["frames"]:
        for region, r in f["regions"].items():
            q = frame_probs(r, T)
            if q is not None:
                per_region[region].append({"q": q, "az": f.get("azimuth"), "area": r["area"]})
    return {region: aggregate_region(per_region.get(region, []), method, tau, deg)
            for region in P.REGIONS}


# ---------------------------------------------------------------------------
def _yes_no(tok_text: str):
    t = tok_text.strip().lstrip('"').strip().lower()
    return "yes" if t == "yes" else "no" if t == "no" else None


def yes_prob_from_logprobs(lp_content):
    """Frame checker (vLLM logprobs) -> P(yes) at the answer token, renormalized over
    yes/no spellings; None if no yes/no token was generated."""
    for t in lp_content or []:
        if _yes_no(t["token"]) is None:
            continue
        py = sum(math.exp(a["logprob"]) for a in t["top_logprobs"] if _yes_no(a["token"]) == "yes")
        pn = sum(math.exp(a["logprob"]) for a in t["top_logprobs"] if _yes_no(a["token"]) == "no")
        if py + pn == 0:
            return 1.0 if _yes_no(t["token"]) == "yes" else 0.0
        return py / (py + pn)
    return None


def decide_by_conf(agg):
    """deploy_qwen.py --decide conf: each region's verdict = the class with the highest
    MEAN probability over the frames that voted (agg[region]["conf"], add_confidence),
    instead of the frame vote. The vote's answer is kept as "plurality_injury".
    Regions without conf (no frame assessed them) keep their vote verdict."""
    for a in agg.values():
        c = a.get("conf")
        if c:
            a["plurality_injury"] = a.get("injury")
            a["injury"] = max(CLASSES, key=lambda k: c.get(k, 0.0))
            a["decided_by"] = "conf"
    return agg


# deploy hook: deploy_qwen.py --vote <method>
# ---------------------------------------------------------------------------
def load_params(path, method):
    """-> (T, tau, view_deg) for `method` from a `fit` params file."""
    p = json.load(open(path))
    if method not in p["methods"]:
        raise SystemExit(f"{path}: no fitted params for --vote {method}")
    m = p["methods"][method]
    return p["T"], m["tau"], m["view_deg"]


def deploy_aggregate(per_frame, plurality_agg, method, T, tau, deg):
    """Re-decide each region of a deploy_qwen casualty from the evidence it attached
    (region rec["evidence"], frame["azimuth"]). Bookkeeping fields (n_frames, votes ...)
    come from the plurality verdict, which is kept as `plurality_injury`; a region with
    no usable evidence keeps the plurality verdict."""
    ev_row = {"frames": [{"azimuth": f.get("azimuth"),
                          "regions": {r: {"label": rec["injury"], **rec["evidence"]}
                                      for r, rec in f["regions"].items()
                                      if rec.get("evidence")}}
                         for f in per_frame]}
    res = aggregate_casualty(ev_row, method, T, tau, deg)
    out = {}
    for region, a in plurality_agg.items():
        a = {**a, "plurality_injury": a.get("injury"), "vote": "plurality"}
        e = res.get(region)
        if e and e["injury"] != NA:
            a.update(injury=e["injury"], p_injured=e["p_injured"], vote=method)
        out[region] = a
    return out


# ---------------------------------------------------------------------------
# scoring (same conventions as infer.score: not_assessable counts as None,
# macro-F1 over the 4 injury classes)
# ---------------------------------------------------------------------------
def score(aggs, gt, ids=None):
    conf = collections.defaultdict(lambda: collections.defaultdict(int))
    for vid, agg in aggs.items():
        if ids is not None and vid not in ids:
            continue
        g = gt.get(vid) or gt.get(infer._norm_id(vid))
        if not g or not agg:
            continue
        for r in P.REGIONS:
            t = infer.gt_code(g, r)
            if t is None:
                continue
            p = infer.INJURY_TO_CODE.get(infer.reported_injury(agg[r]["injury"]))
            conf[t][p] += 1
    codes = infer.INJURY_ORDER
    f1, rec = {}, {}
    for c in codes:
        tp = conf[c][c]
        fp = sum(conf[t][c] for t in codes if t != c)
        fn = sum(conf[c][p] for p in codes if p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rec[c] = (tp, tp + fn)
    n = sum(conf[t][p] for t in codes for p in codes)
    none = infer.INJURY_TO_CODE["None"]
    return {"cells": n,
            "acc": sum(conf[c][c] for c in codes) / n if n else 0.0,
            "macro_f1": sum(f1[c] for c in codes if c != none) / 4,
            "f1": {infer.CODE_TO_INJURY[c]: round(f1[c], 3) for c in codes},
            "recall": {infer.CODE_TO_INJURY[c]: f"{rec[c][0]}/{rec[c][1]}" for c in codes},
            "healthy_flagged": sum(conf[none][p] for p in codes if p != none),
            "injuries_missed": sum(conf[t][none] for t in codes if t != none),
            "injury_cells": sum(conf[t][p] for t in codes if t != none for p in codes)}


# ---------------------------------------------------------------------------
# "acceptable" score: T / (T + F + M), laterality-tolerant (user rules, 2026-10-03)
# ---------------------------------------------------------------------------
# Regions are scored per AREA. Inside a paired area the side is ignored (a Left-arm
# injury predicted on the Right arm is fine) but the COUNT is not: GT on one arm and
# the model on both = 1 T + 1 F; GT on both and the model on one = 1 T + 1 M.
# GT None + pred None is never counted. Wrong type in the area = 1 F (not F + M).
# not_assessable counts as None; a casualty with no verdict = every GT injury missed.
AREAS = [("Head",), ("Torso-Front", "Torso-Back"),
         ("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]


def acceptable_score(agg, gt_row):
    """-> {"T", "F", "M"} for one casualty (agg may be None)."""
    T = F = M = 0
    for area in AREAS:
        g, p = [], []
        for r in area:
            c = infer.gt_code(gt_row, r)
            if c is None:
                continue
            gi = infer.CODE_TO_INJURY.get(c, "None")
            pi = infer.reported_injury(agg[r]["injury"]) if agg and r in agg else "None"
            if gi != "None":
                g.append((r, gi))
            if pi in P.INJURY_SET and pi != "None":
                p.append((r, pi))
        # 1) same side + same type, 2) other side + same type -> T
        for same_side in (True, False):
            for gx in list(g):
                for px in p:
                    if px[1] == gx[1] and (px[0] == gx[0]) == same_side:
                        g.remove(gx); p.remove(px); T += 1
                        break
        # 3) wrong type somewhere in the area -> one F, consumes both
        for same_side in (True, False):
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
        g = gt.get(vid) or gt.get(infer._norm_id(vid))
        if not g:
            continue
        per[vid] = acceptable_score(agg, g)
        for k in tot:
            tot[k] += per[vid][k]
    d = tot["T"] + tot["F"] + tot["M"]
    tot["score"] = round(tot["T"] / d, 4) if d else None
    return tot, per


def baseline_aggs(vp):
    return {vid: r["aggregate"] for vid, r in vp.items()}


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def gold_frame_labels(paths=("corrected.train.jsonl", "corrected.test21.jsonl")):
    gold = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            key = os.path.basename(r["image_local"])
            for g in r["regions"]:
                if g.get("injury") in CLASSES:
                    gold[(key, g["region"])] = g["injury"]
    return gold


def fit_temperature(ev):
    gold = gold_frame_labels()
    pairs = []
    for row in ev:
        for f in row["frames"]:
            key = os.path.basename(f["image"])
            for region, r in f["regions"].items():
                y = gold.get((key, region))
                if y is not None and r["label"] in CLASSES and r.get("logp"):
                    pairs.append((r, y))
    best = None
    for T in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]:
        nll = -sum(math.log(max(frame_probs(r, T)[y], 1e-12)) for r, y in pairs) / len(pairs)
        if best is None or nll < best[1]:
            best = (T, nll)
    n_acc = sum(r["label"] == y for r, y in pairs)
    return best[0], best[1], len(pairs), n_acc


def fmt(s):
    return (f"macroF1 {s['macro_f1']:.3f}  acc {s['acc']:.3f}  "
            f"missed {s['injuries_missed']:3d}/{s['injury_cells']}  "
            f"healthy-flagged {s['healthy_flagged']:3d}  | R " +
            " ".join(f"{k[:4]}:{v}" for k, v in s["recall"].items() if k != "None"))


TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
DEGS = [20, 30, 45, 60, 90]


def cmd_fit(a):
    ev, vp = load_run(a.evidence)
    gt = infer.load_gt(a.gt)
    ids = {r["video_id"] for r in ev
           if gt.get(r["video_id"]) or gt.get(infer._norm_id(r["video_id"]))}
    T, nll, n, n_acc = fit_temperature(ev)
    print(f"[fit] temperature T={T} (frame NLL {nll:.4f} over {n} gold-labelled region "
          f"readings; greedy frame accuracy {n_acc}/{n})")
    print(f"[fit] tuning on {len(ids)} out-of-fold training casualties with casualty GT")
    base = score(baseline_aggs(vp), gt, ids)
    print(f"\n  {'plurality (current)':22s} {fmt(base)}")
    params = {"T": T, "fitted_on": a.evidence, "n_casualties": len(ids), "methods": {},
              "baseline": base}
    for m in METHODS:
        best = None
        for deg in (DEGS if m.startswith("views") or m == "max_view" else [None]):
            for tau in TAUS:
                aggs = {r["video_id"]: aggregate_casualty(r, m, T, tau, deg or 0) for r in ev}
                s = score(aggs, gt, ids)
                # primary: macro-F1; ties -> fewer healthy regions flagged, then the
                # higher tau (the more conservative setting)
                k = (round(s["macro_f1"], 6), -s["healthy_flagged"], tau)
                if best is None or k > best[0]:
                    best = (k, tau, deg, s)
        _, tau, deg, s = best
        params["methods"][m] = {"tau": tau, "view_deg": deg, "oof": s}
        tag = f"{m} (tau {tau}{', ' + str(deg) + 'deg' if deg else ''})"
        print(f"  {tag:22s} {fmt(s)}")
    json.dump(params, open(a.params, "w"), indent=1)
    print(f"\n[fit] params -> {a.params}")


def overlap_groups(ids, folds_file="corrected.train.jsonl"):
    """Split test casualties by whether a training session shares their scenario
    prefix (name minus its last _part), e.g. P1_C1_c vs training P1_C1_a."""
    stems = {json.loads(l)["session_id"].rsplit("_", 1)[0] for l in open(folds_file)}
    shared = {v for v in ids if v.rsplit("_", 1)[0] in stems}
    return shared, set(ids) - shared


def cmd_apply(a):
    ev, vp = load_run(a.evidence)
    params = json.load(open(a.params))
    T = params["T"]
    gt = infer.load_gt(a.gt) if a.gt else {}
    os.makedirs(a.out, exist_ok=True)
    runs = {"plurality": baseline_aggs(vp)}
    # sanity: plurality recomputed from the saved frames == the run's own verdicts
    re = {vid: infer.aggregate(r["frames"], "plurality") for vid, r in vp.items()}
    mism = [(v, reg) for v in re for reg in P.REGIONS
            if (re[v] or {}).get(reg, {}).get("injury") != (runs["plurality"][v] or {}).get(reg, {}).get("injury")]
    print(f"[apply] plurality reproduction: {'EXACT' if not mism else f'{len(mism)} MISMATCHES'}")
    for m, p in params["methods"].items():
        runs[m] = {r["video_id"]: aggregate_casualty(r, m, T, p["tau"], p["view_deg"] or 0)
                   for r in ev}
    for m, aggs in runs.items():
        with open(os.path.join(a.out, f"{m}.jsonl"), "w") as f:
            for vid, agg in aggs.items():
                f.write(json.dumps({"video_id": vid, "aggregate": agg}) + "\n")
    if not gt:
        print(f"[apply] no --gt: wrote per-method verdicts to {a.out}/")
        return
    ids = [r["video_id"] for r in ev]
    shared, clean = overlap_groups(ids)
    table = {}
    for name, sel in [("all", set(ids)), ("scenario-overlap", shared), ("no-overlap", clean)]:
        print(f"\n== {name} ({len(sel)} casualties) ==")
        for m, aggs in runs.items():
            s = score(aggs, gt, sel)
            table.setdefault(name, {})[m] = s
            p = params["methods"].get(m)
            tag = m if not p else f"{m} (tau {p['tau']}{', ' + str(p['view_deg']) + 'deg' if p['view_deg'] else ''})"
            print(f"  {tag:30s} {fmt(s)}")
    json.dump({"T": T, "params": params["methods"], "scores": table},
              open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    # the regions whose verdict CHANGED vs plurality -- for eyeballing
    print("\n== verdicts that differ from plurality (views_cov) ==")
    for vid in ids:
        g = gt.get(vid) or gt.get(infer._norm_id(vid))
        for reg in P.REGIONS:
            b = runs["plurality"][vid][reg]["injury"]
            n = runs["views_cov"][vid][reg]["injury"]
            if infer.reported_injury(b) != infer.reported_injury(n):
                t = infer.CODE_TO_INJURY.get(infer.gt_code(g, reg), "-") if g else "-"
                print(f"  {vid:16s} {reg:12s} plurality={b:14s} views_cov={n:11s} gt={t:11s} "
                      f"p_inj={runs['views_cov'][vid][reg]['p_injured']}")
    print(f"\n[apply] -> {a.out}/scores.json + <method>.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--evidence", required=True)
    f.add_argument("--gt", required=True)
    f.add_argument("--params", required=True)
    p = sub.add_parser("apply")
    p.add_argument("--evidence", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--gt", default=None)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_apply(a)


if __name__ == "__main__":
    main()
