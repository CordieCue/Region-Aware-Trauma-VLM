"""One crop -> per-region reading: segment, build the dimmed region views, ask Qwen."""

import collections

from prompts import parse_injury
from qwen_backend import answer_probs, value_logprobs
from region_view import darken_outside_polygon, poly_area, rings
from vocab import INJURY_SET, NOT_ASSESSABLE, REGIONS


def _model_vote(v):
    c = collections.Counter(v).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:          # tie between models -> first model
        return v[0]
    return c[0][0]


def assess_frame(backend, crop, region_fn, T=None):
    """One crop -> {region: rec}. With T (answer logprobs on) each rec also gets `probs`:
    Qwen's calibrated 5-class distribution, averaged over the models."""
    full = crop.convert("RGB")
    polys = region_fn(full)
    regs = [r for r in REGIONS if rings(polys.get(r))]
    items = [(r, darken_outside_polygon(full, polys[r])) for r in regs]
    raw = backend.ask(full, items) if items else {}
    out = {}
    for region in REGIONS:
        rec = {"region": region, "bbox": None, "polygon": None,
               "visibility": "occluded", "injury": NOT_ASSESSABLE}
        if region in raw:
            poly = polys[region]
            xs = [p[0] for r in rings(poly) for p in r]
            ys = [p[1] for r in rings(poly) for p in r]
            votes, ev, probs = [], None, []
            for ans in raw[region]:
                text, lpc = ans if isinstance(ans, tuple) else (ans, None)
                inj = parse_injury(text)
                inj = inj if inj in INJURY_SET else NOT_ASSESSABLE
                if T is not None and lpc:
                    pp = answer_probs(lpc, T)
                    if pp:
                        probs.append(pp)
                votes.append(inj)
                if lpc is not None:
                    vl = value_logprobs(lpc)
                    ev = {"logp": {k: round(v, 4) for k, v in vl[0].items()} if vl else None,
                          "floor": round(vl[1], 4) if vl else None,
                          "area": round(poly_area(poly), 5)}
            rec.update(polygon=poly, bbox=[min(xs), min(ys), max(xs), max(ys)],
                       visibility="visible", injury=_model_vote(votes), votes=votes)
            if ev is not None:
                rec["evidence"] = ev
            if probs:
                rec["probs"] = {c: round(sum(p[c] for p in probs) / len(probs), 4)
                                for c in probs[0]}
        out[region] = rec
    return out
