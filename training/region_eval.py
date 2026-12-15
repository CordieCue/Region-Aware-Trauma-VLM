"""Score ANY region segmenter against the gold polygons -- same metrics as ab_region_eval.

  --records val21 : the 21 held-out crops (the only fair set for ft2/ft4, trained on the rest)
  --records all   : all 530 gold crops (fair only for models that never trained on them,
                    e.g. zero-shot Sapiens2) -> 25x the sample of val21

Segmenter specs (repeatable --seg name=spec):
  ft:<dir>                       fine-tuned DensePose, deploy defaults (thresh .5, gate ON)
  ft:<dir>:thresh=0.25,gate=off  loosened; thresh sets BOTH the ROI score and min_score
  sapiens:<hf id or dir>         Sapiens2 zero-shot (rotate=auto)
  sapiens:<id>:rotate=none       without the landscape->portrait rotation

  python region_eval.py --records val21 \
      --seg ft4=ft:$W/densepose_region_ft4 \
      --seg ft4_loose=ft:$W/densepose_region_ft4:thresh=0.25,gate=off \
      --seg sap08=sapiens:facebook/sapiens2-seg-0.8b
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

import ab_region_eval as AB
import finetune_densepose_regions as FT

REGIONS, SIB, limbtype = AB.REGIONS, AB.SIB, AB.limbtype


def all_records():
    recs = []
    for l in open("corrected.jsonl"):
        r = json.loads(l)
        img = FT._remap(r["image_local"])
        if not os.path.exists(img):
            continue
        gt = {rg["region"]: {"polygon": rg["polygon"], "injury": rg.get("injury")}
              for rg in r.get("regions", [])
              if rg.get("region") in REGIONS and rg.get("polygon") and len(rg["polygon"]) >= 3}
        if gt:
            recs.append((r["image_id"], img, gt))
    return recs


def parse_opts(s):
    return dict(kv.split("=", 1) for kv in s.split(",") if "=" in kv) if s else {}


def make_segmenter(spec, dp_cache):
    kind, _, rest = spec.partition(":")
    if kind == "ft":
        path, _, o = rest.partition(":")
        o = parse_opts(o)
        th = float(o.get("thresh", 0.5))
        gate = o.get("gate", "on") != "off"
        pred = FT.load_predictor(path, score_thresh=th)
        if gate and "dp" not in dp_cache:
            import densepose_dataset as dp
            dp_cache["dp"] = (dp, dp.load_model(0.75))

        def fn(bgr):
            pm = None
            if gate:
                dp, (a, b) = dp_cache["dp"]
                pm = dp.person_mask(a, b, bgr)
            return FT.predict_regions(pred, bgr, min_score=min(th, 0.3) if th < 0.3 else 0.3,
                                      person_mask=pm, min_person_overlap=0.35)
        return fn
    if kind == "sapiens":
        # options: rotate=none | conf=0.5 | body=on[,gap=0.03] | gate=on[,dil=0.03]
        # the loaded model is shared between specs with the same id (0.8B each)
        mid, _, o = rest.partition(":")
        o = parse_opts(o)
        from sapiens_regions import SapiensRegions
        key = ("sap", mid)
        if key not in dp_cache:
            dp_cache[key] = SapiensRegions(mid)
        base = dp_cache[key]
        s = SapiensRegions((base.model, base.proc), rotate=o.get("rotate", "auto"),
                           min_conf=float(o.get("conf", 0)),
                           keep_body=o.get("body", "off") == "on",
                           body_gap_frac=float(o.get("gap", 0.03)),
                           gate_dilate_frac=float(o.get("dil", 0.03)))
        gate = o.get("gate", "off") == "on"
        if gate and "dp" not in dp_cache:
            import densepose_dataset as dp
            dp_cache["dp"] = (dp, dp.load_model(0.75))

        def fn(bgr):
            pm = None
            if gate:
                dp, (a, b) = dp_cache["dp"]
                pm = dp.person_mask(a, b, bgr)
            return s.predict_bgr(bgr, person_mask=pm)
        return fn
    raise SystemExit(f"unknown segmenter kind in {spec!r}")


def evaluate(name, fn, recs):
    iou_sum = {r: 0.0 for r in REGIONS}; iou_n = {r: 0 for r in REGIONS}
    tp = {r: 0 for r in REGIONS}; fn_ = {r: 0 for r in REGIONS}; fp = {r: 0 for r in REGIONS}
    n_limb = lr_flip = armleg = other = loc_ok = extra = 0
    stump = []
    for i, (iid, img, gt) in enumerate(recs):
        bgr = cv2.imread(img)
        H, W = bgr.shape[:2]
        got = fn(bgr)
        gm = {r: AB.rasterize(v["polygon"], H, W) for r, v in gt.items()}
        pm = {r: AB.rasterize(p, H, W) for r, p in got.items()}
        for r in REGIONS:
            if r in gm:
                iou_sum[r] += AB.iou(pm[r], gm[r]) if r in pm else 0.0
                iou_n[r] += 1
                if r in pm: tp[r] += 1
                else: fn_[r] += 1
            elif r in pm:
                fp[r] += 1; extra += 1
        for r, m in pm.items():
            if limbtype(r) is None:
                continue
            n_limb += 1
            best, bi = None, 0.0
            for gr, g in gm.items():
                v = AB.iou(m, g)
                if v > bi: best, bi = gr, v
            if best is None or bi < 0.1: continue
            if best == r: loc_ok += 1
            elif SIB.get(r) == best: lr_flip += 1
            elif limbtype(best) and limbtype(best) != limbtype(r): armleg += 1
            else: other += 1
        for r, v in gt.items():
            if v.get("injury") == "Amputation":
                ga = gm[r].sum()
                stump.append(float((pm[r] & gm[r]).sum() / ga) if (r in pm and ga) else 0.0)
        if (i + 1) % 50 == 0:
            print(f"  [{name}] {i+1}/{len(recs)}", flush=True)

    def rate(x, n): return x / n if n else 0.0
    miou = {r: rate(iou_sum[r], iou_n[r]) for r in REGIONS}
    rec = {r: rate(tp[r], tp[r] + fn_[r]) for r in REGIONS}
    prec = {r: rate(tp[r], tp[r] + fp[r]) for r in REGIONS}
    cond = {r: rate(iou_sum[r], tp[r]) for r in REGIONS}       # IoU given detected
    return {"model": name, "n": len(recs), "mIoU_per_region": miou,
            "mIoU_macro": rate(sum(miou.values()), len(REGIONS)),
            "cond_IoU_per_region": cond,
            "presence_recall_macro": rate(sum(rec.values()), len(REGIONS)),
            "presence_prec_macro": rate(sum(prec.values()), len(REGIONS)),
            "recall_per_region": rec, "precision_per_region": prec,
            "extra_fp_per_crop": rate(extra, len(recs)), "n_limb_pred": n_limb,
            "lr_flip_rate": rate(lr_flip, n_limb), "armleg_swap_rate": rate(armleg, n_limb),
            "loc_ok_rate": rate(loc_ok, n_limb),
            "stump_coverage_mean": rate(sum(stump), len(stump)), "n_amp_regions": len(stump)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", choices=["val21", "all"], default="val21")
    ap.add_argument("--seg", action="append", required=True, help="name=spec")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="region_eval.json")
    args = ap.parse_args()
    recs = AB.val_records() if args.records == "val21" else all_records()
    if args.limit:
        recs = recs[:args.limit]
    print(f"[eval] {len(recs)} gold crops ({args.records})")
    dp_cache, res = {}, []
    for s in args.seg:
        name, _, spec = s.partition("=")
        print(f"[eval] {name}: {spec}", flush=True)
        res.append(evaluate(name, make_segmenter(spec, dp_cache), recs))
        json.dump(res, open(args.out, "w"), indent=1)

    cols = [r["model"] for r in res]
    print("\n" + "metric".ljust(26) + "".join(c[:10].rjust(11) for c in cols))
    rows = [("mIoU macro", "mIoU_macro", 100), ("presence recall", "presence_recall_macro", 100),
            ("presence precision", "presence_prec_macro", 100),
            ("extra FP / crop", "extra_fp_per_crop", 1), ("L/R flip %", "lr_flip_rate", 100),
            ("arm<->leg swap %", "armleg_swap_rate", 100), ("limb loc OK %", "loc_ok_rate", 100),
            ("stump coverage %", "stump_coverage_mean", 100)]
    for lab, k, sc in rows:
        print(lab.ljust(26) + "".join(f"{r[k]*sc:11.1f}" for r in res))
    print("per-region recall / cond.IoU:")
    for g in REGIONS:
        print(f"  {g:24s}" + "".join(f"{r['recall_per_region'][g]*100:6.0f}/{r['cond_IoU_per_region'][g]*100:<4.0f}" for r in res))
    print(f"[eval] -> {args.out}")


if __name__ == "__main__":
    main()
