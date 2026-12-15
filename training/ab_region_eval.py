"""A/B the 7-region segmenter checkpoints on the held-out val crops.

Reports, per model, the metrics that map to our four failure modes:
  * per-region mask IoU vs the GOLD polygon (localization+recall; miss counts as 0)
  * presence precision / recall per region and overall
  * EXTRA (object false-positive) rate       -> failure #1 (objects as body parts)
  * arm<->leg swap rate, L/R flip rate        -> failures #2, #3 (localization-based)
  * stump coverage on GOLD Amputation regions -> failure #4 (mask stops short of stump)

Val = rows in corrected.jsonl NOT in corrected.train.jsonl (same split as training).
Gate matches deployment (DensePose person-silhouette gate ON by default).

  CUDA_VISIBLE_DEVICES=0 python ab_region_eval.py \
    --models ft2=densepose_region_ft2 ft3=densepose_region_ft3 --out ab_ft2_ft3.json
"""
from __future__ import annotations
import argparse, json, os
import cv2
import numpy as np

import finetune_densepose_regions as FT
import prompts as P

REGIONS = list(P.REGIONS)
SIB = {"Arm-Left": "Arm-Right", "Arm-Right": "Arm-Left",
       "Leg-Left": "Leg-Right", "Leg-Right": "Leg-Left"}
def limbtype(r): return "arm" if "Arm" in r else ("leg" if "Leg" in r else None)


def val_records():
    train_ids = {json.loads(l).get("image_id") for l in open("corrected.train.jsonl")}
    recs = []
    for l in open("corrected.jsonl"):
        r = json.loads(l)
        if r.get("image_id") in train_ids:
            continue
        img = FT._remap(r["image_local"])
        if not os.path.exists(img):
            continue
        gt = {}
        for rg in r.get("regions", []):
            if rg.get("region") in REGIONS and rg.get("polygon") and len(rg["polygon"]) >= 3:
                gt[rg["region"]] = {"polygon": rg["polygon"], "injury": rg.get("injury")}
        if gt:
            recs.append((r["image_id"], img, gt))
    return recs


def rasterize(poly_norm, H, W):
    m = np.zeros((H, W), np.uint8)
    pts = np.array([[int(x * W), int(y * H)] for x, y in poly_norm], np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def eval_model(name, model_dir, recs, thresh, gate, dp_ctx, min_overlap):
    pred = FT.load_predictor(model_dir, score_thresh=thresh)
    # accumulators
    iou_sum = {r: 0.0 for r in REGIONS}; iou_n = {r: 0 for r in REGIONS}
    tp = {r: 0 for r in REGIONS}; fn = {r: 0 for r in REGIONS}; fp = {r: 0 for r in REGIONS}
    n_limb_pred = 0; lr_flip = 0; armleg_swap = 0; other_mis = 0; loc_ok = 0
    stump_cov = []; extra_total = 0
    for iid, img, gt in recs:
        bgr = cv2.imread(img)
        H, W = bgr.shape[:2]
        pmask = None
        if gate:
            dp, (dpp, dpe) = dp_ctx
            pmask = dp.person_mask(dpp, dpe, bgr)
        got = FT.predict_regions(pred, bgr, person_mask=pmask, min_person_overlap=min_overlap)
        gt_masks = {r: rasterize(v["polygon"], H, W) for r, v in gt.items()}
        pr_masks = {r: rasterize(poly, H, W) for r, poly in got.items()}
        # presence + IoU (per GT region; miss => IoU 0)
        for r in REGIONS:
            in_gt, in_pr = r in gt_masks, r in pr_masks
            if in_gt:
                iou_sum[r] += iou(pr_masks[r], gt_masks[r]) if in_pr else 0.0
                iou_n[r] += 1
                if in_pr: tp[r] += 1
                else: fn[r] += 1
            elif in_pr:
                fp[r] += 1; extra_total += 1
        # localization confusion for predicted limb regions
        for r, pm in pr_masks.items():
            if limbtype(r) is None:
                continue
            n_limb_pred += 1
            best, best_iou = None, 0.0
            for gr, gm in gt_masks.items():
                i = iou(pm, gm)
                if i > best_iou:
                    best, best_iou = gr, i
            if best is None or best_iou < 0.1:
                continue                                  # off-body / no GT overlap
            if best == r: loc_ok += 1
            elif SIB.get(r) == best: lr_flip += 1
            elif limbtype(best) and limbtype(best) != limbtype(r): armleg_swap += 1
            else: other_mis += 1
        # stump coverage on GOLD amputation regions
        for r, v in gt.items():
            if v.get("injury") == "Amputation":
                cov = (iou_area := 0.0)
                gm = gt_masks[r]; ga = gm.sum()
                if r in pr_masks and ga:
                    cov = float((pr_masks[r] & gm).sum() / ga)
                stump_cov.append((r, cov))

    def rate(x, n): return (x / n) if n else 0.0
    miou = {r: rate(iou_sum[r], iou_n[r]) for r in REGIONS}
    prec = {r: rate(tp[r], tp[r] + fp[r]) for r in REGIONS}
    rec = {r: rate(tp[r], tp[r] + fn[r]) for r in REGIONS}
    res = {
        "model": name, "dir": model_dir, "n_val": len(recs),
        "mIoU_per_region": miou,
        "mIoU_macro": rate(sum(miou.values()), len(REGIONS)),
        "presence_recall_macro": rate(sum(rec.values()), len(REGIONS)),
        "presence_prec_macro": rate(sum(prec.values()), len(REGIONS)),
        "precision_per_region": prec, "recall_per_region": rec,
        "extra_fp_total": extra_total,
        "extra_fp_per_crop": rate(extra_total, len(recs)),
        "n_limb_pred": n_limb_pred,
        "lr_flip_rate": rate(lr_flip, n_limb_pred),
        "armleg_swap_rate": rate(armleg_swap, n_limb_pred),
        "loc_ok_rate": rate(loc_ok, n_limb_pred),
        "other_mislabel_rate": rate(other_mis, n_limb_pred),
        "n_amp_regions": len(stump_cov),
        "stump_coverage_mean": rate(sum(c for _, c in stump_cov), len(stump_cov)),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=dir pairs, e.g. ft2=densepose_region_ft2 ft3=densepose_region_ft3")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--gate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-overlap", type=float, default=0.35)
    ap.add_argument("--out", default="ab_region_eval.json")
    args = ap.parse_args()

    recs = val_records()
    print(f"[ab] {len(recs)} held-out val crops")
    dp_ctx = None
    if args.gate:
        import densepose_dataset as dp
        dp_ctx = (dp, dp.load_model(0.75))
        print("[ab] DensePose person-gate ON (deployment-matched)")

    results = []
    for spec in args.models:
        name, _, d = spec.partition("=")
        print(f"[ab] evaluating {name}  ({d}) ...")
        results.append(eval_model(name, d, recs, args.thresh, args.gate, dp_ctx, args.min_overlap))

    json.dump(results, open(args.out, "w"), indent=2)

    # ---- printed comparison table ----
    def row(label, fn_, pct=True, better="hi"):
        vals = [fn_(r) for r in results]
        cells = "  ".join(f"{v*100:6.1f}" if pct else f"{v:6.2f}" for v in vals)
        arrow = "↑better" if better == "hi" else "↓better"
        print(f"  {label:26s} {cells}    ({arrow})")
    names = "  ".join(f"{r['model']:>6s}" for r in results)
    print("\n================ A/B: region segmenter ================")
    print(f"  {'metric':26s} {names}")
    print("  " + "-" * (26 + len(results) * 8 + 12))
    row("mIoU macro", lambda r: r["mIoU_macro"])
    row("presence recall macro", lambda r: r["presence_recall_macro"])
    row("presence precision macro", lambda r: r["presence_prec_macro"])
    row("extra FP / crop", lambda r: r["extra_fp_per_crop"], pct=False, better="lo")
    row("L/R flip rate", lambda r: r["lr_flip_rate"], better="lo")
    row("arm<->leg swap rate", lambda r: r["armleg_swap_rate"], better="lo")
    row("localization OK rate", lambda r: r["loc_ok_rate"])
    row("stump coverage (Amp)", lambda r: r["stump_coverage_mean"])
    print("  " + "-" * (26 + len(results) * 8 + 12))
    print("  per-region mIoU:")
    for reg in REGIONS:
        cells = "  ".join(f"{r['mIoU_per_region'][reg]*100:6.1f}" for r in results)
        print(f"    {reg:22s} {cells}")
    amp = results[0]["n_amp_regions"]
    print(f"\n  (amputation regions in val: {amp};  limb preds: "
          f"{', '.join(str(r['n_limb_pred']) for r in results)})")
    print(f"[ab] full json -> {args.out}")


if __name__ == "__main__":
    main()
