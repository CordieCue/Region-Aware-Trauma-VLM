"""Trauma (injury) pipeline, self-contained: one casualty video -> per-region injury verdict.

    video -> gallery -> Sapiens2 7-region segmenter -> Qwen3.5-2B injury per region -> vote

    1. gallery  : YOLOE person crops (every 30th frame), each segmented by Sapiens2;
                  2 frames from every ~90 deg side of the casualty, max 8.
                  Or a pre-built gallery (<dir>/gallery_manifest.jsonl).
    2. regions  : fine-tuned Sapiens2 (8 classes = background + 7 regions) -> one polygon
                  per region found. Regions not found stay not_assessable.
    3. injury   : for every region found, Qwen sees [full crop, crop with everything
                  outside that region dimmed] + the prompt it was trained on, through a
                  vLLM engine (serve_qwen35_triage.sh).
    4. verdict  : per region, the class with the highest mean confidence over the frames
                  that saw it (--decide conf, the default). --decide vote = the frame vote
                  (a None frame counts `none_weight` of an injury frame; ties -> the more
                  severe label). With ground truth, the Final Score T/(T+F+M).

This is the command line of finalised_pipeline/ (pipeline/trauma_pipeline.py split into
modules, see README.md). It imports nothing from distill_dataset/RFT_data, so
gate3_pipeline.py can import the pipeline on its own:

    from trauma_pipeline import TraumaPipeline, TraumaConfig
    tp = TraumaPipeline(TraumaConfig(out="results_x"))      # loads the models once
    res = tp.run_video("/path/casualty.mp4")                # or tp.run_crops(vid, [PIL, ...])
    res["verdict"]   -> {"Head": "None", "Arm-Left": "Open", ...}
    res["aggregate"] -> per region: injury, votes, n_assessable, conf, ...

Command line (all defaults = the current held-out run, so no arguments are needed):

    python run_trauma.py                            # pre-built gallery + ground truth
    python run_trauma.py --videos <dir or mp4s> [--gt <csv>]
    python run_trauma.py --obc [URL]                # LIVE: frames from the on-board computer
                                                    # (receiver + wire format: obc_receiver.py)

Left out on purpose (opt-in extras of deploy_qwen.py that the current run does not use):
the in-process HF/LoRA backend, the evidence votes (--vote views_cov ...), the frame
checker (--verify-urls) and --full-view-weight.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from config import HOLDOUT, TraumaConfig
from gallery import load_gallery, write_manifest
from person_detector import list_videos
from scoring import _norm_id, acceptable_total, load_gt, score
from trauma_pipeline import TraumaPipeline


def main():
    d = TraumaConfig()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", default=None,
                    help="video files or folders: build the gallery from them "
                         "(replaces the default --gallery-dir)")
    ap.add_argument("--gallery-dir", default=str(HOLDOUT / "test_cas_new15"),
                    help="pre-built gallery (<dir>/gallery_manifest.jsonl)")
    ap.add_argument("--gt", default=str(HOLDOUT / "cas_new15_gt.csv"),
                    help="ground-truth CSV; 'none' = do not score")
    ap.add_argument("--out", default=d.out)
    ap.add_argument("--vllm-urls", nargs="+", default=d.vllm_urls)
    ap.add_argument("--vllm-workers", type=int, default=d.vllm_workers)
    ap.add_argument("--vllm-timeout", type=float, default=d.vllm_timeout)
    ap.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
    ap.add_argument("--prompt", choices=["v1", "v2"], default=d.prompt,
                    help="MUST match the prompt the served model was trained with")
    ap.add_argument("--sapiens-model", default=d.sapiens_model)
    ap.add_argument("--sapiens-rotate", choices=["auto", "none"], default=d.sapiens_rotate)
    ap.add_argument("--sapiens-min-conf", type=float, default=d.sapiens_min_conf)
    ap.add_argument("--sapiens-min-region", type=float, default=d.sapiens_min_region)
    ap.add_argument("--yoloe-weights", default=d.yoloe_weights)
    ap.add_argument("--yolo-device", default=d.yolo_device)
    ap.add_argument("--cov-stride", type=int, default=d.cov_stride)
    ap.add_argument("--cov-scan-max", type=int, default=d.cov_scan_max)
    ap.add_argument("--frames-per-video", type=int, default=d.frames_per_video)
    ap.add_argument("--gallery-per-side", type=int, default=d.gallery_per_side)
    ap.add_argument("--gallery-quota-rel", type=float, default=d.gallery_quota_rel)
    ap.add_argument("--gallery-dedup", type=float, default=d.gallery_dedup)
    ap.add_argument("--blur-rel", type=float, default=d.blur_rel)
    ap.add_argument("--none-weight", type=float, default=d.none_weight)
    ap.add_argument("--min-injury-frames", type=int, default=d.min_injury_frames)
    ap.add_argument("--decide", choices=["vote", "conf"], default=d.decide)
    ap.add_argument("--conf", action=argparse.BooleanOptionalAction, default=d.conf)
    ap.add_argument("--conf-temp", type=float, default=d.conf_temp)
    ap.add_argument("--strict-na", action="store_true")
    ap.add_argument("--save-annotated", action=argparse.BooleanOptionalAction,
                    default=d.save_annotated)
    ap.add_argument("--limit", type=int, default=0, help="first N casualties (smoke test)")
    ap.add_argument("--obc", nargs="?", const="http://127.0.0.1:8090", default=None,
                    metavar="URL",
                    help="LIVE mode: receive frames from the on-board computer at URL "
                         "(obc_receiver.py; bare --obc = http://127.0.0.1:8090) instead "
                         "of reading a gallery or videos")
    ap.add_argument("--obc-local", default=None,
                    help="--obc: where pulled segments are stored (default <out>/pulled)")
    ap.add_argument("--obc-poll", type=float, default=1.0)
    ap.add_argument("--obc-once", action="store_true",
                    help="--obc: handle what the OBC has now and exit")
    ap.add_argument("--obc-skip-existing", action="store_true",
                    help="--obc: ignore runs already on the OBC at start-up")
    args = ap.parse_args()

    fields = set(asdict(d))
    cfg = TraumaConfig(**{k: v for k, v in vars(args).items() if k in fields})
    gt = (load_gt(args.gt) if args.gt and args.gt.lower() != "none" and not args.obc else {})
    os.makedirs(cfg.out, exist_ok=True)

    if args.obc:
        from obc_receiver import ObcReceiver
        tp = TraumaPipeline(cfg)
        tp.describe()
        rx = ObcReceiver(args.obc, args.obc_local or os.path.join(cfg.out, "pulled"),
                         args.obc_poll, skip_existing=args.obc_skip_existing)
        print(f"[live] polling {rx.server}/runs every {args.obc_poll:g}s | results -> "
              f"{cfg.out}", flush=True)
        try:
            tp.run_live(rx.events(once=args.obc_once))
        except KeyboardInterrupt:
            print("\n[live] stopped")
        return

    if args.videos:
        units = [(Path(v).stem, v, None) for v in list_videos(args.videos)]
    else:
        pre = load_gallery(os.path.join(args.gallery_dir, "gallery_manifest.jsonl"))
        units = [(vid, g.get("video") or vid, g["entries"]) for vid, g in pre.items()]
    if args.limit:
        units = units[:args.limit]
    if not units:
        raise SystemExit("no inputs found")

    print(f"[trauma] {len(units)} casualties | loading models once...", flush=True)
    tp = TraumaPipeline(cfg)
    tp.describe()
    json.dump({**vars(args), "models": tp.backend.desc},
              open(os.path.join(cfg.out, "run_args.json"), "w"), indent=1)

    results, timings, all_entries = [], [], []
    for vi, (vid, vp, pre_entries) in enumerate(units, 1):
        print(f"===== [{vi}/{len(units)}] {vid} =====", flush=True)
        if pre_entries is not None:
            res = tp.run_gallery(vid, pre_entries, vp)
            n_entries = len(pre_entries)
        else:
            res = tp.run_video(vp)
            n_entries = len(res["entries"])
            # keep the cumulative manifest current, so a stopped run's gallery is reusable
            # with --gallery-dir <out>/gallery
            all_entries += res["entries"]
            write_manifest(tp.gal_dir, all_entries)
        results.append({k: res[k] for k in ("video", "video_id", "frames", "aggregate")})
        with open(os.path.join(cfg.out, "video_predictions.partial.jsonl"),
                  "a" if len(results) > 1 else "w") as f:
            f.write(json.dumps(results[-1]) + "\n")
        timings.append(res["timing"])
        gt_row = (gt.get(vid) or gt.get(_norm_id(vid))) if gt else None
        tp.print_verdict(res, gt_row)
        print(f"[time] {vid}: gallery {res['timing']['t_gallery_s']:.1f}s + infer "
              f"{res['timing']['t_infer_s']:.1f}s ({n_entries} frames)\n", flush=True)

    with open(os.path.join(cfg.out, "video_predictions.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    json.dump(timings, open(os.path.join(cfg.out, "timings.json"), "w"), indent=2)
    if args.videos and all_entries:
        print(f"[trauma] gallery manifest: {len(all_entries)} crops -> {tp.gal_dir}")
    n = max(1, len(timings))
    print(f"[trauma] {len(timings)} casualties | avg gallery "
          f"{sum(t['t_gallery_s'] for t in timings)/n:.1f}s | avg infer "
          f"{sum(t['t_infer_s'] for t in timings)/n:.1f}s | load {tp.load_s:.1f}s")
    if gt:
        score(results, gt, cfg.strict_na)
        tot, per = acceptable_total({r["video_id"]: r["aggregate"] for r in results}, gt)
        json.dump({"total": tot, "per_casualty": per},
                  open(os.path.join(cfg.out, "acceptable_score.json"), "w"), indent=1)
        dd = tot["T"] + tot["F"] + tot["M"]
        print(f"\n[final] Acceptable True {tot['T']} | False {tot['F']} | Missed {tot['M']} | "
              f"Final Score {tot['T']}/{dd}" + (f" = {tot['score']:.3f}" if dd else " = n/a"))


if __name__ == "__main__":
    main()
