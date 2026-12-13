"""TraumaPipeline: loads the segmenter, connects to the Qwen engine once, then one call per
casualty (video, saved gallery, in-memory crops, or the live OBC stream).

    from trauma_pipeline import TraumaPipeline, TraumaConfig
    tp = TraumaPipeline(TraumaConfig(out="results_x"))      # loads the models once
    res = tp.run_video("/path/casualty.mp4")                # or tp.run_crops(vid, [PIL, ...])
    res["verdict"]   -> {"Head": "None", "Arm-Left": "Open", ...}
    res["aggregate"] -> per region: injury, votes, n_assessable, conf, ...

Command line: run_trauma.py (also reachable as `python trauma_pipeline.py`)."""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from annotate import draw_annotations
from config import TraumaConfig
from frame_assess import assess_frame
from gallery import build_gallery
from person_detector import YoloePerson
from qwen_backend import VLLMBackend
from scoring import acceptable_score, acceptable_str, gt_code
from segmenter import SapiensRegions, torso_text
from verdict import add_confidence, aggregate, decide_by_conf, reported_injury, torso_summary
from vocab import CLASSES, CODE_TO_INJURY, INJURED, INJURY_TO_CODE, NOT_ASSESSABLE, REGIONS


_SHORT = {"None": "None", "Open": "Open", "Closed": "Clsd", "Burn": "Burn", "Amputation": "Amp"}


def _conf_str(a):
    c = a.get("conf")
    if not c:
        return " | conf: -"
    return " | " + "  ".join(f"{_SHORT[k]} {c[k]:.2f}".replace("0.", ".") for k in CLASSES)


class TraumaPipeline:
    """Loads the segmenter and connects to the Qwen engine once; then one call per casualty.

    run_video(path)            video -> gallery -> verdict
    run_gallery(vid, entries)  manifest entries ({"image", "frame_index", ...}) -> verdict
    run_crops(vid, crops)      person crops (PIL) already in memory -> verdict
    run_live(events)           frames arriving from the on-board computer (obc_receiver.py)
    Each returns {"video", "video_id", "frames", "aggregate", "verdict", "entries",
    "timing"}; "aggregate" is None when no frame was usable."""

    def __init__(self, cfg: Optional[TraumaConfig] = None, **overrides):
        self.cfg = cfg or TraumaConfig()
        for k, v in overrides.items():
            if not hasattr(self.cfg, k):
                raise TypeError(f"unknown TraumaConfig field: {k}")
            setattr(self.cfg, k, v)
        c = self.cfg
        if c.decide not in ("vote", "conf"):
            raise ValueError("decide must be 'vote' or 'conf'")
        if c.decide == "conf" and not c.conf:
            raise ValueError("decide='conf' needs conf=True (the per-class probabilities)")
        t0 = time.perf_counter()
        self.segmenter = SapiensRegions(c.sapiens_model, rotate=c.sapiens_rotate,
                                        min_conf=c.sapiens_min_conf,
                                        min_region_frac=c.sapiens_min_region)
        self.region_fn = self.segmenter.predict
        self.conf_T = c.conf_temp if c.conf else None
        self.backend = VLLMBackend(c.vllm_urls, c.max_new_tokens, c.vllm_workers,
                                   c.vllm_timeout, top_logprobs=20 if self.conf_T else 0,
                                   prompt=c.prompt)
        self._yolo = None
        self.load_s = time.perf_counter() - t0
        self.gal_dir = os.path.join(c.out, "gallery")
        self.ann_root = os.path.join(c.out, "annotated")

    @property
    def yolo(self):
        if self._yolo is None:                      # only needed when starting from video
            self._yolo = YoloePerson(self.cfg.yoloe_weights, device=self.cfg.yolo_device,
                                     conf=self.cfg.person_conf)
        return self._yolo

    def describe(self):
        c = self.cfg
        print(f"[trauma] segmenter: Sapiens2 fine-tuned 7-region ({c.sapiens_model}) "
              f"min-conf {c.sapiens_min_conf:g} | min region {c.sapiens_min_region:g} of crop")
        for i, d in enumerate(self.backend.desc):
            print(f"[trauma] model {i}: {d}")
        print(f"[trauma] prompt {c.prompt} | vote: plurality (None frame weight "
              f"{c.none_weight:g}, injury needs >= {c.min_injury_frames} frame(s)) | "
              f"decide: {c.decide} | confidence: "
              + (f"on (T={self.conf_T:g})" if c.conf else "off"))
        print(f"[trauma] models loaded in {self.load_s:.1f}s\n", flush=True)

    # ---- inputs ----------------------------------------------------------------
    def run_video(self, video_path: str) -> dict:
        tg = time.perf_counter()
        os.makedirs(self.gal_dir, exist_ok=True)
        entries = build_gallery(self.cfg, video_path, self.yolo, self.region_fn, self.gal_dir)
        vid = Path(video_path).stem
        return self._run(vid, video_path, entries, time.perf_counter() - tg)

    def run_gallery(self, vid: str, entries: list, video: Optional[str] = None) -> dict:
        return self._run(vid, video or vid, entries, 0.0)

    def run_crops(self, vid: str, crops: list) -> dict:
        entries = [{"video_id": vid, "frame_index": i, "crop": c} for i, c in enumerate(crops)]
        return self._run(vid, vid, entries, 0.0)

    # ---- core ------------------------------------------------------------------
    def assess_entries(self, entries, ann_dir=None, extra=None, show_torso=False):
        """Frames ({"image": path} or {"crop": PIL}) -> (per-frame records, seconds).
        `extra` is merged into every record (e.g. the segment a live frame came from).
        show_torso: print each frame's torso orientation as soon as it is segmented."""
        c = self.cfg
        if c.save_annotated and entries and ann_dir:
            os.makedirs(ann_dir, exist_ok=True)
        per_frame = []
        ti = time.perf_counter()
        for e in entries:
            if e.get("crop") is not None:
                crop = e["crop"].convert("RGB")
            else:
                try:
                    crop = Image.open(e["image"]).convert("RGB")
                except Exception as ex:
                    print(f"  !! cannot read {e['image']}: {ex}")
                    continue
            polys, torso = self.segmenter.predict(crop, orientation=True)
            if show_torso:
                who = (extra or {}).get("segment_id") or e.get("video_id", "")
                print(f"{'[live]' if extra else '[frame]'}   {who} f{e.get('frame_index')}: "
                      f"{torso_text(torso, facing=False)}", flush=True)
            regions = assess_frame(self.backend, crop, lambda _img: polys, T=self.conf_T)
            per_frame.append({"frame_index": e.get("frame_index"),
                              "timestamp_s": e.get("timestamp_s"),
                              "regions": regions, "region_area": e.get("region_area"),
                              "torso": torso, **(extra or {})})
            if c.save_annotated and ann_dir:
                fi = e.get("frame_index")
                fi = f"{fi:04d}" if isinstance(fi, int) else str(fi)
                draw_annotations(crop, regions, torso).save(
                    os.path.join(ann_dir, f"f{fi}.jpg"), "JPEG", quality=90)
        return per_frame, time.perf_counter() - ti

    def finalize(self, per_frame):
        """Per-frame records of ONE casualty -> (aggregate, verdict); (None, None) if empty."""
        c = self.cfg
        agg = aggregate(per_frame, c.none_weight, c.min_injury_frames) if per_frame else None
        if agg and self.conf_T:
            add_confidence(agg, per_frame)
        if agg and c.decide == "conf":
            decide_by_conf(agg)
        verdict = ({r: reported_injury(agg[r]["injury"], c.strict_na) for r in REGIONS}
                   if agg else None)
        return agg, verdict

    def _run(self, vid, video, entries, t_gallery) -> dict:
        per_frame, t_infer = self.assess_entries(entries, os.path.join(self.ann_root, vid),
                                                 show_torso=True)
        agg, verdict = self.finalize(per_frame)
        return {"video": video, "video_id": vid, "frames": per_frame, "aggregate": agg,
                "verdict": verdict,
                "entries": [{k: v for k, v in e.items() if k != "crop"} for e in entries],
                "timing": {"video_id": vid, "n_frames": len(entries),
                           "t_gallery_s": round(t_gallery, 2), "t_infer_s": round(t_infer, 2)}}

    # ---- live: frames arriving from the on-board computer ------------------------
    def run_live(self, events, on_verdict=None):
        """Consume an event stream (obc_receiver.ObcReceiver.events()): every segment's
        crops are inferred as they arrive and a running verdict is printed; when a run
        is closed its frames are pooled and voted exactly like a saved gallery.

        Per run, under <out>/<run_id>/:
          <segment_id>/video_predictions.jsonl   that segment's frames
          video_predictions.jsonl                FINAL: all frames + aggregate
          verdict.json                           FINAL per-region verdict, compact
        Annotated crops go to <out>/annotated/<run_id>/<segment_id>/.
        on_verdict(result dict) is called once per closed run (gate3_pipeline hook)."""
        c = self.cfg
        frames = {}                      # run_id -> pooled per-frame records
        stop_seen = {}                   # run_id -> local time GLOBAL STOP was seen
        last_warn = 0.0

        def pooled(rid):
            if rid not in frames:        # after a restart: reload the segments already done
                fr = []
                for p in sorted(glob.glob(os.path.join(c.out, rid, "*", "video_predictions.jsonl"))):
                    for line in open(p):
                        if line.strip():
                            fr += json.loads(line).get("frames", [])
                frames[rid] = fr
            return frames[rid]

        def summary(agg):
            if not agg:
                return "no usable frames"
            hits = [f"{r}={a['injury']}" for r, a in agg.items() if a.get("injury") in INJURED]
            return ", ".join(hits) if hits else "no injury so far"

        for ev in events:
            t, rid = ev["type"], ev.get("run_id")
            if t == "unreachable":
                if time.time() - last_warn > 30:
                    print(f"[live] OBC not reachable ({ev['error']}); still polling", flush=True)
                    last_warn = time.time()
            elif t == "pull_error":
                print(f"[live] !! segment {ev['segment_id']}: {ev['error']} "
                      f"(attempt {ev['attempt']}, will retry)", flush=True)
            elif t == "run_start":
                print(f"\n[live] >>> GLOBAL START  {rid}", flush=True)
            elif t == "run_stop":
                stop_seen[rid] = time.time()
                print(f"[live] <<< GLOBAL STOP   {rid}  (verdict once every segment is inferred)",
                      flush=True)
            elif t == "segment_empty":
                print(f"[live] segment {ev['segment_id']}: no crops"
                      + (f" ({ev['error']})" if ev.get("error") else ""), flush=True)
            elif t == "segment":
                sid = ev["segment_id"]
                pf, dt = self.assess_entries(ev["entries"],
                                             os.path.join(self.ann_root, rid, sid),
                                             extra={"segment_id": sid}, show_torso=True)
                seg_dir = os.path.join(c.out, rid, sid)
                os.makedirs(seg_dir, exist_ok=True)
                all_fr = pooled(rid)
                all_fr += pf
                with open(os.path.join(seg_dir, "video_predictions.jsonl"), "w") as f:
                    f.write(json.dumps({"video": rid, "video_id": rid, "segment_id": sid,
                                        "frames": pf, "aggregate": self.finalize(pf)[0]}) + "\n")
                print(f"[live] segment {sid}: {len(pf)} frame(s) inferred in {dt:.1f}s "
                      f"(torso {torso_summary(pf)['facing'] or 'not seen'}) | "
                      f"running {rid} ({len(all_fr)} frames): "
                      f"{summary(self.finalize(all_fr)[0])}", flush=True)
            elif t == "run_closed":
                all_fr = pooled(rid)
                agg, verdict = self.finalize(all_fr)
                run_dir = os.path.join(c.out, rid)
                os.makedirs(run_dir, exist_ok=True)
                res = {"video": rid, "video_id": rid, "frames": all_fr, "aggregate": agg,
                       "verdict": verdict}
                with open(os.path.join(run_dir, "video_predictions.jsonl"), "w") as f:
                    f.write(json.dumps({k: res[k] for k in
                                        ("video", "video_id", "frames", "aggregate")}) + "\n")
                lat = round(time.time() - stop_seen[rid], 1) if rid in stop_seen else None
                run = ev.get("run") or {}
                json.dump({"run_id": rid, "verdict": verdict, "torso": torso_summary(all_fr),
                           "n_frames": len(all_fr),
                           "n_segments": len(run.get("segments", [])),
                           "obc_t_start": run.get("t_start"), "obc_t_stop": run.get("t_stop"),
                           "latency_after_global_stop_s": lat},
                          open(os.path.join(run_dir, "verdict.json"), "w"), indent=1)
                bar = "=" * 72
                print(f"\n{bar}")
                self.print_verdict(res)
                if verdict:
                    hits = [f"{r}={v}" for r, v in verdict.items() if v in INJURED]
                    print(f"   -> injuries: {', '.join(hits) if hits else 'none detected'}")
                print(f"[live] {rid}: {len(all_fr)} frames"
                      + (f" | verdict {lat:.1f}s after GLOBAL STOP" if lat is not None else "")
                      + f" -> {run_dir}/verdict.json\n{bar}\n", flush=True)
                frames.pop(rid, None)
                if on_verdict:
                    on_verdict(res)

    # ---- console ---------------------------------------------------------------
    def print_verdict(self, res, gt_row=None):
        c, vid, agg = self.cfg, res["video_id"], res["aggregate"]
        if not agg:
            print(f"[verdict] {vid}: no person / no usable frames")
            if gt_row is not None:
                print(f"   -> {acceptable_str(acceptable_score(None, gt_row))}")
            return
        n_match = n_cmp = 0
        print(f"[verdict] {vid}" + ("   (pred vs GT)" if gt_row else ""))
        for rname in REGIONS:
            a = agg.get(rname, {})
            inj = reported_injury(a.get("injury", NOT_ASSESSABLE), c.strict_na)
            na, nf = a.get("n_assessable", 0), a.get("n_frames", 0)
            mark = "*" if inj in INJURED else " "
            alt = a.get("plurality_injury")
            alt = f"  [plurality: {alt}]" if alt and alt != a.get("injury") else ""
            if gt_row is not None:
                code = gt_code(gt_row, rname)
                gtname = CODE_TO_INJURY.get(code, "?") if code is not None else "-"
                tag = ""
                if code is not None:
                    n_cmp += 1
                    ok = INJURY_TO_CODE.get(inj) == code
                    n_match += int(ok)
                    tag = "OK " if ok else "XX "
                print(f"   {mark} {rname:12s}: pred={inj:12s} gt={gtname:12s} {tag}"
                      f"{f'({na}/{nf} frames)':14s}{_conf_str(a) if c.conf else ''}{alt}")
            else:
                print(f"   {mark} {rname:12s}: {inj:14s} {f'({na}/{nf} frames saw it)':23s}"
                      f"{_conf_str(a) if c.conf else ''}{alt}")
        ts = torso_summary(res.get("frames") or [])
        print(f"     {'torso':12s}: {ts['facing'] or 'not seen':14s} "
              + "  ".join(f"{k} {v}" for k, v in sorted(ts["frames"].items())) + " frame(s)")
        if gt_row is not None:
            print(f"   -> {n_match}/{n_cmp} regions match GT")
            print(f"   -> {acceptable_str(acceptable_score(agg, gt_row))}")


if __name__ == "__main__":
    from run_trauma import main
    main()
