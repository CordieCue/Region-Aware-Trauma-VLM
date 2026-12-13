"""Orin side of the casualty link: rover-triggered frame extraction + mini-gallery SERVER.

    camera (fcb_orin_driver ROS topic, or V4L2 / a file)
      -> REGION segment buffer (1 frame/s, near-duplicates dropped)
      -> on REGION STOP: YOLOE person crop -> Sapiens2 regions (optional) -> pick K crops
      -> publish the segment as a mini-gallery; the Spark pulls it (obc_receiver.py)

The crops and the frame picker are the SAME code as the Spark's batch galleries
(finalised_pipeline: person_detector.py, segmenter.py, gallery.py are copied here verbatim),
so what the rover sends looks like what the injury model was tested on:
  * YOLOE person box of the focus casualty, 12% padding, min side 384 (finish_crop)
  * Sapiens2 regions -> off-body / shadow gate, side of the casualty from the head->feet axis,
    region coverage; select_gallery picks per segment (sides first, then new regions)
  * --no-sapiens: no Sapiens2 (YOLOE crop + blur gate + time spread + near-dup only)
  * --run-dedup: a candidate that looks like a crop already SENT in this run is skipped

Triggers (one casualty = one run of GLOBAL START ... GLOBAL STOP; REGION START/STOP cut it
into segments):
  --trigger timer   stand-in: back-to-back --window-sec segments, --timer-segments per run
  --trigger http    POST /trigger {"kind": "global"|"region", "state": "start"|"stop"}
                    (GET /trigger?kind=..&state=.. too; rover_trigger.py sends one)
  --trigger ros     std_msgs/String on --trigger-topic: "global start", "region stop", ...
Lenient: REGION START with no run opens one; a START while open closes the open one first;
GLOBAL STOP closes the open region first. Frames outside a region are never sent.

Wire format (what finalised_pipeline/obc_receiver.py pulls; the Spark only connects OUT):
  GET /runs                                  {"runs": [RUN...], "status": {...}}
  GET /<run_id>_sNN/gallery_manifest.jsonl   one JSON line per crop
  GET /<run_id>_sNN/<run_id>/<crop>.jpg
  GET /status                                extractor + camera status

  python3 frame_extractor.py --source ros --trigger http        (see launch.sh)
Ctrl-C once: stop capturing, close the open run, finish the queued segments, keep SERVING.
Ctrl-C again: exit.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import socket
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from frame_sources import open_source
from gallery import SIDES, _gallery_thumb, _sharpness, _sim, body_side, select_gallery
from person_detector import _focus_box_idx, finish_crop, person_box
from region_view import poly_area

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
class PersonDetector:
    """YOLOE, text-prompted "person". A model saved with the class baked in
    (yoloe-11l-seg-person.pt) loads without the 600 MB MobileCLIP text encoder."""

    def __init__(self, weights, device="cuda:0", conf=0.25):
        from ultralytics import YOLOE
        cwd = os.getcwd()
        try:                       # the text encoder is looked up next to the weights
            os.chdir(os.path.dirname(os.path.abspath(weights)))
            self.model = YOLOE(weights)
            if list(self.model.names.values()) != ["person"]:
                self.model.set_classes(["person"], self.model.get_text_pe(["person"]))
        finally:
            os.chdir(cwd)
        self.device, self.conf = device, conf

    def box(self, rgb):
        res = self.model.predict(rgb[:, :, ::-1], conf=self.conf, device=self.device,
                                 verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        return xyxy[_focus_box_idx(xyxy, rgb.shape[:2])].tolist()


# --------------------------------------------------------------------------
# run state, written atomically (the Spark polls GET /runs)
# --------------------------------------------------------------------------
class RunStore:
    def __init__(self, out_root: Path):
        self.dir = out_root / "runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._runs = {}

    def _write(self, run):
        p = self.dir / f"{run['run_id']}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def open_run(self, run_id, trigger):
        with self._lock:
            run = {"run_id": run_id, "state": "open", "trigger": trigger,
                   "t_start": time.time(), "t_stop": None,
                   "ts_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "host": socket.gethostname(), "segments": []}
            self._runs[run_id] = run
            self._write(run)

    def add_segment(self, run_id, seg):
        with self._lock:
            self._runs[run_id]["segments"].append(seg)
            self._write(self._runs[run_id])

    def update_segment(self, run_id, seg_id, **kw):
        with self._lock:
            for s in self._runs[run_id]["segments"]:
                if s["id"] == seg_id:
                    s.update(kw)
            self._write(self._runs[run_id])

    def set_state(self, run_id, state):
        with self._lock:
            run = self._runs[run_id]
            run["state"] = state
            if state == "closing":
                run["t_stop"] = time.time()
            self._write(run)


# --------------------------------------------------------------------------
# one REGION segment: frames sampled from the camera between START and STOP
# --------------------------------------------------------------------------
class SegmentBuffer(threading.Thread):
    """One frame every 1/--buffer-fps s (wall clock); a frame whose 96x96 thumbnail
    correlates > --buffer-dedup with one already kept is dropped (a stopped rover does not
    fill the segment with one view); past --buffer-max frames every other one is dropped
    and the sampling interval doubles (bounded memory, still spans the segment)."""

    def __init__(self, src, seg_id, idx, run_t0, buffer_fps, max_frames, dedup_thr):
        super().__init__(daemon=True)
        self.src, self.seg_id, self.idx, self.run_t0 = src, seg_id, idx, run_t0
        self.interval = 1.0 / max(buffer_fps, 0.01)
        self._next_t = 0.0
        self.max_frames, self.dedup_thr = max(4, max_frames), dedup_thr
        self.frames, self._thumbs = [], []          # [(frame_index, t_rel, bgr)]
        self.n_sampled = self.n_dup = 0
        self.t_start, self.t_stop = time.time(), None
        self._halt = threading.Event()
        self._q = src.subscribe(qsize=4)
        self.start()

    def run(self):
        import cv2
        while not self._halt.is_set():
            try:
                bgr = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t = time.time()
            if t < self._next_t:
                continue
            self._next_t = t + self.interval
            self.n_sampled += 1
            if self.dedup_thr > 0:
                g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (96, 96),
                               interpolation=cv2.INTER_AREA).astype(np.float32)
                if any(_sim(g, k) > self.dedup_thr for k in self._thumbs):
                    self.n_dup += 1
                    continue
                self._thumbs.append(g)
            fps = self.src.fps or 30.0
            self.frames.append((int(round((t - self.run_t0) * fps)), t - self.run_t0, bgr))
            if len(self.frames) > self.max_frames:
                self.frames, self._thumbs = self.frames[::2], self._thumbs[::2]
                self.interval *= 2

    def close(self):
        self.t_stop = time.time()
        self._halt.set()
        self.join(timeout=2)
        self.src.unsubscribe(self._q)
        return self


# --------------------------------------------------------------------------
# selection: the Spark gallery picker, on one segment
# --------------------------------------------------------------------------
def select_segment(args, yolo, seg, buf, run_thumbs):
    """-> (stats, chosen [(frame_index, t_rel, box, crop, region_area, side)])."""
    import cv2
    frames = buf.frames
    if len(frames) > args.seg_scan:              # evenly spaced over the segment
        pick = np.linspace(0, len(frames) - 1, args.seg_scan).round().astype(int)
        frames = [frames[i] for i in sorted(set(pick.tolist()))]
    cands, n_person, n_run_dup = [], 0, 0
    for fidx, t_rel, bgr in frames:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bbox = yolo.box(rgb)
        if bbox is None:
            continue
        box = person_box(rgb, bbox)
        crop = finish_crop(rgb, box)
        if crop is None:
            continue
        n_person += 1
        th = _gallery_thumb(crop)
        if args.run_dedup > 0 and any(_sim(th, k) > args.run_dedup for k in run_thumbs):
            n_run_dup += 1
            continue
        cands.append((fidx, t_rel, box, crop, th))
    info, n_shadow, n_empty = {}, 0, 0
    for k, (fidx, t_rel, box, crop, th) in enumerate(cands):
        area, side = {}, None
        if seg is not None:
            polys = {r: p for r, p in seg.predict(crop.convert("RGB")).items() if p and len(p) >= 3}
            area = {r: poly_area(p) for r, p in polys.items()}
            if not area:
                n_empty += 1
                continue
            xs = [x for p in polys.values() for x, _ in p]
            ys = [y for p in polys.values() for _, y in p]
            if (max(xs) - min(xs)) * (max(ys) - min(ys)) < args.shadow_min:   # off-body / shadow
                n_shadow += 1
                continue
            side, _ = body_side(polys, *crop.size)
        info[k] = {"area": area, "side": side, "t": fidx, "thumb": th,
                   "sharp": _sharpness(np.asarray(crop.convert("RGB")))}
    if info:                                     # blur gate, only if it leaves something
        vals = sorted(v["sharp"] for v in info.values())
        floor = max(args.min_sharpness, args.blur_rel * vals[len(vals) // 2])
        info = {k: v for k, v in info.items() if v["sharp"] >= floor} or info
    chosen = []
    if info:
        ids, _ = select_gallery(info, args.frames_per_segment, args.per_side,
                                args.quota_rel, args.gallery_dedup, (0.97, 0.99))
        chosen = [(cands[k][0], cands[k][1], cands[k][2], cands[k][3],
                   {r: round(a, 4) for r, a in info[k]["area"].items()},
                   SIDES[info[k]["side"]] if info[k]["side"] is not None else None,
                   cands[k][4]) for k in ids]
    stats = {"n_scanned": len(frames), "n_person": n_person, "n_run_dup": n_run_dup,
             "n_offbody": n_shadow, "n_nobody": n_empty}
    return stats, chosen


def publish_segment(out_root: Path, run_id, buf, chosen, stats):
    """<out_root>/<seg_id>/{<run_id>/<crops>.jpg, gallery_manifest.jsonl, session.json};
    crops first, manifest last via rename, so the Spark never sees half a gallery."""
    sdir = out_root / buf.seg_id
    vdir = sdir / run_id
    vdir.mkdir(parents=True, exist_ok=True)
    wire, local = [], []
    for fidx, t_rel, box, crop, region_area, side, _ in chosen:
        name = f"{buf.seg_id}_f{fidx:06d}.jpg"
        crop.save(vdir / name, quality=95)
        e = {"video": run_id, "video_id": run_id, "run_id": run_id,
             "segment_id": buf.seg_id, "segment_idx": buf.idx,
             "frame_index": fidx, "timestamp_s": round(t_rel, 2),
             "person_box_px": [round(v, 1) for v in box], "crop_size": list(crop.size),
             "image": f"{run_id}/{name}", "region_area": region_area or None, "side": side,
             "gallery_select": "orin-sapiens" if region_area else "orin-yoloe"}
        wire.append(json.dumps(e))
        local.append(str(vdir / name))
    (sdir / "session.json").write_text(json.dumps(
        {"segment_id": buf.seg_id, "run_id": run_id, "segment_idx": buf.idx,
         "ts_local": time.strftime("%Y-%m-%d %H:%M:%S"), "n_crops": len(wire),
         "host": socket.gethostname(), **stats}, indent=1), encoding="utf-8")
    tmp = sdir / "gallery_manifest.jsonl.tmp"
    tmp.write_text("\n".join(wire) + "\n" if wire else "", encoding="utf-8")
    os.replace(tmp, sdir / "gallery_manifest.jsonl")
    return local


# --------------------------------------------------------------------------
# controller: triggers -> runs/segments; one worker thread does the GPU selection
# --------------------------------------------------------------------------
class RunController:
    def __init__(self, args, src, yolo, seg, out_root, store):
        self.args, self.src, self.yolo, self.seg = args, src, yolo, seg
        self.out_root, self.store = out_root, store
        self.events, self.jobs = queue.Queue(), queue.Queue()
        self.run_thumbs = {}
        self.run_id, self.run_t0, self.seg_n, self.region = None, 0.0, 0, None
        self.capturing = True
        self.last_segment = None
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()
        self._ctl = threading.Thread(target=self._control, daemon=True)
        self._ctl.start()

    def emit(self, kind, state, source="?"):
        kind, state = str(kind).lower().strip(), str(state).lower().strip()
        if kind not in ("global", "region") or state not in ("start", "stop"):
            raise ValueError(f"bad trigger kind={kind!r} state={state!r}")
        self.events.put((kind, state, source))

    def status(self):
        return {"run_id": self.run_id, "region_open": self.region.seg_id if self.region else None,
                "queued_segments": self.jobs.qsize(), "capturing": self.capturing,
                "last_segment": self.last_segment,
                "camera": {"frames": self.src.n_frames, "fps": round(self.src.fps or 0, 1),
                           "size": [self.src.w, self.src.h],
                           "age_s": round(time.time() - self.src.last_ok, 1) if self.src.last_ok else None}}

    def shutdown(self, timeout=None):
        self.emit("global", "stop", "shutdown")
        self.events.put(None)
        self._ctl.join(timeout=10)
        self.capturing = False
        self.jobs.put(None)
        self._worker.join(timeout=timeout)

    def _control(self):
        while True:
            ev = self.events.get()
            if ev is None:
                return
            kind, state, source = ev
            try:
                getattr(self, f"_{kind}_{state}")(source)
            except Exception as e:
                print(f"[extract] !! {kind} {state} from {source} failed: {e}", flush=True)

    def _global_start(self, source):
        if self.run_id:
            print(f"[extract] GLOBAL START while run {self.run_id} is open -> closing it", flush=True)
            self._global_stop(source)
        rid = time.strftime("run-%Y%m%d-%H%M%S")
        if (self.store.dir / f"{rid}.json").exists():
            rid += f"-{int(time.time() * 1000) % 1000:03d}"
        self.run_id, self.run_t0, self.seg_n = rid, time.time(), 0
        self.store.open_run(rid, self.args.trigger)
        print(f"\n[extract] ===== GLOBAL START  {rid}  ({source}) =====", flush=True)

    def _global_stop(self, source):
        if not self.run_id:
            print(f"[extract] GLOBAL STOP with no open run ({source}) - ignored", flush=True)
            return
        if self.region:
            self._region_stop(source)
        rid = self.run_id
        self.store.set_state(rid, "closing")
        self.jobs.put(("close", rid))            # FIFO: closes after its segments
        self.run_id = None
        print(f"[extract] ===== GLOBAL STOP   {rid}  ({source}, {self.seg_n} segments) =====",
              flush=True)

    def _region_start(self, source):
        if not self.run_id:
            print("[extract] REGION START with no open run -> opening one", flush=True)
            self._global_start(source + "/implicit")
        if self.region:
            self._region_stop(source)
        self.seg_n += 1
        sid = f"{self.run_id}_s{self.seg_n:02d}"
        self.region = SegmentBuffer(self.src, sid, self.seg_n, self.run_t0, self.args.buffer_fps,
                                    self.args.buffer_max, self.args.buffer_dedup)
        self.store.add_segment(self.run_id, {"id": sid, "idx": self.seg_n, "status": "capturing",
                                             "t_start": self.region.t_start, "t_stop": None,
                                             "n_crops": 0})
        print(f"[extract] -- REGION START {sid}  ({source})", flush=True)

    def _region_stop(self, source):
        if not self.region:
            print(f"[extract] REGION STOP with no open region ({source}) - ignored", flush=True)
            return
        buf = self.region.close()
        self.region = None
        self.store.update_segment(self.run_id, buf.seg_id, status="queued", t_stop=buf.t_stop,
                                  n_buffered=len(buf.frames), n_sampled=buf.n_sampled,
                                  n_dup=buf.n_dup)
        self.jobs.put(("segment", self.run_id, buf))
        print(f"[extract] -- REGION STOP  {buf.seg_id}  ({source}) {buf.t_stop - buf.t_start:.1f}s, "
              f"{len(buf.frames)} frames kept ({buf.n_dup} duplicates dropped), "
              f"backlog {self.jobs.qsize()}", flush=True)

    def _work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job[0] == "close":
                self.run_thumbs.pop(job[1], None)
                self.store.set_state(job[1], "closed")
                print(f"[extract] run {job[1]} CLOSED - every segment published", flush=True)
                continue
            _, rid, buf = job
            self.store.update_segment(rid, buf.seg_id, status="selecting")
            t0 = time.perf_counter()
            try:
                sent = self.run_thumbs.setdefault(rid, [])
                stats, chosen = select_segment(self.args, self.yolo, self.seg, buf, sent)
                sent += [c[6] for c in chosen]
                stats["select_s"] = round(time.perf_counter() - t0, 2)
                local = publish_segment(self.out_root, rid, buf, chosen, stats)
                self.store.update_segment(rid, buf.seg_id, status="done", n_crops=len(chosen), **stats)
                self.last_segment = {"id": buf.seg_id, "n_crops": len(chosen), **stats}
                print(f"[extract] >>> {buf.seg_id}: {len(chosen)} crop(s) published "
                      f"(person in {stats['n_person']}/{stats['n_scanned']}, "
                      f"{stats['n_run_dup']} already sent, {stats['n_offbody']} off-body) "
                      f"in {stats['select_s']:.1f}s", flush=True)
                waiting = sum(1 for j in list(self.jobs.queue) if j and j[0] == "segment")
                if waiting:
                    print(f"[extract] !! selection is behind: {waiting} segment(s) waiting "
                          f"(lower --seg-scan)", flush=True)
                if self.args.archive_root and local:
                    dest = Path(self.args.archive_root) / buf.seg_id
                    dest.mkdir(parents=True, exist_ok=True)
                    for p in local:
                        shutil.copy2(p, dest / os.path.basename(p))
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.store.update_segment(rid, buf.seg_id, status="failed", error=str(e))
                print(f"[extract] !! {buf.seg_id} selection failed: {e}", flush=True)
            finally:
                buf.frames = []


# --------------------------------------------------------------------------
# trigger sources + HTTP
# --------------------------------------------------------------------------
def timer_source(ctl, args, stop_evt):
    runs = 0
    while not stop_evt.is_set():
        ctl.emit("global", "start", "timer")
        for _ in range(args.timer_segments):
            ctl.emit("region", "start", "timer")
            if stop_evt.wait(args.window_sec):
                return
            ctl.emit("region", "stop", "timer")
        ctl.emit("global", "stop", "timer")
        runs += 1
        if args.timer_runs and runs >= args.timer_runs:
            print(f"[extract] timer: {runs} run(s) done; idle, still serving", flush=True)
            return
        if stop_evt.wait(args.timer_gap):
            return


def ros_trigger_source(ctl, topic, node):
    """std_msgs/String "global start" | "global stop" | "region start" | "region stop"."""
    from std_msgs.msg import String

    def cb(msg):
        parts = msg.data.replace("_", " ").split()
        try:
            ctl.emit(parts[0], parts[1], f"ros:{topic}")
        except (ValueError, IndexError):
            node.get_logger().warn(f"bad trigger {msg.data!r} (want e.g. 'region start')")
    return node.create_subscription(String, topic, cb, 10)


class Handler(SimpleHTTPRequestHandler):
    root = "."
    ctl = None
    accept_triggers = False

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=self.root, **kw)

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _trigger(self, p):
        if not self.accept_triggers:
            return self._json(409, {"error": "not started with --trigger http"})
        try:
            self.ctl.emit(p.get("kind"), p.get("state"), f"http:{self.client_address[0]}")
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        self._json(200, {"ok": True, **p})

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path.rstrip("/")
        if p == "/runs":
            runs = []
            rdir = Path(self.root) / "runs"
            for f in sorted(rdir.glob("*.json")) if rdir.is_dir() else []:
                try:
                    runs.append(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass                       # being replaced; next poll
            return self._json(200, {"runs": runs, "status": self.ctl.status() if self.ctl else None})
        if p == "/status":
            return self._json(200, self.ctl.status() if self.ctl else {"loading": True})
        if p == "/trigger":
            return self._trigger({k: v[0] for k, v in parse_qs(u.query).items()})
        super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path.rstrip("/") != "/trigger":
            return self._json(404, {"error": "POST only on /trigger"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json(400, {"error": "body must be JSON"})
        self._trigger(body)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.1.1", 9))          # no packet sent; picks the LAN interface
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("camera")
    g.add_argument("--source", choices=["fcb", "ros", "v4l2", "file"], default="ros")
    g.add_argument("--image-topic", default="/fcb_driver/image_raw/compressed")
    g.add_argument("--device", default="", help="v4l2: /dev/video0; file: a video path")
    g.add_argument("--fcb-driver", choices=["fcbbbb", "manipulator"], default="fcbbbb",
                   help="driver bundle for direct FCB capture")
    g.add_argument("--flip", action="store_true", help="rotate camera frames another 180 degrees")
    g.add_argument("--cw90", action="store_true", help="rotate camera frames clockwise")
    g.add_argument("--width", type=int, default=1920)
    g.add_argument("--height", type=int, default=1080)
    g.add_argument("--fps", type=float, default=30.0)
    g = ap.add_argument_group("triggers")
    g.add_argument("--trigger", choices=["timer", "http", "ros"], default="http")
    g.add_argument("--trigger-topic", default="/frame_extraction/trigger")
    g.add_argument("--window-sec", type=float, default=5.0, help="timer: seconds per segment")
    g.add_argument("--timer-segments", type=int, default=4, help="timer: segments per run")
    g.add_argument("--timer-runs", type=int, default=0, help="timer: stop after N runs (0 = never)")
    g.add_argument("--timer-gap", type=float, default=0.0)
    g = ap.add_argument_group("selection (defaults = the Spark galleries)")
    g.add_argument("--frames-per-segment", type=int, default=2, help="K crops sent per segment")
    g.add_argument("--per-side", type=int, default=1, help="max crops per side within a segment")
    g.add_argument("--seg-scan", type=int, default=4,
                   help="candidate frames per segment through YOLOE (+ Sapiens2); bounds the time")
    g.add_argument("--buffer-fps", type=float, default=1.0)
    g.add_argument("--buffer-dedup", type=float, default=0.95)
    g.add_argument("--buffer-max", type=int, default=32)
    g.add_argument("--run-dedup", type=float, default=0.95,
                   help="skip candidates like a crop already sent this run (0 = off)")
    g.add_argument("--gallery-dedup", type=float, default=0.95)
    g.add_argument("--quota-rel", type=float, default=0.3)
    g.add_argument("--blur-rel", type=float, default=0.2)
    g.add_argument("--min-sharpness", type=float, default=0.0)
    g.add_argument("--shadow-min", type=float, default=0.2,
                   help="segmented body must span this share of the crop (else off-body)")
    g = ap.add_argument_group("models")
    g.add_argument("--yoloe-weights", default=str(HERE / "weights" / "yoloe-11l-seg-person.pt"))
    g.add_argument("--person-conf", type=float, default=0.25)
    g.add_argument("--yolo-device", default="cuda:0")
    g.add_argument("--sapiens-model", default=str(HERE / "weights" / "sapiens2_regions_all_bf16"))
    g.add_argument("--no-sapiens", action="store_true", help="select without Sapiens2")
    g.add_argument("--sapiens-rotate", choices=["auto", "none"], default="none",
                   help="none: 1 pass per crop (~2x faster); auto: landscape crops tried at +/-90")
    g.add_argument("--sapiens-min-conf", type=float, default=0.85)
    g.add_argument("--sapiens-min-region", type=float, default=0.005)
    g = ap.add_argument_group("serving")
    g.add_argument("--out-root", default=os.path.expanduser("~/frame_extraction_sessions"))
    g.add_argument("--archive-root", default=os.path.expanduser("~/frame_extraction_archive"),
                   help="copy of every crop sent, per segment ('' = off)")
    g.add_argument("--host", default="0.0.0.0")
    g.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    store = RunStore(out_root)
    Handler.root, Handler.accept_triggers = str(out_root), args.trigger == "http"
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    ip = lan_ip()
    print(f"[extract] serving {out_root} on http://{ip}:{args.port}/  (GET /runs /status"
          + (", POST /trigger" if args.trigger == "http" else "") + ")", flush=True)

    t0 = time.perf_counter()
    yolo = PersonDetector(args.yoloe_weights, args.yolo_device, args.person_conf)
    seg = None
    if not args.no_sapiens:
        from segmenter import SapiensRegions
        seg = SapiensRegions(args.sapiens_model, rotate=args.sapiens_rotate,
                             min_conf=args.sapiens_min_conf, min_region_frac=args.sapiens_min_region)
    print("[extract] YOLOE" + ("" if seg is None else " + Sapiens2") +
          f" loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    src = open_source(args.source, args.device, args.image_topic, args.width, args.height, args.fps,
                      fcb_driver=args.fcb_driver, flip=args.flip, cw90=args.cw90)
    if args.source == "ros" and not src.wait_first(15):
        print(f"[extract] !! nothing on {args.image_topic} yet (is fcb_driver running with "
              f"publish_image:=true?) - waiting for it", flush=True)
    print(f"[extract] camera: {args.source} {args.image_topic if args.source == 'ros' else args.device} "
          f"{src.w}x{src.h} ~{src.fps:.0f} fps", flush=True)

    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    ctl = RunController(args, src, yolo, seg, out_root, store)
    Handler.ctl = ctl
    stop_evt = threading.Event()
    if args.trigger == "timer":
        threading.Thread(target=timer_source, args=(ctl, args, stop_evt), daemon=True).start()
        print(f"[extract] trigger=timer: {args.timer_segments} x {args.window_sec:g}s segments per "
              f"run, K={args.frames_per_segment}", flush=True)
    elif args.trigger == "ros":
        node = src.node if args.source == "ros" else None
        if node is None:
            import rclpy
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("frame_extractor_trigger")
            ex = rclpy.executors.SingleThreadedExecutor()
            ex.add_node(node)
            threading.Thread(target=ex.spin, daemon=True).start()
        ros_trigger_source(ctl, args.trigger_topic, node)
        print(f"[extract] trigger=ros: listening on {args.trigger_topic} "
              f"(std_msgs/String 'region start' ...)", flush=True)
    else:
        print(f"[extract] trigger=http: POST http://{ip}:{args.port}/trigger "
              f"(rover_trigger.py --server http://{ip}:{args.port} region start)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[extract] Ctrl-C: stop capturing, closing the open run ...", flush=True)
    stop_evt.set()
    try:
        ctl.shutdown()
        src.close()
        print("[extract] capture stopped; still SERVING for the Spark. Ctrl-C again to exit.",
              flush=True)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[extract] exit.", flush=True)


if __name__ == "__main__":
    main()
