"""Receiver end of the OBC -> Spark frame link (standard library only).

The on-board computer (OBC) runs the frame extraction: per casualty it picks a few person
crops per rover segment and publishes them. This module is the Spark side: it polls the
OBC, downloads every published segment once, and hands the frames to whoever consumes
them (trauma_pipeline.py --obc ..., later gate3_pipeline.py).

The Spark only makes OUTBOUND requests (its firewall blocks inbound), so the OBC is the
HTTP server and the Spark is the client.

WIRE FORMAT (what the transmitter on the OBC has to serve; the earlier Orin NX server,
distill_dataset/RFT_data/fcb_rover_server.py, already speaks it):

  GET /runs  ->  {"runs": [RUN, ...]}
      RUN = {"run_id":   "<id>",                  one casualty = one run
             "state":    "open" | "closing" | "closed",
                         open    = capturing (after GLOBAL START)
                         closing = GLOBAL STOP received, segments still being selected
                         closed  = every segment is final
             "t_start":  <epoch s>, "t_stop": <epoch s or null>,
             "segments": [SEG, ...]}
      SEG = {"id":      "<segment id>",           unique, e.g. "<run_id>_s03"
             "status":  "capturing" | "selecting" | "done" | "failed",
                         only "done" / "failed" are final; anything else = not ready yet
             "n_crops": <int>}                    0 = nothing to pull

  GET /<segment id>/gallery_manifest.jsonl  ->  one JSON object per line, one per crop:
      {"image": "<path relative to the segment dir>", "video_id": "<run_id>",
       "frame_index": <int>, "timestamp_s": <float, optional>, ...}
      (an absolute "image" path is reduced to "<video_id>/<file name>")

  GET /<segment id>/<image path>            ->  the crop (JPEG/PNG) of ONE casualty, cut
                                                to the person box the way the training
                                                galleries were (12% padding, min side 384)

Use:
    rx = ObcReceiver("http://127.0.0.1:8090", local="pulled_obc")
    for ev in rx.events():
        ev["type"] == "run_start"      GLOBAL START seen           ev["run_id"], ev["run"]
        ev["type"] == "segment"        a segment's crops are here  ev["entries"] (local paths)
        ev["type"] == "segment_empty"  a final segment without crops (or one that failed)
        ev["type"] == "run_stop"       GLOBAL STOP seen
        ev["type"] == "run_closed"     run closed AND every segment delivered -> verdict time
An event counts as delivered when the consumer asks for the next one, so a crash while a
segment is being processed re-delivers that segment after a restart.

No OBC at hand? Serve any saved gallery in this format and point the receiver at it:
    python obc_receiver.py --mock-serve <gallery dir> --port 8090      (terminal 1)
    python obc_receiver.py --server http://127.0.0.1:8090 --once       (terminal 2)
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_SERVER = "http://0.0.0.0:8091"
FINAL_SEGMENT = ("done", "failed")
MAX_FAILS = 3


class ObcReceiver:
    def __init__(self, server: str = DEFAULT_SERVER, local: str = "pulled_obc",
                 poll: float = 1.0, timeout: float = 30.0, skip_existing: bool = False):
        if "://" not in server:
            server = "http://" + server
        self.server = server.rstrip("/")
        self.local = Path(local).resolve()
        self.local.mkdir(parents=True, exist_ok=True)
        self.poll, self.timeout = poll, timeout
        self.skip_existing = skip_existing
        self._state_path = self.local / "receiver_state.json"
        # run_id -> {"segments": [delivered segment ids], "closed": bool}
        self.state = (json.loads(self._state_path.read_text())
                      if self._state_path.is_file() else {})
        self._announced = {}                # run_id -> "open" | "stopped"  (this process only)
        self._fails = {}                    # segment id -> consecutive pull failures
        self._skip = set()

    # ---- transport -------------------------------------------------------------
    def _get(self, path: str, timeout=None) -> bytes:
        req = urllib.request.Request(f"{self.server}/{path.lstrip('/')}",
                                     headers={"User-Agent": "spark-obc-receiver/1.0"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return r.read()

    def list_runs(self) -> list:
        data = json.loads(self._get("runs", 10).decode("utf-8", "replace"))
        runs = data.get("runs", []) if isinstance(data, dict) else data
        return sorted(runs, key=lambda r: r.get("t_start") or 0)

    @staticmethod
    def _rel_image(entry: dict, sid: str) -> str:
        """Segment-relative "<video_id>/<crop>" of one manifest entry (see WIRE FORMAT)."""
        img = (entry.get("image") or "").strip()
        if not img:
            return ""
        if not img.startswith("/"):
            return img
        parts = img.split("/")
        if sid in parts:                       # ".../<sid>/<video_id>/<crop>.jpg"
            return "/".join(parts[parts.index(sid) + 1:])
        vid = entry.get("video_id") or ""
        return os.path.join(vid, os.path.basename(img)) if vid else os.path.basename(img)

    def pull_segment(self, sid: str) -> list:
        """Download one segment into <local>/<sid>/ -> its manifest entries, with "image"
        rewritten to the local absolute path."""
        seg_dir = self.local / sid
        seg_dir.mkdir(parents=True, exist_ok=True)
        text = self._get(f"{sid}/gallery_manifest.jsonl").decode("utf-8", "replace")
        entries = [json.loads(l) for l in text.splitlines() if l.strip()]
        out = []
        for e in entries:
            rel = self._rel_image(e, sid)
            if not rel:
                continue
            target = (seg_dir / rel).resolve()
            if seg_dir not in target.parents:          # never write outside the segment dir
                raise ValueError(f"manifest image path escapes the segment dir: {rel!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not (target.exists() and target.stat().st_size > 0):
                tmp = target.with_suffix(target.suffix + ".part")
                tmp.write_bytes(self._get(f"{sid}/{rel.lstrip('/')}", 60))
                tmp.replace(target)
            out.append({**e, "image": str(target)})
        (seg_dir / "gallery_manifest.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in out), encoding="utf-8")
        return out

    # ---- bookkeeping -----------------------------------------------------------
    def _save(self):
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self._state_path)

    def _run_state(self, rid):
        return self.state.setdefault(rid, {"segments": [], "closed": False})

    # ---- event stream ----------------------------------------------------------
    def _pass(self):
        """One poll of the OBC -> events, oldest run first."""
        try:
            runs = self.list_runs()
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            yield {"type": "unreachable", "error": str(e)}
            return
        if self.skip_existing:                 # ignore whatever was there at start-up
            self._skip |= {r.get("run_id") for r in runs}
            self.skip_existing = False
            return
        for run in runs:
            rid = run.get("run_id")
            if not rid or rid in self._skip:
                continue
            st = self._run_state(rid)
            if st["closed"]:
                continue
            segs = run.get("segments", [])
            if rid not in self._announced:
                self._announced[rid] = "open"
                yield {"type": "run_start", "run_id": rid, "run": run}
            if run.get("state") in ("closing", "closed") and self._announced[rid] == "open":
                self._announced[rid] = "stopped"
                yield {"type": "run_stop", "run_id": rid, "run": run}
            for seg in segs:
                sid, status = seg.get("id"), seg.get("status")
                if not sid or sid in st["segments"] or status not in FINAL_SEGMENT:
                    continue
                ev = {"run_id": rid, "segment_id": sid, "segment": seg, "run": run}
                if status == "failed" or not seg.get("n_crops"):
                    ev.update(type="segment_empty", entries=[])
                else:
                    try:
                        ev.update(type="segment", entries=self.pull_segment(sid))
                    except Exception as e:
                        n = self._fails[sid] = self._fails.get(sid, 0) + 1
                        if n < MAX_FAILS:
                            yield {"type": "pull_error", "run_id": rid, "segment_id": sid,
                                   "error": str(e), "attempt": n}
                            continue
                        ev.update(type="segment_empty", entries=[], error=str(e))
                yield ev
                st["segments"].append(sid)     # reached only after the consumer came back
                self._save()
            if run.get("state") == "closed" and all(s.get("id") in st["segments"] for s in segs):
                yield {"type": "run_closed", "run_id": rid, "run": run}
                st["closed"] = True
                self._save()

    def events(self, once: bool = False):
        """Endless stream of events (see the module doc). once=True: one poll, then stop."""
        while True:
            yield from self._pass()
            if once:
                return
            time.sleep(self.poll)


# ---------------------------------------------------------------------------
# stand-in OBC: serve a saved gallery in the wire format (testing without hardware)
# ---------------------------------------------------------------------------
def mock_serve(gallery_dir: str, port: int = 8090, per_segment: int = 2,
               segment_sec: float = 2.0, host: str = "127.0.0.1"):
    """Every casualty (video_id) of <gallery_dir>/gallery_manifest.jsonl becomes one run,
    cut into segments of `per_segment` crops. Runs play one after another: a segment
    turns "done" every `segment_sec` seconds, then the run closes. Returns the server."""
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    root = Path(gallery_dir).resolve()
    by_vid = {}
    for line in (root / "gallery_manifest.jsonl").read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            by_vid.setdefault(e["video_id"], []).append(e)
    t0 = time.time()
    plan, t = [], 0.0                          # (run_id, t_start, [(sid, entries, t_done)], t_closed)
    for vid, es in by_vid.items():
        segs, ts = [], t
        for i in range(0, len(es), per_segment):
            t += segment_sec
            segs.append((f"{vid}_s{i // per_segment:02d}", es[i:i + per_segment], t))
        t += 0.5
        plan.append((vid, ts, segs, t))
    seg_entries = {sid: es for _, _, segs, _ in plan for sid, es, _ in segs}

    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            now = time.time() - t0
            parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
            if parts == ["runs"]:
                runs = []
                for rid, ts, segs, tc in plan:
                    if now < ts:
                        continue
                    last = segs[-1][2] if segs else ts
                    runs.append({
                        "run_id": rid, "t_start": t0 + ts,
                        "t_stop": t0 + last if now >= last else None,
                        "state": "closed" if now >= tc else "closing" if now >= last else "open",
                        "segments": [{"id": sid, "n_crops": len(es),
                                      "status": "done" if now >= td else "capturing"}
                                     for sid, es, td in segs if now >= td - segment_sec]})
                return self._send(json.dumps({"runs": runs}).encode(), "application/json")
            if len(parts) == 2 and parts[1] == "gallery_manifest.jsonl" and parts[0] in seg_entries:
                rows = [{**e, "image": f"{e['video_id']}/{os.path.basename(e['image'])}"}
                        for e in seg_entries[parts[0]]]
                return self._send("".join(json.dumps(r) + "\n" for r in rows).encode(),
                                  "application/x-ndjson")
            if len(parts) == 3 and parts[0] in seg_entries:
                f = (root / parts[1] / parts[2]).resolve()
                if root in f.parents and f.is_file():
                    return self._send(f.read_bytes(), "application/octet-stream")
            self.send_error(404)

    httpd = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[mock-obc] {len(plan)} run(s), {len(seg_entries)} segment(s) from {root} "
          f"on http://{host}:{port}  (a segment every {segment_sec:g}s)", flush=True)
    return httpd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=DEFAULT_SERVER, help="OBC base URL")
    ap.add_argument("--local", default="pulled_obc", help="where pulled segments are stored")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--skip-existing", action="store_true",
                    help="ignore runs already on the OBC when this starts")
    ap.add_argument("--mock-serve", default=None, metavar="GALLERY_DIR",
                    help="act as a stand-in OBC serving this saved gallery (no receiving)")
    ap.add_argument("--port", type=int, default=8090, help="--mock-serve port")
    ap.add_argument("--per-segment", type=int, default=2, help="--mock-serve crops per segment")
    ap.add_argument("--segment-sec", type=float, default=2.0)
    a = ap.parse_args()
    if a.mock_serve:
        mock_serve(a.mock_serve, a.port, a.per_segment, a.segment_sec)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    rx = ObcReceiver(a.server, a.local, a.poll, skip_existing=a.skip_existing)
    print(f"[obc-rx] polling {rx.server}/runs every {a.poll:g}s -> {rx.local}", flush=True)
    for ev in rx.events(once=a.once):
        t = ev["type"]
        if t == "segment":
            print(f"[obc-rx] segment {ev['segment_id']} of {ev['run_id']}: "
                  f"{len(ev['entries'])} crop(s)", flush=True)
        elif t in ("unreachable", "pull_error"):
            print(f"[obc-rx] {t}: {ev['error']}", flush=True)
        else:
            print(f"[obc-rx] {t} {ev.get('run_id', '')} {ev.get('segment_id', '')}", flush=True)


if __name__ == "__main__":
    main()
