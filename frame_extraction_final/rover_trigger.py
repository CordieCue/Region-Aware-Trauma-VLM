"""Send one rover trigger to fcb_rover_server.py (--trigger http). Stdlib only.

  python rover_trigger.py --server http://127.0.0.1:8090 global start
  python rover_trigger.py --server http://127.0.0.1:8090 region start
  python rover_trigger.py --server http://127.0.0.1:8090 region stop
  python rover_trigger.py --server http://127.0.0.1:8090 global stop
  python rover_trigger.py --server http://127.0.0.1:8090 status

Until the rover's own topics are settled this doubles as the reference for the
adapter: whatever the rover publishes just has to end up as this one POST.
"""
import argparse
import json
import urllib.request


def send(server, kind, state, timeout=5):
    req = urllib.request.Request(
        server.rstrip("/") + "/trigger", method="POST",
        data=json.dumps({"kind": kind, "state": state}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("kind", choices=["global", "region", "status"])
    ap.add_argument("state", nargs="?", choices=["start", "stop"])
    a = ap.parse_args()
    if a.kind == "status":
        with urllib.request.urlopen(a.server.rstrip("/") + "/runs", timeout=5) as r:
            d = json.loads(r.read())
        print(json.dumps(d.get("status"), indent=1))
        for run in d.get("runs", [])[-3:]:
            segs = run.get("segments", [])
            print(f"{run['run_id']}  {run['state']:8s}  {len(segs)} segs  "
                  + " ".join(f"{s['idx']}:{s['status']}/{s.get('n_crops', 0)}"
                             for s in segs))
        return
    if not a.state:
        ap.error("start or stop required")
    print(send(a.server, a.kind, a.state))


if __name__ == "__main__":
    main()
