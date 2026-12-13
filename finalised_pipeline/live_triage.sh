#!/usr/bin/env bash
# One-shot launcher for the live casualty link on the DGX Spark, in one tmux session:
#
#   window "qwen"   vLLM engine (serve_qwen35_triage.sh), then its log
#   window "obc"    link watch: what the OBC is serving now + the latest verdicts (read only)
#   window "infer"  run_trauma.py --obc: pulls each finished segment from the OBC, judges it,
#                   final verdict per run after GLOBAL STOP (waits for engine + OBC first)
#   window "mock"   only with MOCK=1: a saved gallery served as a stand-in OBC
#
#   ./live_triage.sh                 start (attaches if it is already running)
#   ./live_triage.sh stop            close the session AND stop the engine
#   ./live_triage.sh attach          attach to the running session
#
# Knobs (env vars):
#   OBC=http://<extractor-host>:8090    frame extractor endpoint; set this for a remote device
#                                    serves on :8090 (the port its "DGX viewer:" line prints).
#                                    "http://" may be left out. MOCK=1 default: http://127.0.0.1:8091
#   (model)                          default new_gcp_weights/trauma_final_weights (all-data SFT
#                                    epoch2); BACKUP=1 = trauma_backup_final_weights (all-but-held-out
#                                    GRPO step 20); MODEL_DIR=<merged dir> = any other model
#   PORT=8100  TAG=final  UTIL=0.20  engine port / container suffix / memory share
#   OUT=results_live                 results folder (restart-safe: resumes from <OUT>/pulled)
#   SKIP_EXISTING=0                  1 = ignore runs already on the OBC at start-up
#   EXTRA="..."                      more run_trauma.py arguments (e.g. "--decide vote")
#   MOCK=1 [MOCK_GALLERY=dir]        serve a saved gallery on :8091 as the OBC (no rover needed)
#   SESSION=triage_live              tmux session name
#
# tmux: Ctrl-b n / Ctrl-b p = next / previous window, Ctrl-b d = detach (everything keeps running).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
BIG_VLM="$(dirname "$HERE")"
PY="${PY:-python3}"
SESSION="${SESSION:-triage_live}"
BACKUP="${BACKUP:-0}"
if [ "$BACKUP" = 1 ]; then DEFAULT_MODEL=trauma_backup_final_weights; else DEFAULT_MODEL=trauma_final_weights; fi
MODEL_DIR="${MODEL_DIR:-$BIG_VLM/weights/$DEFAULT_MODEL}"
MODEL_DIR="${MODEL_DIR%/}"
PORT="${PORT:-8100}"
TAG="${TAG:-final}"
UTIL="${UTIL:-0.20}"
OUT="${OUT:-results_live}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
EXTRA="${EXTRA:-}"
MOCK="${MOCK:-0}"
MOCK_GALLERY="${MOCK_GALLERY:-$BIG_VLM/data/gallery}"
if [ "$MOCK" = 1 ]; then OBC="${OBC:-http://127.0.0.1:8091}"; else OBC="${OBC:-http://127.0.0.1:8090}"; fi
case "$OBC" in *://*) ;; *) OBC="http://$OBC";; esac
OBC="${OBC%/}"
case "$OUT" in /*) OUTDIR="$OUT";; *) OUTDIR="$HERE/$OUT";; esac
ENGINE_URL="http://127.0.0.1:$PORT/v1"
CONTAINER="qwen35-triage-$TAG"
engine_up() { curl -fsS --max-time 3 "$ENGINE_URL/models" >/dev/null 2>&1; }
serving()   { local m; m="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/model"}}{{.Source}}{{end}}{{end}}' \
                "$CONTAINER" 2>/dev/null)"; echo "${m%/}"; }   # model dir the engine container mounts
obc_up()    { curl -fsS --max-time 4 "$OBC/runs" >/dev/null 2>&1; }

case "${1:-start}" in
  # ---------------- the windows ----------------
  _qwen)
    # reuse a running engine only if it serves THIS model (main and backup share the port/tag)
    SERVING="$(serving)"
    if engine_up && [ "$SERVING" = "$MODEL_DIR" ]; then
      echo "engine already up on :$PORT serving $MODEL_DIR"
    else
      if engine_up && [ -n "$SERVING" ]; then
        echo "engine $CONTAINER serves $SERVING, not $MODEL_DIR -> restarting it with $MODEL_DIR"; fi
      cd "$BIG_VLM"
      FOLDS=custom MODEL_DIR="$MODEL_DIR" TAG="$TAG" PORT="$PORT" UTIL="$UTIL" ./serve_qwen35_triage.sh
    fi
    exec docker logs -f --tail 5 "$CONTAINER" ;;
  _watch)
    set +eo pipefail                     # a down OBC / no verdicts yet must not end the watch
    while true; do
      clear; echo "$(date +%T)  OBC $OBC   engine $ENGINE_URL: $(engine_up && echo up || echo DOWN)"
      curl -fsS --max-time 4 "$OBC/runs" | "$PY" -c '
import json, sys
d = json.load(sys.stdin); runs = d.get("runs", []) if isinstance(d, dict) else d
runs = sorted(runs, key=lambda r: r.get("t_start") or 0)
print("%d runs on the OBC (last 10):" % len(runs))
for r in runs[-10:]:
    s = r.get("segments", [])
    done = sum(x.get("status") in ("done", "failed") for x in s)
    print("  %-34s %-8s %d/%d segments final" % (r.get("run_id", "?"), r.get("state", "?"), done, len(s)))
' || echo "  OBC not answering: NX down / off the network, or the pipeline not running there
  (on the NX: cd ~/podman_rover && ./rover.sh teleops; check: curl $OBC/runs)"
      echo; echo "latest verdicts in $OUTDIR:"
      ls -t "$OUTDIR"/*/verdict.json 2>/dev/null | head -5 | while read -r f; do
        "$PY" -c '
import json, sys
v = json.load(open(sys.argv[1]))
inj = {k: x for k, x in v["verdict"].items() if x != "None"}
print("  %-34s %s  (%s frames, %s s after STOP)" % (v["run_id"], inj or "all None",
      v.get("n_frames"), v.get("latency_after_global_stop_s")))' "$f"
      done
      sleep 3
    done ;;
  _infer)
    cd "$HERE"
    # wait for the engine serving THIS model (an old engine may still answer while "qwen" swaps it)
    echo "waiting for the engine at $ENGINE_URL serving $MODEL_DIR ..."
    until engine_up && [ "$(serving)" = "$MODEL_DIR" ]; do sleep 5; done; echo "engine up"
    echo "waiting for the OBC at $OBC ...";           until obc_up;    do sleep 3; done; echo "OBC up"
    SKIP_ARG=(); [ "$SKIP_EXISTING" = 1 ] && SKIP_ARG=(--obc-skip-existing)
    # shellcheck disable=SC2086
    HF_HUB_OFFLINE=1 exec "$PY" run_trauma.py --obc "$OBC" --out "$OUT" --vllm-urls "$ENGINE_URL" \
        "${SKIP_ARG[@]}" $EXTRA ;;
  _mock)
    cd "$HERE"; exec "$PY" obc_receiver.py --mock-serve "$MOCK_GALLERY" --port 8091 ;;
  # ---------------- user commands ----------------
  stop)
    tmux kill-session -t "$SESSION" 2>/dev/null && echo "tmux session $SESSION closed" || true
    docker rm -f "$CONTAINER" >/dev/null 2>&1 && echo "engine $CONTAINER stopped" || true
    exit 0 ;;
  attach) exec tmux attach -t "$SESSION" ;;
  start) ;;
  *) echo "usage: $0 [start|stop|attach]"; exit 2 ;;
esac

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session $SESSION already running ($0 stop, then start again, to restart it)"
  if [ -t 1 ]; then exec tmux attach -t "$SESSION"; fi; exit 0
fi
[ -f "$MODEL_DIR/config.json" ] || { echo "no merged model in $MODEL_DIR"; exit 2; }
if [ "$MOCK" = 1 ] && [ ! -f "$MOCK_GALLERY/gallery_manifest.jsonl" ]; then
  echo "MOCK_GALLERY has no gallery_manifest.jsonl: $MOCK_GALLERY"; exit 2; fi

# the tmux server may be older than this shell: hand every knob to the windows explicitly.
# Each window drops to a shell when its command ends (Ctrl-C too), so errors stay readable
# and the command can be rerun with arrow-up.
ENVS=()
for v in PY SESSION BACKUP MODEL_DIR PORT TAG UTIL OUT SKIP_EXISTING EXTRA MOCK MOCK_GALLERY OBC; do
  ENVS+=(-e "$v=${!v}")
done
win() {  # win NAME SUBCOMMAND
  if [ "$1" = qwen ]; then tmux new-session -d -s "$SESSION" -n qwen -c "$HERE" "${ENVS[@]}"
  else tmux new-window -t "$SESSION" -n "$1" -c "$HERE" "${ENVS[@]}"; fi
  tmux send-keys -t "$SESSION:$1" "./$(basename "$SELF") $2" C-m
}
win qwen _qwen
[ "$MOCK" = 1 ] && win mock _mock
win obc _watch
win infer _infer

echo "tmux session '$SESSION': windows qwen$([ "$MOCK" = 1 ] && echo ' mock') obc infer"
echo "  model  $MODEL_DIR -> $ENGINE_URL"
echo "  OBC    $OBC -> results in $OUTDIR"
echo "  attach: tmux attach -t $SESSION     stop all: SESSION=$SESSION TAG=$TAG $0 stop"
if [ -t 1 ]; then exec tmux attach -t "$SESSION:infer"; fi
