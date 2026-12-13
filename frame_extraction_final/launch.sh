#!/usr/bin/env bash
# Frame extractor on the Orin. Every knob is an env var; extra flags go straight through.
#   ./launch.sh                               camera from ROS, triggers by HTTP (rover)
#   TRIGGER=timer ./launch.sh                 stand-in: 4 x 5 s segments per run, forever
#   TRIGGER=ros ./launch.sh                   std_msgs/String on /frame_extraction/trigger
#   SAPIENS=0 ./launch.sh                     YOLOE only (no Sapiens2)
#   SOURCE=file DEVICE=/path/video.mp4 TRIGGER=timer ./launch.sh     bench test
# Camera first: ./start_camera.sh (or ~/fcb_orin_ros/fcb_ros.sh).
set -eo pipefail
cd "$(dirname "$0")"
SOURCE="${SOURCE:-ros}"              # ros | v4l2 | file
DEVICE="${DEVICE:-}"
TOPIC="${TOPIC:-/fcb_driver/image_raw}"
TRIGGER="${TRIGGER:-http}"           # http | timer | ros
WINDOW_SEC="${WINDOW_SEC:-5}"
SEGMENTS="${SEGMENTS:-4}"
K="${K:-2}"                          # crops sent per segment
SEG_SCAN="${SEG_SCAN:-4}"            # candidates per segment through YOLOE (+ Sapiens2)
ROTATE="${ROTATE:-none}"             # Sapiens2 rotation: none (fast) | auto (as the Spark)
SAPIENS="${SAPIENS:-1}"
RUN_DEDUP="${RUN_DEDUP:-0.95}"
PORT="${PORT:-8090}"
source /opt/ros/jazzy/setup.bash
[ -f "$HOME/fcb_orin_ros/install/setup.bash" ] && source "$HOME/fcb_orin_ros/install/setup.bash"
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
EXTRA=(); [ "$SAPIENS" = 1 ] || EXTRA+=(--no-sapiens)
[ -n "$DEVICE" ] && EXTRA+=(--device "$DEVICE")
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
exec $PY frame_extractor.py --source "$SOURCE" --image-topic "$TOPIC" --trigger "$TRIGGER" \
  --window-sec "$WINDOW_SEC" --timer-segments "$SEGMENTS" --frames-per-segment "$K" \
  --seg-scan "$SEG_SCAN" --sapiens-rotate "$ROTATE" --run-dedup "$RUN_DEDUP" --port "$PORT" \
  "${EXTRA[@]}" "$@"
