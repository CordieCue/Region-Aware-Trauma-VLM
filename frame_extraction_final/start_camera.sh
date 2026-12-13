#!/usr/bin/env bash
# The FCB camera driver alone (no MAVROS / tmux), publishing /fcb_driver/image_raw at a rate
# the Python consumers can take (frame extractor + HR_lidar_RGB). The full stack is
# ~/fcb_orin_ros/fcb_ros.sh; either works -- but only ONE program may own the camera.
#   RATE=10 ./start_camera.sh        FC=pymavlink ./start_camera.sh
set -eo pipefail
RATE="${RATE:-10}"
FC="${FC:-none}"
source /opt/ros/jazzy/setup.bash
source "$HOME/fcb_orin_ros/install/setup.bash"
if fuser /dev/video0 >/dev/null 2>&1; then
  echo "!! /dev/video0 is already held (fuser -v /dev/video0) - is fcb_ros.sh running? Not starting a second driver."
  exit 1
fi
exec ros2 launch fcb_orin_driver fcb_driver.launch.py fc_source:="$FC" publish_rate_hz:="$RATE"
