#!/usr/bin/env bash
# One-time setup on the Orin: a venv on top of the system Python (which already has torch
# + CUDA, ultralytics, OpenCV, and rclpy once ROS is sourced) that adds transformers 5.13
# for Sapiens2. Weights go in ./weights/ (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade "transformers==5.13.0" safetensors
.venv/bin/python - <<'PY'
import torch, ultralytics, transformers, cv2
from transformers import Sapiens2ForSemanticSegmentation
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| ultralytics", ultralytics.__version__,
      "| transformers", transformers.__version__, "(Sapiens2 OK) | cv2", cv2.__version__)
PY
ls -la weights/ 2>/dev/null || echo "!! no weights/ yet"
