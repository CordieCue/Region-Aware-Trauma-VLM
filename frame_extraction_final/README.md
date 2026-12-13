# Frame extraction component

This directory contains the Orin-side frame selector and HTTP server, aligned to the upstream Gate-3 repository `time-optimised` commit `b8d37f5`. It accepts direct FCB capture, a ROS camera topic, V4L2 device, or video file; finds the casualty with YOLOE; optionally uses Sapiens2 to assess region coverage; and publishes a small crop gallery for the [trauma inference component](../finalised_pipeline/README.md).

Run from this directory. A file source is the simplest local demonstration:

```bash
python frame_extractor.py --source file --device /path/to/clip.mp4 \
  --trigger timer --no-sapiens \
  --yoloe-weights ../weights/yoloe-11l-seg-person.pt --port 8090
```

The command still needs YOLOE weights. Omit `--no-sapiens` and pass `--sapiens-model` to use the region checkpoint. ROS mode additionally needs ROS 2, `rclpy`, the camera driver, and a sourced ROS environment. The source project used `launch.sh` and `start_camera.sh` for that deployment; adapt their environment paths before use elsewhere. `setup.sh` assumes system-level GPU packages and installs Transformers for Sapiens2.

`frame_extractor.py --help` lists camera, trigger, selection, and output controls. The server exposes `GET /runs` and `GET /status`, plus per-segment gallery manifests and images. `rover_trigger.py --server http://<host>:8090 global start` sends a manual trigger. See the [repository README](../README.md) for the full architecture, requirements, and limitations.

Direct FCB mode (`--source fcb --fcb-driver manipulator`) uses the bundled `fcb_manipulator/fcb_base_driver`; `fcbbbb` selects an external driver bundle. ROS mode supports compressed images. Camera modes accept `--flip` and `--cw90` to match the physical mount; file mode keeps its recorded orientation. The Sapiens2 loader also accepts a model folder containing `quant_config.json` for FP4 weights.
