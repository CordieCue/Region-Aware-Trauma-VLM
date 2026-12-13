"""Where the camera frames come from. Every source has the same interface:

    src.subscribe(qsize) -> queue.Queue of BGR uint8 frames (newest dropped when full)
    src.unsubscribe(q)
    src.fps, src.w, src.h, src.close()

  FcbSource        (default) the FCB opened directly, NO ROS, with an fcb_base_driver package
                   (found by USB ID, raw YUYV/UYVY, newest frame only, the Oppila board's
                   repeated frames dropped). Which package: fcb_driver="fcbbbb" (default, the
                   non-ROS driver bundle ~/fcbbbb, mounted at /opt/fcbbbb by humble.sh) or
                   "manipulator" (fcb_manipulator/ next to this file); their capture code is
                   the same. Holds the camera itself, so the ROS driver (fcb_jazzy podman
                   container, start_camera.sh, fcb_ros.sh) and fcb_track.py must NOT run.
  RosImageSource   the ROS FCB driver's frames (--fcbros): ~/fcb_orin_ros (package
                   fcb_orin_driver, Jazzy; run by the fcb_jazzy podman container or fcb_ros.sh). A topic ending in /compressed is sensor_msgs/CompressedImage
                   (JPEG, decoded here: ~/image_raw/compressed, the default), anything else
                   sensor_msgs/Image. The driver owns the camera; only ONE program may open
                   /dev/video0 and /dev/ttyACM0 (see ~/fcb_cheatsheet.md), so going through ROS
                   lets the pipeline, the rosbag and the lidar overlay share the one camera.
  V4L2Source       opens the camera directly (only when nothing else holds it).
  FileSource       a video file read at real-time pace, looping (bench tests).

Camera mounting: since the new mic-array mount (2026-10-24) the FCB is UPRIGHT - its raw 1920x1080 frame is the
upright picture, so CAMERA_ROTATE = "none" (the same as the audio's face_target.UPRIGHT: its face -> direction maths
needs the two to agree). Before, it was mounted turned 90 deg and "ccw90" made an upright portrait (1080x1920) picture.
Every CAMERA source (fcb, ros, v4l2) turns each frame by CAMERA_ROTATE before handing it out, so every consumer (motor
pose, trauma crops, StaticFeed, media/ video and frames) sees an upright picture. FileSource is never rotated
(recorded clips are upright). The camera is at its widest already (zoom wide end, no stabiliser crop): more vertical
field of view only comes from mounting it turned again (then "ccw90" here and "cw90"/"ccw90" in face_target).
--flip (cfg.flip, 2026-10-21): every frame is turned 180 deg MORE, for a camera mounted upside down (files
too). It is folded into the same one cv2.rotate (ccw90 + 180 = cw90), so it costs nothing extra.
--cw90 (cfg.cw90, 2026-10-31): every CAMERA frame turned 90 deg clockwise (a 1080x1920 portrait picture; with --flip
ccw90). Since the 10-31 remount that is CAMERA_ROTATE itself, so --cw90 changes nothing now. Files are not turned. The
audio's face steering is always told the camera's actual turn (checks.open_camera -> TELEOPS_UPRIGHT -> face_target.upright()).
2026-10-31 (later): the camera is mounted sideways again - CAMERA_ROTATE "cw90" (the text above about 10-24 is history).
Measured 2026-10-19 on the 17-18 Oct live motor runs: as recorded the torso angle was 81-107 deg
("lying"), turned ccw90 1-18 deg (upright); cw90 gave 120-179 deg (upside down).
"""
from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np

FCB_DRIVER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcb_manipulator")
# the non-ROS recorder bundle: humble.sh mounts ~/fcbbbb at /opt/fcbbbb (FCBBBB_DIR); on the host
# it is ~/fcbbbb
FCBBBB_DIRS = [d for d in (os.environ.get("FCBBBB_DIR", ""), "/opt/fcbbbb",
                           os.path.expanduser("~/fcbbbb"),
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fcbbbb"))
               if d]
FCB_DRIVERS = ("fcbbbb", "manipulator")
DRIVER_ALIASES = {"non-ros": "fcbbbb"}        # another name used for ~/fcbbbb

CAMERA_ROTATE = "cw90"                  # none | ccw90 | cw90 | 180: turn every camera frame (not files). "cw90" since
                                        # 2026-10-31: the camera mounted sideways again (raw 1920x1080 turned 90 deg cw =
                                        # the upright 1080x1920 portrait picture; checked on a frame). "none" 10-24..10-31
_ROTATE_CODES = {"none": None, "ccw90": 2, "cw90": 0, "180": 1}   # cv2.ROTATE_90_COUNTERCLOCKWISE=2,
if CAMERA_ROTATE not in _ROTATE_CODES:                            # ROTATE_90_CLOCKWISE=0, ROTATE_180=1
    raise ValueError(f"CAMERA_ROTATE {CAMERA_ROTATE!r}: one of {', '.join(_ROTATE_CODES)}")
_FLIPPED = {"none": "180", "ccw90": "cw90", "cw90": "ccw90", "180": "none"}   # the turn + 180 deg (--flip)


class _Fanout:
    """Hands every frame to all subscriber queues without blocking the producer.
    Camera frames are turned by `rotate` first (w / h then report the turned size)."""

    rotate = CAMERA_ROTATE
    flip = False                                # --flip: 180 deg more (set by open_source)

    def __init__(self):
        self._subs, self._lock = [], threading.Lock()
        self.last_ok = 0.0
        self.n_frames = 0
        self.stopped = False                    # closed on purpose: the camera watchdog goes quiet

    def subscribe(self, qsize):
        q = queue.Queue(maxsize=qsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def _push(self, bgr):
        code = _ROTATE_CODES[_FLIPPED[self.rotate] if self.flip else self.rotate]
        if code is not None:
            import cv2
            bgr = cv2.rotate(bgr, code)
            self.h, self.w = bgr.shape[:2]
        self.last_ok = time.time()
        self.n_frames += 1
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(bgr)
            except queue.Full:
                pass                      # consumer is behind; it samples anyway


class RosImageSource(_Fanout):
    """Frames from a ROS 2 topic, spun on its own thread: sensor_msgs/CompressedImage (JPEG/PNG)
    when the topic ends in /compressed, else sensor_msgs/Image (bgr8 / rgb8 / mono8).
    Frames are only decoded while somebody is subscribed (a 1080p frame is a 6 MB copy).

    Between containers the compressed stream is the one to use: the Jazzy driver's raw
    ~/image_raw is 1080p60 (~370 MB/s through DDS)."""

    def __init__(self, topic="/fcb_driver/image_raw/compressed", node_name="frame_extractor", fps=30.0):
        super().__init__()
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image
        self._own_init = not rclpy.ok()          # we started ROS here -> we shut it down
        if self._own_init:
            rclpy.init()
        self._rclpy = rclpy
        self.node = rclpy.create_node(node_name)
        self.topic, self.fps = topic, fps
        self.w = self.h = 0
        self._stamps = []                       # before the subscription: callbacks use it
        self.compressed = topic.rstrip("/").endswith("/compressed")
        msg_type, cb = (CompressedImage, self._cb_compressed) if self.compressed else (Image, self._cb)
        self._sub = self.node.create_subscription(msg_type, topic, cb, qos_profile_sensor_data)
        self._exec = rclpy.executors.SingleThreadedExecutor()
        self._exec.add_node(self.node)
        self.stopped = False                    # True once ROS is shut down (Ctrl-C): no more frames
        self._t = threading.Thread(target=self._spin, daemon=True)
        self._t.start()

    def _spin(self):
        """rclpy's own Ctrl-C handler shuts ROS down on the first Ctrl-C (the program then closes
        its run and keeps serving): end quietly instead of a traceback, and let the camera
        watchdog know the silence is on purpose."""
        from rclpy.executors import ExternalShutdownException
        try:
            self._exec.spin()
        except ExternalShutdownException:
            pass
        except Exception as e:                  # a dead spin thread = a dead camera: say so once
            print(f"[camera] ROS spin stopped: {e!r}", flush=True)
        if not self._rclpy.ok():
            self.stopped = True
            print(f"[camera] ROS shut down: no more frames from {self.topic}", flush=True)

    def _cb(self, msg):
        with self._lock:
            idle = not self._subs
        now = time.time()
        self._stamps = [t for t in self._stamps if now - t < 2.0] + [now]
        if len(self._stamps) > 5:
            self.fps = (len(self._stamps) - 1) / max(1e-3, self._stamps[-1] - self._stamps[0])
        self.w, self.h = msg.width, msg.height
        if idle:
            self.last_ok = now
            return
        a = np.frombuffer(msg.data, np.uint8)
        if msg.encoding in ("bgr8", "rgb8"):
            a = a.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
            if msg.encoding == "rgb8":
                a = a[:, :, ::-1]
        elif msg.encoding == "mono8":
            a = np.repeat(a.reshape(msg.height, msg.step)[:, :msg.width, None], 3, axis=2)
        else:
            self.node.get_logger().warn(f"unsupported encoding {msg.encoding}", once=True)
            return
        self._push(np.ascontiguousarray(a))

    def _cb_compressed(self, msg):
        with self._lock:
            idle = not self._subs
        now = time.time()
        self._stamps = [t for t in self._stamps if now - t < 2.0] + [now]
        if len(self._stamps) > 5:
            self.fps = (len(self._stamps) - 1) / max(1e-3, self._stamps[-1] - self._stamps[0])
        if idle and self.w:                     # size known, nobody listening: no decode
            self.last_ok = now
            return
        import cv2
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            self.node.get_logger().warn(f"undecodable {msg.format!r} frame on {self.topic}", once=True)
            return
        self.h, self.w = bgr.shape[:2]
        if idle:
            self.last_ok = now
            return
        self._push(bgr)

    def wait_first(self, timeout=10.0):
        t0 = time.time()
        while not self.w and time.time() - t0 < timeout:
            time.sleep(0.1)
        return bool(self.w)

    def close(self):
        """Stop spinning and wait for the spin thread: a ROS thread still alive at exit makes
        the C++ runtime abort ("terminate called without an active exception")."""
        self._exec.shutdown()
        self._t.join(timeout=2)
        self.node.destroy_node()
        if self._own_init:
            self._rclpy.try_shutdown()


class V4L2Source(_Fanout):
    """The FCB board straight from V4L2 (YUYV 1920x1080). Keep ONE program on the device:
    the board wedges after repeated open/close (fcb_cheatsheet.md section 4)."""

    def __init__(self, device="/dev/video0", width=1920, height=1080, fps=30.0):
        super().__init__()
        import cv2
        src = int(device) if str(device).isdigit() else device
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device!r} (held by the ROS driver?)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.fps = fps
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue
            self._push(bgr)

    def close(self):
        self.stopped = True
        self._stop.set()
        self._t.join(timeout=5)
        self.cap.release()


class FileSource(_Fanout):
    """Bench test: a video file paced at its own frame rate, looping at the end."""

    rotate = "none"                             # recorded clips are already upright

    def __init__(self, path, fps=30.0):
        super().__init__()
        import cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        import cv2
        period, nxt = 1.0 / self.fps, time.time()
        while not self._stop.is_set():
            ok, bgr = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))
            self._push(bgr)

    def close(self):
        self.stopped = True
        self._stop.set()
        self._t.join(timeout=5)
        self.cap.release()


class FcbSourceError(RuntimeError):
    def __init__(self, what, fix=""):
        super().__init__(what)
        self.what, self.fix = what, fix


def _fcb_driver_dir(which):
    """The folder holding the fcb_base_driver package for fcb_driver `which`."""
    which = DRIVER_ALIASES.get(which, which)
    if which == "manipulator":
        if not os.path.isdir(os.path.join(FCB_DRIVER_DIR, "fcb_base_driver")):
            raise FcbSourceError(f"FCB driver not found in {FCB_DRIVER_DIR}",
                                 "git clone https://github.com/kreideprinze/fcb_manipulator.git "
                                 "next to the code")
        return FCB_DRIVER_DIR
    if which == "fcbbbb":
        for d in FCBBBB_DIRS:
            if os.path.isdir(os.path.join(d, "fcb_base_driver")):
                return os.path.abspath(d)
        raise FcbSourceError("FCB driver fcbbbb (~/fcbbbb) not found in " + ", ".join(FCBBBB_DIRS),
                             "humble.sh mounts ~/fcbbbb at /opt/fcbbbb (FCBBBB_DIR=<dir> for another "
                             "place), or use --fcb-driver manipulator")
    raise FcbSourceError(f"unknown FCB driver {which!r}", f"one of: {', '.join(FCB_DRIVERS)}")


def _fcb_driver(which="fcbbbb"):
    """Import fcb_base_driver from the chosen driver folder. Both folders hold a package of that
    name, so one process can only ever use one of them."""
    import sys
    path = _fcb_driver_dir(which)
    loaded = sys.modules.get("fcb_base_driver")
    if loaded is not None:
        have = os.path.dirname(os.path.dirname(os.path.abspath(loaded.__file__)))
        if os.path.realpath(have) != os.path.realpath(path):
            raise FcbSourceError(f"fcb_base_driver is already loaded from {have}, not {path}",
                                 "one FCB driver per process: run again with the other --fcb-driver")
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        from fcb_base_driver import devices
        from fcb_base_driver.frame_grabber import FrameGrabber
    except ImportError as e:
        fix = "pip install pyserial" if "serial" in str(e) else "pip install opencv-python"
        raise FcbSourceError(f"FCB driver ({which}, {path}) cannot load: {e}", fix)
    return devices, FrameGrabber


class FcbSource(_Fanout):
    """The FCB through an fcb_base_driver package (fcb_driver: "fcbbbb" | "manipulator"),
    opened the way fcb_track.py / fcb_record.py open it. A pump thread waits on the driver's
    newest frame; the YUV->BGR conversion (6 MB a frame at up to 60 fps) only happens while
    somebody is subscribed."""

    def __init__(self, device="", width=1920, height=1080, fourcc=None, log=print, fcb_driver="fcbbbb"):
        super().__init__()
        devices, FrameGrabber = _fcb_driver(fcb_driver)
        self.driver = fcb_driver
        log(f"[fcb] driver: {fcb_driver} ({_fcb_driver_dir(fcb_driver)})")
        import cv2
        if not device:
            device = devices.autodetect_video(log=lambda m: log(f"[fcb] video: {m}"))
            if device is None:
                raise FcbSourceError(
                    "no FCB camera found",
                    "is the camera board plugged into a USB 3 port and powered? "
                    "check: v4l2-ctl --list-devices  (sudo apt install v4l-utils); "
                    "or name it with --device /dev/videoN")
        capture = devices.open_capture(device, width, height, fourcc)
        if capture is None:
            raise FcbSourceError(
                f"could not open {device}",
                "another program holds the camera: stop start_camera.sh / fcb_ros.sh / "
                f"fcb_track.py / fcb_record.py (fuser -v {device})")
        fmt = devices.fourcc_of(capture)
        repeats = devices.usb_id(device) in devices.REPEATING_FRAME_USB_IDS
        self.device = device
        self.w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        log(f"[fcb] video: {device} at {self.w}x{self.h} {fmt or 'format not reported'}"
            + (", dropping the board's repeated frames" if repeats else ""))
        try:
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 1.0)
        except Exception:
            pass
        self._start(FrameGrabber(capture, devices.yuv422_to_bgr_code(fmt), drop_repeats=repeats))

    def _start(self, grabber):
        self.grabber = grabber
        self.fps = 30.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._pump, daemon=True)
        self._t.start()

    def _pump(self):
        seq = 0
        while not self._stop.is_set():
            with self.grabber._new_frame:               # wait for a newer frame, no conversion yet
                if self.grabber._seq <= seq:
                    self.grabber._new_frame.wait(0.5)
                newest = self.grabber._seq
            if newest <= seq:
                continue
            seq = newest
            self.fps = self.grabber.fps() or self.fps
            with self._lock:
                idle = not self._subs
            if idle:
                self.last_ok = time.time()
                continue
            bgr, seq, _ = self.grabber.latest_meta()
            if bgr is not None:
                if not self.w:
                    self.h, self.w = bgr.shape[:2]
                self._push(bgr)

    def close(self):
        self.stopped = True
        self._stop.set()
        self._t.join(timeout=2)
        self.grabber.stop()


def open_source(kind, device="", topic="/fcb_driver/image_raw/compressed", width=1920, height=1080,
                fps=30.0, fcb_driver="fcbbbb", flip=False, cw90=False):
    """The camera source; flip: every frame turned 180 deg more (--flip: the camera is upside down); cw90: a camera's
    frames turned 90 deg clockwise instead of CAMERA_ROTATE (--cw90; a file is never turned)."""
    src = _new_source(kind, device, topic, width, height, fps, fcb_driver)
    src.flip = bool(flip)
    if cw90 and not isinstance(src, FileSource):
        src.rotate = "cw90"
    return src


def turn_of(src):
    """The one turn a source's frames get (CAMERA_ROTATE / --cw90, + --flip)."""
    return _FLIPPED[src.rotate] if src.flip else src.rotate


def _new_source(kind, device, topic, width, height, fps, fcb_driver):
    if kind == "fcb":
        return FcbSource(device, width, height, fcb_driver=fcb_driver)
    if kind == "ros":
        return RosImageSource(topic, fps=fps)
    if kind == "v4l2":
        return V4L2Source(device or "/dev/video0", width, height, fps)
    if kind == "file":
        return FileSource(device, fps)
    raise ValueError(f"unknown source {kind!r}")
