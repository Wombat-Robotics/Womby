"""
vision.py - Windows iGPU-accelerated (OpenVINO) pose inference, concurrent ArUco
detection, threaded camera capture, and DirectShow camera enumeration.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, TYPE_CHECKING

import cv2
import numpy as np
import openvino as ov
from openvino.preprocess import ColorFormat, PrePostProcessor

from tracker import Det, RobotTracker

if TYPE_CHECKING:
    from harness.harness import ActorHarness

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OV_MODEL_DIR = BASE_DIR / "best_openvino_model"
DEFAULT_PT_MODEL_PATH = BASE_DIR / "best.pt"
DEFAULT_TAGS_PATH = BASE_DIR / "tags.yml"

FRONT_IDX = 1
BACK_IDX = 0
ARROW_LENGTH_PX = 40
TAG_THETA_OFFSET = math.radians(90.0)

CAMERA_WIDTH = 1600
CAMERA_HEIGHT = 1200
CAMERA_FPS = 60


def load_custom_aruco_dictionary(
    yaml_path: Path = DEFAULT_TAGS_PATH,
) -> tuple[cv2.aruco.Dictionary, frozenset[int]]:
    """Load custom ArUco dictionary from an OpenCV YAML file."""
    fs = cv2.FileStorage(str(yaml_path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"Could not open ArUco tag dictionary: {yaml_path}")
    try:
        nmarkers = int(fs.getNode("nmarkers").real())
        marker_size = int(fs.getNode("markersize").real())
        max_corr = int(fs.getNode("maxCorrectionBits").real())
        expected_len = marker_size * marker_size

        byte_rows = []
        for idx in range(nmarkers):
            bits_str = fs.getNode(f"marker_{idx}").string().strip()
            if len(bits_str) != expected_len:
                raise ValueError(
                    f"marker_{idx} has length {len(bits_str)}, expected {expected_len}"
                )
            bits = np.array([int(c) for c in bits_str], dtype=np.uint8).reshape(
                (marker_size, marker_size)
            )
            byte_rows.append(cv2.aruco.Dictionary.getByteListFromBits(bits))
    finally:
        fs.release()

    bytes_list = np.vstack(byte_rows)
    aruco_dict = cv2.aruco.Dictionary(bytes_list, marker_size, max_corr)
    return aruco_dict, frozenset(range(nmarkers))


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str

    @property
    def label(self) -> str:
        return f"{self.index}: {self.name}"


@dataclass(frozen=True)
class PoseDet:
    cx: float
    cy: float
    theta: float
    conf: float
    end_x: float
    end_y: float


@dataclass
class FrameResult:
    frame_id: int
    annotated_bgr: np.ndarray
    frame_w: int
    frame_h: int
    poses: list[PoseDet]
    state: dict
    tag_ids: list[int]
    proc_fps: float
    cam_fps: float
    infer_ms: float
    total_ms: float
    device_name: str
    camera_status: str
    action: Optional[list[float]] = None


# ---------------------------------------------------------------------------
# Fast Windows DirectShow camera enumeration (zero extra dependencies)
# ---------------------------------------------------------------------------

def _list_dshow_camera_names_windows() -> list[str]:
    """Enumerate Windows video capture devices in exact DirectShow index order."""
    from ctypes import wintypes

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class VARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", ctypes.c_ushort),
            ("r1", ctypes.c_ushort),
            ("r2", ctypes.c_ushort),
            ("r3", ctypes.c_ushort),
            ("bstrVal", ctypes.c_void_p),
            ("pad", ctypes.c_void_p),
        ]

    def parse_guid(text: str) -> GUID:
        g = GUID()
        hr = ole32.CLSIDFromString(text, ctypes.byref(g))
        if hr != 0:
            raise OSError(f"CLSIDFromString failed: {hr:#x}")
        return g

    def com_release(ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            vtbl = ctypes.cast(
                ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            release_fn = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
            release_fn(ptr)

    # COINIT_APARTMENTTHREADED = 0x2
    hr_init = ole32.CoInitializeEx(None, 0x2)
    need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE
    names: list[str] = []
    try:
        clsid_sys = parse_guid("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
        iid_dev = parse_guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        clsid_vid = parse_guid("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")
        iid_bag = parse_guid("{55272A00-42CB-11CE-8135-00AA004BB851}")

        p_dev_enum = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_sys), None, 1, ctypes.byref(iid_dev), ctypes.byref(p_dev_enum)
        )
        if hr != 0 or not p_dev_enum.value:
            return []

        try:
            vtbl = ctypes.cast(
                ctypes.cast(p_dev_enum, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            create_enum = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(GUID),
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.DWORD,
            )(vtbl[3])

            p_enum = ctypes.c_void_p()
            hr = create_enum(p_dev_enum, ctypes.byref(clsid_vid), ctypes.byref(p_enum), 0)
            if hr == 0 and p_enum.value:
                try:
                    evtbl = ctypes.cast(
                        ctypes.cast(p_enum, ctypes.POINTER(ctypes.c_void_p))[0],
                        ctypes.POINTER(ctypes.c_void_p),
                    )
                    next_fn = ctypes.WINFUNCTYPE(
                        ctypes.c_long,
                        ctypes.c_void_p,
                        wintypes.ULONG,
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(wintypes.ULONG),
                    )(evtbl[3])

                    while True:
                        p_moniker = ctypes.c_void_p()
                        fetched = wintypes.ULONG(0)
                        if (
                            next_fn(p_enum, 1, ctypes.byref(p_moniker), ctypes.byref(fetched)) != 0
                            or fetched.value == 0
                        ):
                            break
                        try:
                            mvtbl = ctypes.cast(
                                ctypes.cast(p_moniker, ctypes.POINTER(ctypes.c_void_p))[0],
                                ctypes.POINTER(ctypes.c_void_p),
                            )
                            bind_storage = ctypes.WINFUNCTYPE(
                                ctypes.c_long,
                                ctypes.c_void_p,
                                ctypes.c_void_p,
                                ctypes.c_void_p,
                                ctypes.POINTER(GUID),
                                ctypes.POINTER(ctypes.c_void_p),
                            )(mvtbl[9])

                            p_bag = ctypes.c_void_p()
                            friendly = f"Camera {len(names)}"
                            if (
                                bind_storage(
                                    p_moniker, None, None, ctypes.byref(iid_bag), ctypes.byref(p_bag)
                                )
                                == 0
                                and p_bag.value
                            ):
                                try:
                                    bvtbl = ctypes.cast(
                                        ctypes.cast(p_bag, ctypes.POINTER(ctypes.c_void_p))[0],
                                        ctypes.POINTER(ctypes.c_void_p),
                                    )
                                    read_fn = ctypes.WINFUNCTYPE(
                                        ctypes.c_long,
                                        ctypes.c_void_p,
                                        wintypes.LPCWSTR,
                                        ctypes.POINTER(VARIANT),
                                        ctypes.c_void_p,
                                    )(bvtbl[3])
                                    var = VARIANT()
                                    if read_fn(p_bag, "FriendlyName", ctypes.byref(var), None) == 0:
                                        if var.bstrVal:
                                            friendly = ctypes.wstring_at(var.bstrVal)
                                        oleaut32.VariantClear(ctypes.byref(var))
                                finally:
                                    com_release(p_bag)
                            names.append(friendly)
                        finally:
                            com_release(p_moniker)
                finally:
                    com_release(p_enum)
        finally:
            com_release(p_dev_enum)
    finally:
        if need_uninit:
            ole32.CoUninitialize()

    return names


def _list_v4l2_cameras_linux() -> list[CameraInfo]:
    """Enumerate Linux V4L2 video capture devices without disturbing active streams."""
    import fcntl
    import re
    import struct

    # Linux V4L2 constants for struct v4l2_capability (104 bytes)
    VIDIOC_QUERYCAP = 0x80685600
    V4L2_CAP_VIDEO_CAPTURE = 0x00000001
    V4L2_CAP_DEVICE_CAPS = 0x80000000

    dev_dir = Path("/dev")
    if not dev_dir.exists():
        return []

    nodes: list[tuple[int, Path]] = []
    for path in dev_dir.glob("video*"):
        m = re.fullmatch(r"video(\d+)", path.name)
        if m:
            nodes.append((int(m.group(1)), path))
    nodes.sort(key=lambda item: item[0])

    cameras: list[CameraInfo] = []
    for idx, dev_path in nodes:
        fd = None
        try:
            fd = os.open(str(dev_path), os.O_RDWR | os.O_NONBLOCK)
            buf = bytearray(104)
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
            _, card_raw, _, _, caps, dev_caps = struct.unpack("16s32s32sIII12x", buf)
            effective_caps = dev_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
            if not (effective_caps & V4L2_CAP_VIDEO_CAPTURE):
                continue

            name = card_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            if not name:
                sys_name = Path(f"/sys/class/video4linux/video{idx}/name")
                if sys_name.exists():
                    name = sys_name.read_text(encoding="utf-8", errors="replace").strip()
            cameras.append(CameraInfo(idx, name or f"video{idx}"))
        except OSError:
            continue
        finally:
            if fd is not None:
                os.close(fd)

    return cameras


def list_cameras(max_probe: int = 6) -> list[CameraInfo]:
    """Return available cameras with friendly names when possible."""
    if sys.platform == "win32":
        try:
            names = _list_dshow_camera_names_windows()
            if names:
                return [CameraInfo(idx, name) for idx, name in enumerate(names)]
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            cams = _list_v4l2_cameras_linux()
            if cams:
                return cams
        except Exception:
            pass

    # Fallback: probe OpenCV indices
    if sys.platform == "win32":
        backend = cv2.CAP_DSHOW
    elif sys.platform.startswith("linux"):
        backend = cv2.CAP_V4L2
    else:
        backend = cv2.CAP_ANY

    found: list[CameraInfo] = []
    for idx in range(max_probe):
        source = f"/dev/video{idx}" if backend == cv2.CAP_V4L2 else idx
        cap = cv2.VideoCapture(source, backend)
        if cap.isOpened():
            found.append(CameraInfo(idx, f"Camera {idx}"))
        cap.release()
    return found


# ---------------------------------------------------------------------------
# OpenVINO iGPU Pose Inference Engine
# ---------------------------------------------------------------------------

class OpenVINOPoseModel:
    """
    Direct OpenVINO YOLO-Pose inference compiled for Windows Intel iGPU.
    - Uses OpenVINO PrePostProcessor (u8 NHWC BGR -> f32 NCHW RGB / 255 on iGPU)
    - Uses OpenVINO model cache so GPU kernel compilation is fast on repeat runs
    - Supports async execution so CPU ArUco detection overlaps with iGPU inference
    """

    def __init__(
        self,
        ov_model_dir: Path = DEFAULT_OV_MODEL_DIR,
        pt_model_path: Path = DEFAULT_PT_MODEL_PATH,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.70,
    ) -> None:
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        xml_path = self._ensure_openvino_model(ov_model_dir, pt_model_path)

        self.core = ov.Core()
        cache_dir = Path(tempfile.gettempdir()) / "nhrl_vision_ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.core.set_property({"CACHE_DIR": str(cache_dir)})
        except Exception:
            pass

        self.device, self.device_label = self._select_igpu_device()

        model = self.core.read_model(str(xml_path))
        in_shape = model.input(0).shape
        self.input_h = int(in_shape[2])
        self.input_w = int(in_shape[3])

        # Offload BGR->RGB, u8->f32, /255, NHWC->NCHW onto the OpenVINO device (iGPU)
        ppp = PrePostProcessor(model)
        ppp.input().tensor() \
            .set_element_type(ov.Type.u8) \
            .set_layout(ov.Layout("NHWC")) \
            .set_color_format(ColorFormat.BGR)
        ppp.input().preprocess() \
            .convert_color(ColorFormat.RGB) \
            .convert_element_type(ov.Type.f32) \
            .scale(255.0)
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        model = ppp.build()

        compile_cfg = {"PERFORMANCE_HINT": "LATENCY"}
        try:
            self.compiled_model = self.core.compile_model(model, self.device, compile_cfg)
        except Exception:
            # Safe fallback to CPU if GPU compilation fails for any driver reason
            self.device = "CPU"
            self.device_label = self._format_device_name("CPU")
            self.compiled_model = self.core.compile_model(model, "CPU", compile_cfg)

        self.infer_request = self.compiled_model.create_infer_request()

        # Pre-allocated letterbox buffer to avoid per-frame allocations
        self._lb_buf = np.full((1, self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        self._last_src_shape: Optional[tuple[int, int]] = None
        self._lb_params = (1.0, 0, 0, self.input_w, self.input_h)

        # Warm up GPU pipelines
        for _ in range(2):
            self.infer_request.infer({0: self._lb_buf})

    def _ensure_openvino_model(self, ov_dir: Path, pt_path: Path) -> Path:
        xml_path = ov_dir / "best.xml"
        if xml_path.exists():
            return xml_path
        # Check for any .xml in the directory
        if ov_dir.exists():
            xmls = list(ov_dir.glob("*.xml"))
            if xmls:
                return xmls[0]
        if pt_path.exists():
            from ultralytics import YOLO

            exported = Path(YOLO(str(pt_path)).export(format="openvino", half=True))
            xmls = list(exported.glob("*.xml"))
            if xmls:
                return xmls[0]
        raise FileNotFoundError(
            f"Could not find OpenVINO model in {ov_dir} or fallback weights at {pt_path}"
        )

    def _format_device_name(self, dev: str) -> str:
        try:
            full = str(self.core.get_property(dev, "FULL_DEVICE_NAME"))
            return f"{dev} ({full})"
        except Exception:
            return dev

    def _select_igpu_device(self) -> tuple[str, str]:
        devices = list(self.core.available_devices)
        gpu_devices = [d for d in devices if d.startswith("GPU")]

        # Prefer an integrated GPU (iGPU) explicitly when multiple GPUs are present
        for dev in gpu_devices:
            try:
                dev_type = str(self.core.get_property(dev, "DEVICE_TYPE")).upper()
                full_name = str(self.core.get_property(dev, "FULL_DEVICE_NAME")).lower()
                if "INTEGRATED" in dev_type or "igpu" in full_name:
                    return dev, self._format_device_name(dev)
            except Exception:
                pass

        if gpu_devices:
            dev = gpu_devices[0]
            return dev, self._format_device_name(dev)

        return "CPU", self._format_device_name("CPU")

    def _prepare_letterbox(self, frame_bgr: np.ndarray) -> tuple[float, int, int]:
        h, w = frame_bgr.shape[:2]
        if self._last_src_shape != (h, w):
            ratio = min(self.input_h / h, self.input_w / w)
            nw, nh = int(round(w * ratio)), int(round(h * ratio))
            dw, dh = (self.input_w - nw) / 2.0, (self.input_h - nh) / 2.0
            left = int(round(dw - 0.1))
            top = int(round(dh - 0.1))
            # Refill padding area cleanly when resolution changes
            self._lb_buf.fill(114)
            self._lb_params = (ratio, left, top, nw, nh)
            self._last_src_shape = (h, w)

        ratio, left, top, nw, nh = self._lb_params
        if (w, h) == (nw, nh):
            self._lb_buf[0, top : top + nh, left : left + nw] = frame_bgr
        else:
            resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            self._lb_buf[0, top : top + nh, left : left + nw] = resized
        return ratio, left, top

    def start_async(self, frame_bgr: np.ndarray) -> tuple[int, int, float, int, int, float]:
        """Letterbox frame and kick off non-blocking iGPU inference."""
        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        ratio, pad_x, pad_y = self._prepare_letterbox(frame_bgr)
        self.infer_request.set_input_tensor(0, ov.Tensor(self._lb_buf, shared_memory=True))
        self.infer_request.start_async()
        return w, h, ratio, pad_x, pad_y, t0

    def wait_and_parse(
        self, meta: tuple[int, int, float, int, int, float]
    ) -> tuple[list[PoseDet], list[Det], float]:
        """Wait for iGPU inference completion and decode pose keypoints + Det objects."""
        orig_w, orig_h, ratio, pad_x, pad_y, t0 = meta
        self.infer_request.wait()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        raw = self.infer_request.get_output_tensor(0).data[0]
        # Expected shape: (11, 8400) -> [cx, cy, w, h, conf, k0x, k0y, k0v, k1x, k1y, k1v]
        if raw.shape[0] < raw.shape[1]:
            confs = raw[4]
            mask = confs >= self.conf_thresh
            if not np.any(mask):
                return [], [], infer_ms
            sel = raw[:, mask].T
        else:
            confs = raw[:, 4]
            mask = confs >= self.conf_thresh
            if not np.any(mask):
                return [], [], infer_ms
            sel = raw[mask]

        # Fast OpenCV NMS
        boxes_xywh = np.empty((len(sel), 4), dtype=np.float32)
        boxes_xywh[:, 0] = sel[:, 0] - sel[:, 2] * 0.5
        boxes_xywh[:, 1] = sel[:, 1] - sel[:, 3] * 0.5
        boxes_xywh[:, 2] = sel[:, 2]
        boxes_xywh[:, 3] = sel[:, 3]

        idxs = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            sel[:, 4].tolist(),
            self.conf_thresh,
            self.iou_thresh,
        )
        if len(idxs) == 0:
            return [], [], infer_ms

        keep = np.asarray(idxs).flatten()
        # Sort highest confidence first
        keep = keep[np.argsort(-sel[keep, 4])]

        inv_ratio = 1.0 / ratio
        poses: list[PoseDet] = []
        dets: list[Det] = []

        for row in sel[keep]:
            conf = float(row[4])
            kpts = row[5:].reshape(-1, 3)
            fx = float(np.clip((kpts[FRONT_IDX, 0] - pad_x) * inv_ratio, 0.0, orig_w - 1.0))
            fy = float(np.clip((kpts[FRONT_IDX, 1] - pad_y) * inv_ratio, 0.0, orig_h - 1.0))
            bx = float(np.clip((kpts[BACK_IDX, 0] - pad_x) * inv_ratio, 0.0, orig_w - 1.0))
            by = float(np.clip((kpts[BACK_IDX, 1] - pad_y) * inv_ratio, 0.0, orig_h - 1.0))

            cx = (fx + bx) * 0.5
            cy = (fy + by) * 0.5
            theta = math.atan2(fy - by, fx - bx)
            end_x = cx + ARROW_LENGTH_PX * math.cos(theta)
            end_y = cy + ARROW_LENGTH_PX * math.sin(theta)

            poses.append(PoseDet(cx=cx, cy=cy, theta=theta, conf=conf, end_x=end_x, end_y=end_y))
            dets.append(Det(cx, cy, theta, conf))

        return poses, dets, infer_ms


# ---------------------------------------------------------------------------
# Threaded Latest-Frame Camera Capture (never blocks UI or builds stale queue)
# ---------------------------------------------------------------------------

class CameraStream:
    """Background camera reader that supports live camera switching without UI stalls."""

    def __init__(
        self,
        initial_index: int = 0,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        fps: int = CAMERA_FPS,
    ) -> None:
        self.req_width = width
        self.req_height = height
        self.req_fps = fps

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self._target_index: Optional[int] = initial_index
        self._active_index: Optional[int] = None
        self._switch_requested = threading.Event()
        self._switch_requested.set()
        self._generation = 0

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_id = 0
        self._latest_ts = 0.0
        self._cam_fps = 0.0
        self._status = "Initializing camera..."

        self._thread = threading.Thread(target=self._run, name="CameraStream", daemon=True)
        self._thread.start()

    def select_camera(self, index: int) -> None:
        with self._lock:
            self._target_index = index
            self._status = f"Switching to camera {index}..."
            self._generation += 1
        self._switch_requested.set()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def wait_for_frame(
        self, last_frame_id: int, timeout: float = 0.25
    ) -> Optional[tuple[int, float, np.ndarray, float, int]]:
        """Wait until a newer frame than last_frame_id is available."""
        with self._frame_cond:
            if self._latest_frame_id == last_frame_id and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            if self._stop_event.is_set() or self._latest_frame is None:
                return None
            if self._latest_frame_id == last_frame_id:
                return None
            return (
                self._latest_frame_id,
                self._latest_ts,
                self._latest_frame,
                self._cam_fps,
                self._generation,
            )

    def stop(self) -> None:
        self._stop_event.set()
        self._switch_requested.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._thread.join(timeout=2.5)

    def _open_capture(self, index: int) -> Optional[cv2.VideoCapture]:
        if sys.platform == "win32":
            attempts: list[tuple[int | str, int]] = [
                (index, cv2.CAP_DSHOW),
                (index, cv2.CAP_ANY),
            ]
        elif sys.platform.startswith("linux"):
            attempts = [
                (f"/dev/video{index}", cv2.CAP_V4L2),
                (index, cv2.CAP_ANY),
            ]
        else:
            attempts = [(index, cv2.CAP_ANY)]

        for source, backend in attempts:
            cap = cv2.VideoCapture(source, backend)
            if not cap.isOpened():
                cap.release()
                continue

            if backend == cv2.CAP_DSHOW:
                # On Windows DirectShow, set W/H/FPS BEFORE FOURCC; setting them after
                # FOURCC resets the stream back to uncompressed YUY2 (10 FPS on USB 2.0).
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            else:
                # On Linux V4L2, set FOURCC (MJPG) BEFORE W/H/FPS so high-FPS MJPG modes unlock.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, test_frame = cap.read()
            if ret and test_frame is not None and test_frame.size > 0:
                return cap
            cap.release()
        return None

    def _run(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        fps_times: deque[float] = deque(maxlen=30)
        fail_count = 0

        try:
            while not self._stop_event.is_set():
                if self._switch_requested.is_set():
                    self._switch_requested.clear()
                    if cap is not None:
                        cap.release()
                        cap = None
                    fps_times.clear()
                    fail_count = 0

                    with self._lock:
                        target = self._target_index
                        self._active_index = target
                        self._status = (
                            f"Opening camera {target}..."
                            if target is not None
                            else "No camera selected"
                        )

                    if target is not None and not self._stop_event.is_set():
                        cap = self._open_capture(target)
                        with self._lock:
                            if cap is not None:
                                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                self._status = f"Cam {target} ({w}x{h})"
                            else:
                                self._status = f"Failed to open camera {target}"

                if cap is None:
                    self._stop_event.wait(0.1)
                    continue

                ret, frame = cap.read()
                if not ret or frame is None:
                    fail_count += 1
                    if fail_count >= 15:
                        with self._lock:
                            self._status = f"Camera {self._active_index} disconnected"
                        cap.release()
                        cap = None
                    else:
                        time.sleep(0.005)
                    continue

                fail_count = 0
                now = time.perf_counter()
                fps_times.append(now)
                cam_fps = (
                    (len(fps_times) - 1) / (fps_times[-1] - fps_times[0])
                    if len(fps_times) >= 2 and fps_times[-1] > fps_times[0]
                    else 0.0
                )

                with self._frame_cond:
                    self._latest_frame = frame
                    self._latest_frame_id += 1
                    self._latest_ts = now
                    self._cam_fps = cam_fps
                    self._frame_cond.notify_all()
        finally:
            if cap is not None:
                cap.release()


# ---------------------------------------------------------------------------
# Concurrent Vision Pipeline (iGPU YOLO overlapped with CPU ArUco + Tracking)
# ---------------------------------------------------------------------------

class VisionPipeline:
    """Runs iGPU pose inference concurrently with CPU ArUco detection + Kalman tracking."""

    def __init__(
        self,
        camera_stream: CameraStream,
        model: OpenVINOPoseModel,
        tags_path: Path = DEFAULT_TAGS_PATH,
        actor_harness: Optional[ActorHarness] = None,
        action_callback: Optional[Callable[[int, list[float], dict], None]] = None,
        result_callback: Optional[Callable[[Optional[FrameResult]], None]] = None,
        reset_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        self.camera = camera_stream
        self.model = model
        self.actor_harness = actor_harness
        self.action_callback = action_callback
        self.result_callback = result_callback
        self.reset_callback = reset_callback
        self.tracker = RobotTracker()

        aruco_dict, self.allowed_tag_ids = load_custom_aruco_dictionary(tags_path)
        params = cv2.aruco.DetectorParameters()
        params.perspectiveRemoveIgnoredMarginPerCell = 0.25
        params.maxErroneousBitsInBorderRate = 0.50
        params.errorCorrectionRate = 0.8
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        self._lock = threading.Lock()
        self._latest_result: Optional[FrameResult] = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="VisionPipeline", daemon=True)
        self._thread.start()

    def get_latest_result(self) -> Optional[FrameResult]:
        with self._lock:
            return self._latest_result

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=2.5)

    @staticmethod
    def _marker_center(marker: np.ndarray) -> tuple[float, float]:
        pts = marker.reshape((4, 2))
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

    @staticmethod
    def _tag_theta(corners: list[np.ndarray]) -> float:
        """Circular mean of every detected tag's heading, in image coords (y down)."""
        sx = 0.0
        sy = 0.0
        for c in corners:
            pts = np.asarray(c).reshape(4, 2)  # TL, TR, BR, BL
            v = pts[1] - pts[0]
            ang = math.atan2(v[1], v[0]) + TAG_THETA_OFFSET
            sx += math.cos(ang)
            sy += math.sin(ang)
        return math.atan2(sy, sx)

    def _run(self) -> None:
        last_frame_id = 0
        last_gen = self.camera.generation
        proc_times: deque[float] = deque(maxlen=30)

        while not self._stop_event.is_set():
            item = self.camera.wait_for_frame(last_frame_id, timeout=0.2)
            if item is None:
                continue

            frame_id, frame_ts, frame_bgr, cam_fps, gen = item
            last_frame_id = frame_id
            if gen != last_gen:
                self.tracker = RobotTracker()
                if self.actor_harness is not None:
                    self.actor_harness.reset_state()
                proc_times.clear()
                last_gen = gen
                if self.reset_callback is not None:
                    self.reset_callback()

            t_frame_start = time.perf_counter()

            # 1. Kick off async iGPU inference
            infer_meta = self.model.start_async(frame_bgr)

            # 2. Run ArUco detection + tag pose math on CPU CONCURRENTLY while iGPU runs YOLO
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
            tag_xy = None
            tag_theta = None
            matched_ids: list[int] = []
            matched_corners: list[np.ndarray] = []
            if ids is not None and len(corners) > 0:
                for corner, mid in zip(corners, ids.flatten()):
                    mid_int = int(mid)
                    if mid_int in self.allowed_tag_ids:
                        matched_corners.append(corner)
                        matched_ids.append(mid_int)
                if matched_corners:
                    cs = [self._marker_center(c) for c in matched_corners]
                    tag_xy = (
                        sum(c[0] for c in cs) / len(cs),
                        sum(c[1] for c in cs) / len(cs),
                    )
                    tag_theta = self._tag_theta(matched_corners)

            # 3. Collect iGPU pose results
            poses, dets, infer_ms = self.model.wait_and_parse(infer_meta)

            # 4. Update Kalman tracker
            state = self.tracker.update(
                dets,
                tag_xy,
                frame_ts,
                tag_theta,
                matched_ids,
            )

            # 5. Step actor model immediately (1 processed frame = 1 model update,
            #    before frame copy and OpenCV UI annotations to minimize latency)
            h, w = frame_bgr.shape[:2]
            action: Optional[list[float]] = None
            if self.actor_harness is not None:
                action = self.actor_harness.step(frame_id, state, w, h)
                if self.action_callback is not None:
                    self.action_callback(frame_id, action, state)

            # 6. Annotate frame copy in BGR (fast OpenCV drawing)
            annotated = frame_bgr.copy()
            for p in poses:
                icx, icy = int(p.cx), int(p.cy)
                cv2.circle(annotated, (icx, icy), 4, (0, 255, 0), -1)
                cv2.arrowedLine(
                    annotated,
                    (icx, icy),
                    (int(p.end_x), int(p.end_y)),
                    (0, 0, 255),
                    2,
                    tipLength=0.3,
                )

            if ids is not None and len(corners) > 0:
                cv2.aruco.drawDetectedMarkers(annotated, corners, ids)

            now = time.perf_counter()
            total_ms = (now - t_frame_start) * 1000.0
            proc_times.append(now)
            proc_fps = (
                (len(proc_times) - 1) / (proc_times[-1] - proc_times[0])
                if len(proc_times) >= 2 and proc_times[-1] > proc_times[0]
                else 0.0
            )

            result = FrameResult(
                frame_id=frame_id,
                annotated_bgr=annotated,
                frame_w=w,
                frame_h=h,
                poses=poses,
                state=state,
                tag_ids=matched_ids,
                proc_fps=proc_fps,
                cam_fps=cam_fps,
                infer_ms=infer_ms,
                total_ms=total_ms,
                device_name=self.model.device_label,
                camera_status=self.camera.status,
                action=action,
            )
            with self._lock:
                self._latest_result = result
            if self.result_callback is not None:
                self.result_callback(result)
