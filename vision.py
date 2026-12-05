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

from harness.perspective import ArenaPerspective, CORNER_LABELS
from scrcpy_stream import ScrcpyCameraConfig, ScrcpyCapture
from tracker import ARENA_METER_TRACKER_CONFIG, Det, PIXEL_TRACKER_CONFIG, RobotTracker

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
    fx: float = 0.0
    fy: float = 0.0
    bx: float = 0.0
    by: float = 0.0
    in_arena: bool = True
    arena_x: Optional[float] = None
    arena_y: Optional[float] = None
    arena_theta: Optional[float] = None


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
    perspective: Optional[ArenaPerspective] = None
    excluded_count: int = 0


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


DEFAULT_CAMERA_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (1600, 1200),
    (1280, 960),
    (1280, 720),
    (800, 600),
    (640, 480),
)


def _list_dshow_camera_modes_windows(
    cam_index: int,
    *,
    min_width: int = 320,
    min_height: int = 240,
) -> list[tuple[int, int, float]]:
    """Query native supported (width, height, max_fps) modes for a DirectShow camera."""
    from ctypes import wintypes

    ole32 = ctypes.windll.ole32
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class AM_MEDIA_TYPE(ctypes.Structure):
        _fields_ = [
            ("majortype", GUID),
            ("subtype", GUID),
            ("bFixedSizeSamples", wintypes.BOOL),
            ("bTemporalCompression", wintypes.BOOL),
            ("lSampleSize", wintypes.ULONG),
            ("formattype", GUID),
            ("pUnk", ctypes.c_void_p),
            ("cbFormat", wintypes.ULONG),
            ("pbFormat", ctypes.c_void_p),
        ]

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class VIDEOINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("rcSource", RECT),
            ("rcTarget", RECT),
            ("dwBitRate", wintypes.DWORD),
            ("dwBitErrorRate", wintypes.DWORD),
            ("AvgTimePerFrame", ctypes.c_longlong),
            ("bmiHeader", BITMAPINFOHEADER),
        ]

    class VIDEOINFOHEADER2(ctypes.Structure):
        _fields_ = [
            ("rcSource", RECT),
            ("rcTarget", RECT),
            ("dwBitRate", wintypes.DWORD),
            ("dwBitErrorRate", wintypes.DWORD),
            ("AvgTimePerFrame", ctypes.c_longlong),
            ("dwInterlaceFlags", wintypes.DWORD),
            ("dwCopyProtectFlags", wintypes.DWORD),
            ("dwPictAspectRatioX", wintypes.DWORD),
            ("dwPictAspectRatioY", wintypes.DWORD),
            ("dwControlFlags", wintypes.DWORD),
            ("dwReserved2", wintypes.DWORD),
            ("bmiHeader", BITMAPINFOHEADER),
        ]

    class VIDEO_STREAM_CONFIG_CAPS(ctypes.Structure):
        _fields_ = [
            ("guid", GUID),
            ("VideoStandard", wintypes.ULONG),
            ("InputSize", ctypes.c_long * 2),
            ("MinCroppingSize", ctypes.c_long * 2),
            ("MaxCroppingSize", ctypes.c_long * 2),
            ("CropGranularityX", ctypes.c_int),
            ("CropGranularityY", ctypes.c_int),
            ("CropAlignX", ctypes.c_int),
            ("CropAlignY", ctypes.c_int),
            ("MinOutputSize", ctypes.c_long * 2),
            ("MaxOutputSize", ctypes.c_long * 2),
            ("OutputGranularityX", ctypes.c_int),
            ("OutputGranularityY", ctypes.c_int),
            ("StretchTapsX", ctypes.c_int),
            ("StretchTapsY", ctypes.c_int),
            ("ShrinkTapsX", ctypes.c_int),
            ("ShrinkTapsY", ctypes.c_int),
            ("MinFrameInterval", ctypes.c_longlong),
            ("MaxFrameInterval", ctypes.c_longlong),
            ("MinBitsPerSecond", wintypes.LONG),
            ("MaxBitsPerSecond", wintypes.LONG),
        ]

    def parse_guid(text: str) -> GUID:
        g = GUID()
        hr = ole32.CLSIDFromString(text, ctypes.byref(g))
        if hr != 0:
            raise OSError(f"CLSIDFromString failed: {hr:#x}")
        return g

    def com_vtbl(ptr: ctypes.c_void_p):
        return ctypes.cast(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )

    def com_release(ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            vtbl = com_vtbl(ptr)
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])(ptr)

    hr_init = ole32.CoInitializeEx(None, 0x2)
    need_uninit = hr_init in (0, 1)
    best_fps_by_res: dict[tuple[int, int], float] = {}
    try:
        clsid_sys = parse_guid("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
        iid_dev = parse_guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        clsid_vid = parse_guid("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")
        iid_base_filter = parse_guid("{56A86895-0AD4-11CE-B03A-0020AF0BA770}")
        iid_stream_cfg = parse_guid("{C6E13340-30AC-11D0-A18C-00A0C9118956}")
        fmt_vih_bytes = bytes(parse_guid("{05589F80-C356-11CE-BF01-00AA0055595A}"))
        fmt_vih2_bytes = bytes(parse_guid("{F72A76A0-EB0A-11D0-ACE4-0000C0CC16BA}"))

        p_dev_enum = ctypes.c_void_p()
        if (
            ole32.CoCreateInstance(
                ctypes.byref(clsid_sys), None, 1, ctypes.byref(iid_dev), ctypes.byref(p_dev_enum)
            )
            != 0
            or not p_dev_enum.value
        ):
            return []

        try:
            create_enum = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(GUID),
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.DWORD,
            )(com_vtbl(p_dev_enum)[3])
            p_enum = ctypes.c_void_p()
            if create_enum(p_dev_enum, ctypes.byref(clsid_vid), ctypes.byref(p_enum), 0) != 0 or not p_enum.value:
                return []
            try:
                next_fn = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    wintypes.ULONG,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(wintypes.ULONG),
                )(com_vtbl(p_enum)[3])
                idx = 0
                while True:
                    p_moniker = ctypes.c_void_p()
                    fetched = wintypes.ULONG(0)
                    if (
                        next_fn(p_enum, 1, ctypes.byref(p_moniker), ctypes.byref(fetched)) != 0
                        or fetched.value == 0
                    ):
                        break
                    try:
                        if idx == cam_index:
                            bind_obj = ctypes.WINFUNCTYPE(
                                ctypes.c_long,
                                ctypes.c_void_p,
                                ctypes.c_void_p,
                                ctypes.c_void_p,
                                ctypes.POINTER(GUID),
                                ctypes.POINTER(ctypes.c_void_p),
                            )(com_vtbl(p_moniker)[8])
                            p_filter = ctypes.c_void_p()
                            if (
                                bind_obj(
                                    p_moniker, None, None, ctypes.byref(iid_base_filter), ctypes.byref(p_filter)
                                )
                                == 0
                                and p_filter.value
                            ):
                                try:
                                    enum_pins = ctypes.WINFUNCTYPE(
                                        ctypes.c_long,
                                        ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_void_p),
                                    )(com_vtbl(p_filter)[10])
                                    p_pin_enum = ctypes.c_void_p()
                                    if enum_pins(p_filter, ctypes.byref(p_pin_enum)) == 0 and p_pin_enum.value:
                                        try:
                                            pin_next = ctypes.WINFUNCTYPE(
                                                ctypes.c_long,
                                                ctypes.c_void_p,
                                                wintypes.ULONG,
                                                ctypes.POINTER(ctypes.c_void_p),
                                                ctypes.POINTER(wintypes.ULONG),
                                            )(com_vtbl(p_pin_enum)[3])
                                            while True:
                                                p_pin = ctypes.c_void_p()
                                                pf = wintypes.ULONG(0)
                                                if (
                                                    pin_next(p_pin_enum, 1, ctypes.byref(p_pin), ctypes.byref(pf)) != 0
                                                    or pf.value == 0
                                                ):
                                                    break
                                                try:
                                                    qi = ctypes.WINFUNCTYPE(
                                                        ctypes.c_long,
                                                        ctypes.c_void_p,
                                                        ctypes.POINTER(GUID),
                                                        ctypes.POINTER(ctypes.c_void_p),
                                                    )(com_vtbl(p_pin)[0])
                                                    p_cfg = ctypes.c_void_p()
                                                    if (
                                                        qi(p_pin, ctypes.byref(iid_stream_cfg), ctypes.byref(p_cfg)) == 0
                                                        and p_cfg.value
                                                    ):
                                                        try:
                                                            get_num = ctypes.WINFUNCTYPE(
                                                                ctypes.c_long,
                                                                ctypes.c_void_p,
                                                                ctypes.POINTER(ctypes.c_int),
                                                                ctypes.POINTER(ctypes.c_int),
                                                            )(com_vtbl(p_cfg)[5])
                                                            count = ctypes.c_int(0)
                                                            cap_size = ctypes.c_int(0)
                                                            if (
                                                                get_num(p_cfg, ctypes.byref(count), ctypes.byref(cap_size)) == 0
                                                                and count.value > 0
                                                            ):
                                                                get_caps = ctypes.WINFUNCTYPE(
                                                                    ctypes.c_long,
                                                                    ctypes.c_void_p,
                                                                    ctypes.c_int,
                                                                    ctypes.POINTER(ctypes.POINTER(AM_MEDIA_TYPE)),
                                                                    ctypes.c_void_p,
                                                                )(com_vtbl(p_cfg)[6])
                                                                scc_buf = (ctypes.c_ubyte * max(cap_size.value, ctypes.sizeof(VIDEO_STREAM_CONFIG_CAPS)))()
                                                                for ci in range(count.value):
                                                                    pmt = ctypes.POINTER(AM_MEDIA_TYPE)()
                                                                    if get_caps(p_cfg, ci, ctypes.byref(pmt), ctypes.byref(scc_buf)) == 0 and pmt:
                                                                        try:
                                                                            mt = pmt.contents
                                                                            if mt.pbFormat:
                                                                                fmt_b = bytes(mt.formattype)
                                                                                w = h = 0
                                                                                avg_interval = 0
                                                                                if fmt_b == fmt_vih_bytes and mt.cbFormat >= ctypes.sizeof(VIDEOINFOHEADER):
                                                                                    vih = ctypes.cast(mt.pbFormat, ctypes.POINTER(VIDEOINFOHEADER)).contents
                                                                                    w = abs(int(vih.bmiHeader.biWidth))
                                                                                    h = abs(int(vih.bmiHeader.biHeight))
                                                                                    avg_interval = int(vih.AvgTimePerFrame)
                                                                                elif fmt_b == fmt_vih2_bytes and mt.cbFormat >= ctypes.sizeof(VIDEOINFOHEADER2):
                                                                                    vih2 = ctypes.cast(mt.pbFormat, ctypes.POINTER(VIDEOINFOHEADER2)).contents
                                                                                    w = abs(int(vih2.bmiHeader.biWidth))
                                                                                    h = abs(int(vih2.bmiHeader.biHeight))
                                                                                    avg_interval = int(vih2.AvgTimePerFrame)
                                                                                if w >= min_width and h >= min_height:
                                                                                    min_iv = 0
                                                                                    if cap_size.value >= ctypes.sizeof(VIDEO_STREAM_CONFIG_CAPS):
                                                                                        vscc = VIDEO_STREAM_CONFIG_CAPS.from_buffer(scc_buf)
                                                                                        min_iv = int(vscc.MinFrameInterval)
                                                                                    iv = min_iv if min_iv > 0 else avg_interval
                                                                                    fps = round(1e7 / iv, 1) if iv > 0 else 0.0
                                                                                    prev = best_fps_by_res.get((w, h), 0.0)
                                                                                    if fps >= prev:
                                                                                        best_fps_by_res[(w, h)] = fps
                                                                        finally:
                                                                            if pmt.contents.pbFormat:
                                                                                ole32.CoTaskMemFree(pmt.contents.pbFormat)
                                                                            if pmt.contents.pUnk:
                                                                                com_release(ctypes.c_void_p(pmt.contents.pUnk))
                                                                            ole32.CoTaskMemFree(pmt)
                                                        finally:
                                                            com_release(p_cfg)
                                                finally:
                                                    com_release(p_pin)
                                        finally:
                                            com_release(p_pin_enum)
                                finally:
                                    com_release(p_filter)
                            break
                        idx += 1
                    finally:
                        com_release(p_moniker)
            finally:
                com_release(p_enum)
        finally:
            com_release(p_dev_enum)
    finally:
        if need_uninit:
            ole32.CoUninitialize()

    return [
        (w, h, fps)
        for (w, h), fps in sorted(
            best_fps_by_res.items(), key=lambda kv: (kv[0][0] * kv[0][1], kv[0][0]), reverse=True
        )
    ]


def _list_v4l2_camera_resolutions_linux(
    cam_index: int,
    *,
    min_width: int = 320,
    min_height: int = 240,
) -> list[tuple[int, int]]:
    """Query supported (width, height) modes for a Linux V4L2 camera without interrupting capture."""
    import fcntl
    import struct

    VIDIOC_ENUM_FMT = 0xC0405602
    VIDIOC_ENUM_FRAMESIZES = 0xC02C564A
    V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
    V4L2_FRMSIZE_TYPE_DISCRETE = 1

    dev_path = f"/dev/video{cam_index}"
    fd = None
    resolutions: set[tuple[int, int]] = set()
    try:
        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        pixel_formats: list[int] = []
        fmt_idx = 0
        while True:
            buf = bytearray(64)
            struct.pack_into("II", buf, 0, fmt_idx, V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, buf)
            except OSError:
                break
            pixfmt = struct.unpack_from("I", buf, 44)[0]
            if pixfmt not in pixel_formats:
                pixel_formats.append(pixfmt)
            fmt_idx += 1

        for pixfmt in pixel_formats:
            size_idx = 0
            while True:
                sbuf = bytearray(44)
                struct.pack_into("II", sbuf, 0, size_idx, pixfmt)
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, sbuf)
                except OSError:
                    break
                stype = struct.unpack_from("I", sbuf, 8)[0]
                if stype == V4L2_FRMSIZE_TYPE_DISCRETE:
                    w, h = struct.unpack_from("II", sbuf, 12)
                    if w >= min_width and h >= min_height:
                        resolutions.add((int(w), int(h)))
                size_idx += 1
    except OSError:
        return []
    finally:
        if fd is not None:
            os.close(fd)

    return sorted(resolutions, key=lambda r: (r[0] * r[1], r[0]), reverse=True)


def list_camera_modes(index: int) -> list[tuple[int, int, float]]:
    """Return supported (width, height, max_fps) modes for the given USB/local camera index."""
    if sys.platform == "win32":
        try:
            modes = _list_dshow_camera_modes_windows(index)
            if modes:
                return modes
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            res_list = _list_v4l2_camera_resolutions_linux(index)
            if res_list:
                return [(w, h, 0.0) for w, h in res_list]
        except Exception:
            pass
    return [(w, h, 0.0) for w, h in DEFAULT_CAMERA_RESOLUTIONS]


def list_camera_resolutions(index: int) -> list[tuple[int, int]]:
    """Return supported (width, height) modes for the given USB/local camera index."""
    return [(w, h) for w, h, _ in list_camera_modes(index)]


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

            poses.append(
                PoseDet(
                    cx=cx,
                    cy=cy,
                    theta=theta,
                    conf=conf,
                    end_x=end_x,
                    end_y=end_y,
                    fx=fx,
                    fy=fy,
                    bx=bx,
                    by=by,
                )
            )
            dets.append(Det(cx, cy, theta, conf))

        return poses, dets, infer_ms


# ---------------------------------------------------------------------------
# Threaded Latest-Frame Camera Capture (never blocks UI or builds stale queue)
# ---------------------------------------------------------------------------

class CameraStream:
    """Background camera reader that supports live camera switching without UI stalls."""

    def __init__(
        self,
        initial_index: Optional[int] = 0,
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

        self._target_source: Optional[int | ScrcpyCameraConfig] = initial_index
        self._active_source: Optional[int | ScrcpyCameraConfig] = None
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

    def select_camera(
        self,
        index: Optional[int],
        resolution: Optional[tuple[int, int]] = None,
    ) -> None:
        with self._lock:
            if resolution is not None:
                self.req_width = int(resolution[0])
                self.req_height = int(resolution[1])
            self._target_source = index
            if index is not None:
                self._status = f"Switching to camera {index} ({self.req_width}x{self.req_height})..."
            else:
                self._status = "No camera selected"
            self._generation += 1
        self._switch_requested.set()

    def set_resolution(self, width: int, height: int) -> None:
        """Apply a new (width, height) resolution to the active USB or scrcpy camera source."""
        w, h = int(width), int(height)
        with self._lock:
            self.req_width = w
            self.req_height = h
            if isinstance(self._target_source, ScrcpyCameraConfig):
                cfg = self._target_source
                self._target_source = ScrcpyCameraConfig(
                    camera_id=cfg.camera_id,
                    camera_size=f"{w}x{h}",
                    camera_fps=cfg.camera_fps,
                    camera_zoom=cfg.camera_zoom,
                    video_bit_rate=cfg.video_bit_rate,
                    scrcpy_path=cfg.scrcpy_path,
                    serial=cfg.serial,
                )
                self._status = f"Restarting scrcpy ({self._target_source.summary})..."
            elif self._target_source is not None:
                self._status = f"Setting camera {self._target_source} to {w}x{h}..."
            self._generation += 1
        self._switch_requested.set()

    def select_scrcpy(self, config: ScrcpyCameraConfig) -> None:
        with self._lock:
            self._target_source = config
            self._status = f"Starting scrcpy ({config.summary})..."
            self._generation += 1
        self._switch_requested.set()

    @property
    def is_scrcpy_active(self) -> bool:
        with self._lock:
            return isinstance(self._target_source, ScrcpyCameraConfig)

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

    def _open_capture(
        self, index: int, req_width: int, req_height: int
    ) -> Optional[cv2.VideoCapture]:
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
                # On Windows DirectShow, set W/H/FPS BEFORE FOURCC so MJPG sticks, then
                # re-apply FPS afterward so 60 FPS MJPG modes aren't left at 30 FPS.
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            else:
                # On Linux V4L2, set FOURCC (MJPG) BEFORE W/H/FPS so high-FPS MJPG modes unlock.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, test_frame = cap.read()
            if ret and test_frame is not None and test_frame.size > 0:
                return cap
            cap.release()
        return None

    def _run(self) -> None:
        cap: Optional[cv2.VideoCapture | ScrcpyCapture] = None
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
                        target = self._target_source
                        req_w = self.req_width
                        req_h = self.req_height
                        self._active_source = target
                        if isinstance(target, ScrcpyCameraConfig):
                            self._status = f"Connecting scrcpy ({target.summary})..."
                        elif target is not None:
                            self._status = f"Opening camera {target} ({req_w}x{req_h})..."
                        else:
                            self._status = "No camera selected"

                    if target is not None and not self._stop_event.is_set():
                        if isinstance(target, ScrcpyCameraConfig):
                            scrcpy_cap = ScrcpyCapture(
                                target,
                                abort_check=lambda: (
                                    self._stop_event.is_set() or self._switch_requested.is_set()
                                ),
                            )
                            if scrcpy_cap.isOpened():
                                cap = scrcpy_cap
                                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                dev = scrcpy_cap.device_label or "scrcpy"
                                mode_tag = "direct" if scrcpy_cap.mode_name == "direct" else "mkv"
                                with self._lock:
                                    self._status = (
                                        f"scrcpy [{mode_tag}] {dev} ({w}x{h} @ {target.camera_fps}fps, "
                                        f"{target.camera_zoom:g}x)"
                                    )
                            else:
                                err = scrcpy_cap.error_message or "failed to start"
                                scrcpy_cap.release()
                                with self._lock:
                                    if not self._switch_requested.is_set():
                                        self._status = f"scrcpy error: {err}"
                        else:
                            cap = self._open_capture(target, req_w, req_h)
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
                    max_fails = 3 if isinstance(cap, ScrcpyCapture) else 15
                    if fail_count >= max_fails:
                        with self._lock:
                            if isinstance(self._active_source, ScrcpyCameraConfig):
                                self._status = "scrcpy camera disconnected"
                            else:
                                self._status = f"Camera {self._active_source} disconnected"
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
        perspective: Optional[ArenaPerspective] = None,
    ) -> None:
        self.camera = camera_stream
        self.model = model
        self.actor_harness = actor_harness
        self.action_callback = action_callback
        self.result_callback = result_callback
        self.reset_callback = reset_callback

        if perspective is None and actor_harness is not None:
            perspective = actor_harness.perspective
        elif perspective is not None and actor_harness is not None:
            actor_harness.set_perspective(perspective, reset=False)

        self._lock = threading.Lock()
        self._perspective: Optional[ArenaPerspective] = perspective
        self._perspective_gen = 0
        self.tracker = self._make_tracker(perspective)

        aruco_dict, self.allowed_tag_ids = load_custom_aruco_dictionary(tags_path)
        params = cv2.aruco.DetectorParameters()
        params.perspectiveRemoveIgnoredMarginPerCell = 0.25
        params.maxErroneousBitsInBorderRate = 0.50
        params.errorCorrectionRate = 0.8
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        self._latest_result: Optional[FrameResult] = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="VisionPipeline", daemon=True)
        self._thread.start()

    @staticmethod
    def _make_tracker(perspective: Optional[ArenaPerspective]) -> RobotTracker:
        return RobotTracker(
            ARENA_METER_TRACKER_CONFIG if perspective is not None else PIXEL_TRACKER_CONFIG
        )

    @property
    def perspective(self) -> Optional[ArenaPerspective]:
        with self._lock:
            return self._perspective

    def set_perspective(self, perspective: Optional[ArenaPerspective]) -> None:
        """Update or clear the 4-corner arena perspective mapping cleanly across pipeline & harness."""
        with self._lock:
            self._perspective = perspective
            self._perspective_gen += 1
        if self.actor_harness is not None:
            self.actor_harness.set_perspective(perspective, reset=True)

    @staticmethod
    def _build_outside_dim_mask(persp: ArenaPerspective, w: int, h: int) -> np.ndarray:
        """Precompute a 3-channel uint8 subtract mask (70 outside arena, 0 inside) for fast SIMD dimming."""
        mask = np.full((h, w, 3), 70, dtype=np.uint8)
        poly = np.round(persp.corners).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly], (0, 0, 0))
        return mask

    @staticmethod
    def _arena_roi_bounds(persp: ArenaPerspective, w: int, h: int, pad: int = 16) -> tuple[int, int, int, int]:
        xs = persp.corners[:, 0]
        ys = persp.corners[:, 1]
        x0 = max(0, int(math.floor(float(xs.min()))) - pad)
        y0 = max(0, int(math.floor(float(ys.min()))) - pad)
        x1 = min(w, int(math.ceil(float(xs.max()))) + pad)
        y1 = min(h, int(math.ceil(float(ys.max()))) + pad)
        if x1 <= x0 + 8 or y1 <= y0 + 8:
            return 0, 0, w, h
        return x0, y0, x1, y1

    @staticmethod
    def _draw_perspective_overlay(
        frame_bgr: np.ndarray,
        persp: ArenaPerspective,
        outside_dim_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        if outside_dim_mask is not None:
            # Single AVX2-vectorized OpenCV subtract (~1.7 ms at 1600x1200 vs ~89 ms for numpy bool indexing)
            annotated = cv2.subtract(frame_bgr, outside_dim_mask)
        else:
            annotated = frame_bgr.copy()

        grid_lines = persp.grid_lines_in_image(subdivisions=4)
        for idx, (p0, p1) in enumerate(grid_lines):
            is_center = idx in (2, 3)
            color = (220, 190, 70) if is_center else (150, 130, 60)
            cv2.line(
                annotated,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                color,
                1,
                cv2.LINE_AA,
            )

        poly = np.round(persp.corners).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [poly], True, (240, 210, 50), 2, cv2.LINE_AA)

        for idx, label in enumerate(CORNER_LABELS):
            cx = int(round(float(persp.corners[idx, 0])))
            cy = int(round(float(persp.corners[idx, 1])))
            cv2.circle(annotated, (cx, cy), 8, (15, 23, 42), -1, cv2.LINE_AA)
            cv2.circle(annotated, (cx, cy), 6, (240, 210, 50), -1, cv2.LINE_AA)
            cv2.putText(
                annotated,
                label,
                (cx + 10, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (cx + 10, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (250, 230, 90),
                1,
                cv2.LINE_AA,
            )
        return annotated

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
        with self._lock:
            last_persp_gen = self._perspective_gen
        proc_times: deque[float] = deque(maxlen=30)
        cached_mask_key: Optional[tuple[int, int, int]] = None
        cached_outside_mask: Optional[np.ndarray] = None

        while not self._stop_event.is_set():
            item = self.camera.wait_for_frame(last_frame_id, timeout=0.2)
            if item is None:
                continue

            frame_id, frame_ts, frame_bgr, cam_fps, gen = item
            last_frame_id = frame_id

            with self._lock:
                persp_raw = self._perspective
                persp_gen = self._perspective_gen

            if gen != last_gen or persp_gen != last_persp_gen:
                self.tracker = self._make_tracker(persp_raw)
                if self.actor_harness is not None:
                    self.actor_harness.reset_state()
                if gen != last_gen:
                    proc_times.clear()
                cached_mask_key = None
                cached_outside_mask = None
                last_gen = gen
                last_persp_gen = persp_gen
                if self.reset_callback is not None:
                    self.reset_callback()

            t_frame_start = time.perf_counter()
            h, w = frame_bgr.shape[:2]
            active_persp = persp_raw.for_frame_size(w, h) if persp_raw is not None else None

            # 1. Kick off async iGPU inference
            infer_meta = self.model.start_async(frame_bgr)

            # 2. Run ArUco detection + tag pose math on CPU CONCURRENTLY while iGPU runs YOLO
            #    When perspective is active, crop to the arena bounding box to skip outside clutter.
            if active_persp is not None:
                rx0, ry0, rx1, ry1 = self._arena_roi_bounds(active_persp, w, h)
                gray = cv2.cvtColor(frame_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
                corners_roi, ids, _ = self.aruco_detector.detectMarkers(gray)
                if corners_roi and (rx0 != 0 or ry0 != 0):
                    offset = np.array([[[float(rx0), float(ry0)]]], dtype=np.float32)
                    corners = tuple(c + offset for c in corners_roi)
                else:
                    corners = corners_roi
            else:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = self.aruco_detector.detectMarkers(gray)
            tag_xy = None
            tag_theta = None
            matched_ids: list[int] = []
            matched_corners: list[np.ndarray] = []
            excluded_tag_corners: list[np.ndarray] = []
            excluded_count = 0
            if ids is not None and len(corners) > 0:
                for corner, mid in zip(corners, ids.flatten()):
                    mid_int = int(mid)
                    if mid_int not in self.allowed_tag_ids:
                        continue
                    tx, ty = self._marker_center(corner)
                    if active_persp is not None and not active_persp.contains_image_point(tx, ty):
                        excluded_tag_corners.append(corner)
                        excluded_count += 1
                        continue
                    matched_corners.append(corner)
                    matched_ids.append(mid_int)
                if matched_corners:
                    if active_persp is not None:
                        tag_x_m, tag_y_m, tag_theta = active_persp.map_tag_corners_to_arena(
                            matched_corners, TAG_THETA_OFFSET
                        )
                        tag_xy = (tag_x_m, tag_y_m)
                    else:
                        cs = [self._marker_center(c) for c in matched_corners]
                        tag_xy = (
                            sum(c[0] for c in cs) / len(cs),
                            sum(c[1] for c in cs) / len(cs),
                        )
                        tag_theta = self._tag_theta(matched_corners)

            # 3. Collect iGPU pose results, exclude outside-arena points, and map to flat 2D plane
            raw_poses, raw_dets, infer_ms = self.model.wait_and_parse(infer_meta)
            if active_persp is not None:
                poses: list[PoseDet] = []
                tracker_dets: list[Det] = []
                for p in raw_poses:
                    if active_persp.contains_image_point(p.cx, p.cy):
                        ax, ay, atheta = active_persp.map_keypoints_to_arena(
                            p.fx, p.fy, p.bx, p.by
                        )
                        poses.append(
                            PoseDet(
                                cx=p.cx,
                                cy=p.cy,
                                theta=p.theta,
                                conf=p.conf,
                                end_x=p.end_x,
                                end_y=p.end_y,
                                fx=p.fx,
                                fy=p.fy,
                                bx=p.bx,
                                by=p.by,
                                in_arena=True,
                                arena_x=ax,
                                arena_y=ay,
                                arena_theta=atheta,
                            )
                        )
                        tracker_dets.append(Det(ax, ay, atheta, p.conf))
                    else:
                        excluded_count += 1
                        poses.append(
                            PoseDet(
                                cx=p.cx,
                                cy=p.cy,
                                theta=p.theta,
                                conf=p.conf,
                                end_x=p.end_x,
                                end_y=p.end_y,
                                fx=p.fx,
                                fy=p.fy,
                                bx=p.bx,
                                by=p.by,
                                in_arena=False,
                            )
                        )
            else:
                poses = raw_poses
                tracker_dets = raw_dets

            # 4. Update Kalman tracker (only receives in-arena detections when perspective is active)
            state = self.tracker.update(
                tracker_dets,
                tag_xy,
                frame_ts,
                tag_theta,
                matched_ids,
            )

            # 5. Step actor model immediately (1 processed frame = 1 model update,
            #    before frame copy and OpenCV UI annotations to minimize latency)
            action: Optional[list[float]] = None
            if self.actor_harness is not None:
                action = self.actor_harness.step(frame_id, state, w, h)
                if self.action_callback is not None:
                    self.action_callback(frame_id, action, state)

            # 6. Annotate frame copy in BGR (fast OpenCV SIMD drawing)
            if active_persp is not None:
                mask_key = (persp_gen, w, h)
                if cached_mask_key != mask_key:
                    cached_outside_mask = self._build_outside_dim_mask(active_persp, w, h)
                    cached_mask_key = mask_key
                annotated = self._draw_perspective_overlay(
                    frame_bgr, active_persp, cached_outside_mask
                )
            else:
                annotated = frame_bgr.copy()

            for p in poses:
                icx, icy = int(p.cx), int(p.cy)
                if p.in_arena:
                    cv2.circle(annotated, (icx, icy), 4, (0, 255, 0), -1)
                    cv2.arrowedLine(
                        annotated,
                        (icx, icy),
                        (int(p.end_x), int(p.end_y)),
                        (0, 0, 255),
                        2,
                        tipLength=0.3,
                    )
                else:
                    cv2.line(annotated, (icx - 5, icy - 5), (icx + 5, icy + 5), (140, 140, 140), 1)
                    cv2.line(annotated, (icx - 5, icy + 5), (icx + 5, icy - 5), (140, 140, 140), 1)

            if matched_corners:
                cv2.aruco.drawDetectedMarkers(
                    annotated,
                    matched_corners,
                    np.asarray(matched_ids, dtype=np.int32).reshape(-1, 1),
                )
            for ex_corner in excluded_tag_corners:
                poly = np.round(np.asarray(ex_corner).reshape(4, 2)).astype(np.int32)
                cv2.polylines(annotated, [poly], True, (130, 130, 130), 1, cv2.LINE_AA)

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
                perspective=active_persp,
                excluded_count=excluded_count,
            )
            with self._lock:
                self._latest_result = result
            if self.result_callback is not None:
                self.result_callback(result)
