r"""
scrcpy_stream.py - Acquire a live camera stream from an Android device (e.g. Pixel 10 Pro)
via `scrcpy --video-source=camera ...` without needing a virtual webcam driver or extra
Python dependencies.

On Windows, scrcpy writes a live Matroska (MKV) stream directly into a zero-disk-I/O
Win32 Named Pipe (`\\.\pipe\...`), which is bridged over a localhost TCP socket into
OpenCV's FFmpeg VideoCapture with low-latency flags. On Linux/POSIX, a temporary FIFO
is used instead.
"""
from __future__ import annotations

import ctypes
import itertools
import os
import re
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_SCRCPY_CAMERA_ID = "0"
DEFAULT_SCRCPY_CAMERA_SIZE = "800x600"
DEFAULT_SCRCPY_CAMERA_FPS = 60
DEFAULT_SCRCPY_CAMERA_ZOOM = 0.5
DEFAULT_SCRCPY_BITRATE = "10M"
# Constrained Baseline (profile=1, CAVLC) + 0 B-frames + latency=0 + real-time priority:
# cuts Pixel 10 Pro hardware encode + PC decode+BGR latency to ~1–2 ms.
LOW_LATENCY_CODEC_OPTIONS = (
    "max-bframes:int=0,priority:int=0,latency:int=0,i-frame-interval:int=1,profile:int=1"
)

PIXEL_COMMON_CAMERA_SIZES: tuple[str, ...] = (
    "800x600",
    "1600x1200",
    "1920x1440",
    "1440x1080",
    "1280x960",
    "1080x1080",
    "1920x1080",
    "1280x720",
    "1920x1920",
)

_PIPE_COUNTER = itertools.count(1)


@dataclass(frozen=True)
class ScrcpyCameraConfig:
    """Parameters passed to `scrcpy --video-source=camera ...`."""

    camera_id: str = DEFAULT_SCRCPY_CAMERA_ID
    camera_size: str = DEFAULT_SCRCPY_CAMERA_SIZE
    camera_fps: int = DEFAULT_SCRCPY_CAMERA_FPS
    camera_zoom: float = DEFAULT_SCRCPY_CAMERA_ZOOM
    video_bit_rate: str = DEFAULT_SCRCPY_BITRATE
    scrcpy_path: Optional[str] = None
    serial: Optional[str] = None

    def build_command(self, scrcpy_exe: str, record_target: str) -> list[str]:
        cmd = [scrcpy_exe]
        if self.serial:
            cmd.append(f"--serial={self.serial}")
        cmd.extend(
            [
                "--video-source=camera",
                f"--camera-id={self.camera_id}",
                f"--camera-size={self.camera_size}",
                f"--camera-fps={int(self.camera_fps)}",
                f"--camera-zoom={self.camera_zoom:g}",
                f"--video-bit-rate={self.video_bit_rate}",
                f"--video-codec-options={LOW_LATENCY_CODEC_OPTIONS}",
                "--no-window",
                "--no-audio",
                f"--record={record_target}",
                "--record-format=mkv",
            ]
        )
        if int(self.camera_fps) >= 120:
            cmd.append("--camera-high-speed")
        return cmd

    @property
    def is_high_speed(self) -> bool:
        return int(self.camera_fps) >= 120

    @property
    def summary(self) -> str:
        hs = " HS" if self.is_high_speed else ""
        return (
            f"cam {self.camera_id} ({self.camera_size}@{self.camera_fps}fps{hs}, "
            f"{self.camera_zoom:g}x)"
        )


def parse_resolution(text: str) -> Optional[tuple[int, int]]:
    """Parse a 'WxH' (or 'WxH (60fps)') resolution string into (width, height), or None if invalid."""
    m = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)(?:\s*\([^)]*\))?\s*$", text or "")
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        return None
    return w, h


def parse_resolution_fps(text: str) -> Optional[tuple[int, int, Optional[int]]]:
    """Parse 'WxH' or 'WxH (120fps ...)' into (width, height, fps_or_None)."""
    m = re.match(
        r"^\s*(\d+)\s*[xX×]\s*(\d+)(?:\s*\(\s*(\d+)\s*fps[^)]*\))?\s*$",
        text or "",
        re.IGNORECASE,
    )
    if not m:
        res = parse_resolution(text)
        return (res[0], res[1], None) if res is not None else None
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        return None
    fps = int(m.group(3)) if m.group(3) else None
    return w, h, fps


def format_resolution(width: int, height: int) -> str:
    return f"{int(width)}x{int(height)}"


def parse_scrcpy_camera_sizes_output(
    output: str,
    *,
    min_width: int = 320,
    min_height: int = 240,
) -> dict[str, list[tuple[int, int]]]:
    """Parse stdout/stderr from `scrcpy --video-source=camera --list-camera-sizes`."""
    by_cam: dict[str, set[tuple[int, int]]] = {}
    current_cam: Optional[str] = None
    in_high_speed = False

    for line in output.splitlines():
        cam_match = re.search(r"--camera-id=(\S+)", line)
        if cam_match:
            current_cam = cam_match.group(1)
            by_cam.setdefault(current_cam, set())
            in_high_speed = False
            continue
        if current_cam is None:
            continue
        if "high speed" in line.lower():
            in_high_speed = True
            continue
        if in_high_speed:
            continue
        size_match = re.match(r"^\s*-\s*(\d+)x(\d+)\b", line)
        if size_match:
            w, h = int(size_match.group(1)), int(size_match.group(2))
            if w >= min_width and h >= min_height:
                by_cam[current_cam].add((w, h))

    return {
        cam_id: sorted(sizes, key=lambda r: (r[0] * r[1], r[0]), reverse=True)
        for cam_id, sizes in by_cam.items()
    }


def list_scrcpy_camera_sizes(
    scrcpy_path: Optional[str | Path] = None,
    *,
    serial: Optional[str] = None,
    timeout_s: float = 8.0,
) -> dict[str, list[tuple[int, int]]]:
    """Query supported camera sizes per camera ID from a connected Android device via scrcpy."""
    exe = find_scrcpy_executable(scrcpy_path)
    if exe is None:
        return {}

    cmd = [str(exe)]
    if serial:
        cmd.append(f"--serial={serial}")
    cmd.extend(["--video-source=camera", "--list-camera-sizes"])

    run_kwargs: dict = {
        "capture_output": True,
        "text": True,
        "timeout": timeout_s,
        "cwd": str(exe.parent),
    }
    if sys.platform == "win32":
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        res = subprocess.run(cmd, **run_kwargs)
    except Exception:
        return {}

    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    return parse_scrcpy_camera_sizes_output(combined)


def _version_sort_key(path: Path) -> tuple:
    parts = [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(path))]
    return tuple(parts)


def find_scrcpy_executable(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate the scrcpy binary from explicit path, env vars, PATH, or common install folders."""
    exe_name = "scrcpy.exe" if sys.platform == "win32" else "scrcpy"

    # 1. Explicit override
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p
        if p.is_dir() and (p / exe_name).is_file():
            return p / exe_name

    # 2. Environment variables
    for env_key in ("SCRCPY", "SCRCPY_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser()
            if p.is_file():
                return p
            if p.is_dir() and (p / exe_name).is_file():
                return p / exe_name

    # 3. System PATH
    which_hit = shutil.which(exe_name) or shutil.which("scrcpy")
    if which_hit:
        return Path(which_hit)

    # 4. Common local / Windows locations (newest version first)
    candidates: list[Path] = []
    home = Path.home()
    search_globs: list[tuple[Path, str]] = [
        (BASE_DIR, f"scrcpy*/{exe_name}"),
        (BASE_DIR, f"scrcpy*/*/{exe_name}"),
        (home / "Downloads", f"scrcpy*/*/{exe_name}"),
        (home / "Downloads", f"scrcpy*/{exe_name}"),
    ]
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        search_globs.extend(
            [
                (local_app / "Microsoft" / "WinGet" / "Links", exe_name),
                (local_app / "Microsoft" / "WinGet" / "Packages", f"*scrcpy*/*/{exe_name}"),
                (home / "scoop" / "shims", exe_name),
                (Path("C:/Program Files/scrcpy"), exe_name),
                (Path("C:/scrcpy"), exe_name),
            ]
        )

    for root, pattern in search_globs:
        if not root.exists():
            continue
        try:
            for hit in root.glob(pattern):
                if hit.is_file():
                    candidates.append(hit)
        except OSError:
            continue

    if not candidates:
        return None
    candidates.sort(key=_version_sort_key, reverse=True)
    return candidates[0]


# ---------------------------------------------------------------------------
# Win32 Overlapped Named Pipe helper (zero external dependencies)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32.CreateNamedPipeW.restype = wintypes.HANDLE
    _kernel32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
    ]
    _kernel32.CreateEventW.restype = wintypes.HANDLE
    _kernel32.CreateEventW.argtypes = [
        wintypes.LPVOID,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    _kernel32.ResetEvent.restype = wintypes.BOOL
    _kernel32.ResetEvent.argtypes = [wintypes.HANDLE]
    _kernel32.ConnectNamedPipe.restype = wintypes.BOOL
    _kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD
    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.GetOverlappedResult.restype = wintypes.BOOL
    _kernel32.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    _kernel32.CancelIoEx.restype = wintypes.BOOL
    _kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    _PIPE_ACCESS_INBOUND = 0x00000001
    _FILE_FLAG_OVERLAPPED = 0x40000000
    _PIPE_TYPE_BYTE = 0x00000000
    _PIPE_WAIT = 0x00000000
    _INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    _ERROR_PIPE_CONNECTED = 535
    _ERROR_IO_PENDING = 997
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_TIMEOUT = 0x00000102


def _parse_bitrate_bps(text: str, default_bps: int = 16_000_000) -> int:
    s = (text or "").strip().upper()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KM]?)", s)
    if not m:
        return default_bps
    val = float(m.group(1))
    unit = m.group(2)
    mult = 1_000_000 if unit == "M" else (1_000 if unit == "K" else 1)
    return max(500_000, int(round(val * mult)))


_SCRCPY_VERSION_CACHE: dict[str, str] = {}


def _detect_scrcpy_version(scrcpy_exe: Path) -> Optional[str]:
    key = str(scrcpy_exe)
    cached = _SCRCPY_VERSION_CACHE.get(key)
    if cached:
        return cached
    run_kwargs: dict = {
        "capture_output": True,
        "text": True,
        "timeout": 4.0,
        "cwd": str(scrcpy_exe.parent),
    }
    if sys.platform == "win32":
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        res = subprocess.run([str(scrcpy_exe), "--version"], **run_kwargs)
    except Exception:
        return None
    m = re.search(r"scrcpy\s+(\d+\.\d+(?:\.\d+)?)", f"{res.stdout or ''}\n{res.stderr or ''}")
    if not m:
        return None
    _SCRCPY_VERSION_CACHE[key] = m.group(1)
    return m.group(1)


def _find_adb_executable(scrcpy_dir: Path) -> Optional[Path]:
    exe_name = "adb.exe" if sys.platform == "win32" else "adb"
    local_adb = scrcpy_dir / exe_name
    if local_adb.is_file():
        return local_adb
    env_adb = os.environ.get("ADB")
    if env_adb and Path(env_adb).is_file():
        return Path(env_adb)
    hit = shutil.which(exe_name) or shutil.which("adb")
    return Path(hit) if hit else None


def _find_scrcpy_server(scrcpy_dir: Path) -> Optional[Path]:
    env_srv = os.environ.get("SCRCPY_SERVER_PATH")
    if env_srv and Path(env_srv).is_file():
        return Path(env_srv)
    for candidate in (
        scrcpy_dir / "scrcpy-server",
        scrcpy_dir / "scrcpy-server.jar",
        scrcpy_dir.parent / "share" / "scrcpy" / "scrcpy-server",
    ):
        if candidate.is_file():
            return candidate
    return None


class _AVPacket(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("pts", ctypes.c_int64),
        ("dts", ctypes.c_int64),
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("size", ctypes.c_int),
    ]


class _AVFrame(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8) * 8),
        ("linesize", ctypes.c_int * 8),
        ("extended_data", ctypes.c_void_p),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("nb_samples", ctypes.c_int),
        ("format", ctypes.c_int),
    ]


class _LibAVDecoder:
    """Thin zero-queue H.264 decoder backed by scrcpy's bundled libavcodec + libavutil."""

    _DLL_CACHE: dict[str, tuple[ctypes.CDLL, ctypes.CDLL]] = {}

    def __init__(self, scrcpy_dir: Path) -> None:
        self._avcodec, self._avutil = self._load_libs(scrcpy_dir)
        self._ctx: Optional[int] = None
        self._pkt = None
        self._frame = None
        self._i420_buf: Optional[np.ndarray] = None
        self._nv12_buf: Optional[np.ndarray] = None

        codec = self._avcodec.avcodec_find_decoder_by_name(b"h264")
        if not codec:
            raise RuntimeError("h264 decoder unavailable in libavcodec")
        ctx = self._avcodec.avcodec_alloc_context3(codec)
        if not ctx:
            raise RuntimeError("avcodec_alloc_context3 failed")

        # Zero frame-level buffering + fastest CAVLC H.264 decode (~2.0 ms @ 1600x1200, ~1.1 ms @ 720p120)
        self._avutil.av_opt_set(ctx, b"flags", b"low_delay", 0)
        self._avutil.av_opt_set(ctx, b"flags2", b"fast", 0)
        self._avutil.av_opt_set(ctx, b"thread_type", b"slice", 0)
        self._avutil.av_opt_set_int(ctx, b"threads", 1, 0)
        self._avutil.av_opt_set(ctx, b"skip_loop_filter", b"all", 0)

        rc = self._avcodec.avcodec_open2(ctx, codec, None)
        if rc != 0:
            ctx_p = ctypes.c_void_p(ctx)
            self._avcodec.avcodec_free_context(ctypes.byref(ctx_p))
            raise RuntimeError(f"avcodec_open2 failed ({rc})")

        self._ctx = int(ctx)
        self._pkt = self._avcodec.av_packet_alloc()
        self._frame = self._avutil.av_frame_alloc()

    @classmethod
    def _load_libs(cls, scrcpy_dir: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
        key = str(scrcpy_dir)
        cached = cls._DLL_CACHE.get(key)
        if cached is not None:
            return cached

        if sys.platform == "win32":
            avutil_hits = sorted(scrcpy_dir.glob("avutil-*.dll"), reverse=True)
            avcodec_hits = sorted(scrcpy_dir.glob("avcodec-*.dll"), reverse=True)
            if not avutil_hits or not avcodec_hits:
                raise FileNotFoundError("Bundled avcodec/avutil DLLs not found in scrcpy directory")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(scrcpy_dir))
            avutil = ctypes.CDLL(str(avutil_hits[0]))
            avcodec = ctypes.CDLL(str(avcodec_hits[0]))
        else:
            from ctypes.util import find_library

            avutil_name = find_library("avutil")
            avcodec_name = find_library("avcodec")
            if not avutil_name or not avcodec_name:
                raise FileNotFoundError("System libavcodec/libavutil not found")
            avutil = ctypes.CDLL(avutil_name)
            avcodec = ctypes.CDLL(avcodec_name)

        avcodec.avcodec_find_decoder_by_name.argtypes = [ctypes.c_char_p]
        avcodec.avcodec_find_decoder_by_name.restype = ctypes.c_void_p
        avcodec.avcodec_alloc_context3.argtypes = [ctypes.c_void_p]
        avcodec.avcodec_alloc_context3.restype = ctypes.c_void_p
        avcodec.avcodec_open2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        avcodec.avcodec_open2.restype = ctypes.c_int
        avcodec.avcodec_send_packet.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        avcodec.avcodec_send_packet.restype = ctypes.c_int
        avcodec.avcodec_receive_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        avcodec.avcodec_receive_frame.restype = ctypes.c_int
        avcodec.avcodec_free_context.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        avcodec.av_packet_alloc.restype = ctypes.POINTER(_AVPacket)
        avcodec.av_packet_free.argtypes = [ctypes.POINTER(ctypes.POINTER(_AVPacket))]
        avcodec.av_new_packet.argtypes = [ctypes.POINTER(_AVPacket), ctypes.c_int]
        avcodec.av_new_packet.restype = ctypes.c_int
        avcodec.av_packet_unref.argtypes = [ctypes.POINTER(_AVPacket)]

        avutil.av_frame_alloc.restype = ctypes.POINTER(_AVFrame)
        avutil.av_frame_free.argtypes = [ctypes.POINTER(ctypes.POINTER(_AVFrame))]
        avutil.av_frame_unref.argtypes = [ctypes.POINTER(_AVFrame)]
        avutil.av_opt_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        avutil.av_opt_set.restype = ctypes.c_int
        avutil.av_opt_set_int.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        avutil.av_opt_set_int.restype = ctypes.c_int

        cls._DLL_CACHE[key] = (avcodec, avutil)
        return avcodec, avutil

    def decode_packet(self, payload: bytes, *, convert_bgr: bool = True) -> Optional[np.ndarray]:
        """Decode one Annex-B H.264 packet immediately; optionally skip YUV->BGR if draining backlog."""
        if not self._ctx or not self._pkt or not self._frame:
            return None
        if self._avcodec.av_new_packet(self._pkt, len(payload)) != 0:
            return None
        ctypes.memmove(self._pkt.contents.data, payload, len(payload))
        rc = self._avcodec.avcodec_send_packet(self._ctx, self._pkt)
        self._avcodec.av_packet_unref(self._pkt)
        if rc != 0:
            return None

        rc = self._avcodec.avcodec_receive_frame(self._ctx, self._frame)
        if rc != 0:
            return None

        try:
            if not convert_bgr:
                return None
            return self._frame_to_bgr()
        finally:
            self._avutil.av_frame_unref(self._frame)

    def _frame_to_bgr(self) -> Optional[np.ndarray]:
        fr = self._frame.contents
        fw, fh, fmt = int(fr.width), int(fr.height), int(fr.format)
        if fw <= 0 or fh <= 0 or (fw % 2) != 0 or (fh % 2) != 0:
            return None
        ls0 = int(fr.linesize[0])
        ls1 = int(fr.linesize[1])
        if ls0 < fw or ls1 <= 0:
            return None

        # AV_PIX_FMT_YUV420P (0) or AV_PIX_FMT_YUVJ420P (12)
        if fmt in (0, 12):
            ls2 = int(fr.linesize[2])
            if ls2 < fw // 2:
                return None
            if self._i420_buf is None or self._i420_buf.shape != (fh * 3 // 2, fw):
                self._i420_buf = np.empty((fh * 3 // 2, fw), dtype=np.uint8)
            buf = self._i420_buf
            buf[:fh, :] = np.ctypeslib.as_array(fr.data[0], shape=(fh, ls0))[:, :fw]
            u_h = fh // 2
            u_w = fw // 2
            buf[fh : fh + fh // 4, :] = np.ctypeslib.as_array(fr.data[1], shape=(u_h, ls1))[
                :, :u_w
            ].reshape(fh // 4, fw)
            buf[fh + fh // 4 :, :] = np.ctypeslib.as_array(fr.data[2], shape=(u_h, ls2))[
                :, :u_w
            ].reshape(fh // 4, fw)
            return cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_I420)

        # AV_PIX_FMT_NV12 (23)
        if fmt == 23:
            if self._nv12_buf is None or self._nv12_buf.shape != (fh * 3 // 2, fw):
                self._nv12_buf = np.empty((fh * 3 // 2, fw), dtype=np.uint8)
            buf = self._nv12_buf
            buf[:fh, :] = np.ctypeslib.as_array(fr.data[0], shape=(fh, ls0))[:, :fw]
            buf[fh:, :] = np.ctypeslib.as_array(fr.data[1], shape=(fh // 2, ls1))[:, :fw]
            return cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_NV12)

        return None

    def close(self) -> None:
        if self._pkt is not None:
            self._avcodec.av_packet_free(ctypes.byref(self._pkt))
            self._pkt = None
        if self._frame is not None:
            self._avutil.av_frame_free(ctypes.byref(self._frame))
            self._frame = None
        if self._ctx:
            ctx_p = ctypes.c_void_p(self._ctx)
            self._avcodec.avcodec_free_context(ctypes.byref(ctx_p))
            self._ctx = None
        self._i420_buf = None
        self._nv12_buf = None


class _DirectScrcpyCapture:
    """
    Ultra-low-latency direct `scrcpy-server` raw H.264 capture:
      Android Camera2 -> Hardware H.264 (0 B-frames, latency=0, priority=0)
      -> ADB forward TCP (TCP_NODELAY)
      -> Bundled libavcodec (low_delay, slice threads, 0 buffered frames)
      -> OpenCV SIMD YUV->BGR (~6 ms total PC decode latency, live-tail socket drain).
    """

    def __init__(
        self,
        config: ScrcpyCameraConfig,
        *,
        connect_timeout_s: float = 8.0,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.config = config
        self._abort_check = abort_check
        self._closed = False
        self._lock = threading.Lock()

        self.error_message: str = ""
        self.device_label: str = ""
        self.fallback_eligible: bool = False

        self._frame_w: int = 0
        self._frame_h: int = 0
        self._first_frame: Optional[np.ndarray] = None
        self._first_frame_consumed = False
        self._config_pkt: bytes = b""

        self._adb_exe: Optional[Path] = None
        self._tcp_port: Optional[int] = None
        self._proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._decoder: Optional[_LibAVDecoder] = None
        self._log_thread: Optional[threading.Thread] = None
        self._log_lines: list[str] = []

        self._opened = self._start(connect_timeout_s)
        if not self._opened:
            self.release()

    def _should_abort(self) -> bool:
        return self._closed or (self._abort_check is not None and bool(self._abort_check()))

    def _adb_base_cmd(self) -> list[str]:
        assert self._adb_exe is not None
        cmd = [str(self._adb_exe)]
        if self.config.serial:
            cmd.extend(["-s", self.config.serial])
        return cmd

    def _run_adb(self, args: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess:
        kwargs: dict = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        return subprocess.run(self._adb_base_cmd() + args, **kwargs)

    def _start(self, timeout_s: float) -> bool:
        scrcpy_exe = find_scrcpy_executable(self.config.scrcpy_path)
        if scrcpy_exe is None:
            self.error_message = "scrcpy executable not found"
            return False
        scrcpy_dir = scrcpy_exe.parent

        adb_exe = _find_adb_executable(scrcpy_dir)
        server_bin = _find_scrcpy_server(scrcpy_dir)
        version = _detect_scrcpy_version(scrcpy_exe)
        if adb_exe is None or server_bin is None or version is None:
            self.fallback_eligible = True
            self.error_message = "Direct scrcpy-server assets unavailable"
            return False
        self._adb_exe = adb_exe

        try:
            self._decoder = _LibAVDecoder(scrcpy_dir)
        except Exception as exc:
            self.fallback_eligible = True
            self.error_message = f"Direct libavcodec init unavailable: {exc}"
            return False

        # Push scrcpy-server to device
        try:
            push_res = self._run_adb(
                ["push", str(server_bin), "/data/local/tmp/scrcpy-server.jar"], timeout=6.0
            )
        except Exception as exc:
            self.error_message = f"ADB push failed: {exc}"
            return False
        if push_res.returncode != 0:
            err = (push_res.stderr or push_res.stdout or "No ADB device found").strip()
            self.error_message = err.splitlines()[-1] if err else "No ADB device found"
            return False

        # Reserve ephemeral local TCP port for ADB forward tunnel
        tmp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tmp_sock.bind(("127.0.0.1", 0))
        port = tmp_sock.getsockname()[1]
        tmp_sock.close()

        scid = f"{((os.getpid() << 8) ^ next(_PIPE_COUNTER)) & 0x7FFFFFFF:08x}"
        sock_name = f"scrcpy_{scid}"
        fwd_res = self._run_adb(["forward", f"tcp:{port}", f"localabstract:{sock_name}"])
        if fwd_res.returncode != 0:
            self.error_message = (fwd_res.stderr or "ADB forward failed").strip()
            return False
        self._tcp_port = port

        bitrate_bps = _parse_bitrate_bps(self.config.video_bit_rate, default_bps=10_000_000)
        hs_opt = " camera_high_speed=true" if self.config.is_high_speed else ""
        server_args = (
            f"CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / com.genymobile.scrcpy.Server "
            f"{version} scid={scid} log_level=info video_source=camera "
            f"camera_id={self.config.camera_id} camera_size={self.config.camera_size} "
            f"camera_fps={int(self.config.camera_fps)} camera_zoom={self.config.camera_zoom:g}{hs_opt} "
            f"video_bit_rate={bitrate_bps} video_codec_options={LOW_LATENCY_CODEC_OPTIONS} "
            f"audio=false control=false tunnel_forward=true send_device_meta=true "
            f"send_frame_meta=true send_dummy_byte=true cleanup=true"
        )
        popen_kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "cwd": str(scrcpy_dir),
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self._proc = subprocess.Popen(self._adb_base_cmd() + ["shell", server_args], **popen_kwargs)
        except OSError as exc:
            self.error_message = f"Failed to launch adb shell scrcpy-server: {exc}"
            return False

        self._log_thread = threading.Thread(
            target=self._read_logs, name="ScrcpyDirectLogs", daemon=True
        )
        self._log_thread.start()

        # Connect TCP socket to forwarded scrcpy-server socket (retry until server binds)
        deadline = time.perf_counter() + timeout_s
        connected_sock: Optional[socket.socket] = None
        while time.perf_counter() < deadline:
            if self._should_abort():
                self.error_message = "Cancelled"
                return False
            if self._proc.poll() is not None:
                self.error_message = self._extract_log_error() or "scrcpy-server exited"
                return False
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 131072)
                s.settimeout(0.4)
                s.connect(("127.0.0.1", port))
                # scrcpy-server writes 1 dummy byte once accepted; EOF means server wasn't listening yet
                dummy = self._recv_exact(s, 1)
                if dummy:
                    connected_sock = s
                    break
            except Exception:
                pass
            try:
                s.close()
            except OSError:
                pass
            time.sleep(0.025)

        if connected_sock is None:
            self.error_message = self._extract_log_error() or "Timed out connecting to scrcpy-server"
            return False

        connected_sock.settimeout(2.5)
        self._sock = connected_sock

        try:
            dev_raw = self._recv_exact(connected_sock, 64)
            self.device_label = (
                self.device_label
                or dev_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            )
            # Video codec metadata header:
            # scrcpy 5.x: codec_id(4B) + flags(4B, bit 31 set) + width(4B) + height(4B) = 16B
            # scrcpy 2.x/3.x: codec_id(4B) + width(4B) + height(4B) = 12B
            hdr12 = self._recv_exact(connected_sock, 12)
            codec_id, word1, word2 = struct.unpack(">4sII", hdr12)
            if codec_id != b"h264":
                self.fallback_eligible = True
                self.error_message = f"Unsupported direct codec {codec_id!r}"
                return False
            if word1 & 0x80000000:
                (h_hdr,) = struct.unpack(">I", self._recv_exact(connected_sock, 4))
                w_hdr = word2
            else:
                w_hdr, h_hdr = word1, word2
        except Exception as exc:
            self.error_message = self._extract_log_error() or f"Stream handshake failed: {exc}"
            return False

        # Decode the very first live frame to verify ABI & geometry cleanly
        for _ in range(12):
            if self._should_abort():
                self.error_message = "Cancelled"
                return False
            ok, frame = self._read_next_frame(drain_backlog=False)
            if ok and frame is not None:
                fh, fw = frame.shape[:2]
                if (w_hdr > 0 and fw != w_hdr) or (h_hdr > 0 and fh != h_hdr):
                    self.fallback_eligible = True
                    self.error_message = f"Decoded size {fw}x{fh} != header {w_hdr}x{h_hdr}"
                    return False
                self._frame_w, self._frame_h = fw, fh
                self._first_frame = frame
                self._first_frame_consumed = False
                return True
            if self._proc.poll() is not None:
                break

        self.error_message = self._extract_log_error() or "No video frames received from scrcpy-server"
        return False

    def _read_logs(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self._log_lines.append(line)
                    if len(self._log_lines) > 60:
                        self._log_lines.pop(0)
                    if "Device:" in line:
                        self.device_label = line.split("Device:", 1)[1].strip()
        except Exception:
            pass

    def _extract_log_error(self) -> str:
        time.sleep(0.04)
        with self._lock:
            lines = list(self._log_lines)
        for line in reversed(lines):
            if "ERROR:" in line:
                return line.split("ERROR:", 1)[1].strip()
        for line in reversed(lines):
            if "WARN:" in line:
                return line.split("WARN:", 1)[1].strip()
        return lines[-1] if lines else ""

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            chunk = sock.recv_into(mv[got:])
            if chunk == 0:
                raise EOFError("scrcpy socket closed")
            got += chunk
        return bytes(buf)

    @staticmethod
    def _is_config_packet(pts_flags: int, payload: bytes) -> bool:
        has_flag = bool(pts_flags & ((1 << 63) | (1 << 62)))
        if not has_flag or len(payload) >= 1024:
            return False
        return (
            payload.startswith(b"\x00\x00\x00\x01\x67")
            or payload.startswith(b"\x00\x00\x00\x01\x27")
            or payload.startswith(b"\x00\x00\x01\x67")
            or payload.startswith(b"\x00\x00\x00\x01\x68")
        )

    def _has_queued_socket_data(self) -> bool:
        sock = self._sock
        if sock is None:
            return False
        try:
            r, _, _ = select.select([sock], [], [], 0.0)
            return bool(r)
        except Exception:
            return False

    def _read_next_frame(self, *, drain_backlog: bool = True) -> tuple[bool, Optional[np.ndarray]]:
        sock = self._sock
        dec = self._decoder
        if sock is None or dec is None or self._closed:
            return False, None

        try:
            # Read packets until we decode the newest frame at the live tail of the TCP socket.
            skipped = 0
            while not self._closed:
                hdr = self._recv_exact(sock, 12)
                pts_flags, pkt_size = struct.unpack(">QI", hdr)
                if pkt_size == 0 or pkt_size > 16 * 1024 * 1024:
                    return False, None
                payload = self._recv_exact(sock, pkt_size)

                if self._is_config_packet(pts_flags, payload):
                    self._config_pkt = payload
                    continue

                if self._config_pkt:
                    data = self._config_pkt + payload
                    self._config_pkt = b""
                else:
                    data = payload

                # If another packet is already queued in the socket, decode H.264 reference state
                # without spending CPU on YUV->BGR for the stale intermediate frame.
                more_queued = drain_backlog and skipped < 8 and self._has_queued_socket_data()
                bgr = dec.decode_packet(data, convert_bgr=not more_queued)
                if more_queued:
                    skipped += 1
                    continue
                if bgr is not None:
                    self._frame_h, self._frame_w = bgr.shape[:2]
                    return True, bgr
        except (OSError, EOFError):
            return False, None
        return False, None

    def isOpened(self) -> bool:
        return self._opened and not self._closed and self._sock is not None

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        if not self._first_frame_consumed and self._first_frame is not None:
            self._first_frame_consumed = True
            frame = self._first_frame
            self._first_frame = None
            return True, frame
        return self._read_next_frame(drain_backlog=True)

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._frame_w)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._frame_h)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self.config.camera_fps)
        return 0.0

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._opened = False

        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.2)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.8)
                    except Exception:
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        if self._tcp_port is not None and self._adb_exe is not None:
            port = self._tcp_port
            self._tcp_port = None
            try:
                self._run_adb(["forward", "--remove", f"tcp:{port}"], timeout=2.0)
            except Exception:
                pass

        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None


class _PipeScrcpyCapture:
    """
    Fallback OpenCV-compatible VideoCapture backed by headless `scrcpy --video-source=camera`
    streaming MKV through a Named Pipe (Windows) or FIFO (POSIX) into OpenCV FFmpeg.
    """

    def __init__(
        self,
        config: ScrcpyCameraConfig,
        *,
        connect_timeout_s: float = 10.0,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.config = config
        self._abort_check = abort_check
        self._stop_event = threading.Event()
        self._closed = False
        self._lock = threading.Lock()

        self.error_message: str = ""
        self.device_label: str = ""
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._first_frame: Optional[np.ndarray] = None
        self._first_frame_consumed = False

        self._proc: Optional[subprocess.Popen] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._srv_sock: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None
        self._pipe_handle: Optional[int] = None
        self._event_handle: Optional[int] = None
        self._fifo_dir: Optional[Path] = None
        self._bridge_thread: Optional[threading.Thread] = None
        self._log_thread: Optional[threading.Thread] = None
        self._log_lines: list[str] = []

        self._opened = self._start(connect_timeout_s)
        if not self._opened:
            self.release()

    def _should_abort(self) -> bool:
        return self._stop_event.is_set() or (
            self._abort_check is not None and bool(self._abort_check())
        )

    def _start(self, timeout_s: float) -> bool:
        scrcpy_exe = find_scrcpy_executable(self.config.scrcpy_path)
        if scrcpy_exe is None:
            self.error_message = "scrcpy executable not found"
            return False

        # Local TCP server for OpenCV FFmpeg reader
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        tcp_port = srv.getsockname()[1]
        srv.listen(1)
        self._srv_sock = srv

        if sys.platform == "win32":
            pipe_name = rf"\\.\pipe\womby_scrcpy_{os.getpid()}_{next(_PIPE_COUNTER)}"
            h_pipe = _kernel32.CreateNamedPipeW(
                pipe_name,
                _PIPE_ACCESS_INBOUND | _FILE_FLAG_OVERLAPPED,
                _PIPE_TYPE_BYTE | _PIPE_WAIT,
                1,
                0,
                32768,
                0,
                None,
            )
            if not h_pipe or h_pipe == _INVALID_HANDLE_VALUE:
                self.error_message = f"CreateNamedPipe failed ({ctypes.get_last_error()})"
                return False
            h_evt = _kernel32.CreateEventW(None, True, False, None)
            if not h_evt:
                _kernel32.CloseHandle(h_pipe)
                self.error_message = f"CreateEvent failed ({ctypes.get_last_error()})"
                return False
            self._pipe_handle = int(h_pipe)
            self._event_handle = int(h_evt)
            record_target = pipe_name
        else:
            fifo_dir = Path(tempfile.mkdtemp(prefix="womby_scrcpy_"))
            fifo_path = fifo_dir / "stream.mkv"
            os.mkfifo(fifo_path)
            self._fifo_dir = fifo_dir
            record_target = str(fifo_path)

        cmd = self.config.build_command(str(scrcpy_exe), record_target)
        popen_kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "cwd": str(scrcpy_exe.parent),
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            self.error_message = f"Failed to launch scrcpy: {exc}"
            return False

        self._log_thread = threading.Thread(
            target=self._read_logs, name="ScrcpyLogs", daemon=True
        )
        self._log_thread.start()

        # Wait until scrcpy writes the first MKV header chunk before opening cv2.VideoCapture,
        # so startup errors (e.g. unplugged phone or invalid camera size) fail fast (<1.5s).
        stream_ready = threading.Event()
        stream_failed = threading.Event()
        self._bridge_thread = threading.Thread(
            target=self._bridge_loop,
            args=(record_target, stream_ready, stream_failed, timeout_s),
            name="ScrcpyPipeBridge",
            daemon=True,
        )
        self._bridge_thread.start()

        deadline = time.perf_counter() + timeout_s
        while not stream_ready.is_set() and not stream_failed.is_set():
            if self._should_abort():
                self.error_message = "Cancelled"
                return False
            if time.perf_counter() > deadline:
                self.error_message = "Timed out waiting for scrcpy camera stream"
                return False
            time.sleep(0.03)

        if stream_failed.is_set() or not stream_ready.is_set():
            if not self.error_message:
                self.error_message = self._extract_log_error() or "scrcpy exited before streaming"
            return False

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "fflags;nobuffer|flags;low_delay|threads;1|thread_type;slice|"
            "probesize;8192|analyzeduration;0|max_delay;0|rw_timeout;4000000"
        )
        cap = cv2.VideoCapture(f"tcp://127.0.0.1:{tcp_port}", cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            self.error_message = self._extract_log_error() or "OpenCV failed to open scrcpy stream"
            return False

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            cap.release()
            self.error_message = self._extract_log_error() or "No video frames received from scrcpy"
            return False

        self._cap = cap
        self._frame_h, self._frame_w = frame.shape[:2]
        self._first_frame = frame
        self._first_frame_consumed = False
        return True

    def _read_logs(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self._log_lines.append(line)
                    if len(self._log_lines) > 60:
                        self._log_lines.pop(0)
                    if "[server] INFO: Device:" in line:
                        self.device_label = line.split("Device:", 1)[1].strip()
        except Exception:
            pass

    def _extract_log_error(self) -> str:
        # Give log reader a brief moment to flush final stderr/stdout lines
        time.sleep(0.05)
        with self._lock:
            lines = list(self._log_lines)
        for line in reversed(lines):
            if "ERROR:" in line:
                return line.split("ERROR:", 1)[1].strip()
        for line in reversed(lines):
            if "WARN:" in line:
                return line.split("WARN:", 1)[1].strip()
        return lines[-1] if lines else ""

    def _bridge_loop(
        self,
        record_target: str,
        stream_ready: threading.Event,
        stream_failed: threading.Event,
        timeout_s: float,
    ) -> None:
        if sys.platform == "win32":
            self._bridge_loop_windows(stream_ready, stream_failed, timeout_s)
        else:
            self._bridge_loop_posix(record_target, stream_ready, stream_failed, timeout_s)

    def _bridge_loop_windows(
        self,
        stream_ready: threading.Event,
        stream_failed: threading.Event,
        timeout_s: float,
    ) -> None:
        h_pipe = self._pipe_handle
        h_evt = self._event_handle
        srv = self._srv_sock
        if not h_pipe or not h_evt or srv is None:
            stream_failed.set()
            return

        ov = _OVERLAPPED()
        ov.hEvent = h_evt
        deadline = time.perf_counter() + timeout_s

        # 1. Wait for scrcpy to open the Named Pipe
        _kernel32.ResetEvent(h_evt)
        ok = _kernel32.ConnectNamedPipe(h_pipe, ctypes.byref(ov))
        if not ok:
            err = ctypes.get_last_error()
            if err == _ERROR_PIPE_CONNECTED:
                pass
            elif err == _ERROR_IO_PENDING:
                while True:
                    if self._should_abort():
                        _kernel32.CancelIoEx(h_pipe, None)
                        stream_failed.set()
                        return
                    if self._proc is not None and self._proc.poll() is not None:
                        _kernel32.CancelIoEx(h_pipe, None)
                        stream_failed.set()
                        return
                    if time.perf_counter() > deadline:
                        _kernel32.CancelIoEx(h_pipe, None)
                        stream_failed.set()
                        return
                    wait = _kernel32.WaitForSingleObject(h_evt, 80)
                    if wait == _WAIT_OBJECT_0:
                        dummy = wintypes.DWORD(0)
                        if not _kernel32.GetOverlappedResult(
                            h_pipe, ctypes.byref(ov), ctypes.byref(dummy), False
                        ):
                            stream_failed.set()
                            return
                        break
                    if wait != _WAIT_TIMEOUT:
                        stream_failed.set()
                        return
            else:
                stream_failed.set()
                return

        def read_chunk(buf_arr: ctypes.Array, buf_size: int) -> Optional[bytes]:
            _kernel32.ResetEvent(h_evt)
            nread = wintypes.DWORD(0)
            res = _kernel32.ReadFile(
                h_pipe, buf_arr, buf_size, ctypes.byref(nread), ctypes.byref(ov)
            )
            if res:
                return bytes(buf_arr[: nread.value]) if nread.value > 0 else b""
            err = ctypes.get_last_error()
            if err != _ERROR_IO_PENDING:
                return None
            while True:
                if self._should_abort():
                    _kernel32.CancelIoEx(h_pipe, None)
                    return None
                wait = _kernel32.WaitForSingleObject(h_evt, 100)
                if wait == _WAIT_OBJECT_0:
                    if not _kernel32.GetOverlappedResult(
                        h_pipe, ctypes.byref(ov), ctypes.byref(nread), False
                    ):
                        return None
                    return bytes(buf_arr[: nread.value]) if nread.value > 0 else b""
                if wait == _WAIT_TIMEOUT:
                    if self._proc is not None and self._proc.poll() is not None:
                        _kernel32.CancelIoEx(h_pipe, None)
                        return None
                    continue
                return None

        buf = (ctypes.c_char * 65536)()

        # 2. Read the first non-empty MKV header chunk to confirm camera stream actually started
        first_chunk = read_chunk(buf, 65536)
        if not first_chunk:
            stream_failed.set()
            return

        stream_ready.set()

        # 3. Accept OpenCV TCP client and stream MKV packets with TCP_NODELAY
        conn: Optional[socket.socket] = None
        try:
            srv.settimeout(8.0)
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._client_sock = conn
            conn.sendall(first_chunk)
            while not self._should_abort():
                chunk = read_chunk(buf, 65536)
                if not chunk:
                    break
                conn.sendall(chunk)
        except OSError:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
                self._client_sock = None

    def _bridge_loop_posix(
        self,
        fifo_path: str,
        stream_ready: threading.Event,
        stream_failed: threading.Event,
        timeout_s: float,
    ) -> None:
        srv = self._srv_sock
        if srv is None:
            stream_failed.set()
            return

        fd: Optional[int] = None
        conn: Optional[socket.socket] = None
        deadline = time.perf_counter() + timeout_s
        try:
            # Open FIFO non-blocking until writer (scrcpy) opens it and writes first bytes
            fd = os.open(fifo_path, os.O_RDONLY | os.O_NONBLOCK)
            first_chunk = b""
            while not first_chunk:
                if self._should_abort() or time.perf_counter() > deadline:
                    stream_failed.set()
                    return
                if self._proc is not None and self._proc.poll() is not None:
                    stream_failed.set()
                    return
                try:
                    data = os.read(fd, 65536)
                    if data:
                        first_chunk = data
                        break
                except BlockingIOError:
                    pass
                time.sleep(0.01)

            stream_ready.set()
            srv.settimeout(8.0)
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._client_sock = conn
            conn.sendall(first_chunk)

            while not self._should_abort():
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    if self._proc is not None and self._proc.poll() is not None:
                        break
                    time.sleep(0.002)
                    continue
                if not data:
                    if self._proc is not None and self._proc.poll() is not None:
                        break
                    time.sleep(0.002)
                    continue
                conn.sendall(data)
        except OSError:
            if not stream_ready.is_set():
                stream_failed.set()
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
                self._client_sock = None
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # cv2.VideoCapture-compatible interface
    # ------------------------------------------------------------------
    def isOpened(self) -> bool:
        return self._opened and not self._closed and self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        if not self._first_frame_consumed and self._first_frame is not None:
            self._first_frame_consumed = True
            frame = self._first_frame
            self._first_frame = None
            return True, frame
        assert self._cap is not None
        ret, frame = self._cap.read()
        if ret and frame is not None and frame.size > 0:
            self._frame_h, self._frame_w = frame.shape[:2]
            return True, frame
        return False, None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._frame_w)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._frame_h)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self.config.camera_fps)
        if self._cap is not None:
            return float(self._cap.get(prop_id))
        return 0.0

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._opened = False
        self._stop_event.set()

        if sys.platform == "win32" and self._pipe_handle:
            try:
                _kernel32.CancelIoEx(self._pipe_handle, None)
            except Exception:
                pass

        for sock_attr in ("_client_sock", "_srv_sock"):
            sock = getattr(self, sock_attr)
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
                setattr(self, sock_attr, None)

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        if self._bridge_thread is not None and self._bridge_thread.is_alive():
            self._bridge_thread.join(timeout=1.0)
        self._bridge_thread = None

        if sys.platform == "win32":
            if self._pipe_handle:
                try:
                    _kernel32.CloseHandle(self._pipe_handle)
                except Exception:
                    pass
                self._pipe_handle = None
            if self._event_handle:
                try:
                    _kernel32.CloseHandle(self._event_handle)
                except Exception:
                    pass
                self._event_handle = None

        if self._fifo_dir is not None:
            shutil.rmtree(self._fifo_dir, ignore_errors=True)
            self._fifo_dir = None


class ScrcpyCapture:
    """
    OpenCV-compatible VideoCapture for Android cameras via scrcpy.

    Uses direct raw H.264 `scrcpy-server` + bundled `libavcodec` zero-queue decoding
    for minimum possible glass-to-frame latency, falling back to the MKV Named Pipe
    bridge automatically if direct libavcodec assets are unavailable.
    """

    def __init__(
        self,
        config: ScrcpyCameraConfig,
        *,
        connect_timeout_s: float = 10.0,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.config = config
        self._impl: _DirectScrcpyCapture | _PipeScrcpyCapture

        direct = _DirectScrcpyCapture(
            config,
            connect_timeout_s=min(connect_timeout_s, 8.0),
            abort_check=abort_check,
        )
        if direct.isOpened() or not direct.fallback_eligible:
            self._impl = direct
        else:
            direct.release()
            self._impl = _PipeScrcpyCapture(
                config,
                connect_timeout_s=connect_timeout_s,
                abort_check=abort_check,
            )

    @property
    def error_message(self) -> str:
        return self._impl.error_message

    @property
    def device_label(self) -> str:
        return self._impl.device_label

    @property
    def mode_name(self) -> str:
        return "direct" if isinstance(self._impl, _DirectScrcpyCapture) else "pipe"

    def isOpened(self) -> bool:
        return self._impl.isOpened()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        return self._impl.read()

    def get(self, prop_id: int) -> float:
        return self._impl.get(prop_id)

    def release(self) -> None:
        self._impl.release()
