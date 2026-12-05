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
import shutil
import socket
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
DEFAULT_SCRCPY_CAMERA_SIZE = "1600x1200"
DEFAULT_SCRCPY_CAMERA_FPS = 60
DEFAULT_SCRCPY_CAMERA_ZOOM = 0.5
DEFAULT_SCRCPY_BITRATE = "16M"

PIXEL_COMMON_CAMERA_SIZES: tuple[str, ...] = (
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
                "--no-window",
                "--no-audio",
                f"--record={record_target}",
                "--record-format=mkv",
            ]
        )
        return cmd

    @property
    def summary(self) -> str:
        return (
            f"cam {self.camera_id} ({self.camera_size}@{self.camera_fps}fps, "
            f"{self.camera_zoom:g}x)"
        )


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


class ScrcpyCapture:
    """
    OpenCV-compatible VideoCapture backed by a headless `scrcpy --video-source=camera`
    subprocess streaming MKV through a Named Pipe (Windows) or FIFO (POSIX) into a
    low-latency localhost TCP socket consumed by `cv2.VideoCapture(..., CAP_FFMPEG)`.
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
                262144,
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
            "fflags;nobuffer|flags;low_delay|probesize;32768|analyzeduration;0|rw_timeout;4000000"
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
