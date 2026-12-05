"""
main.py - Responsive Tkinter UI for Windows iGPU (OpenVINO) robot pose + ArUco tracking.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Optional, TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageTk

from harness.perspective import (
    ArenaPerspective,
    CORNER_LABELS,
    DEFAULT_ARENA_SPAN_M,
    DEFAULT_PERSPECTIVE_PATH,
)
from harness.trainer_output import (
    DEFAULT_BAUD,
    SerialPortInfo,
    TrainerOutput,
    list_trainer_ports,
)
from scrcpy_stream import (
    PIXEL_COMMON_CAMERA_SIZES,
    ScrcpyCameraConfig,
    find_scrcpy_executable,
    format_resolution,
    list_scrcpy_camera_sizes,
    parse_resolution,
    parse_resolution_fps,
)
from vision import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CameraInfo,
    CameraStream,
    FrameResult,
    OpenVINOPoseModel,
    VisionPipeline,
    list_camera_modes,
    list_camera_resolutions,
    list_cameras,
)

if TYPE_CHECKING:
    from harness.harness import ActorHarness

# Enable crisp DPI scaling on Windows BEFORE creating the Tk root window
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# Platform-appropriate fonts
FONT_UI = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
FONT_MONO = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"

# Dark slate palette for clear contrast in both windowed and fullscreen modes
BG_ROOT = "#0f172a"
BG_BAR = "#1e293b"
BG_PANEL = "#111827"
BG_CARD = "#1e293b"
FG_PRIMARY = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_GPU = "#22c55e"
ACCENT_WARN = "#f59e0b"
BORDER_COLOR = "#334155"


class _Win32VideoBlitter:
    """
    Zero-copy Win32 GDI 24-bit BGR blitter (`SetDIBitsToDevice`) straight onto a
    Tkinter widget's HWND. Eliminates BGR->RGB conversion, PIL Image allocation,
    and Tk PhotoImage.paste() Tcl marshalling (~6x faster GUI video rendering).
    """

    def __init__(self, bg_colorref: int = 0x00160D09) -> None:
        self.available = False
        self._last_layout: Optional[tuple[int, int, int, int, int, int, int]] = None
        self._resize_buf: Optional[np.ndarray] = None
        self._brush = None
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            class _BITMAPINFOHEADER(ctypes.Structure):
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

            class _RECT(ctypes.Structure):
                _fields_ = [
                    ("left", wintypes.LONG),
                    ("top", wintypes.LONG),
                    ("right", wintypes.LONG),
                    ("bottom", wintypes.LONG),
                ]

            self._RECT = _RECT
            self._bmi = _BITMAPINFOHEADER()
            self._bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            self._bmi.biPlanes = 1
            self._bmi.biBitCount = 24
            self._bmi.biCompression = 0  # BI_RGB (native 24-bit BGR)

            self._user32 = ctypes.windll.user32
            self._gdi32 = ctypes.windll.gdi32
            self._user32.GetDC.argtypes = [wintypes.HWND]
            self._user32.GetDC.restype = wintypes.HDC
            self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
            self._user32.ReleaseDC.restype = ctypes.c_int
            self._user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(_RECT), wintypes.HBRUSH]
            self._user32.FillRect.restype = ctypes.c_int
            self._gdi32.CreateSolidBrush.argtypes = [wintypes.DWORD]
            self._gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
            self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
            self._gdi32.DeleteObject.restype = wintypes.BOOL
            self._gdi32.SetDIBitsToDevice.argtypes = [
                wintypes.HDC,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.UINT,
                ctypes.c_void_p,
                ctypes.POINTER(_BITMAPINFOHEADER),
                wintypes.UINT,
            ]
            self._gdi32.SetDIBitsToDevice.restype = ctypes.c_int
            self._brush = self._gdi32.CreateSolidBrush(bg_colorref)
            self.available = bool(self._brush)
        except Exception:
            self.available = False

    def invalidate(self) -> None:
        self._last_layout = None

    def blit_bgr(
        self,
        hwnd: int,
        frame_bgr: np.ndarray,
        label_w: int,
        label_h: int,
        ox: int,
        oy: int,
        disp_w: int,
        disp_h: int,
    ) -> bool:
        if not self.available or not hwnd or disp_w < 4 or disp_h < 2:
            return False

        # Resize into a reusable contiguous 4-byte-row-aligned BGR buffer
        src_h, src_w = frame_bgr.shape[:2]
        if src_w == disp_w and src_h == disp_h and frame_bgr.flags["C_CONTIGUOUS"]:
            bgr = frame_bgr
        else:
            if self._resize_buf is None or self._resize_buf.shape != (disp_h, disp_w, 3):
                self._resize_buf = np.empty((disp_h, disp_w, 3), dtype=np.uint8)
            if src_w == disp_w and src_h == disp_h:
                np.copyto(self._resize_buf, frame_bgr)
            else:
                cv2.resize(
                    frame_bgr,
                    (disp_w, disp_h),
                    dst=self._resize_buf,
                    interpolation=cv2.INTER_LINEAR,
                )
            bgr = self._resize_buf

        hdc = self._user32.GetDC(hwnd)
        if not hdc:
            return False
        try:
            layout = (hwnd, label_w, label_h, ox, oy, disp_w, disp_h)
            if layout != self._last_layout:
                # Paint dark letterbox borders around the video area when geometry changes
                if oy > 0:
                    self._user32.FillRect(hdc, ctypes.byref(self._RECT(0, 0, label_w, oy)), self._brush)
                if oy + disp_h < label_h:
                    self._user32.FillRect(
                        hdc, ctypes.byref(self._RECT(0, oy + disp_h, label_w, label_h)), self._brush
                    )
                if ox > 0:
                    self._user32.FillRect(
                        hdc, ctypes.byref(self._RECT(0, oy, ox, oy + disp_h)), self._brush
                    )
                if ox + disp_w < label_w:
                    self._user32.FillRect(
                        hdc,
                        ctypes.byref(self._RECT(ox + disp_w, oy, label_w, oy + disp_h)),
                        self._brush,
                    )
                self._last_layout = layout

            self._bmi.biWidth = disp_w
            self._bmi.biHeight = -disp_h  # negative height = top-down DIB matching OpenCV memory order
            lines = self._gdi32.SetDIBitsToDevice(
                hdc,
                ox,
                oy,
                disp_w,
                disp_h,
                0,
                0,
                0,
                disp_h,
                bgr.ctypes.data,
                ctypes.byref(self._bmi),
                0,  # DIB_RGB_COLORS
            )
            return lines > 0
        finally:
            self._user32.ReleaseDC(hwnd, hdc)

    def close(self) -> None:
        if self._brush:
            try:
                self._gdi32.DeleteObject(self._brush)
            except Exception:
                pass
            self._brush = None
        self._resize_buf = None
        self.available = False


class App:
    def __init__(
        self,
        window: tk.Tk,
        window_title: str,
        initial_trainer_port: Optional[str] = None,
        trainer_baud: int = DEFAULT_BAUD,
        perspective_path: Path = DEFAULT_PERSPECTIVE_PATH,
        scrcpy_path: Optional[str] = None,
        start_with_scrcpy: bool = False,
    ) -> None:
        self.window = window
        self.window.title(window_title)
        self.window.configure(bg=BG_ROOT)

        self.is_fullscreen = False
        self._closing = False
        self._last_rendered_frame_id = -1
        self._last_result: Optional[FrameResult] = None
        self.actor_harness: Optional[ActorHarness] = None
        self.action_output: Optional[list[float]] = None
        self.trainer_output = TrainerOutput()
        self.trainer_baud = trainer_baud
        self._trainer_connecting = False
        self.serial_ports: list[SerialPortInfo] = []
        self._video_photo: Optional[ImageTk.PhotoImage] = None
        self._video_photo_size: tuple[int, int] = (0, 0)
        self._video_disp_rect: Optional[tuple[float, float, int, int, int, int]] = None
        self._gdi_blitter = _Win32VideoBlitter()
        self._video_text_cleared = False
        self._modal_dialogs_open = 0
        self._map_static_key: Optional[tuple] = None
        self._var_cache: dict[int, str] = {}
        self._last_viewport_size: tuple[int, int] = (0, 0)
        self._last_canvas_size: tuple[int, int] = (0, 0)

        # Request 1 ms Windows system timer resolution so UI ticks & waits don't quantize to 15.6 ms
        self._win_timer_1ms = False
        if sys.platform == "win32":
            try:
                if ctypes.windll.winmm.timeBeginPeriod(1) == 0:
                    self._win_timer_1ms = True
            except Exception:
                pass

        # scrcpy Android camera stream config (Pixel 10 Pro defaults)
        detected_scrcpy = find_scrcpy_executable(scrcpy_path)
        self.scrcpy_config = ScrcpyCameraConfig(
            scrcpy_path=str(detected_scrcpy) if detected_scrcpy is not None else scrcpy_path
        )
        self._use_scrcpy = bool(start_with_scrcpy)

        # Arena perspective calibration state
        self.perspective_path = Path(perspective_path)
        self.perspective: Optional[ArenaPerspective] = None
        try:
            self.perspective = ArenaPerspective.load(self.perspective_path)
        except Exception:
            self.perspective = None
        self._picking_corners = False
        self._pending_corners: list[tuple[float, float]] = []
        self._pick_cursor_frame: Optional[tuple[float, float]] = None
        self._dragging_corner_idx: Optional[int] = None
        self._hovered_corner_idx: Optional[int] = None
        self._perspective_error: Optional[str] = None

        self.cameras: list[CameraInfo] = []
        self.selected_camera_index: Optional[int] = None
        self.selected_usb_resolution: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)
        self._usb_modes_cache: dict[int, list[tuple[int, int, float]]] = {}
        self._scrcpy_resolutions_cache: dict[tuple[Optional[str], str], list[tuple[int, int]]] = {}
        self._scrcpy_size_query_inflight: set[tuple[Optional[str], str]] = set()
        self._active_resolutions: list[tuple[int, int]] = []

        self.camera_stream: Optional[CameraStream] = None
        self.model: Optional[OpenVINOPoseModel] = None
        self.pipeline: Optional[VisionPipeline] = None
        self._init_error: Optional[str] = None

        self._configure_window_geometry()
        self._configure_styles()
        self._build_ui()
        self._bind_events()
        self._sync_perspective_ui()
        self._sync_scrcpy_ui()

        # Populate camera, resolution & serial port lists quickly
        self.refresh_cameras(select_default=True)
        if self._use_scrcpy:
            self._refresh_resolution_options()
        self.refresh_serial_ports(select_port=initial_trainer_port)
        if initial_trainer_port:
            self._start_trainer_connect(initial_trainer_port)

        # Start iGPU model compilation & camera pipeline in background so UI opens instantly
        threading.Thread(target=self._init_backend, name="BackendInit", daemon=True).start()

        # UI refresh loop (2 ms poll with 1 ms Windows timer; skips work in <0.01 ms when idle)
        self.window.after(4, self._ui_tick)

    # ------------------------------------------------------------------
    # Window & Styling
    # ------------------------------------------------------------------
    def _configure_window_geometry(self) -> None:
        sw = self.window.winfo_screenwidth()
        sh = self.window.winfo_screenheight()
        init_w = max(960, min(int(sw * 0.85), 1600))
        init_h = max(580, min(int(sh * 0.85), 960))
        pos_x = max(0, (sw - init_w) // 2)
        pos_y = max(0, (sh - init_h) // 2)
        self.window.geometry(f"{init_w}x{init_h}+{pos_x}+{pos_y}")
        self.window.minsize(820, 500)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.window)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Bar.TFrame", background=BG_BAR)
        style.configure(
            "Bar.TLabel",
            background=BG_BAR,
            foreground=FG_PRIMARY,
            font=(FONT_UI, 10),
        )
        style.configure(
            "Muted.TLabel",
            background=BG_BAR,
            foreground=FG_MUTED,
            font=(FONT_UI, 9),
        )
        style.configure(
            "GPU.TLabel",
            background="#14532d",
            foreground="#bbf7d0",
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "TrainerOff.TLabel",
            background="#334155",
            foreground=FG_MUTED,
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "TrainerSafe.TLabel",
            background="#78350f",
            foreground="#fde68a",
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "TrainerArmed.TLabel",
            background="#7f1d1d",
            foreground="#fecaca",
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "ArenaOff.TLabel",
            background="#334155",
            foreground=FG_MUTED,
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "ArenaPick.TLabel",
            background="#78350f",
            foreground="#fde68a",
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "ArenaOn.TLabel",
            background="#164e63",
            foreground="#a5f3fc",
            font=(FONT_UI, 9, "bold"),
            padding=(8, 3),
        )
        style.configure(
            "Action.TButton",
            background="#334155",
            foreground=FG_PRIMARY,
            borderwidth=0,
            padding=(10, 4),
            font=(FONT_UI, 9),
        )
        style.map(
            "Action.TButton",
            background=[("disabled", "#1e293b"), ("active", "#475569"), ("pressed", "#1e293b")],
            foreground=[("disabled", "#475569"), ("active", "#ffffff")],
        )
        style.configure(
            "PickActive.TButton",
            background="#d97706",
            foreground="#ffffff",
            borderwidth=0,
            padding=(10, 4),
            font=(FONT_UI, 9, "bold"),
        )
        style.map(
            "PickActive.TButton",
            background=[("active", "#f59e0b"), ("pressed", "#b45309")],
            foreground=[("active", "#ffffff")],
        )
        style.configure(
            "ScrcpyActive.TButton",
            background="#0284c7",
            foreground="#ffffff",
            borderwidth=0,
            padding=(10, 4),
            font=(FONT_UI, 9, "bold"),
        )
        style.map(
            "ScrcpyActive.TButton",
            background=[("active", "#0ea5e9"), ("pressed", "#0369a1")],
            foreground=[("active", "#ffffff")],
        )
        style.configure(
            "Dim.TEntry",
            fieldbackground="#0f172a",
            foreground=FG_PRIMARY,
            insertcolor=FG_PRIMARY,
            borderwidth=1,
            padding=(4, 2),
        )
        style.configure(
            "Arm.TButton",
            background="#b91c1c",
            foreground="#ffffff",
            borderwidth=0,
            padding=(10, 4),
            font=(FONT_UI, 9, "bold"),
        )
        style.map(
            "Arm.TButton",
            background=[("active", "#dc2626"), ("pressed", "#991b1b")],
            foreground=[("active", "#ffffff")],
        )
        style.configure(
            "Cam.TCombobox",
            fieldbackground="#0f172a",
            background="#334155",
            foreground=FG_PRIMARY,
            arrowcolor=FG_PRIMARY,
            borderwidth=1,
            padding=4,
        )
        style.map(
            "Cam.TCombobox",
            fieldbackground=[("readonly", "#0f172a")],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", "#1d4ed8")],
            selectforeground=[("readonly", "#ffffff")],
        )

    # ------------------------------------------------------------------
    # Responsive Layout (guaranteed 100% visible windowed & fullscreen)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.window.grid_rowconfigure(0, weight=0)
        self.window.grid_rowconfigure(1, weight=1)
        self.window.grid_columnconfigure(0, weight=1)

        # ---- Row 0: Top Control Bar ----
        top_bar = ttk.Frame(self.window, style="Bar.TFrame", padding=(12, 8))
        top_bar.grid(row=0, column=0, sticky="ew")
        top_bar.grid_columnconfigure(4, weight=1)  # flexible spacer

        ttk.Label(top_bar, text="Camera:", style="Bar.TLabel").grid(
            row=0, column=0, padx=(0, 6), sticky="w"
        )

        self.camera_var = tk.StringVar(value="Scanning cameras...")
        self.camera_combo = ttk.Combobox(
            top_bar,
            textvariable=self.camera_var,
            state="readonly",
            width=26,
            style="Cam.TCombobox",
        )
        self.camera_combo.grid(row=0, column=1, padx=(0, 6), sticky="w")

        self.refresh_btn = ttk.Button(
            top_bar,
            text="Refresh",
            style="Action.TButton",
            command=lambda: self.refresh_cameras(select_default=False, force_res_query=True),
        )
        self.refresh_btn.grid(row=0, column=2, padx=(0, 8), sticky="w")

        cam_extra = ttk.Frame(top_bar, style="Bar.TFrame")
        cam_extra.grid(row=0, column=3, padx=(0, 12), sticky="w")

        ttk.Label(cam_extra, text="Res:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.res_var = tk.StringVar(value="--")
        self.res_combo = ttk.Combobox(
            cam_extra,
            textvariable=self.res_var,
            state="readonly",
            width=17,
            style="Cam.TCombobox",
        )
        self.res_combo.pack(side=tk.LEFT, padx=(0, 8))

        self.scrcpy_btn = ttk.Button(
            cam_extra,
            text="Pixel (scrcpy)",
            style="Action.TButton",
            command=self.toggle_scrcpy_camera,
        )
        self.scrcpy_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.scrcpy_cfg_btn = ttk.Button(
            cam_extra,
            text="Cfg",
            style="Action.TButton",
            command=self.open_scrcpy_config_dialog,
        )
        self.scrcpy_cfg_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.device_var = tk.StringVar(value="Loading iGPU...")
        self.device_badge = ttk.Label(cam_extra, textvariable=self.device_var, style="GPU.TLabel")
        self.device_badge.pack(side=tk.LEFT)

        self.metrics_var = tk.StringVar(value="FPS: -- | Infer: -- ms")
        self.metrics_label = ttk.Label(
            top_bar, textvariable=self.metrics_var, style="Bar.TLabel"
        )
        self.metrics_label.grid(row=0, column=5, padx=(0, 14), sticky="e")

        self.fullscreen_btn = ttk.Button(
            top_bar,
            text="Fullscreen (F11)",
            style="Action.TButton",
            command=self.toggle_fullscreen,
        )
        self.fullscreen_btn.grid(row=0, column=6, sticky="e")

        # ---- Row 1 inside Top Bar: EdgeTX Trainer Controls ----
        ttk.Label(top_bar, text="Trainer:", style="Bar.TLabel").grid(
            row=1, column=0, padx=(0, 6), pady=(6, 0), sticky="w"
        )

        self.port_var = tk.StringVar(value="No serial ports")
        self.port_combo = ttk.Combobox(
            top_bar,
            textvariable=self.port_var,
            state="readonly",
            width=30,
            style="Cam.TCombobox",
        )
        self.port_combo.grid(row=1, column=1, padx=(0, 6), pady=(6, 0), sticky="w")

        self.port_scan_btn = ttk.Button(
            top_bar,
            text="Scan",
            style="Action.TButton",
            command=self.refresh_serial_ports,
        )
        self.port_scan_btn.grid(row=1, column=2, padx=(0, 14), pady=(6, 0), sticky="w")

        trainer_btns = ttk.Frame(top_bar, style="Bar.TFrame")
        trainer_btns.grid(row=1, column=3, columnspan=2, pady=(6, 0), sticky="w")

        self.trainer_connect_btn = ttk.Button(
            trainer_btns,
            text="Connect",
            style="Action.TButton",
            command=self.toggle_trainer_connection,
        )
        self.trainer_connect_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.arm_btn = ttk.Button(
            trainer_btns,
            text="ARM Output",
            style="Action.TButton",
            state="disabled",
            command=self.toggle_arm,
        )
        self.arm_btn.pack(side=tk.LEFT)

        self.trainer_status_var = tk.StringVar(value="Disconnected")
        self.trainer_status_badge = ttk.Label(
            top_bar,
            textvariable=self.trainer_status_var,
            style="TrainerOff.TLabel",
        )
        self.trainer_status_badge.grid(row=1, column=5, columnspan=2, pady=(6, 0), sticky="e")

        # ---- Row 2 inside Top Bar: Arena Perspective Mapping Controls ----
        ttk.Label(top_bar, text="Arena:", style="Bar.TLabel").grid(
            row=2, column=0, padx=(0, 6), pady=(6, 0), sticky="w"
        )

        arena_ctrl = ttk.Frame(top_bar, style="Bar.TFrame")
        arena_ctrl.grid(row=2, column=1, columnspan=4, pady=(6, 0), sticky="w")

        self.pick_corners_btn = ttk.Button(
            arena_ctrl,
            text="Set 4 Corners",
            style="Action.TButton",
            command=self.toggle_corner_picking,
        )
        self.pick_corners_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.rotate_arena_btn = ttk.Button(
            arena_ctrl,
            text="Rotate 90°",
            style="Action.TButton",
            state="disabled",
            command=self.rotate_arena_corners,
        )
        self.rotate_arena_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.clear_arena_btn = ttk.Button(
            arena_ctrl,
            text="Clear",
            style="Action.TButton",
            state="disabled",
            command=self.clear_perspective,
        )
        self.clear_arena_btn.pack(side=tk.LEFT, padx=(0, 14))

        init_w = (
            self.perspective.arena_width_m if self.perspective is not None else DEFAULT_ARENA_SPAN_M
        )
        init_h = (
            self.perspective.arena_height_m
            if self.perspective is not None
            else DEFAULT_ARENA_SPAN_M
        )
        self.arena_w_var = tk.StringVar(value=f"{init_w:.4f}")
        self.arena_h_var = tk.StringVar(value=f"{init_h:.4f}")

        ttk.Label(arena_ctrl, text="W:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 3))
        self.arena_w_entry = ttk.Entry(
            arena_ctrl, textvariable=self.arena_w_var, width=7, style="Dim.TEntry"
        )
        self.arena_w_entry.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(arena_ctrl, text="H:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 3))
        self.arena_h_entry = ttk.Entry(
            arena_ctrl, textvariable=self.arena_h_var, width=7, style="Dim.TEntry"
        )
        self.arena_h_entry.pack(side=tk.LEFT, padx=(0, 4))

        ttk.Label(arena_ctrl, text="m", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))

        self.apply_dims_btn = ttk.Button(
            arena_ctrl,
            text="Apply Scale",
            style="Action.TButton",
            command=self.apply_arena_dimensions,
        )
        self.apply_dims_btn.pack(side=tk.LEFT)

        self.arena_status_var = tk.StringVar(value="Perspective: Off (Full Frame)")
        self.arena_status_badge = ttk.Label(
            top_bar,
            textvariable=self.arena_status_var,
            style="ArenaOff.TLabel",
        )
        self.arena_status_badge.grid(row=2, column=5, columnspan=2, pady=(6, 0), sticky="e")

        # ---- Row 1: Main Split Content (Video Left | Map + Telemetry Right) ----
        main_frame = tk.Frame(self.window, bg=BG_ROOT)
        main_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=3, minsize=460)
        main_frame.grid_columnconfigure(1, weight=1, minsize=320)

        # Left Pane: Video Container (propagate=False prevents image from ever overflowing UI)
        self.video_container = tk.Frame(
            main_frame,
            bg="#090d16",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.video_container.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.video_container.pack_propagate(False)
        self.video_container.grid_propagate(False)

        self.video_label = tk.Label(
            self.video_container,
            bg="#090d16",
            fg=FG_MUTED,
            text="Initializing OpenVINO iGPU model & camera...",
            font=(FONT_UI, 12),
        )
        self.video_label.pack(expand=True, fill=tk.BOTH)

        # Right Pane: Arena Map (top, expandable) + Telemetry Card (bottom, fixed)
        side_panel = tk.Frame(main_frame, bg=BG_ROOT)
        side_panel.grid(row=0, column=1, sticky="nsew")
        side_panel.grid_propagate(False)
        side_panel.grid_rowconfigure(0, weight=0)
        side_panel.grid_rowconfigure(1, weight=1)
        side_panel.grid_rowconfigure(2, weight=0)
        side_panel.grid_columnconfigure(0, weight=1)

        # Header & Legend
        map_header = tk.Frame(side_panel, bg=BG_CARD, padx=10, pady=6)
        map_header.grid(row=0, column=0, sticky="ew")
        self.map_title_var = tk.StringVar(value="Arena Map")
        tk.Label(
            map_header,
            textvariable=self.map_title_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=(FONT_UI, 10, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            map_header,
            text="● Us   ● Enemy   ● Raw",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=(FONT_UI, 9),
        ).pack(side=tk.RIGHT)

        # Arena Map Canvas container (propagate=False keeps map inside visible bounds)
        self.map_container = tk.Frame(
            side_panel,
            bg="#0b1120",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.map_container.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        self.map_container.pack_propagate(False)
        self.map_container.grid_propagate(False)

        self.canvas = tk.Canvas(
            self.map_container,
            bg="#0b1120",
            highlightthickness=0,
        )
        self.canvas.pack(expand=True, fill=tk.BOTH)

        # Bottom Telemetry Card
        card = tk.Frame(
            side_panel,
            bg=BG_CARD,
            padx=12,
            pady=10,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        card.grid(row=2, column=0, sticky="ew")
        card.grid_columnconfigure(1, weight=1)

        self.us_var = tk.StringVar(value="--")
        self.enemy_var = tk.StringVar(value="--")
        self.tags_var = tk.StringVar(value="None")
        self.action_var = tk.StringVar(value="--")
        self.cam_status_var = tk.StringVar(value="Starting...")

        rows = [
            ("Us (Pink):", self.us_var, "#f472b6"),
            ("Enemy (Blue):", self.enemy_var, "#60a5fa"),
            ("ArUco Tags:", self.tags_var, "#fbbf24"),
            ("Action:", self.action_var, "#34d399"),
            ("Camera:", self.cam_status_var, FG_MUTED),
        ]
        for r_idx, (title, var, color) in enumerate(rows):
            tk.Label(
                card,
                text=title,
                bg=BG_CARD,
                fg=color,
                font=(FONT_UI, 9, "bold"),
                anchor="w",
            ).grid(row=r_idx, column=0, sticky="w", padx=(0, 8), pady=2)
            tk.Label(
                card,
                textvariable=var,
                bg=BG_CARD,
                fg=FG_PRIMARY,
                font=(FONT_MONO, 9),
                anchor="w",
            ).grid(row=r_idx, column=1, sticky="ew", pady=2)

        tk.Label(
            card,
            text="F11 Fullscreen • Esc Cancel/Exit • Space Disarm • Drag arena corners to fine-tune",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=(FONT_UI, 8),
            anchor="w",
        ).grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(6, 0))

    def _bind_events(self) -> None:
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.window.bind("<F11>", self._on_toggle_fullscreen_key)
        self.window.bind("<Escape>", self._on_escape_key)
        self.window.bind("<space>", self._on_space_disarm_key)
        self.camera_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)
        self.res_combo.bind("<<ComboboxSelected>>", self._on_resolution_selected)
        self.video_container.bind("<Configure>", self._on_viewport_resize)
        self.canvas.bind("<Configure>", self._on_viewport_resize)
        self.arena_w_entry.bind("<Return>", lambda _e: self.apply_arena_dimensions())
        self.arena_h_entry.bind("<Return>", lambda _e: self.apply_arena_dimensions())

        # Interactive 4-corner arena perspective picking & live handle dragging
        self.video_label.bind("<ButtonPress-1>", self._on_video_press)
        self.video_label.bind("<B1-Motion>", self._on_video_drag)
        self.video_label.bind("<ButtonRelease-1>", self._on_video_release)
        self.video_label.bind("<Motion>", self._on_video_hover)
        self.video_label.bind("<Leave>", self._on_video_leave)
        self.video_label.bind("<ButtonPress-3>", self._on_video_right_click)
        self.video_label.bind("<Expose>", self._on_video_expose)

    # ------------------------------------------------------------------
    # Fullscreen, Camera & Trainer Selection
    # ------------------------------------------------------------------
    def _on_toggle_fullscreen_key(self, _event=None) -> None:
        self.toggle_fullscreen()

    def _on_escape_key(self, _event=None) -> None:
        if self._picking_corners:
            self._cancel_corner_picking()
            return
        if self.is_fullscreen:
            self.toggle_fullscreen(force=False)

    # ------------------------------------------------------------------
    # Arena Perspective Mapping UI & Mouse Interaction
    # ------------------------------------------------------------------
    def _parse_arena_dimensions(self) -> Optional[tuple[float, float]]:
        try:
            w_m = float(self.arena_w_var.get().strip())
            h_m = float(self.arena_h_var.get().strip())
            if not (math.isfinite(w_m) and math.isfinite(h_m) and w_m > 0.0 and h_m > 0.0):
                raise ValueError
            return w_m, h_m
        except ValueError:
            self._perspective_error = "Arena W & H must be positive numbers (m)"
            self._sync_perspective_ui()
            return None

    def _apply_perspective(
        self,
        perspective: Optional[ArenaPerspective],
        *,
        save: bool = True,
    ) -> None:
        self.perspective = perspective
        self._perspective_error = None
        if self.pipeline is not None:
            self.pipeline.set_perspective(perspective)
        elif self.actor_harness is not None:
            self.actor_harness.set_perspective(perspective, reset=True)

        if save:
            try:
                if perspective is not None:
                    perspective.save(self.perspective_path)
                elif self.perspective_path.exists():
                    self.perspective_path.unlink()
            except Exception as exc:
                self._perspective_error = f"Save failed: {exc}"

        self._sync_perspective_ui()
        self._last_rendered_frame_id = -1

    def _sync_perspective_ui(self) -> None:
        if self._picking_corners:
            idx = len(self._pending_corners)
            label = CORNER_LABELS[min(idx, 3)]
            self.pick_corners_btn.configure(text="Cancel Pick", style="PickActive.TButton")
            self.rotate_arena_btn.configure(state="disabled")
            self.clear_arena_btn.configure(state="normal" if self.perspective is not None else "disabled")
            if self._perspective_error:
                self.arena_status_var.set(self._perspective_error)
            else:
                self.arena_status_var.set(f"Click corner {idx + 1}/4: {label}")
            self.arena_status_badge.configure(style="ArenaPick.TLabel")
            self.video_label.configure(cursor="crosshair")
            return

        self.pick_corners_btn.configure(
            text="Redefine Corners" if self.perspective is not None else "Set 4 Corners",
            style="Action.TButton",
        )
        has_persp = self.perspective is not None
        self.rotate_arena_btn.configure(state="normal" if has_persp else "disabled")
        self.clear_arena_btn.configure(state="normal" if has_persp else "disabled")

        if self._perspective_error:
            self.arena_status_var.set(self._perspective_error)
            self.arena_status_badge.configure(style="ArenaPick.TLabel")
        elif self.perspective is not None:
            self.arena_status_var.set(
                f"Perspective: {self.perspective.arena_width_m:.2f}×{self.perspective.arena_height_m:.2f} m"
            )
            self.arena_status_badge.configure(style="ArenaOn.TLabel")
            self.map_title_var.set("Arena Map (2D Plane)")
        else:
            self.arena_status_var.set("Perspective: Off (Full Frame)")
            self.arena_status_badge.configure(style="ArenaOff.TLabel")
            self.map_title_var.set("Arena Map (Full Frame)")

        if self._dragging_corner_idx is not None or self._hovered_corner_idx is not None:
            self.video_label.configure(cursor="fleur")
        else:
            self.video_label.configure(cursor="")

    def toggle_corner_picking(self) -> None:
        if self._picking_corners:
            self._cancel_corner_picking()
            return
        self._picking_corners = True
        self._pending_corners = []
        self._pick_cursor_frame = None
        self._dragging_corner_idx = None
        self._hovered_corner_idx = None
        self._perspective_error = None
        self._sync_perspective_ui()
        self._last_rendered_frame_id = -1

    def _cancel_corner_picking(self) -> None:
        self._picking_corners = False
        self._pending_corners = []
        self._pick_cursor_frame = None
        self._perspective_error = None
        self._sync_perspective_ui()
        self._last_rendered_frame_id = -1

    def rotate_arena_corners(self) -> None:
        if self.perspective is None:
            return
        rotated = self.perspective.rotated_90(clockwise=True)
        self.arena_w_var.set(f"{rotated.arena_width_m:.4f}")
        self.arena_h_var.set(f"{rotated.arena_height_m:.4f}")
        self._apply_perspective(rotated, save=True)

    def clear_perspective(self) -> None:
        self._picking_corners = False
        self._pending_corners = []
        self._pick_cursor_frame = None
        self._dragging_corner_idx = None
        self._hovered_corner_idx = None
        self._apply_perspective(None, save=True)

    def apply_arena_dimensions(self) -> None:
        dims = self._parse_arena_dimensions()
        if dims is None:
            return
        w_m, h_m = dims
        self._perspective_error = None
        if self.perspective is not None:
            self._apply_perspective(self.perspective.with_dimensions(w_m, h_m), save=True)
        else:
            self._sync_perspective_ui()

    def _widget_to_frame(
        self, ex: float, ey: float, *, clamp: bool = False
    ) -> Optional[tuple[float, float]]:
        if self._video_disp_rect is None:
            return None
        ox, oy, disp_w, disp_h, frame_w, frame_h = self._video_disp_rect
        if disp_w <= 1 or disp_h <= 1:
            return None
        u = (ex - ox) / float(disp_w)
        v = (ey - oy) / float(disp_h)
        if not clamp and not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
        return u * max(frame_w - 1, 1), v * max(frame_h - 1, 1)

    def _find_corner_handle(self, ex: float, ey: float, radius_px: float = 16.0) -> Optional[int]:
        if self.perspective is None or self._video_disp_rect is None:
            return None
        ox, oy, disp_w, disp_h, frame_w, frame_h = self._video_disp_rect
        if disp_w <= 1 or disp_h <= 1 or frame_w <= 1 or frame_h <= 1:
            return None
        active = self.perspective.for_frame_size(frame_w, frame_h)
        sx = disp_w / float(frame_w)
        sy = disp_h / float(frame_h)
        best_idx: Optional[int] = None
        best_dist = radius_px
        for idx in range(4):
            hx = ox + float(active.corners[idx, 0]) * sx
            hy = oy + float(active.corners[idx, 1]) * sy
            d = math.hypot(ex - hx, ey - hy)
            if d <= best_dist:
                best_dist = d
                best_idx = idx
        return best_idx

    def _on_video_press(self, event) -> None:
        if self._picking_corners:
            pt = self._widget_to_frame(event.x, event.y, clamp=False)
            if pt is None or self._video_disp_rect is None:
                return
            self._perspective_error = None
            self._pending_corners.append(pt)
            if len(self._pending_corners) < 4:
                self._sync_perspective_ui()
                self._last_rendered_frame_id = -1
                return

            dims = self._parse_arena_dimensions()
            w_m, h_m = dims if dims is not None else (DEFAULT_ARENA_SPAN_M, DEFAULT_ARENA_SPAN_M)
            _, _, _, _, frame_w, frame_h = self._video_disp_rect
            try:
                new_persp = ArenaPerspective(
                    self._pending_corners,
                    arena_width_m=w_m,
                    arena_height_m=h_m,
                    frame_size=(frame_w, frame_h),
                )
            except ValueError as exc:
                # Reject invalid 4th corner so user can re-place it cleanly.
                self._pending_corners.pop()
                self._perspective_error = str(exc)
                self._sync_perspective_ui()
                self._last_rendered_frame_id = -1
                return

            self._picking_corners = False
            self._pending_corners = []
            self._pick_cursor_frame = None
            self._apply_perspective(new_persp, save=True)
            return

        # Not picking: allow grabbing an existing arena corner handle to fine-tune.
        hit = self._find_corner_handle(event.x, event.y)
        if hit is not None:
            self._dragging_corner_idx = hit
            self._hovered_corner_idx = hit
            self._sync_perspective_ui()
            self._last_rendered_frame_id = -1

    def _on_video_drag(self, event) -> None:
        if self._dragging_corner_idx is None or self.perspective is None:
            return
        pt = self._widget_to_frame(event.x, event.y, clamp=True)
        if pt is None or self._video_disp_rect is None:
            return
        _, _, _, _, frame_w, frame_h = self._video_disp_rect
        active = self.perspective.for_frame_size(frame_w, frame_h)
        try:
            updated = active.with_corner(self._dragging_corner_idx, pt[0], pt[1])
        except ValueError:
            return
        self._apply_perspective(updated, save=False)

    def _on_video_release(self, _event) -> None:
        if self._dragging_corner_idx is None:
            return
        self._dragging_corner_idx = None
        if self.perspective is not None:
            try:
                self.perspective.save(self.perspective_path)
            except Exception as exc:
                self._perspective_error = f"Save failed: {exc}"
        self._sync_perspective_ui()
        self._last_rendered_frame_id = -1

    def _on_video_hover(self, event) -> None:
        if self._picking_corners:
            pt = self._widget_to_frame(event.x, event.y, clamp=False)
            if pt != self._pick_cursor_frame:
                self._pick_cursor_frame = pt
                self._last_rendered_frame_id = -1
            return

        if self._dragging_corner_idx is not None:
            return

        hit = self._find_corner_handle(event.x, event.y)
        if hit != self._hovered_corner_idx:
            self._hovered_corner_idx = hit
            self._sync_perspective_ui()
            self._last_rendered_frame_id = -1

    def _on_video_leave(self, _event) -> None:
        changed = False
        if self._pick_cursor_frame is not None:
            self._pick_cursor_frame = None
            changed = True
        if self._hovered_corner_idx is not None and self._dragging_corner_idx is None:
            self._hovered_corner_idx = None
            self._sync_perspective_ui()
            changed = True
        if changed:
            self._last_rendered_frame_id = -1

    def _on_video_right_click(self, _event) -> None:
        if self._picking_corners and self._pending_corners:
            self._pending_corners.pop()
            self._perspective_error = None
            self._sync_perspective_ui()
            self._last_rendered_frame_id = -1

    def _draw_interactive_video_overlay(
        self, frame_bgr: np.ndarray, res: FrameResult
    ) -> np.ndarray:
        """Draw corner-picking preview or active handle highlight without mutating res.annotated_bgr."""
        need_overlay = (
            self._picking_corners
            or self._hovered_corner_idx is not None
            or self._dragging_corner_idx is not None
        )
        if not need_overlay:
            return frame_bgr

        img = frame_bgr.copy()
        if self._picking_corners:
            pts = [(int(round(x)), int(round(y))) for x, y in self._pending_corners]
            for i in range(len(pts) - 1):
                cv2.line(img, pts[i], pts[i + 1], (40, 210, 250), 2, cv2.LINE_AA)

            if self._pick_cursor_frame is not None:
                cur = (
                    int(round(self._pick_cursor_frame[0])),
                    int(round(self._pick_cursor_frame[1])),
                )
                if pts:
                    cv2.line(img, pts[-1], cur, (80, 220, 255), 2, cv2.LINE_AA)
                if len(pts) == 3:
                    cv2.line(img, cur, pts[0], (160, 230, 255), 1, cv2.LINE_AA)
                cv2.circle(img, cur, 6, (80, 220, 255), 2, cv2.LINE_AA)

            for i, p in enumerate(pts):
                cv2.circle(img, p, 9, (15, 23, 42), -1, cv2.LINE_AA)
                cv2.circle(img, p, 7, (40, 200, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    img,
                    f"{i + 1}:{CORNER_LABELS[i]}",
                    (p[0] + 10, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (15, 23, 42),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    img,
                    f"{i + 1}:{CORNER_LABELS[i]}",
                    (p[0] + 10, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (100, 230, 255),
                    1,
                    cv2.LINE_AA,
                )

            next_idx = len(pts)
            banner = (
                f"Click Arena Corner {next_idx + 1}/4: {CORNER_LABELS[min(next_idx, 3)]}   "
                "(Right-click: Undo  |  Esc: Cancel)"
            )
            cv2.rectangle(img, (12, 12), (min(res.frame_w - 12, 680), 46), (15, 23, 42), -1)
            cv2.rectangle(img, (12, 12), (min(res.frame_w - 12, 680), 46), (40, 190, 250), 1)
            cv2.putText(
                img,
                banner,
                (22, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (140, 235, 255),
                1,
                cv2.LINE_AA,
            )
            return img

        active_idx = (
            self._dragging_corner_idx
            if self._dragging_corner_idx is not None
            else self._hovered_corner_idx
        )
        if active_idx is not None and self.perspective is not None:
            active_persp = self.perspective.for_frame_size(res.frame_w, res.frame_h)
            hx = int(round(float(active_persp.corners[active_idx, 0])))
            hy = int(round(float(active_persp.corners[active_idx, 1])))
            ring_color = (40, 200, 255) if self._dragging_corner_idx is not None else (255, 255, 255)
            cv2.circle(img, (hx, hy), 13, ring_color, 2, cv2.LINE_AA)
        return img

    def _on_space_disarm_key(self, _event=None) -> None:
        if self.trainer_output.is_armed:
            self.trainer_output.set_armed(False, actor_harness=self.actor_harness)
            self._sync_trainer_ui()

    def refresh_serial_ports(self, select_port: Optional[str] = None) -> None:
        self.serial_ports = list_trainer_ports()
        if select_port and all(p.device != select_port for p in self.serial_ports):
            self.serial_ports.insert(0, SerialPortInfo(select_port, select_port))

        if not self.serial_ports:
            self.port_combo["values"] = ["No serial ports"]
            self.port_var.set("No serial ports")
            return

        self.port_combo["values"] = [p.label for p in self.serial_ports]
        target = select_port or self.trainer_output.port
        if target:
            for idx, p in enumerate(self.serial_ports):
                if p.device == target:
                    self.port_combo.current(idx)
                    return
        self.port_combo.current(0)

    def _selected_serial_device(self) -> Optional[str]:
        idx = self.port_combo.current()
        if 0 <= idx < len(self.serial_ports):
            return self.serial_ports[idx].device
        return None

    def toggle_trainer_connection(self) -> None:
        if self._trainer_connecting:
            return
        if self.trainer_output.is_connected:
            self.trainer_output.disconnect(actor_harness=self.actor_harness)
            self._sync_trainer_ui()
            return

        port = self._selected_serial_device()
        if not port:
            self.trainer_status_var.set("Select a serial port")
            return
        self._start_trainer_connect(port)

    def _start_trainer_connect(self, port: str) -> None:
        self._trainer_connecting = True
        self.trainer_connect_btn.configure(state="disabled", text="Connecting...")
        self.arm_btn.configure(state="disabled")
        self.trainer_status_var.set(f"Connecting {port}...")

        def _worker() -> None:
            try:
                self.trainer_output.connect(port, baudrate=self.trainer_baud)
            except Exception:
                pass
            finally:
                self._trainer_connecting = False

        threading.Thread(target=_worker, name="TrainerConnect", daemon=True).start()

    def toggle_arm(self) -> None:
        if not self.trainer_output.is_connected:
            return
        self.trainer_output.set_armed(
            not self.trainer_output.is_armed,
            actor_harness=self.actor_harness,
        )
        self._sync_trainer_ui()

    def _sync_trainer_ui(self) -> None:
        if self._trainer_connecting:
            return
        connected = self.trainer_output.is_connected
        armed = self.trainer_output.is_armed
        self.trainer_status_var.set(self.trainer_output.status)

        if connected:
            self.trainer_connect_btn.configure(state="normal", text="Disconnect")
            self.arm_btn.configure(
                state="normal",
                text="DISARM (Space)" if armed else "ARM Output",
                style="Arm.TButton" if armed else "Action.TButton",
            )
            self.trainer_status_badge.configure(
                style="TrainerArmed.TLabel" if armed else "TrainerSafe.TLabel"
            )
        else:
            self.trainer_connect_btn.configure(state="normal", text="Connect")
            self.arm_btn.configure(state="disabled", text="ARM Output", style="Action.TButton")
            self.trainer_status_badge.configure(style="TrainerOff.TLabel")

    def toggle_fullscreen(self, force: Optional[bool] = None) -> None:
        self.is_fullscreen = (not self.is_fullscreen) if force is None else force
        self.window.attributes("-fullscreen", self.is_fullscreen)
        self.fullscreen_btn.configure(
            text="Exit Fullscreen (Esc)" if self.is_fullscreen else "Fullscreen (F11)"
        )
        self._last_rendered_frame_id = -1  # force immediate rescale on next tick

    def _on_video_expose(self, _event=None) -> None:
        self._gdi_blitter.invalidate()
        self._last_rendered_frame_id = -1

    def _on_viewport_resize(self, event=None) -> None:
        if event is not None:
            size = (event.width, event.height)
            if event.widget is self.video_container:
                if size == self._last_viewport_size:
                    return
                self._last_viewport_size = size
                self._gdi_blitter.invalidate()
            elif event.widget is self.canvas:
                if size == self._last_canvas_size:
                    return
                self._last_canvas_size = size
                self._map_static_key = None
        # Force redraw at the new fitted dimensions
        self._last_rendered_frame_id = -1

    @staticmethod
    def _pick_default_resolution(
        modes: list[tuple[int, int]],
        preferred: Optional[tuple[int, int]],
        fps_by_res: Optional[dict[tuple[int, int], float]] = None,
    ) -> tuple[int, int]:
        if not modes:
            return preferred or (CAMERA_WIDTH, CAMERA_HEIGHT)
        if preferred is not None and preferred in modes:
            if not fps_by_res or fps_by_res.get(preferred, 0.0) >= 50.0:
                return preferred
        # Prefer high-FPS (>=50 fps) modes when available (e.g. 1280x720@60 on Logitech c922)
        if fps_by_res:
            fast_modes = [r for r in modes if fps_by_res.get(r, 0.0) >= 50.0]
            if fast_modes:
                for candidate in ((1600, 1200), (1280, 720), (1920, 1080), (1280, 960)):
                    if candidate in fast_modes:
                        return candidate
                return fast_modes[0]
        if preferred is not None and preferred in modes:
            return preferred
        for candidate in ((1600, 1200), (1280, 720), (1920, 1080), (1280, 960)):
            if candidate in modes:
                return candidate
        target_area = 1280 * 720
        return min(modes, key=lambda r: abs(r[0] * r[1] - target_area))

    def _populate_resolution_dropdown(
        self,
        modes: list[tuple[int, int]],
        selected: Optional[tuple[int, int]],
        fps_by_res: Optional[dict[tuple[int, int], float]] = None,
    ) -> None:
        ordered = list(dict.fromkeys(modes))
        if selected is not None and selected not in ordered:
            ordered.insert(0, selected)
            ordered.sort(key=lambda r: (r[0] * r[1], r[0]), reverse=True)
        self._active_resolutions = ordered
        if not ordered:
            self.res_combo["values"] = ["--"]
            self.res_var.set("--")
            return
        labels = []
        for w, h in ordered:
            fps = fps_by_res.get((w, h), 0.0) if fps_by_res else 0.0
            if fps > 0.0:
                labels.append(f"{w}x{h} ({int(round(fps))}fps)")
            else:
                labels.append(format_resolution(w, h))
        self.res_combo["values"] = labels
        target_res = selected if selected in ordered else ordered[0]
        self.res_combo.current(ordered.index(target_res))

    def _query_scrcpy_sizes_async(self, serial: Optional[str], camera_id: str) -> None:
        key = (serial, camera_id)
        if key in self._scrcpy_size_query_inflight:
            return
        self._scrcpy_size_query_inflight.add(key)
        scrcpy_path = self.scrcpy_config.scrcpy_path

        def _worker() -> None:
            found = list_scrcpy_camera_sizes(scrcpy_path, serial=serial)

            def _apply() -> None:
                self._scrcpy_size_query_inflight.discard(key)
                if found:
                    for cid, sizes in found.items():
                        if sizes:
                            self._scrcpy_resolutions_cache[(serial, cid)] = sizes
                if (
                    self._closing
                    or not self._use_scrcpy
                    or self.scrcpy_config.serial != serial
                    or self.scrcpy_config.camera_id != camera_id
                ):
                    return
                modes = self._scrcpy_resolutions_cache.get(key)
                if modes:
                    self._populate_scrcpy_resolution_dropdown(modes)

            if not self._closing:
                try:
                    self.window.after(0, _apply)
                except tk.TclError:
                    pass

        threading.Thread(target=_worker, name="ScrcpySizeQuery", daemon=True).start()

    def _populate_scrcpy_resolution_dropdown(self, modes: list[tuple[int, int]]) -> None:
        ordered = list(dict.fromkeys(modes))
        cur = parse_resolution(self.scrcpy_config.camera_size)
        if cur is not None and cur not in ordered:
            ordered.insert(0, cur)
            ordered.sort(key=lambda r: (r[0] * r[1], r[0]), reverse=True)
        self._active_resolutions = ordered

        # Include a 1-click 1280x720 (120fps HS) ultra-low-latency option right at the top
        hs_label = "1280x720 (120fps)"
        labels = [hs_label] + [f"{w}x{h} (60fps)" for w, h in ordered]
        self.res_combo["values"] = labels

        if self.scrcpy_config.is_high_speed and cur == (1280, 720):
            self.res_combo.current(0)
            return
        if cur is not None and cur in ordered:
            target_label = f"{cur[0]}x{cur[1]} ({int(self.scrcpy_config.camera_fps)}fps)"
            if target_label in labels:
                self.res_combo.current(labels.index(target_label))
                return
            self.res_combo.current(ordered.index(cur) + 1)
        elif labels:
            self.res_combo.current(0)

    def _refresh_resolution_options(self, *, force_query: bool = False) -> None:
        if self._use_scrcpy:
            key = (self.scrcpy_config.serial, self.scrcpy_config.camera_id)
            if force_query:
                self._scrcpy_resolutions_cache.pop(key, None)
            cached = self._scrcpy_resolutions_cache.get(key)
            if cached:
                self._populate_scrcpy_resolution_dropdown(cached)
            else:
                fallback = [
                    r for r in (parse_resolution(s) for s in PIXEL_COMMON_CAMERA_SIZES) if r is not None
                ]
                self._populate_scrcpy_resolution_dropdown(fallback)
                self._query_scrcpy_sizes_async(self.scrcpy_config.serial, self.scrcpy_config.camera_id)
            return

        if self.selected_camera_index is None:
            self._populate_resolution_dropdown([], None)
            return

        cam_idx = self.selected_camera_index
        if force_query:
            self._usb_modes_cache.pop(cam_idx, None)
        mode_triples = self._usb_modes_cache.get(cam_idx)
        if mode_triples is None:
            mode_triples = list_camera_modes(cam_idx)
            self._usb_modes_cache[cam_idx] = mode_triples
        modes = [(w, h) for w, h, _ in mode_triples]
        fps_by_res = {(w, h): fps for w, h, fps in mode_triples if fps > 0.0}
        chosen = self._pick_default_resolution(modes, self.selected_usb_resolution, fps_by_res)
        self.selected_usb_resolution = chosen
        self._populate_resolution_dropdown(modes, chosen, fps_by_res)

    def _on_resolution_selected(self, _event=None) -> None:
        parsed = parse_resolution_fps(self.res_var.get())
        if parsed is None:
            return
        w, h, sel_fps = parsed
        if self._use_scrcpy:
            new_size = format_resolution(w, h)
            new_fps = sel_fps if sel_fps is not None else self.scrcpy_config.camera_fps
            if new_size == self.scrcpy_config.camera_size and new_fps == self.scrcpy_config.camera_fps:
                return
            self.scrcpy_config = ScrcpyCameraConfig(
                camera_id=self.scrcpy_config.camera_id,
                camera_size=new_size,
                camera_fps=new_fps,
                camera_zoom=self.scrcpy_config.camera_zoom,
                video_bit_rate=self.scrcpy_config.video_bit_rate,
                scrcpy_path=self.scrcpy_config.scrcpy_path,
                serial=self.scrcpy_config.serial,
            )
            self.cam_status_var.set(f"Restarting scrcpy ({self.scrcpy_config.summary})...")
            if self.camera_stream is not None:
                self.camera_stream.select_scrcpy(self.scrcpy_config)
            return

        if self.selected_camera_index is None:
            return
        if (w, h) == self.selected_usb_resolution:
            return
        self.selected_usb_resolution = (w, h)
        self.cam_status_var.set(f"Setting camera {self.selected_camera_index} to {w}x{h}...")
        if self.camera_stream is not None:
            self.camera_stream.select_camera(self.selected_camera_index, resolution=(w, h))

    def refresh_cameras(self, select_default: bool = False, *, force_res_query: bool = False) -> None:
        if force_res_query:
            self._usb_modes_cache.clear()
            self._scrcpy_resolutions_cache.clear()
        self.cameras = list_cameras()
        labels = [c.label for c in self.cameras]
        if not labels:
            self.camera_combo["values"] = ["No cameras detected"]
            self.camera_var.set("No cameras detected")
            self.selected_camera_index = None
            self._refresh_resolution_options(force_query=force_res_query)
            return

        self.camera_combo["values"] = labels

        # Keep currently selected camera if still connected
        if not select_default and self.selected_camera_index is not None:
            for i, cam in enumerate(self.cameras):
                if cam.index == self.selected_camera_index:
                    self.camera_combo.current(i)
                    self._refresh_resolution_options(force_query=force_res_query)
                    return

        # Default to first available camera
        self.camera_combo.current(0)
        self.selected_camera_index = self.cameras[0].index
        if not self._use_scrcpy:
            self._refresh_resolution_options(force_query=force_res_query)
        if self.camera_stream is not None and not self._use_scrcpy:
            self.camera_stream.select_camera(
                self.selected_camera_index, resolution=self.selected_usb_resolution
            )

    def _on_camera_selected(self, _event=None) -> None:
        sel_idx = self.camera_combo.current()
        if sel_idx < 0 or sel_idx >= len(self.cameras):
            return
        cam = self.cameras[sel_idx]
        if cam.index == self.selected_camera_index and not self._use_scrcpy:
            return
        self._use_scrcpy = False
        self.selected_camera_index = cam.index
        self._sync_scrcpy_ui()
        self._refresh_resolution_options()
        w, h = self.selected_usb_resolution
        self.cam_status_var.set(f"Switching to {cam.name} ({w}x{h})...")
        if self.camera_stream is not None:
            self.camera_stream.select_camera(cam.index, resolution=self.selected_usb_resolution)

    def _sync_scrcpy_ui(self) -> None:
        if self._use_scrcpy:
            self.scrcpy_btn.configure(text="Stop scrcpy", style="ScrcpyActive.TButton")
        else:
            self.scrcpy_btn.configure(text="Pixel (scrcpy)", style="Action.TButton")

    def toggle_scrcpy_camera(self) -> None:
        if self._use_scrcpy:
            self._use_scrcpy = False
            self._sync_scrcpy_ui()
            self._refresh_resolution_options()
            if self.camera_stream is not None:
                self.camera_stream.select_camera(
                    self.selected_camera_index, resolution=self.selected_usb_resolution
                )
            return

        self._start_scrcpy_camera()

    def _start_scrcpy_camera(self) -> None:
        exe = find_scrcpy_executable(self.scrcpy_config.scrcpy_path)
        if exe is None:
            self.cam_status_var.set("scrcpy not found — click Cfg to choose scrcpy.exe")
            self.open_scrcpy_config_dialog()
            return

        if self.scrcpy_config.scrcpy_path != str(exe):
            self.scrcpy_config = ScrcpyCameraConfig(
                camera_id=self.scrcpy_config.camera_id,
                camera_size=self.scrcpy_config.camera_size,
                camera_fps=self.scrcpy_config.camera_fps,
                camera_zoom=self.scrcpy_config.camera_zoom,
                video_bit_rate=self.scrcpy_config.video_bit_rate,
                scrcpy_path=str(exe),
                serial=self.scrcpy_config.serial,
            )

        self._use_scrcpy = True
        self._sync_scrcpy_ui()
        self._refresh_resolution_options()
        self.cam_status_var.set(f"Starting scrcpy ({self.scrcpy_config.summary})...")
        if self.camera_stream is not None:
            self.camera_stream.select_scrcpy(self.scrcpy_config)

    def open_scrcpy_config_dialog(self) -> None:
        self._modal_dialogs_open += 1
        dlg = tk.Toplevel(self.window)
        dlg.title("scrcpy Camera Settings (Pixel 10 Pro)")
        dlg.configure(bg=BG_BAR)
        dlg.transient(self.window)
        dlg.grab_set()
        dlg.resizable(False, False)

        def _close_dlg() -> None:
            self._modal_dialogs_open = max(0, self._modal_dialogs_open - 1)
            self._gdi_blitter.invalidate()
            self._last_rendered_frame_id = -1
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", _close_dlg)

        frame = tk.Frame(dlg, bg=BG_BAR, padx=16, pady=14)
        frame.pack(fill=tk.BOTH, expand=True)
        frame.grid_columnconfigure(1, weight=1)

        cfg = self.scrcpy_config
        path_var = tk.StringVar(value=cfg.scrcpy_path or "")
        cam_id_var = tk.StringVar(value=cfg.camera_id)
        size_var = tk.StringVar(value=cfg.camera_size)
        fps_var = tk.StringVar(value=str(cfg.camera_fps))
        zoom_var = tk.StringVar(value=f"{cfg.camera_zoom:g}")
        bitrate_var = tk.StringVar(value=cfg.video_bit_rate)
        serial_var = tk.StringVar(value=cfg.serial or "")
        err_var = tk.StringVar(value="")

        def browse_scrcpy() -> None:
            filetypes = (
                [("scrcpy executable", "scrcpy.exe"), ("All files", "*.*")]
                if sys.platform == "win32"
                else [("All files", "*")]
            )
            chosen = filedialog.askopenfilename(
                parent=dlg,
                title="Select scrcpy executable",
                filetypes=filetypes,
            )
            if chosen:
                path_var.set(chosen)

        # Row 0: scrcpy binary path
        tk.Label(frame, text="scrcpy Path:", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4
        )
        path_row = tk.Frame(frame, bg=BG_BAR)
        path_row.grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Entry(path_row, textvariable=path_var, width=36, style="Dim.TEntry").pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
        )
        ttk.Button(path_row, text="Browse", style="Action.TButton", command=browse_scrcpy).pack(
            side=tk.LEFT
        )

        # Row 1: Camera ID
        tk.Label(
            frame, text="Camera ID (0=back):", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)
        ).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(frame, textvariable=cam_id_var, width=12, style="Dim.TEntry").grid(
            row=1, column=1, sticky="w", pady=4
        )

        # Row 2: Camera Size
        tk.Label(frame, text="Camera Size:", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)).grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=4
        )
        cached_sizes = self._scrcpy_resolutions_cache.get((cfg.serial, cfg.camera_id))
        dlg_size_values = (
            [format_resolution(w, h) for w, h in cached_sizes]
            if cached_sizes
            else list(PIXEL_COMMON_CAMERA_SIZES)
        )
        size_combo = ttk.Combobox(
            frame,
            textvariable=size_var,
            values=dlg_size_values,
            width=16,
            style="Cam.TCombobox",
        )
        size_combo.grid(row=2, column=1, sticky="w", pady=4)

        # Row 3: Camera FPS
        tk.Label(frame, text="Camera FPS:", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)).grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(frame, textvariable=fps_var, width=12, style="Dim.TEntry").grid(
            row=3, column=1, sticky="w", pady=4
        )

        # Row 4: Camera Zoom
        tk.Label(frame, text="Camera Zoom:", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)).grid(
            row=4, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(frame, textvariable=zoom_var, width=12, style="Dim.TEntry").grid(
            row=4, column=1, sticky="w", pady=4
        )

        # Row 5: Bitrate
        tk.Label(frame, text="Video Bitrate:", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)).grid(
            row=5, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(frame, textvariable=bitrate_var, width=12, style="Dim.TEntry").grid(
            row=5, column=1, sticky="w", pady=4
        )

        # Row 6: Optional ADB serial
        tk.Label(
            frame, text="ADB Serial (opt):", bg=BG_BAR, fg=FG_PRIMARY, font=(FONT_UI, 9)
        ).grid(row=6, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(frame, textvariable=serial_var, width=24, style="Dim.TEntry").grid(
            row=6, column=1, sticky="w", pady=4
        )

        tk.Label(
            frame,
            textvariable=err_var,
            bg=BG_BAR,
            fg="#fca5a5",
            font=(FONT_UI, 9),
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(4, 2))

        def apply_settings(start_stream: bool) -> None:
            try:
                fps_val = int(fps_var.get().strip())
                zoom_val = float(zoom_var.get().strip())
                size_val = size_var.get().strip()
                cam_id_val = cam_id_var.get().strip() or "0"
                bitrate_val = bitrate_var.get().strip() or "16M"
                if fps_val <= 0 or zoom_val <= 0 or "x" not in size_val.lower():
                    raise ValueError("Enter valid size (WxH), positive FPS, and positive zoom.")
            except ValueError as exc:
                err_var.set(str(exc))
                return

            raw_path = path_var.get().strip() or None
            resolved = find_scrcpy_executable(raw_path)
            if start_stream and resolved is None:
                err_var.set("scrcpy executable not found at the specified path.")
                return

            self.scrcpy_config = ScrcpyCameraConfig(
                camera_id=cam_id_val,
                camera_size=size_val,
                camera_fps=fps_val,
                camera_zoom=zoom_val,
                video_bit_rate=bitrate_val,
                scrcpy_path=str(resolved) if resolved is not None else raw_path,
                serial=serial_var.get().strip() or None,
            )
            _close_dlg()
            if start_stream or self._use_scrcpy:
                self._start_scrcpy_camera()
            else:
                self._refresh_resolution_options()

        btns = tk.Frame(frame, bg=BG_BAR)
        btns.grid(row=8, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Cancel", style="Action.TButton", command=_close_dlg).pack(
            side=tk.RIGHT, padx=(6, 0)
        )
        ttk.Button(
            btns,
            text="Save",
            style="Action.TButton",
            command=lambda: apply_settings(False),
        ).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(
            btns,
            text="Save & Connect",
            style="ScrcpyActive.TButton",
            command=lambda: apply_settings(True),
        ).pack(side=tk.RIGHT)

        dlg.update_idletasks()
        x = self.window.winfo_rootx() + (self.window.winfo_width() - dlg.winfo_width()) // 2
        y = self.window.winfo_rooty() + (self.window.winfo_height() - dlg.winfo_height()) // 2
        dlg.geometry(f"+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------------
    # Background Initialization
    # ------------------------------------------------------------------
    def _init_backend(self) -> None:
        try:
            from harness.harness import ActorHarness

            initial_persp = self.perspective
            actor = ActorHarness(perspective=initial_persp)
            actor.initialize()
            self.actor_harness = actor

            model = OpenVINOPoseModel()
            if self._closing:
                return
            initial_idx = (
                self.selected_camera_index if self.selected_camera_index is not None else 0
            )
            init_w, init_h = self.selected_usb_resolution
            cam_stream = CameraStream(
                initial_index=None if self._use_scrcpy else initial_idx,
                width=init_w,
                height=init_h,
            )
            pipeline = VisionPipeline(
                cam_stream,
                model,
                actor_harness=actor,
                action_callback=self._on_action,
                reset_callback=self._on_pipeline_reset,
                perspective=self.perspective,
            )

            self.model = model
            self.camera_stream = cam_stream
            self.pipeline = pipeline

            # Sync in case user changed camera, resolution, scrcpy mode, or perspective while compiling
            if self.perspective is not initial_persp:
                pipeline.set_perspective(self.perspective)
            if self._use_scrcpy:
                cam_stream.select_scrcpy(self.scrcpy_config)
            elif self.selected_camera_index is not None and (
                self.selected_camera_index != initial_idx
                or self.selected_usb_resolution != (init_w, init_h)
            ):
                cam_stream.select_camera(
                    self.selected_camera_index, resolution=self.selected_usb_resolution
                )
        except Exception as exc:
            self._init_error = str(exc)

    def _on_action(self, _frame_id: int, action: list[float], state: dict) -> None:
        self.action_output = action
        inverted = bool(state.get("own_inverted", 0.0) >= 0.5)
        self.trainer_output.send_action(
            action, actor_harness=self.actor_harness, inverted=inverted
        )

    def _on_pipeline_reset(self) -> None:
        self.trainer_output.send_safe(actor_harness=self.actor_harness)

    # ------------------------------------------------------------------
    # UI Rendering Loop (Main Thread Only)
    # ------------------------------------------------------------------
    def _set_var(self, var: tk.StringVar, value: str) -> None:
        """Update a Tk StringVar only when its value actually changed (avoids Tcl redraw churn)."""
        vid = id(var)
        if self._var_cache.get(vid) != value:
            self._var_cache[vid] = value
            var.set(value)

    def _ui_tick(self) -> None:
        if self._closing:
            return

        self._sync_trainer_ui()

        if self._init_error is not None:
            self._set_var(self.device_var, "Init Error")
            self.video_label.configure(
                image="",
                text=f"Initialization failed:\n{self._init_error}",
                fg="#f87171",
            )
            return

        if self.pipeline is not None:
            if self.camera_stream is not None:
                self._set_var(self.cam_status_var, self.camera_stream.status)
            result = self.pipeline.get_latest_result()
            if result is not None:
                self._last_result = result
                if result.frame_id != self._last_rendered_frame_id:
                    self._last_rendered_frame_id = result.frame_id
                    self._render_result(result)
            elif self.camera_stream is not None:
                self._set_var(self.device_var, self.model.device_label if self.model else "Ready")
                status = self.camera_stream.status
                self.video_label.configure(text=status)
                self._video_text_cleared = False

        # With winmm.timeBeginPeriod(1), 2 ms polling wakes up within 0-2 ms of every new frame
        # (supports both 60 FPS and 120 FPS streams) while doing ~0 work when idle.
        self.window.after(2 if self._win_timer_1ms else 4, self._ui_tick)

    def _render_result(self, res: FrameResult) -> None:
        # 1. Update top bar & telemetry (diff-checked to avoid unnecessary Tcl invalidations)
        self._set_var(self.device_var, res.device_name)
        self._set_var(
            self.metrics_var,
            f"Proc: {res.proc_fps:4.1f} FPS  |  Cam: {res.cam_fps:4.1f} FPS  |  Infer: {res.infer_ms:4.1f} ms",
        )
        self._set_var(self.cam_status_var, res.camera_status)
        self._set_var(
            self.tags_var, ", ".join(str(t) for t in res.tag_ids) if res.tag_ids else "None"
        )

        is_arena_m = res.state.get("coord_frame") == "arena_m"
        for key, var in (("us", self.us_var), ("enemy", self.enemy_var)):
            s = res.state.get(key)
            if s is None:
                self._set_var(var, "--")
            else:
                deg = math.degrees(s.theta)
                tag = "LOCKED" if s.missed == 0 else f"COAST ({s.missed})"
                if is_arena_m:
                    self._set_var(var, f"({s.x:+5.2f}, {s.y:+5.2f})m  {deg:+6.1f}°  [{tag}]")
                else:
                    self._set_var(var, f"({s.x:6.1f}, {s.y:6.1f})  {deg:+6.1f}°  [{tag}]")

        if res.action is not None and len(res.action) >= 3:
            av, aw, awpn = res.action[0], res.action[1], res.action[2]
            inv_tag = " INV" if res.state.get("own_inverted", 0.0) >= 0.5 else ""
            if self.trainer_output.is_armed:
                u0, u1, u2, u3 = self.trainer_output.last_channels_us[:4]
                self._set_var(
                    self.action_var,
                    f"v={av:+.2f} w={aw:+.2f} wpn={awpn:+.2f}  [{u0}/{u1}/{u2}/{u3} us]{inv_tag}",
                )
            else:
                self._set_var(
                    self.action_var, f"v={av:+.2f} w={aw:+.2f} wpn={awpn:+.2f}  [SAFE]{inv_tag}"
                )
        else:
            self._set_var(self.action_var, "--")

        # 2. Fit annotated video frame into video_container preserving aspect ratio
        cw = max(1, self.video_container.winfo_width() - 4)
        ch = max(1, self.video_container.winfo_height() - 4)
        if cw > 10 and ch > 10:
            scale = min(cw / res.frame_w, ch / res.frame_h)
            disp_w = max(4, int(res.frame_w * scale))
            disp_h = max(2, int(res.frame_h * scale))
            if self._gdi_blitter.available:
                # 24-bit Windows DIB rows must be 4-byte aligned -> multiple of 4 pixels wide
                disp_w = max(4, (disp_w // 4) * 4)

            label_w = max(disp_w, self.video_label.winfo_width())
            label_h = max(disp_h, self.video_label.winfo_height())
            img_ox = (label_w - disp_w) // 2
            img_oy = (label_h - disp_h) // 2
            self._video_disp_rect = (
                float(img_ox),
                float(img_oy),
                disp_w,
                disp_h,
                res.frame_w,
                res.frame_h,
            )

            frame_to_show = self._draw_interactive_video_overlay(res.annotated_bgr, res)

            blitted = False
            if self._gdi_blitter.available and self._modal_dialogs_open == 0:
                if not self._video_text_cleared:
                    self.video_label.configure(image="", text="")
                    self._video_photo = None
                    self._video_photo_size = (0, 0)
                    self._video_text_cleared = True
                blitted = self._gdi_blitter.blit_bgr(
                    self.video_label.winfo_id(),
                    frame_to_show,
                    label_w,
                    label_h,
                    img_ox,
                    img_oy,
                    disp_w,
                    disp_h,
                )

            if not blitted and self._modal_dialogs_open == 0:
                if disp_w != res.frame_w or disp_h != res.frame_h:
                    resized_bgr = cv2.resize(
                        frame_to_show, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR
                    )
                else:
                    resized_bgr = frame_to_show

                rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                if self._video_photo is not None and self._video_photo_size == (disp_w, disp_h):
                    self._video_photo.paste(pil_img)
                else:
                    photo = ImageTk.PhotoImage(image=pil_img)
                    self.video_label.configure(image=photo, text="")
                    self._video_photo = photo
                    self._video_photo_size = (disp_w, disp_h)
                    self._video_text_cleared = True

        # 3. Render scalable Arena Map inside canvas (retained static layer + fast dynamic redraw)
        self._render_arena_map(res)

    def _render_arena_map(self, res: FrameResult) -> None:
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return

        persp = res.perspective
        is_arena_m = persp is not None and res.state.get("coord_frame") == "arena_m"

        # Fit an aspect-matched arena rectangle centered inside the canvas with padding
        pad = 14
        avail_w = max(10, cw - 2 * pad)
        avail_h = max(10, ch - 2 * pad)
        if is_arena_m:
            aspect = persp.arena_width_m / max(1e-6, persp.arena_height_m)
        else:
            aspect = res.frame_w / max(1, res.frame_h)
        if avail_w / avail_h > aspect:
            map_h = avail_h
            map_w = map_h * aspect
        else:
            map_w = avail_w
            map_h = map_w / aspect

        ox = (cw - map_w) * 0.5
        oy = (ch - map_h) * 0.5

        static_key = (
            cw,
            ch,
            is_arena_m,
            round(persp.arena_width_m, 4) if is_arena_m else res.frame_w,
            round(persp.arena_height_m, 4) if is_arena_m else res.frame_h,
        )
        if static_key != self._map_static_key:
            self.canvas.delete("all")
            self._map_static_key = static_key

            # Arena background & border
            self.canvas.create_rectangle(
                ox, oy, ox + map_w, oy + map_h, fill="#f8fafc", outline="#475569", width=2, tags="static"
            )

            # Subtle quarter-grid lines when perspective-mapped
            if is_arena_m:
                for frac in (0.25, 0.75):
                    self.canvas.create_line(
                        ox + map_w * frac, oy, ox + map_w * frac, oy + map_h, fill="#e2e8f0", tags="static"
                    )
                    self.canvas.create_line(
                        ox, oy + map_h * frac, ox + map_w, oy + map_h * frac, fill="#e2e8f0", tags="static"
                    )

            # Center crosshair grid
            self.canvas.create_line(
                ox + map_w * 0.5, oy, ox + map_w * 0.5, oy + map_h, fill="#93c5fd", dash=(4, 4), tags="static"
            )
            self.canvas.create_line(
                ox, oy + map_h * 0.5, ox + map_w, oy + map_h * 0.5, fill="#93c5fd", dash=(4, 4), tags="static"
            )

            if is_arena_m:
                self.canvas.create_text(
                    ox + 6, oy + map_h - 6, anchor="sw", text="BL", fill="#94a3b8", font=(FONT_MONO, 8), tags="static"
                )
                self.canvas.create_text(
                    ox + map_w - 6, oy + 6, anchor="ne", text="TR", fill="#94a3b8", font=(FONT_MONO, 8), tags="static"
                )
                self.canvas.create_text(
                    ox + map_w - 6,
                    oy + map_h - 6,
                    anchor="se",
                    text=f"{persp.arena_width_m:.2f}×{persp.arena_height_m:.2f}m",
                    fill="#64748b",
                    font=(FONT_MONO, 8),
                    tags="static",
                )
                self.canvas.create_text(
                    ox + map_w * 0.5 + 4,
                    oy + 6,
                    anchor="nw",
                    text="+Y",
                    fill="#64748b",
                    font=(FONT_MONO, 8, "bold"),
                    tags="static",
                )
                self.canvas.create_text(
                    ox + map_w - 6,
                    oy + map_h * 0.5 - 4,
                    anchor="se",
                    text="+X",
                    fill="#64748b",
                    font=(FONT_MONO, 8, "bold"),
                    tags="static",
                )
        else:
            self.canvas.delete("dyn")

        if is_arena_m:
            def to_map(x_m: float, y_m: float) -> tuple[float, float]:
                u = (x_m + persp.half_width_m) / persp.arena_width_m
                v = (persp.half_height_m - y_m) / persp.arena_height_m
                return ox + u * map_w, oy + v * map_h
        else:
            def to_map(px: float, py: float) -> tuple[float, float]:
                return ox + (px / res.frame_w) * map_w, oy + (py / res.frame_h) * map_h

        # Raw YOLO pose detections (red; only in-arena detections when perspective is active)
        raw_arrow_len = max(12.0, min(map_w, map_h) * 0.06)
        for p in res.poses:
            if is_arena_m:
                if not p.in_arena or p.arena_x is None or p.arena_y is None or p.arena_theta is None:
                    continue
                mx, my = to_map(p.arena_x, p.arena_y)
                ex = mx + raw_arrow_len * math.cos(p.arena_theta)
                ey = my - raw_arrow_len * math.sin(p.arena_theta)
            else:
                mx, my = to_map(p.cx, p.cy)
                ex, ey = to_map(p.end_x, p.end_y)
            self.canvas.create_oval(
                mx - 4, my - 4, mx + 4, my + 4, fill="#ef4444", outline="", tags="dyn"
            )
            self.canvas.create_line(
                mx, my, ex, ey, fill="#dc2626", width=1.5, arrow=tk.LAST, tags="dyn"
            )

        # Tracked robots (Us = pink, Enemy = blue)
        arrow_len = max(16.0, min(map_w, map_h) * 0.08)
        y_sign = -1.0 if is_arena_m else 1.0
        for name, color in (("us", "#ec4899"), ("enemy", "#2563eb")):
            s = res.state.get(name)
            if s is None:
                continue
            mx, my = to_map(s.x, s.y)
            r = 7 if s.missed == 0 else 5
            self.canvas.create_oval(
                mx - r, my - r, mx + r, my + r, fill=color, outline="#0f172a", width=1.5, tags="dyn"
            )
            self.canvas.create_line(
                mx,
                my,
                mx + arrow_len * math.cos(s.theta),
                my + y_sign * arrow_len * math.sin(s.theta),
                fill="#0f172a",
                width=2,
                arrow=tk.LAST,
                tags="dyn",
            )

        # Overlay FPS & excluded count inside top-left of arena map
        fps_text = f"FPS {res.proc_fps:.1f}  ({res.infer_ms:.1f} ms)"
        if res.excluded_count > 0:
            fps_text += f"  |  Excl: {res.excluded_count}"
        self.canvas.create_text(
            ox + 8,
            oy + 10,
            anchor="nw",
            text=fps_text,
            fill="#0f172a",
            font=(FONT_MONO, 9, "bold"),
            tags="dyn",
        )

    # ------------------------------------------------------------------
    # Clean Shutdown
    # ------------------------------------------------------------------
    def on_closing(self) -> None:
        self._closing = True
        self.trainer_output.disconnect(actor_harness=self.actor_harness)
        if self.pipeline is not None:
            self.pipeline.stop()
        if self.camera_stream is not None:
            self.camera_stream.stop()
        self._gdi_blitter.close()
        if self._win_timer_1ms:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._win_timer_1ms = False
        self.window.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Robot Vision Tracker & EdgeTX Actor Control")
    parser.add_argument("--port", help="EdgeTX trainer serial port (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUD,
        help=f"EdgeTX trainer baud rate (default {DEFAULT_BAUD})",
    )
    parser.add_argument(
        "--perspective",
        type=Path,
        default=DEFAULT_PERSPECTIVE_PATH,
        help=f"Arena 4-corner perspective calibration JSON (default {DEFAULT_PERSPECTIVE_PATH})",
    )
    parser.add_argument(
        "--scrcpy",
        help="Path to scrcpy executable (auto-detected if omitted)",
    )
    parser.add_argument(
        "--use-scrcpy",
        action="store_true",
        help="Start directly with the scrcpy Android camera stream",
    )
    args = parser.parse_args()

    root = tk.Tk()
    App(
        root,
        "Robot Vision Tracker (OpenVINO iGPU)",
        initial_trainer_port=args.port,
        trainer_baud=args.baud,
        perspective_path=args.perspective,
        scrcpy_path=args.scrcpy,
        start_with_scrcpy=args.use_scrcpy,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
