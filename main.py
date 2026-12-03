"""
main.py - Responsive Tkinter UI for Windows iGPU (OpenVINO) robot pose + ArUco tracking.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import threading
import tkinter as tk
from tkinter import ttk
from typing import Optional, TYPE_CHECKING

import cv2
from PIL import Image, ImageTk

from harness.trainer_output import (
    DEFAULT_BAUD,
    SerialPortInfo,
    TrainerOutput,
    list_trainer_ports,
)
from vision import (
    CameraInfo,
    CameraStream,
    FrameResult,
    OpenVINOPoseModel,
    VisionPipeline,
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


class App:
    def __init__(
        self,
        window: tk.Tk,
        window_title: str,
        initial_trainer_port: Optional[str] = None,
        trainer_baud: int = DEFAULT_BAUD,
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
        self._last_viewport_size: tuple[int, int] = (0, 0)
        self._last_canvas_size: tuple[int, int] = (0, 0)

        self.cameras: list[CameraInfo] = []
        self.selected_camera_index: Optional[int] = None

        self.camera_stream: Optional[CameraStream] = None
        self.model: Optional[OpenVINOPoseModel] = None
        self.pipeline: Optional[VisionPipeline] = None
        self._init_error: Optional[str] = None

        self._configure_window_geometry()
        self._configure_styles()
        self._build_ui()
        self._bind_events()

        # Populate camera & serial port lists quickly
        self.refresh_cameras(select_default=True)
        self.refresh_serial_ports(select_port=initial_trainer_port)
        if initial_trainer_port:
            self._start_trainer_connect(initial_trainer_port)

        # Start iGPU model compilation & camera pipeline in background so UI opens instantly
        threading.Thread(target=self._init_backend, name="BackendInit", daemon=True).start()

        # UI refresh loop (~60 Hz max; skips work when no new frame arrived)
        self.window.after(16, self._ui_tick)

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
            width=30,
            style="Cam.TCombobox",
        )
        self.camera_combo.grid(row=0, column=1, padx=(0, 6), sticky="w")

        self.refresh_btn = ttk.Button(
            top_bar,
            text="Refresh",
            style="Action.TButton",
            command=lambda: self.refresh_cameras(select_default=False),
        )
        self.refresh_btn.grid(row=0, column=2, padx=(0, 14), sticky="w")

        self.device_var = tk.StringVar(value="Loading iGPU...")
        self.device_badge = ttk.Label(top_bar, textvariable=self.device_var, style="GPU.TLabel")
        self.device_badge.grid(row=0, column=3, padx=(0, 12), sticky="w")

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
        tk.Label(
            map_header,
            text="Arena Map",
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
            text="Shortcuts: F11 Fullscreen  •  Esc Exit Fullscreen  •  Space Disarm",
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
        self.video_container.bind("<Configure>", self._on_viewport_resize)
        self.canvas.bind("<Configure>", self._on_viewport_resize)

    # ------------------------------------------------------------------
    # Fullscreen, Camera & Trainer Selection
    # ------------------------------------------------------------------
    def _on_toggle_fullscreen_key(self, _event=None) -> None:
        self.toggle_fullscreen()

    def _on_escape_key(self, _event=None) -> None:
        if self.is_fullscreen:
            self.toggle_fullscreen(force=False)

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

    def _on_viewport_resize(self, event=None) -> None:
        if event is not None:
            size = (event.width, event.height)
            if event.widget is self.video_container:
                if size == self._last_viewport_size:
                    return
                self._last_viewport_size = size
            elif event.widget is self.canvas:
                if size == self._last_canvas_size:
                    return
                self._last_canvas_size = size
        # Force redraw at the new fitted dimensions
        self._last_rendered_frame_id = -1

    def refresh_cameras(self, select_default: bool = False) -> None:
        self.cameras = list_cameras()
        labels = [c.label for c in self.cameras]
        if not labels:
            self.camera_combo["values"] = ["No cameras detected"]
            self.camera_var.set("No cameras detected")
            self.selected_camera_index = None
            return

        self.camera_combo["values"] = labels

        # Keep currently selected camera if still connected
        if not select_default and self.selected_camera_index is not None:
            for i, cam in enumerate(self.cameras):
                if cam.index == self.selected_camera_index:
                    self.camera_combo.current(i)
                    return

        # Default to first available camera
        self.camera_combo.current(0)
        self.selected_camera_index = self.cameras[0].index
        if self.camera_stream is not None:
            self.camera_stream.select_camera(self.selected_camera_index)

    def _on_camera_selected(self, _event=None) -> None:
        sel_idx = self.camera_combo.current()
        if sel_idx < 0 or sel_idx >= len(self.cameras):
            return
        cam = self.cameras[sel_idx]
        if cam.index == self.selected_camera_index:
            return
        self.selected_camera_index = cam.index
        self.cam_status_var.set(f"Switching to {cam.name}...")
        if self.camera_stream is not None:
            self.camera_stream.select_camera(cam.index)

    # ------------------------------------------------------------------
    # Background Initialization
    # ------------------------------------------------------------------
    def _init_backend(self) -> None:
        try:
            from harness.harness import ActorHarness

            actor = ActorHarness()
            actor.initialize()
            self.actor_harness = actor

            model = OpenVINOPoseModel()
            if self._closing:
                return
            initial_idx = (
                self.selected_camera_index if self.selected_camera_index is not None else 0
            )
            cam_stream = CameraStream(initial_index=initial_idx)
            pipeline = VisionPipeline(
                cam_stream,
                model,
                actor_harness=actor,
                action_callback=self._on_action,
            )

            self.model = model
            self.camera_stream = cam_stream
            self.pipeline = pipeline

            # Sync in case user changed dropdown while model was compiling
            if self.selected_camera_index is not None and self.selected_camera_index != initial_idx:
                cam_stream.select_camera(self.selected_camera_index)
        except Exception as exc:
            self._init_error = str(exc)

    def _on_action(self, _frame_id: int, action: list[float], _state: dict) -> None:
        self.action_output = action
        self.trainer_output.send_action(action, actor_harness=self.actor_harness)

    # ------------------------------------------------------------------
    # UI Rendering Loop (Main Thread Only)
    # ------------------------------------------------------------------
    def _ui_tick(self) -> None:
        if self._closing:
            return

        self._sync_trainer_ui()

        if self._init_error is not None:
            self.device_var.set("Init Error")
            self.video_label.configure(
                image="",
                text=f"Initialization failed:\n{self._init_error}",
                fg="#f87171",
            )
            return

        if self.pipeline is not None:
            result = self.pipeline.get_latest_result()
            if result is not None:
                self._last_result = result
                if result.frame_id != self._last_rendered_frame_id:
                    self._last_rendered_frame_id = result.frame_id
                    self._render_result(result)
            elif self.camera_stream is not None:
                self.device_var.set(self.model.device_label if self.model else "Ready")
                status = self.camera_stream.status
                self.cam_status_var.set(status)
                self.video_label.configure(text=status)

        self.window.after(16, self._ui_tick)

    def _render_result(self, res: FrameResult) -> None:
        # 1. Update top bar & telemetry
        self.device_var.set(res.device_name)
        self.metrics_var.set(
            f"Proc: {res.proc_fps:4.1f} FPS  |  Cam: {res.cam_fps:4.1f} FPS  |  Infer: {res.infer_ms:4.1f} ms"
        )
        self.cam_status_var.set(res.camera_status)
        self.tags_var.set(", ".join(str(t) for t in res.tag_ids) if res.tag_ids else "None")

        for key, var in (("us", self.us_var), ("enemy", self.enemy_var)):
            s = res.state.get(key)
            if s is None:
                var.set("--")
            else:
                deg = math.degrees(s.theta)
                tag = "LOCKED" if s.missed == 0 else f"COAST ({s.missed})"
                var.set(f"({s.x:6.1f}, {s.y:6.1f})  {deg:+6.1f}°  [{tag}]")

        if res.action is not None and len(res.action) >= 3:
            av, aw, awpn = res.action[0], res.action[1], res.action[2]
            if self.trainer_output.is_armed:
                u0, u1, u2 = self.trainer_output.last_channels_us[:3]
                self.action_var.set(
                    f"v={av:+.2f} w={aw:+.2f} wpn={awpn:+.2f}  [{u0}/{u1}/{u2} us]"
                )
            else:
                self.action_var.set(f"v={av:+.2f} w={aw:+.2f} wpn={awpn:+.2f}  [SAFE]")
        else:
            self.action_var.set("--")

        # 2. Fit annotated video frame into video_container preserving aspect ratio
        cw = max(1, self.video_container.winfo_width() - 4)
        ch = max(1, self.video_container.winfo_height() - 4)
        if cw > 10 and ch > 10:
            scale = min(cw / res.frame_w, ch / res.frame_h)
            disp_w = max(1, int(res.frame_w * scale))
            disp_h = max(1, int(res.frame_h * scale))

            if disp_w != res.frame_w or disp_h != res.frame_h:
                resized_bgr = cv2.resize(
                    res.annotated_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR
                )
            else:
                resized_bgr = res.annotated_bgr

            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            if self._video_photo is not None and self._video_photo_size == (disp_w, disp_h):
                self._video_photo.paste(pil_img)
            else:
                photo = ImageTk.PhotoImage(image=pil_img)
                self.video_label.configure(image=photo, text="")
                self._video_photo = photo
                self._video_photo_size = (disp_w, disp_h)

        # 3. Render scalable Arena Map inside canvas
        self._render_arena_map(res)

    def _render_arena_map(self, res: FrameResult) -> None:
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return

        self.canvas.delete("all")

        # Fit an aspect-matched arena rectangle centered inside the canvas with padding
        pad = 12
        avail_w = max(10, cw - 2 * pad)
        avail_h = max(10, ch - 2 * pad)
        aspect = res.frame_w / max(1, res.frame_h)
        if avail_w / avail_h > aspect:
            map_h = avail_h
            map_w = map_h * aspect
        else:
            map_w = avail_w
            map_h = map_w / aspect

        ox = (cw - map_w) * 0.5
        oy = (ch - map_h) * 0.5

        def to_map(px: float, py: float) -> tuple[float, float]:
            return ox + (px / res.frame_w) * map_w, oy + (py / res.frame_h) * map_h

        # Arena background & border
        self.canvas.create_rectangle(
            ox, oy, ox + map_w, oy + map_h, fill="#f8fafc", outline="#475569", width=2
        )

        # Center crosshair grid
        self.canvas.create_line(
            ox + map_w * 0.5, oy, ox + map_w * 0.5, oy + map_h, fill="#93c5fd", dash=(4, 4)
        )
        self.canvas.create_line(
            ox, oy + map_h * 0.5, ox + map_w, oy + map_h * 0.5, fill="#93c5fd", dash=(4, 4)
        )

        # Raw YOLO pose detections (red)
        for p in res.poses:
            mx, my = to_map(p.cx, p.cy)
            ex, ey = to_map(p.end_x, p.end_y)
            self.canvas.create_oval(mx - 4, my - 4, mx + 4, my + 4, fill="#ef4444", outline="")
            self.canvas.create_line(mx, my, ex, ey, fill="#dc2626", width=1.5, arrow=tk.LAST)

        # Tracked robots (Us = pink, Enemy = blue)
        arrow_len = max(16.0, min(map_w, map_h) * 0.08)
        for name, color in (("us", "#ec4899"), ("enemy", "#2563eb")):
            s = res.state.get(name)
            if s is None:
                continue
            mx, my = to_map(s.x, s.y)
            r = 7 if s.missed == 0 else 5
            self.canvas.create_oval(
                mx - r, my - r, mx + r, my + r, fill=color, outline="#0f172a", width=1.5
            )
            self.canvas.create_line(
                mx,
                my,
                mx + arrow_len * math.cos(s.theta),
                my + arrow_len * math.sin(s.theta),
                fill="#0f172a",
                width=2,
                arrow=tk.LAST,
            )

        # Overlay FPS inside top-left of arena map
        self.canvas.create_text(
            ox + 8,
            oy + 10,
            anchor="nw",
            text=f"FPS {res.proc_fps:.1f}  ({res.infer_ms:.1f} ms)",
            fill="#0f172a",
            font=(FONT_MONO, 9, "bold"),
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
    args = parser.parse_args()

    root = tk.Tk()
    App(
        root,
        "Robot Vision Tracker (OpenVINO iGPU)",
        initial_trainer_port=args.port,
        trainer_baud=args.baud,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
