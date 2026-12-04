"""Python client library and interactive CLI for the USB-to-EdgeTX Trainer Adapter.

Usage as a library:
    from edgetx_trainer import EdgeTXTrainer

    with EdgeTXTrainer("COM3") as trainer:
        trainer.set_pwm(0, 255)      # Left wheel PWM = 255 (2000 us)
        trainer.set_signed(1, -128)  # Signed channel = -128 (~1249 us)
        trainer.set_digital(4, True) # Enable pin HIGH (2000 us)
        print(trainer.status())

Usage as an interactive CLI:
    python edgetx_trainer.py --list
    python edgetx_trainer.py --port COM3
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import threading
import time
from typing import Iterable, List, Optional, Sequence

try:
    import serial
    from serial.tools import list_ports as serial_list_ports
except ImportError:  # pragma: no cover - allows importing formatters/parsers without pyserial
    serial = None  # type: ignore[assignment]
    serial_list_ports = None  # type: ignore[assignment]

NUM_CHANNELS = 8
PPM_MIN_US = 1000
PPM_CENTER_US = 1500
PPM_MAX_US = 2000
DEFAULT_BAUD = 115200


@dataclasses.dataclass(frozen=True)
class TrainerStatus:
    """Decoded response from the firmware `?` status query."""

    failsafe: bool
    channels_us: tuple[int, ...]
    watchdog_ms: int


def _validate_channel(channel: int) -> int:
    if isinstance(channel, bool) or not isinstance(channel, int):
        raise ValueError(f"Channel must be an int, got {channel!r}")
    if not (0 <= channel < NUM_CHANNELS):
        raise ValueError(f"Channel must be in 0..{NUM_CHANNELS - 1}, got {channel}")
    return channel


def _validate_int_range(name: str, value: int, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if not (low <= value <= high):
        raise ValueError(f"{name} must be in {low}..{high}, got {value}")
    return value


def format_pwm_cmd(channel: int, value: int) -> str:
    ch = _validate_channel(channel)
    val = _validate_int_range("pwm", value, 0, 255)
    return f"P {ch} {val}\n"


def format_signed_cmd(channel: int, value: int) -> str:
    ch = _validate_channel(channel)
    val = _validate_int_range("signed", value, -255, 255)
    return f"S {ch} {val}\n"


def format_digital_cmd(channel: int, state: bool | int) -> str:
    ch = _validate_channel(channel)
    if isinstance(state, bool):
        bit = 1 if state else 0
    elif isinstance(state, int) and state in (0, 1):
        bit = state
    else:
        raise ValueError(f"Digital state must be bool or 0/1, got {state!r}")
    return f"D {ch} {bit}\n"


def format_us_cmd(channel: int, microseconds: int) -> str:
    ch = _validate_channel(channel)
    us = _validate_int_range("microseconds", microseconds, PPM_MIN_US, PPM_MAX_US)
    return f"U {ch} {us}\n"


def format_all_us_cmd(values: Sequence[int]) -> str:
    vals = list(values)
    if len(vals) != NUM_CHANNELS:
        raise ValueError(f"Expected {NUM_CHANNELS} channel values, got {len(vals)}")
    validated = [
        _validate_int_range(f"ch{i}", v, PPM_MIN_US, PPM_MAX_US)
        for i, v in enumerate(vals)
    ]
    return "A " + " ".join(str(v) for v in validated) + "\n"


def format_watchdog_cmd(timeout_ms: int) -> str:
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        raise ValueError(f"timeout_ms must be an int, got {timeout_ms!r}")
    if timeout_ms != 0 and not (50 <= timeout_ms <= 60000):
        raise ValueError(f"timeout_ms must be 0 or in 50..60000, got {timeout_ms}")
    return f"T {timeout_ms}\n"


def parse_status_line(line: str) -> TrainerStatus:
    """Parse `STATUS <OK|FAILSAFE> <u0> ... <u7> WD=<ms>` into a TrainerStatus."""
    parts = line.strip().split()
    expected_len = 2 + NUM_CHANNELS + 1
    if len(parts) != expected_len or parts[0] != "STATUS":
        raise ValueError(f"Unexpected status line: {line!r}")

    state_str = parts[1]
    if state_str == "OK":
        failsafe = False
    elif state_str == "FAILSAFE":
        failsafe = True
    else:
        raise ValueError(f"Unknown failsafe state: {state_str!r}")

    channels = tuple(int(tok) for tok in parts[2 : 2 + NUM_CHANNELS])
    wd_token = parts[-1]
    if not wd_token.startswith("WD="):
        raise ValueError(f"Missing WD= field in status line: {line!r}")
    watchdog_ms = int(wd_token[3:])
    return TrainerStatus(
        failsafe=failsafe,
        channels_us=channels,
        watchdog_ms=watchdog_ms,
    )


class EdgeTXTrainer:
    """Thread-safe serial client for the Arduino USB-to-EdgeTX Trainer Adapter."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUD,
        *,
        heartbeat_interval: Optional[float] = 0.15,
        boot_timeout: float = 3.0,
        read_timeout: float = 0.5,
        auto_connect: bool = True,
    ) -> None:
        if serial is None:
            raise RuntimeError(
                "pyserial is required. Install it with: pip install -r requirements.txt"
            )
        self.port = port
        self.baudrate = baudrate
        self.heartbeat_interval = heartbeat_interval
        self.boot_timeout = boot_timeout
        self.read_timeout = read_timeout

        self._ser: Optional[serial.Serial] = None
        self._lock = threading.Lock()
        self._hb_stop = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None

        if auto_connect:
            self.connect()

    def connect(self) -> None:
        """Open the serial port, wait for Uno R3 READY banner, and start heartbeat."""
        if self._ser is not None and self._ser.is_open:
            return

        ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=0.1,
            write_timeout=self.read_timeout,
        )
        self._ser = ser

        # Opening a serial port toggles DTR and resets an Arduino Uno R3 (~1.5-2 s).
        deadline = time.monotonic() + self.boot_timeout
        ready_seen = False
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            if line == "READY":
                ready_seen = True
                break

        if not ready_seen:
            # Handle the case where auto-reset was disabled and board was already booted
            ser.reset_input_buffer()
            ser.write(b"?\n")
            ser.flush()
            probe = ser.readline().decode("ascii", errors="replace").strip()
            if not probe.startswith("STATUS "):
                ser.close()
                self._ser = None
                raise TimeoutError(
                    f"No READY banner or STATUS reply from {self.port} within {self.boot_timeout:.1f}s"
                )

        ser.timeout = self.read_timeout
        if self.heartbeat_interval is not None and self.heartbeat_interval > 0:
            self._start_heartbeat()

    def close(self, *, send_failsafe: bool = True) -> None:
        """Stop heartbeat, optionally command failsafe, and close the serial port."""
        self._stop_heartbeat()
        with self._lock:
            if self._ser is not None:
                try:
                    if send_failsafe and self._ser.is_open:
                        self._ser.write(b"F\n")
                        self._ser.flush()
                except Exception:
                    pass
                try:
                    self._ser.close()
                finally:
                    self._ser = None

    def __enter__(self) -> "EdgeTXTrainer":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(send_failsafe=True)

    def _start_heartbeat(self) -> None:
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="edgetx-trainer-heartbeat",
            daemon=True,
        )
        self._hb_thread.start()

    def _stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=1.0)
            self._hb_thread = None

    def _heartbeat_loop(self) -> None:
        assert self.heartbeat_interval is not None
        while not self._hb_stop.wait(self.heartbeat_interval):
            try:
                self.heartbeat()
            except Exception:
                # Port closed or disconnected; stop background heartbeat cleanly
                break

    def _send_line(self, line: str) -> None:
        with self._lock:
            if self._ser is None or not self._ser.is_open:
                raise RuntimeError("Serial connection is not open")
            self._ser.write(line.encode("ascii"))
            self._ser.flush()

    # -- Public control methods ------------------------------------------------

    def set_pwm(self, channel: int, value: int) -> None:
        """Set channel from unsigned PWM (0..255 -> 1000..2000 us)."""
        self._send_line(format_pwm_cmd(channel, value))

    def set_signed(self, channel: int, value: int) -> None:
        """Set channel from signed value (-255..255 -> 1000..2000 us, 0=1500 us)."""
        self._send_line(format_signed_cmd(channel, value))

    def set_digital(self, channel: int, state: bool | int) -> None:
        """Set digital/enable channel (False/0 -> 1000 us, True/1 -> 2000 us)."""
        self._send_line(format_digital_cmd(channel, state))

    def set_us(self, channel: int, microseconds: int) -> None:
        """Set channel directly in microseconds (1000..2000 us)."""
        self._send_line(format_us_cmd(channel, microseconds))

    def set_all_us(self, values: Sequence[int]) -> None:
        """Atomically update all 8 channels in microseconds (1000..2000 us)."""
        self._send_line(format_all_us_cmd(values))

    def heartbeat(self) -> None:
        """Feed the firmware watchdog without modifying channel outputs."""
        self._send_line("H\n")

    def failsafe(self) -> None:
        """Immediately snap all channels to their firmware FAILSAFE_US defaults."""
        self._send_line("F\n")

    def set_watchdog(self, timeout_ms: int) -> None:
        """Override watchdog timeout (0 disables, or 50..60000 ms)."""
        self._send_line(format_watchdog_cmd(timeout_ms))

    def status(self) -> TrainerStatus:
        """Query current channel microseconds and failsafe state."""
        with self._lock:
            if self._ser is None or not self._ser.is_open:
                raise RuntimeError("Serial connection is not open")
            # Drain any stray error lines before issuing '?'
            while self._ser.in_waiting:
                self._ser.readline()
            self._ser.write(b"?\n")
            self._ser.flush()
            deadline = time.monotonic() + self.read_timeout
            while time.monotonic() < deadline:
                raw = self._ser.readline()
                if not raw:
                    continue
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("STATUS "):
                    return parse_status_line(line)
            raise TimeoutError("Timed out waiting for STATUS response")


def list_serial_ports() -> List[str]:
    if serial_list_ports is None:
        raise RuntimeError(
            "pyserial is required. Install it with: pip install -r requirements.txt"
        )
    return [f"{p.device}  ({p.description})" for p in serial_list_ports.comports()]


def _run_sweep(trainer: EdgeTXTrainer, channel: int, cycles: int = 1) -> None:
    ch = _validate_channel(channel)
    print(f"Sweeping CH{ch} (EdgeTX TR{ch + 1}) for {cycles} cycle(s)...")
    steps = 60
    for _ in range(cycles):
        for i in range(steps + 1):
            angle = (2.0 * math.pi * i) / steps
            val = int(round(255.0 * math.sin(angle)))
            trainer.set_signed(ch, val)
            time.sleep(0.03)
    trainer.set_signed(ch, 0)
    print("Sweep complete (returned to 0 / 1500 us).")


def _interactive_cli(trainer: EdgeTXTrainer) -> None:
    print("Connected! Commands:")
    print("  p <ch> <0..255>       Unsigned PWM")
    print("  s <ch> <-255..255>    Signed / bidirectional")
    print("  d <ch> <0|1>          Digital / enable")
    print("  u <ch> <1000..2000>   Raw microseconds")
    print("  a <u0> ... <u7>       All 8 channels in us")
    print("  sweep <ch>            Sine-wave test sweep on a channel")
    print("  wd <ms>               Set watchdog timeout (0 disables)")
    print("  f / failsafe          Trigger immediate failsafe")
    print("  ? / status            Query firmware status")
    print("  q / quit              Exit (triggers failsafe)")

    while True:
        try:
            raw = input("trainer> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue
        tokens = raw.split()
        cmd = tokens[0].lower()

        try:
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("?", "status"):
                st = trainer.status()
                state = "FAILSAFE" if st.failsafe else "OK"
                ch_str = " ".join(f"CH{i}={v}" for i, v in enumerate(st.channels_us))
                print(f"[{state} | WD={st.watchdog_ms}ms] {ch_str}")
            elif cmd in ("f", "failsafe"):
                trainer.failsafe()
                print("Failsafe triggered.")
            elif cmd == "h":
                trainer.heartbeat()
                print("Heartbeat sent.")
            elif cmd in ("wd", "t") and len(tokens) == 2:
                trainer.set_watchdog(int(tokens[1]))
                print(f"Watchdog set to {tokens[1]} ms.")
            elif cmd == "p" and len(tokens) == 3:
                trainer.set_pwm(int(tokens[1]), int(tokens[2]))
            elif cmd == "s" and len(tokens) == 3:
                trainer.set_signed(int(tokens[1]), int(tokens[2]))
            elif cmd == "d" and len(tokens) == 3:
                trainer.set_digital(int(tokens[1]), int(tokens[2]))
            elif cmd == "u" and len(tokens) == 3:
                trainer.set_us(int(tokens[1]), int(tokens[2]))
            elif cmd == "a" and len(tokens) == 1 + NUM_CHANNELS:
                trainer.set_all_us([int(x) for x in tokens[1:]])
            elif cmd == "sweep" and len(tokens) == 2:
                _run_sweep(trainer, int(tokens[1]))
            else:
                print("Unknown command or wrong argument count. Type '?' or 'q'.")
        except Exception as exc:
            print(f"Error: {exc}")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="USB-to-EdgeTX 3.5mm Trainer Adapter CLI"
    )
    parser.add_argument("--list", action="store_true", help="List available serial ports")
    parser.add_argument("--port", help="Serial port (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument(
        "--baud", type=int, default=DEFAULT_BAUD, help=f"Baud rate (default {DEFAULT_BAUD})"
    )
    parser.add_argument(
        "--no-heartbeat",
        action="store_true",
        help="Disable background heartbeat thread (useful for testing watchdog timeout)",
    )
    parser.add_argument(
        "--sweep",
        type=int,
        metavar="CH",
        help="Run a sine-wave sweep on channel CH (0..7) and exit",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list:
        ports = list_serial_ports()
        if not ports:
            print("No serial ports found.")
        else:
            for p in ports:
                print(p)
        return 0

    if not args.port:
        parser.error("Provide --port <PORT> or --list.")

    hb = None if args.no_heartbeat else 0.15
    with EdgeTXTrainer(args.port, args.baud, heartbeat_interval=hb) as trainer:
        if args.sweep is not None:
            _run_sweep(trainer, args.sweep)
        else:
            _interactive_cli(trainer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
