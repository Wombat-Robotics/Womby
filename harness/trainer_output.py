from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, TYPE_CHECKING

from trainerAdapter.edgetx_trainer import (
    DEFAULT_BAUD,
    NUM_CHANNELS,
    PPM_CENTER_US,
    PPM_MAX_US,
    PPM_MIN_US,
    EdgeTXTrainer,
    list_serial_ports,
)

if TYPE_CHECKING:
    from harness.harness import ActorHarness


MODEL_ACTIVE_CHANNEL = 3  # 0-indexed CH3 (EdgeTX TR4 / 1-indexed channel 4)
MODEL_ACTIVE_LOW_US = PPM_MIN_US
MODEL_ACTIVE_HIGH_US = PPM_MAX_US
DRIVE_V_SIGN = -1.0  # CH0 (TR1) radio/ESC polarity relative to model +a_v
WEAPON_SIGN = -1.0  # CH2 (TR3) radio/ESC polarity relative to model +a_weapon


@dataclass(frozen=True)
class SerialPortInfo:
    device: str
    label: str


def list_trainer_ports() -> list[SerialPortInfo]:
    """Return available serial ports as (device, display_label) entries."""
    try:
        entries = list_serial_ports()
    except Exception:
        return []
    ports: list[SerialPortInfo] = []
    for entry in entries:
        device = entry.split(None, 1)[0]
        ports.append(SerialPortInfo(device=device, label=entry))
    return ports


def normalized_to_us(value: float) -> int:
    """Map a normalized [-1.0, 1.0] command to EdgeTX PPM microseconds [1000, 2000]."""
    if not math.isfinite(value):
        return PPM_CENTER_US
    clamped = max(-1.0, min(1.0, float(value)))
    us = int(round(PPM_CENTER_US + clamped * 500.0))
    return max(PPM_MIN_US, min(PPM_MAX_US, us))


def safe_channels_us() -> tuple[int, ...]:
    """Return neutral CH0..CH2/CH4..CH7 (1500 us) with model-active CH3 LOW (1000 us)."""
    channels = [PPM_CENTER_US] * NUM_CHANNELS
    channels[MODEL_ACTIVE_CHANNEL] = MODEL_ACTIVE_LOW_US
    return tuple(channels)


def action_to_channels_us(
    action: Sequence[float],
    *,
    model_active: bool = True,
    inverted: bool = False,
) -> tuple[int, ...]:
    """Map [a_v, a_w, a_weapon] to CH0..CH2 signed PPM us and CH3 (TR4) binary active flag.

    When inverted is True (robot upside down per dual-sided ArUco tags), negate
    forward velocity (a_v) and weapon throttle (a_weapon) while keeping yaw (a_w)
    unchanged, matching reference_control_cfg.json.
    """
    if len(action) < 3 or not all(math.isfinite(v) for v in action[:3]):
        return safe_channels_us()
    inv_sign = -1.0 if inverted else 1.0
    return (
        normalized_to_us(DRIVE_V_SIGN * inv_sign * action[0]),  # CH0 (TR1): a_v
        normalized_to_us(action[1]),  # CH1 (TR2): a_w
        normalized_to_us(WEAPON_SIGN * inv_sign * action[2]),  # CH2 (TR3): a_weapon
        MODEL_ACTIVE_HIGH_US if model_active else MODEL_ACTIVE_LOW_US,  # CH3 (TR4): model active
        *(PPM_CENTER_US for _ in range(NUM_CHANNELS - 4)),
    )


class TrainerOutput:
    """Thread-safe EdgeTX trainer bridge sending actor actions directly over USB serial."""

    def __init__(
        self,
        trainer_factory: Callable[..., EdgeTXTrainer] = EdgeTXTrainer,
    ) -> None:
        self._trainer_factory = trainer_factory
        self._lock = threading.Lock()
        self._trainer: Optional[EdgeTXTrainer] = None
        self._port: Optional[str] = None
        self._armed = False
        self._status = "Disconnected"
        self._last_channels_us: tuple[int, ...] = safe_channels_us()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._trainer is not None

    @property
    def is_armed(self) -> bool:
        with self._lock:
            return self._trainer is not None and self._armed

    @property
    def is_model_active(self) -> bool:
        with self._lock:
            return (
                self._trainer is not None
                and self._armed
                and self._last_channels_us[MODEL_ACTIVE_CHANNEL] == MODEL_ACTIVE_HIGH_US
            )

    @property
    def port(self) -> Optional[str]:
        with self._lock:
            return self._port

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def last_channels_us(self) -> tuple[int, ...]:
        with self._lock:
            return self._last_channels_us

    def connect(self, port: str, baudrate: int = DEFAULT_BAUD) -> None:
        """Connect to the EdgeTX adapter in a safe, disarmed state with CH3 LOW."""
        self.disconnect()
        with self._lock:
            self._status = f"Connecting {port}..."
        safe = safe_channels_us()
        trainer: Optional[EdgeTXTrainer] = None
        try:
            trainer = self._trainer_factory(port, baudrate=baudrate)
            trainer.set_all_us(safe)
        except Exception as exc:
            if trainer is not None:
                try:
                    trainer.close(send_failsafe=True)
                except Exception:
                    pass
            with self._lock:
                self._status = f"Connect failed: {exc}"
            raise

        with self._lock:
            self._trainer = trainer
            self._port = port
            self._armed = False
            self._last_channels_us = safe
            self._status = f"{port} • DISARMED"

    def disconnect(self, actor_harness: Optional[ActorHarness] = None) -> None:
        """Disarm, send safe channels (CH3 LOW), and close the serial port."""
        safe = safe_channels_us()
        with self._lock:
            trainer = self._trainer
            self._trainer = None
            self._port = None
            self._armed = False
            self._last_channels_us = safe
            self._status = "Disconnected"

        if trainer is not None:
            sent_safe = False
            try:
                trainer.set_all_us(safe)
                sent_safe = True
            except Exception:
                pass
            try:
                trainer.close(send_failsafe=not sent_safe)
            except Exception:
                pass
        if actor_harness is not None:
            actor_harness.reset_state()

    def set_armed(
        self, armed: bool, actor_harness: Optional[ActorHarness] = None
    ) -> bool:
        """Arm or disarm live action transmission. Returns the resulting armed state."""
        safe = safe_channels_us()
        with self._lock:
            if self._trainer is None:
                self._armed = False
                return False

            if armed == self._armed:
                return self._armed

            self._armed = armed
            if not armed:
                self._last_channels_us = safe
                self._status = f"{self._port} • DISARMED"
                try:
                    self._trainer.set_all_us(safe)
                except Exception as exc:
                    self._drop_connection_locked(f"TX error: {exc}")
            else:
                self._status = f"{self._port} • ARMED"
            result = self._armed

        if actor_harness is not None:
            actor_harness.reset_state()
        return result

    def send_safe(self, actor_harness: Optional[ActorHarness] = None) -> None:
        """Send neutral drive/weapon channels with CH3 LOW without changing armed state."""
        safe = safe_channels_us()
        with self._lock:
            trainer = self._trainer
            if trainer is not None:
                try:
                    trainer.set_all_us(safe)
                    self._last_channels_us = safe
                except Exception as exc:
                    self._drop_connection_locked(f"Disconnected ({exc})")

        if actor_harness is not None:
            actor_harness.set_previous_drive_commands(0.0, 0.0, 0.0)

    def send_action(
        self,
        action: Sequence[float],
        actor_harness: Optional[ActorHarness] = None,
        *,
        inverted: bool = False,
    ) -> Optional[tuple[int, ...]]:
        """Immediately transmit [a_v, a_w, a_weapon] and CH3 active flag atomically when armed."""
        channels_us: Optional[tuple[int, ...]] = None
        with self._lock:
            trainer = self._trainer
            if trainer is not None and self._armed:
                candidate = action_to_channels_us(
                    action, model_active=True, inverted=inverted
                )
                try:
                    trainer.set_all_us(candidate)
                    self._last_channels_us = candidate
                    channels_us = candidate
                except Exception as exc:
                    self._drop_connection_locked(f"Disconnected ({exc})")

        if actor_harness is not None:
            if (
                channels_us is not None
                and len(action) >= 3
                and all(math.isfinite(v) for v in action[:3])
            ):
                actor_harness.set_previous_drive_commands(action[0], action[1], action[2])
            else:
                actor_harness.set_previous_drive_commands(0.0, 0.0, 0.0)
        return channels_us

    def _drop_connection_locked(self, status_msg: str) -> None:
        trainer = self._trainer
        self._trainer = None
        self._port = None
        self._armed = False
        self._last_channels_us = safe_channels_us()
        self._status = status_msg
        if trainer is not None:
            try:
                trainer.close(send_failsafe=True)
            except Exception:
                pass
