from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import torch

from harness.perspective import ArenaPerspective, DEFAULT_PERSPECTIVE_PATH

if TYPE_CHECKING:
    from tracker import TrackState
    from vision import FrameResult

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "action model"
MODEL_PATH = MODEL_DIR / "womby_actor_jit.pt"
MANIFEST_PATH = MODEL_DIR / "model_manifest.json"
CONTROL_CFG_PATH = MODEL_DIR / "reference_control_cfg.json"


def _to_body(vx: float, vy: float, cos_a: float, sin_a: float) -> tuple[float, float]:
    """Rotate an arena-up (+X right, +Y up) vector into the robot's (+forward, +left) frame."""
    return (
        vx * cos_a + vy * sin_a,
        -vx * sin_a + vy * cos_a,
    )


class ActorHarness:
    """Stateful TorchScript actor runner backed by the exported model manifest."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        manifest_path: Path = MANIFEST_PATH,
        control_cfg_path: Path = CONTROL_CFG_PATH,
        *,
        meters_per_px: Optional[float] = None,
        arena_span_m: Optional[float] = None,
        perspective: Optional[ArenaPerspective] = None,
        batch_size: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.batch_size = batch_size
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.control_config = json.loads(Path(control_cfg_path).read_text(encoding="utf-8"))

        self.abi = self.manifest["model_abi"]
        self.fields = self.manifest["observation_schema"]["fields"]
        self.max_stale_age_s: float = self.control_config["kalman_estimator"]["max_stale_age_s"]

        # Physical scale: prefer calibrated perspective mapping or meters_per_px;
        # otherwise fit the square arena span (2 * own_x scale = 1.2192 m) inside min(w, h).
        self.meters_per_px = meters_per_px
        self.arena_span_m = (
            float(self.fields[0]["scale"]) * 2.0 if arena_span_m is None else float(arena_span_m)
        )
        self.default_arena_width_m = float(self.fields[0]["scale"]) * 2.0
        self.default_arena_height_m = float(self.fields[1]["scale"]) * 2.0
        self._perspective: Optional[ArenaPerspective] = perspective

        self._h_shape = self._resolve_shape(self.abi["inputs"]["h_in"]["shape"])
        self._c_shape = self._resolve_shape(self.abi["inputs"]["c_in"]["shape"])
        self._neutral_obs = torch.tensor(
            [[float(field["neutral"]) for field in self.fields]] * self.batch_size,
            dtype=torch.float32,
        )

        self._lock = threading.Lock()
        self._model: Optional[torch.jit.ScriptModule] = None
        self._h_in: Optional[torch.Tensor] = None
        self._c_in: Optional[torch.Tensor] = None
        self._last_frame_id: Optional[int] = None
        self._last_action: Optional[list[float]] = None
        self._last_us_track_id: Optional[int] = None
        self._action_history: list[float] = [0.0, 0.0, 0.0]
        self._prev_commands: list[float] = [0.0, 0.0, 0.0]  # [left, right, weapon]

    def _resolve_shape(self, shape: list) -> tuple[int, ...]:
        return tuple(self.batch_size if dim == "B" else int(dim) for dim in shape)

    def _norm(self, index: int, value: float) -> float:
        """Scale and clip a raw observation value according to its manifest field spec."""
        field = self.fields[index]
        low, high = field["clip"]
        return max(low, min(high, float(value) / field["scale"]))

    def _set_obs(
        self, obs: torch.Tensor, start: int, values: tuple[float, ...] | list[float]
    ) -> None:
        for offset, value in enumerate(values):
            obs[0, start + offset] = self._norm(start + offset, value)

    def _scale_m_per_px(self, frame_w: int, frame_h: int) -> float:
        if self.meters_per_px is not None:
            return self.meters_per_px
        return self.arena_span_m / max(min(frame_w, frame_h), 1)

    def _initialize_locked(self) -> tuple[torch.jit.ScriptModule, torch.Tensor, torch.Tensor]:
        if self._model is None:
            self._model = torch.jit.load(str(self.model_path), map_location="cpu")
            self._model.eval()
        if self._h_in is None or self._c_in is None:
            self._h_in = torch.zeros(self._h_shape, dtype=torch.float32)
            self._c_in = torch.zeros(self._c_shape, dtype=torch.float32)
        return self._model, self._h_in, self._c_in

    def _reset_recurrent_locked(self) -> None:
        self._h_in = torch.zeros(self._h_shape, dtype=torch.float32)
        self._c_in = torch.zeros(self._c_shape, dtype=torch.float32)
        self._action_history = [0.0, 0.0, 0.0]
        self._prev_commands = [0.0, 0.0, 0.0]
        self._last_frame_id = None
        self._last_action = None

    def initialize(self) -> None:
        """Eagerly load the TorchScript actor and zero-initialize LSTM state."""
        with self._lock:
            self._initialize_locked()

    @property
    def perspective(self) -> Optional[ArenaPerspective]:
        with self._lock:
            return self._perspective

    def set_perspective(
        self,
        perspective: Optional[ArenaPerspective],
        *,
        reset: bool = True,
    ) -> None:
        """Install or clear the 4-corner arena perspective mapping."""
        with self._lock:
            self._perspective = perspective
            if reset:
                self._reset_recurrent_locked()
                self._last_us_track_id = None

    def load_perspective(
        self,
        path: Path = DEFAULT_PERSPECTIVE_PATH,
        *,
        reset: bool = True,
    ) -> Optional[ArenaPerspective]:
        """Load saved arena perspective calibration from JSON if present."""
        loaded = ArenaPerspective.load(path)
        self.set_perspective(loaded, reset=reset)
        return loaded

    def is_point_in_arena(self, px: float, py: float, frame_w: int, frame_h: int) -> bool:
        """Return True if camera pixel (px, py) lies within the active arena quad (or unmapped)."""
        persp = self.perspective
        if persp is None:
            return True
        return persp.for_frame_size(frame_w, frame_h).contains_image_point(px, py)

    def reset_state(self) -> None:
        """Reset LSTM hidden states and action/command history per manifest reset triggers."""
        with self._lock:
            self._reset_recurrent_locked()
            self._last_us_track_id = None

    def set_previous_drive_commands(
        self,
        left_cmd: float,
        right_cmd: float,
        weapon_cmd: Optional[float] = None,
    ) -> None:
        """Update indices 18-20 with permitted logical output commands from the safety/drive layer."""
        with self._lock:
            self._prev_commands[0] = self._norm(18, left_cmd)
            self._prev_commands[1] = self._norm(19, right_cmd)
            if weapon_cmd is not None:
                self._prev_commands[2] = self._norm(20, weapon_cmd)

    def build_observation(self, state: dict, frame_w: int, frame_h: int) -> torch.Tensor:
        """Build the 29-dim manifest observation tensor from tracker state and frame size."""
        obs = self._neutral_obs.clone()

        # Prior actor requests (15-17) and permitted drive/weapon commands (18-20).
        self._set_obs(obs, 15, self._action_history)
        self._set_obs(obs, 18, self._prev_commands)

        # Tracker confidences (21-24) and observation ages in seconds (25-26).
        for index, key in (
            (21, "own_pos_conf"),
            (22, "own_yaw_conf"),
            (23, "ref_pos_conf"),
            (24, "ref_yaw_conf"),
            (25, "own_obs_age"),
            (26, "ref_obs_age"),
        ):
            value = state.get(key)
            if value is not None:
                obs[0, index] = self._norm(index, value)

        us: Optional[TrackState] = state.get("us")
        enemy: Optional[TrackState] = state.get("enemy")
        own_age = state.get("own_obs_age")
        ref_age = state.get("ref_obs_age")

        # Track validity flags (27-28): present and within estimator stale-age window.
        own_valid = us is not None and own_age is not None and own_age <= self.max_stale_age_s
        ref_valid = enemy is not None and ref_age is not None and ref_age <= self.max_stale_age_s
        self._set_obs(obs, 27, (float(own_valid), float(ref_valid)))

        if us is None:
            return obs

        coord_frame = state.get("coord_frame", "image_px")
        w = max(frame_w, 1)
        h = max(frame_h, 1)
        persp_obj = self._perspective
        persp = persp_obj.for_frame_size(w, h) if persp_obj is not None else None

        if coord_frame == "arena_m":
            # Tracker already operates in the flat 2D arena-up plane (+X right, +Y up, CCW theta, m).
            own_x = float(us.x)
            own_y = float(us.y)
            theta_arena = float(us.theta)
            vx_arena = float(us.vx)
            vy_arena = float(us.vy)
            own_yaw_rate = float(us.yaw_rate)
        elif persp is not None:
            # Map raw camera-pixel tracker state through the homography + local Jacobian.
            own_x, own_y, theta_arena, vx_arena, vy_arena, own_yaw_rate = (
                persp.map_image_state_to_arena(
                    us.x, us.y, us.theta, us.vx, us.vy, us.yaw_rate
                )
            )
        else:
            # Fallback: convert camera image coords (+x right, +y down, CW theta) into arena-up
            # (+x right, +y up, CCW theta) with isotropic meter scaling.
            m_per_px = self._scale_m_per_px(w, h)
            own_x = (us.x - 0.5 * w) * m_per_px
            own_y = -(us.y - 0.5 * h) * m_per_px
            theta_arena = -us.theta
            vx_arena = us.vx * m_per_px
            vy_arena = -us.vy * m_per_px
            own_yaw_rate = -us.yaw_rate

        cos_a = math.cos(theta_arena)
        sin_a = math.sin(theta_arena)
        own_v_forward, own_v_lateral = _to_body(vx_arena, vy_arena, cos_a, sin_a)
        own_inverted = state.get("own_inverted", self.fields[7]["neutral"])

        # Own pose, heading-frame velocity, CCW yaw rate, and inversion flag (0-7).
        self._set_obs(
            obs,
            0,
            (own_x, own_y, sin_a, cos_a, own_v_forward, own_v_lateral, own_yaw_rate, own_inverted),
        )

        if enemy is None:
            return obs

        # Opponent relative position, heading, relative velocity, and CCW yaw rate (8-14).
        if coord_frame == "arena_m":
            enemy_x = float(enemy.x)
            enemy_y = float(enemy.y)
            enemy_theta_arena = float(enemy.theta)
            enemy_vx_arena = float(enemy.vx)
            enemy_vy_arena = float(enemy.vy)
            enemy_yaw_rate = float(enemy.yaw_rate)
        elif persp is not None:
            (
                enemy_x,
                enemy_y,
                enemy_theta_arena,
                enemy_vx_arena,
                enemy_vy_arena,
                enemy_yaw_rate,
            ) = persp.map_image_state_to_arena(
                enemy.x, enemy.y, enemy.theta, enemy.vx, enemy.vy, enemy.yaw_rate
            )
        else:
            m_per_px = self._scale_m_per_px(w, h)
            enemy_x = (enemy.x - 0.5 * w) * m_per_px
            enemy_y = -(enemy.y - 0.5 * h) * m_per_px
            enemy_theta_arena = -enemy.theta
            enemy_vx_arena = enemy.vx * m_per_px
            enemy_vy_arena = -enemy.vy * m_per_px
            enemy_yaw_rate = -enemy.yaw_rate

        dx_arena = enemy_x - own_x
        dy_arena = enemy_y - own_y
        ref_x_body, ref_y_body = _to_body(dx_arena, dy_arena, cos_a, sin_a)

        dvx_arena = enemy_vx_arena - vx_arena
        dvy_arena = enemy_vy_arena - vy_arena
        ref_dvx_body, ref_dvy_body = _to_body(dvx_arena, dvy_arena, cos_a, sin_a)

        self._set_obs(obs, 8, (ref_x_body, ref_y_body))
        if enemy.missed == 0:
            heading_delta = enemy_theta_arena - theta_arena
            self._set_obs(obs, 10, (math.sin(heading_delta), math.cos(heading_delta)))
        self._set_obs(obs, 12, (ref_dvx_body, ref_dvy_body, enemy_yaw_rate))

        return obs

    def step(
        self,
        frame_id: int,
        state: dict,
        frame_w: int,
        frame_h: int,
        previous_left_cmd: Optional[float] = None,
        previous_right_cmd: Optional[float] = None,
        previous_weapon_cmd: Optional[float] = None,
    ) -> list[float]:
        """Run the actor once per unique frame_id directly from tracker state."""
        with self._lock:
            if frame_id == self._last_frame_id and self._last_action is not None:
                return self._last_action

            us_track_id = state.get("us_track_id")
            if (
                us_track_id is not None
                and self._last_us_track_id is not None
                and us_track_id != self._last_us_track_id
            ):
                self._reset_recurrent_locked()
            if us_track_id is not None:
                self._last_us_track_id = us_track_id

            model, h_in, c_in = self._initialize_locked()

            for slot, cmd in enumerate((previous_left_cmd, previous_right_cmd, previous_weapon_cmd)):
                if cmd is not None:
                    self._prev_commands[slot] = self._norm(18 + slot, cmd)

            obs = self.build_observation(state, frame_w, frame_h)
            with torch.inference_mode():
                action, self._h_in, self._c_in = model(obs, h_in, c_in)

            self._last_frame_id = frame_id
            self._last_action = [float(value) for value in action[0].tolist()]
            self._action_history = self._last_action.copy()
            return self._last_action

    def run(
        self,
        frame_result: Optional[FrameResult],
        previous_left_cmd: Optional[float] = None,
        previous_right_cmd: Optional[float] = None,
        previous_weapon_cmd: Optional[float] = None,
    ) -> Optional[list[float]]:
        """Convenience wrapper around step() taking a FrameResult."""
        if frame_result is None:
            return None
        return self.step(
            frame_result.frame_id,
            frame_result.state,
            frame_result.frame_w,
            frame_result.frame_h,
            previous_left_cmd=previous_left_cmd,
            previous_right_cmd=previous_right_cmd,
            previous_weapon_cmd=previous_weapon_cmd,
        )


def main() -> None:
    harness = ActorHarness()
    harness.initialize()
    obs = harness._neutral_obs.clone()
    model, h_in, c_in = harness._initialize_locked()
    with torch.inference_mode():
        action, h_out, c_out = model(obs, h_in, c_in)

    print(f"obs={tuple(obs.shape)}, h_in={tuple(h_in.shape)}, c_in={tuple(c_in.shape)}")
    print(f"action={tuple(action.shape)}, h_out={tuple(h_out.shape)}, c_out={tuple(c_out.shape)}")


if __name__ == "__main__":
    main()
