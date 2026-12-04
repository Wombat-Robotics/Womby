"""
tracker.py - track exactly two robots ("us" = tagged, "enemy" = untagged)
from noisy YOLO detections plus flickery ArUco tag sightings.

All positions are in camera-frame pixels, time in seconds.

Usage:
    tracker = RobotTracker()
    ...each frame...
    dets = [Det(cx, cy, theta_rad, conf), ...]   # from YOLO
    tag_xy = (x, y) or None                      # mean ArUco center, if seen
    state = tracker.update(dets, tag_xy, time.perf_counter())
    # state["us"] / state["enemy"] -> TrackState or None
    # vx/vy are Kalman-filtered pixel velocities in pixels per second.
    # yaw_rate is the smoothed heading change in radians per second.
"""
import math
from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np

# ---------------- tuning knobs (camera pixel defaults) ----------------
MIN_CONF = 0.35          # ignore YOLO detections below this
MAX_DETS = 4             # only consider the N most confident detections
SIGMA_A = 1500.0         # px/s^2: how violently a robot can accelerate (raise if lag)
R_YOLO = 10.0            # px std-dev of a YOLO position measurement
R_TAG = 4.0              # px std-dev of a tag measurement
INIT_VEL_STD = 400.0     # px/s initial velocity std-dev
TAG_CLAIM_PX = 60.0      # YOLO detection this close to the tag is "us"
GATE_BASE = 70.0         # px: how far a detection may be from a prediction
GATE_GROWTH = 25.0       # px added per missed frame (track gets more forgiving)
GATE_MAX = 250.0
MIN_SEPARATION = 40.0    # don't spawn an enemy on top of us
CONFIRM_HITS = 3         # updates before a track is shown
MAX_MISSED_ENEMY = 45    # frames of coasting before the enemy is dropped
MAX_MISSED_US = 120
FLIP_FRAMES = 4          # a 180-degree heading flip must persist this long
HEADING_ALPHA = 0.3      # heading smoothing (0..1, higher = more responsive)
TAG_HEADING_ALPHA = 0.5  # tag heading smoothing (tag is reliable, so respond fast)
ORIENTATION_DEBOUNCE_FRAMES = 2


@dataclass(frozen=True)
class TrackerConfig:
    """Coordinate-frame-aware Kalman and gating parameters."""

    coord_frame: str = "image_px"
    sigma_a: float = SIGMA_A
    r_yolo: float = R_YOLO
    r_tag: float = R_TAG
    init_vel_std: float = INIT_VEL_STD
    tag_claim_dist: float = TAG_CLAIM_PX
    gate_base: float = GATE_BASE
    gate_growth: float = GATE_GROWTH
    gate_max: float = GATE_MAX
    min_separation: float = MIN_SEPARATION


PIXEL_TRACKER_CONFIG = TrackerConfig()

# Physical meter-space parameters for perspective-rectified flat 2D arena tracking
# (arena-up frame: +X right, +Y up, origin at arena center, CCW theta).
ARENA_METER_TRACKER_CONFIG = TrackerConfig(
    coord_frame="arena_m",
    sigma_a=3.0,
    r_yolo=0.018,
    r_tag=0.006,
    init_vel_std=1.0,
    tag_claim_dist=0.12,
    gate_base=0.15,
    gate_growth=0.045,
    gate_max=0.50,
    min_separation=0.07,
)


@dataclass
class Det:
    x: float
    y: float
    theta: float
    conf: float


@dataclass(frozen=True)
class TrackState:
    x: float
    y: float
    theta: float
    missed: int
    vx: float
    vy: float
    yaw_rate: float


class Track:
    def __init__(self, x, y, theta=None, hits=1, config: TrackerConfig = PIXEL_TRACKER_CONFIG):
        self.config = config
        self.s = np.array([x, y, 0.0, 0.0], dtype=np.float64)  # [x, y, vx, vy]
        self.P = np.diag([
            config.r_yolo**2,
            config.r_yolo**2,
            config.init_vel_std**2,
            config.init_vel_std**2,
        ])
        self.h = None if theta is None else np.array([math.cos(theta), math.sin(theta)])
        self.hits = hits
        self.missed = 0
        self.flips = 0
        self.yaw_rate = 0.0
        self._last_heading = theta

    @property
    def pos(self):
        return float(self.s[0]), float(self.s[1])

    @property
    def theta(self):
        return 0.0 if self.h is None else math.atan2(self.h[1], self.h[0])

    def set_heading(self, theta, dt=None):
        """Authoritative heading from the tag: no flip logic, snap if opposite."""
        v = np.array([math.cos(theta), math.sin(theta)])
        self.flips = 0
        if dt is not None:
            self._update_yaw_rate(theta, dt)
        if self.h is None or float(v @ self.h) < 0:
            self.h = v
            return
        h = (1 - TAG_HEADING_ALPHA) * self.h + TAG_HEADING_ALPHA * v
        n = np.linalg.norm(h)
        self.h = h / n if n > 1e-6 else v

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        d2, d3, d4 = dt**2, dt**3 / 2, dt**4 / 4
        Q = self.config.sigma_a**2 * np.array([[d4, 0, d3, 0],
                                               [0, d4, 0, d3],
                                               [d3, 0, d2, 0],
                                               [0, d3, 0, d2]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

    def update(self, zx, zy, r):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        S = H @ self.P @ H.T + (r**2) * np.eye(2)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.array([zx, zy]) - H @ self.s)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1
        self.missed = 0

    def update_heading(self, theta, dt=None):
        v = np.array([math.cos(theta), math.sin(theta)])
        if dt is not None:
            self._update_yaw_rate(theta, dt)
        if self.h is None:
            self.h = v
            return
        if float(v @ self.h) < 0:
            # Looks like front/back swapped (or a bad frame). Only believe it
            # if it persists.
            self.flips += 1
            if self.flips < FLIP_FRAMES:
                return
            self.h = v
            self.flips = 0
            return
        self.flips = 0
        h = (1 - HEADING_ALPHA) * self.h + HEADING_ALPHA * v
        n = np.linalg.norm(h)
        self.h = h / n if n > 1e-6 else v

    def _update_yaw_rate(self, theta, dt):
        if self._last_heading is not None and dt > 0:
            delta = (theta - self._last_heading + math.pi) % (2.0 * math.pi) - math.pi
            measured = delta / dt
            self.yaw_rate = (1.0 - HEADING_ALPHA) * self.yaw_rate + HEADING_ALPHA * measured
        self._last_heading = theta


class RobotTracker:
    def __init__(self, config: Optional[TrackerConfig] = None):
        self.config = PIXEL_TRACKER_CONFIG if config is None else config
        self.us = None
        self.enemy = None
        self.t = None
        self._us_track_id = 0
        self._own_last_obs_time = None
        self._enemy_last_obs_time = None
        self._orientation_confirmed = False
        self._orientation_candidate = False
        self._orientation_candidate_frames = 0
        self.own_pos_conf = 0.0
        self.own_yaw_conf = 0.0
        self.enemy_pos_conf = 0.0
        self.enemy_yaw_conf = 0.0

    # ------------------------------------------------------------------
    def update(self, dets, tag_xy, t, tag_theta=None, tag_ids=None):
        cfg = self.config
        dt = 1 / 30 if self.t is None else min(max(t - self.t, 1e-3), 0.25)
        self.t = t
        self.update_orientation(tag_ids)
        self.own_pos_conf = 0.0
        self.own_yaw_conf = 0.0
        self.enemy_pos_conf = 0.0
        self.enemy_yaw_conf = 0.0

        for tr in (self.us, self.enemy):
            if tr:
                tr.predict(dt)

        dets = sorted((d for d in dets if d.conf >= MIN_CONF),
                      key=lambda d: -d.conf)[:MAX_DETS]
        used = set()
        tag_seen = tag_xy is not None

        # 1. The tag is the only thing that really knows who "us" is.
        if tag_seen:
            self.own_pos_conf = 1.0
            self._own_last_obs_time = t
            us_born = self.us is None
            if us_born:
                self.us = Track(tag_xy[0], tag_xy[1], theta=tag_theta, hits=CONFIRM_HITS, config=cfg)
                self._us_track_id += 1
            else:
                self.us.update(tag_xy[0], tag_xy[1], cfg.r_tag)
            if tag_theta is not None:
                self.us.set_heading(tag_theta, dt)
                self.own_yaw_conf = 1.0
            if dets:
                j = min(range(len(dets)),
                        key=lambda i: math.hypot(dets[i].x - tag_xy[0], dets[i].y - tag_xy[1]))
                if math.hypot(dets[j].x - tag_xy[0], dets[j].y - tag_xy[1]) < cfg.tag_claim_dist:
                    used.add(j)
                    if tag_theta is None:                    # only trust YOLO heading without the tag
                        self.us.update_heading(dets[j].theta, dt)
                        self.own_yaw_conf = dets[j].conf
            # An "enemy" that was really us before we knew our identity.
            if us_born and self.enemy is not None:
                if math.hypot(self.enemy.s[0] - tag_xy[0], self.enemy.s[1] - tag_xy[1]) < cfg.tag_claim_dist:
                    self.enemy = None
                    self._enemy_last_obs_time = None

        # 2. Associate leftover detections with whichever tracks still need one.
        tracks = [tr for tr in ((None if tag_seen else self.us), self.enemy) if tr]
        free = [i for i in range(len(dets)) if i not in used]
        match = self._match(tracks, free, dets, cfg)
        for k, tr in enumerate(tracks):
            c = match.get(k)
            if c is None:
                tr.missed += 1
            else:
                d = dets[c]
                tr.update(d.x, d.y, cfg.r_yolo)
                tr.update_heading(d.theta, dt)
                if tr is self.us:
                    self.own_pos_conf = d.conf
                    self._own_last_obs_time = t
                    if tag_theta is None:
                        self.own_yaw_conf = d.conf
                elif tr is self.enemy:
                    self.enemy_pos_conf = d.conf
                    self.enemy_yaw_conf = d.conf
                    self._enemy_last_obs_time = t
                used.add(c)
        if tag_seen and self.us:
            self.us.missed = 0

        # 3. Spawn an enemy from an unexplained detection.
        if self.enemy is None:
            for i in range(len(dets)):
                if i in used:
                    continue
                d = dets[i]
                if self.us is None or math.hypot(d.x - self.us.s[0], d.y - self.us.s[1]) > cfg.min_separation:
                    self.enemy = Track(d.x, d.y, d.theta, config=cfg)
                    self._enemy_last_obs_time = t
                    break

        # 4. Drop dead tracks.
        if self.enemy and (self.enemy.missed > MAX_MISSED_ENEMY or
                           (self.enemy.hits < CONFIRM_HITS and self.enemy.missed > 2)):
            self.enemy = None
            self._enemy_last_obs_time = None
        if self.us and self.us.missed > MAX_MISSED_US:
            self.us = None
            self._own_last_obs_time = None

        return self.state(t)

    def update_orientation(self, tag_ids):
        """Debounce upright/inverted orientation from the majority of seen tags."""
        if not tag_ids:
            return

        upright_count = sum(1 for tag_id in tag_ids if 0 <= tag_id <= 3)
        inverted_count = sum(1 for tag_id in tag_ids if 4 <= tag_id <= 7)

        if inverted_count > upright_count:
            candidate = True
        else:
            candidate = False

        if candidate == self._orientation_candidate:
            self._orientation_candidate_frames += 1
        else:
            self._orientation_candidate = candidate
            self._orientation_candidate_frames = 1

        if self._orientation_candidate_frames >= ORIENTATION_DEBOUNCE_FRAMES:
            self._orientation_confirmed = candidate

    # ------------------------------------------------------------------
    @staticmethod
    def _match(tracks, free, dets, cfg: TrackerConfig = PIXEL_TRACKER_CONFIG):
        """Best assignment of detections to <=2 tracks (brute force is fine)."""
        gates = [min(cfg.gate_base + cfg.gate_growth * tr.missed, cfg.gate_max) for tr in tracks]
        best, best_cost = {}, float("inf")
        for combo in product(free + [None], repeat=len(tracks)):
            picked = [c for c in combo if c is not None]
            if len(picked) != len(set(picked)):
                continue
            cost, ok = 0.0, True
            for tr, g, c in zip(tracks, gates, combo):
                if c is None:
                    cost += g          # not matching costs the gate, so matches win if closer
                else:
                    d = math.hypot(dets[c].x - tr.s[0], dets[c].y - tr.s[1])
                    if d > g:
                        ok = False
                        break
                    cost += d
            if ok and cost < best_cost:
                best_cost, best = cost, dict(enumerate(combo))
        return best

    def state(self, now=None):
        if now is None:
            now = self.t

        out = {}
        for name in ("us", "enemy"):
            tr = getattr(self, name)
            if tr is not None and tr.hits >= CONFIRM_HITS:
                x, y = tr.pos
                vx, vy = tr.s[2], tr.s[3]
                out[name] = TrackState(
                    x=x,
                    y=y,
                    theta=tr.theta,
                    missed=tr.missed,
                    vx=float(vx),
                    vy=float(vy),
                    yaw_rate=float(tr.yaw_rate),
                )
            else:
                out[name] = None
        out["coord_frame"] = self.config.coord_frame
        out["us_track_id"] = self._us_track_id
        out["own_inverted"] = 1.0 if self._orientation_confirmed else 0.0
        out["own_pos_conf"] = self.own_pos_conf
        out["own_yaw_conf"] = self.own_yaw_conf
        out["ref_pos_conf"] = self.enemy_pos_conf
        out["ref_yaw_conf"] = self.enemy_yaw_conf
        out["own_obs_age"] = (
            None
            if self._own_last_obs_time is None
            else max(0.0, now - self._own_last_obs_time)
        )
        out["ref_obs_age"] = (
            None
            if self._enemy_last_obs_time is None
            else max(0.0, now - self._enemy_last_obs_time)
        )
        return out