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
    # state["us"] / state["enemy"] -> (x, y, theta, missed_frames) or None
"""
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

# ---------------- tuning knobs ----------------
MIN_CONF = 0.35          # ignore YOLO detections below this
MAX_DETS = 4             # only consider the N most confident detections
SIGMA_A = 1500.0         # px/s^2: how violently a robot can accelerate (raise if lag)
R_YOLO = 10.0            # px std-dev of a YOLO position measurement
R_TAG = 4.0              # px std-dev of a tag measurement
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


@dataclass
class Det:
    x: float
    y: float
    theta: float
    conf: float


class Track:
    def __init__(self, x, y, theta=None, hits=1):
        self.s = np.array([x, y, 0.0, 0.0])           # [x, y, vx, vy]
        self.P = np.diag([R_YOLO**2, R_YOLO**2, 400.0**2, 400.0**2])
        self.h = None if theta is None else np.array([math.cos(theta), math.sin(theta)])
        self.hits = hits
        self.missed = 0
        self.flips = 0

    @property
    def pos(self):
        return float(self.s[0]), float(self.s[1])

    @property
    def theta(self):
        return 0.0 if self.h is None else math.atan2(self.h[1], self.h[0])

    def set_heading(self, theta):
        """Authoritative heading from the tag: no flip logic, snap if opposite."""
        v = np.array([math.cos(theta), math.sin(theta)])
        self.flips = 0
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
        Q = SIGMA_A**2 * np.array([[d4, 0, d3, 0],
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

    def update_heading(self, theta):
        v = np.array([math.cos(theta), math.sin(theta)])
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


class RobotTracker:
    def __init__(self):
        self.us = None
        self.enemy = None
        self.t = None

    # ------------------------------------------------------------------
    def update(self, dets, tag_xy, t, tag_theta=None):
        dt = 1 / 30 if self.t is None else min(max(t - self.t, 1e-3), 0.25)
        self.t = t

        for tr in (self.us, self.enemy):
            if tr:
                tr.predict(dt)

        dets = sorted((d for d in dets if d.conf >= MIN_CONF),
                      key=lambda d: -d.conf)[:MAX_DETS]
        used = set()
        tag_seen = tag_xy is not None

        # 1. The tag is the only thing that really knows who "us" is.
        if tag_seen:
            us_born = self.us is None
            if us_born:
                self.us = Track(tag_xy[0], tag_xy[1], theta=tag_theta, hits=CONFIRM_HITS)
            else:
                self.us.update(tag_xy[0], tag_xy[1], R_TAG)
            if tag_theta is not None:
                self.us.set_heading(tag_theta)
            if dets:
                j = min(range(len(dets)),
                        key=lambda i: math.hypot(dets[i].x - tag_xy[0], dets[i].y - tag_xy[1]))
                if math.hypot(dets[j].x - tag_xy[0], dets[j].y - tag_xy[1]) < TAG_CLAIM_PX:
                    used.add(j)
                    if tag_theta is None:                    # only trust YOLO heading without the tag
                        self.us.update_heading(dets[j].theta)
            # An "enemy" that was really us before we knew our identity.
            if us_born and self.enemy is not None:
                if math.hypot(self.enemy.s[0] - tag_xy[0], self.enemy.s[1] - tag_xy[1]) < TAG_CLAIM_PX:
                    self.enemy = None

        # 2. Associate leftover detections with whichever tracks still need one.
        tracks = [tr for tr in ((None if tag_seen else self.us), self.enemy) if tr]
        free = [i for i in range(len(dets)) if i not in used]
        match = self._match(tracks, free, dets)
        for k, tr in enumerate(tracks):
            c = match.get(k)
            if c is None:
                tr.missed += 1
            else:
                d = dets[c]
                tr.update(d.x, d.y, R_YOLO)
                tr.update_heading(d.theta)
                used.add(c)
        if tag_seen and self.us:
            self.us.missed = 0

        # 3. Spawn an enemy from an unexplained detection.
        if self.enemy is None:
            for i in range(len(dets)):
                if i in used:
                    continue
                d = dets[i]
                if self.us is None or math.hypot(d.x - self.us.s[0], d.y - self.us.s[1]) > MIN_SEPARATION:
                    self.enemy = Track(d.x, d.y, d.theta)
                    break

        # 4. Drop dead tracks.
        if self.enemy and (self.enemy.missed > MAX_MISSED_ENEMY or
                           (self.enemy.hits < CONFIRM_HITS and self.enemy.missed > 2)):
            self.enemy = None
        if self.us and self.us.missed > MAX_MISSED_US:
            self.us = None

        return self.state()

    # ------------------------------------------------------------------
    @staticmethod
    def _match(tracks, free, dets):
        """Best assignment of detections to <=2 tracks (brute force is fine)."""
        gates = [min(GATE_BASE + GATE_GROWTH * tr.missed, GATE_MAX) for tr in tracks]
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

    def state(self):
        out = {}
        for name in ("us", "enemy"):
            tr = getattr(self, name)
            if tr is not None and tr.hits >= CONFIRM_HITS:
                x, y = tr.pos
                out[name] = (x, y, tr.theta, tr.missed)
            else:
                out[name] = None
        return out