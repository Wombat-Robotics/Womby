"""
perspective.py - 4-corner arena perspective mapping (homography) between camera
image pixels and the flat 2D arena plane (meters, +X right, +Y up, origin at center)
that the actor model operates in.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARENA_SPAN_M = 1.2192  # 4 ft (2 * 0.6096 m from model_manifest.json)
DEFAULT_PERSPECTIVE_PATH = REPO_ROOT / "arena_perspective.json"
CORNER_LABELS: tuple[str, str, str, str] = ("TL", "TR", "BR", "BL")
MIN_QUAD_AREA_PX2 = 100.0


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _polygon_area_signed(pts: np.ndarray) -> float:
    """Signed area of a 2D polygon. Positive for clockwise in image coords (+y down)."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _edge_cross_products(pts: np.ndarray) -> list[float]:
    edges = np.roll(pts, -1, axis=0) - pts
    return [_cross2d(edges[i], edges[(i + 1) % 4]) for i in range(4)]


def normalize_quad_corners(corners: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """
    Validate and normalize 4 arena corner points into clockwise image-space order
    [TL, TR, BR, BL] (positive signed area in image coords where +y points down).

    - Preserves user's chosen starting corner / rotation if already convex CW.
    - Reverses [P1, P2, P3] if convex CCW so handedness is never mirrored.
    - Untangles a simple self-intersecting click order (e.g. TL, TR, BL, BR) around
      the centroid if the 4 points form a strictly convex hull.
    """
    pts = np.asarray(corners, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected 4 corner points of shape (4, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Arena corners must be finite numbers")

    crosses = _edge_cross_products(pts)
    if all(c > 1e-6 for c in crosses):
        ordered = pts.copy()
    elif all(c < -1e-6 for c in crosses):
        # Keep P0 as TL and reverse winding so screen order is clockwise (unmirrored).
        ordered = pts[[0, 3, 2, 1]].copy()
    else:
        # Attempt to untangle self-intersecting order by angular sort around centroid.
        centroid = np.mean(pts, axis=0)
        angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
        order = np.argsort(angles)  # ascending atan2 is clockwise in image (+y down)
        ordered = pts[order].copy()
        # Rotate sorted quad so the vertex matching original P0 stays first (TL).
        p0_pos = int(np.where(order == 0)[0][0])
        ordered = np.roll(ordered, -p0_pos, axis=0)
        crosses = _edge_cross_products(ordered)
        if not all(c > 1e-6 for c in crosses):
            raise ValueError("Arena corners must form a strictly convex quadrilateral")

    area = _polygon_area_signed(ordered)
    if area < MIN_QUAD_AREA_PX2:
        raise ValueError(
            f"Arena quadrilateral area is too small ({area:.1f} px^2); corners must be distinct"
        )
    return ordered


def _solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve exact 3x3 float64 homography mapping src (4,2) -> dst (4,2)."""
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        sx, sy = float(src[i, 0]), float(src[i, 1])
        dx, dy = float(dst[i, 0]), float(dst[i, 1])
        A[2 * i] = [sx, sy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dx * sy]
        b[2 * i] = dx
        A[2 * i + 1] = [0.0, 0.0, 0.0, sx, sy, 1.0, -dy * sx, -dy * sy]
        b[2 * i + 1] = dy

    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Degenerate arena corners: homography is singular") from exc

    H = np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("Degenerate arena corners: homography determinant is near zero")

    # Normalize sign so projective w > 0 across the quadrilateral interior.
    centroid = np.mean(src, axis=0)
    w_center = H[2, 0] * centroid[0] + H[2, 1] * centroid[1] + H[2, 2]
    if w_center < 0.0:
        H = -H

    ws = H[2, 0] * src[:, 0] + H[2, 1] * src[:, 1] + H[2, 2]
    if np.any(ws <= 1e-6):
        raise ValueError("Degenerate arena corners: projective denominator is non-positive")
    return H


class ArenaPerspective:
    """
    Immutable 4-corner perspective calibration between camera image pixels and the
    flat 2D arena plane (meters, origin at center, +X right, +Y up, CCW angles).

    Corner order in image space (clockwise on screen):
      0: TL -> (-arena_width_m / 2, +arena_height_m / 2)
      1: TR -> (+arena_width_m / 2, +arena_height_m / 2)
      2: BR -> (+arena_width_m / 2, -arena_height_m / 2)
      3: BL -> (-arena_width_m / 2, -arena_height_m / 2)
    """

    def __init__(
        self,
        corners: Sequence[Sequence[float]] | np.ndarray,
        arena_width_m: float = DEFAULT_ARENA_SPAN_M,
        arena_height_m: float = DEFAULT_ARENA_SPAN_M,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> None:
        width_m = float(arena_width_m)
        height_m = float(arena_height_m)
        if not (math.isfinite(width_m) and width_m > 0.0):
            raise ValueError(f"arena_width_m must be positive and finite, got {arena_width_m}")
        if not (math.isfinite(height_m) and height_m > 0.0):
            raise ValueError(f"arena_height_m must be positive and finite, got {arena_height_m}")

        self.arena_width_m: float = width_m
        self.arena_height_m: float = height_m
        self.half_width_m: float = width_m * 0.5
        self.half_height_m: float = height_m * 0.5

        if frame_size is not None:
            fw, fh = int(frame_size[0]), int(frame_size[1])
            if fw <= 0 or fh <= 0:
                raise ValueError(f"frame_size dimensions must be positive, got {frame_size}")
            self.frame_size: Optional[tuple[int, int]] = (fw, fh)
        else:
            self.frame_size = None

        self.corners: np.ndarray = normalize_quad_corners(corners)
        self.corners.setflags(write=False)

        self.arena_corners_m: np.ndarray = np.array(
            [
                [-self.half_width_m, self.half_height_m],   # TL
                [self.half_width_m, self.half_height_m],    # TR
                [self.half_width_m, -self.half_height_m],   # BR
                [-self.half_width_m, -self.half_height_m],  # BL
            ],
            dtype=np.float64,
        )
        self.arena_corners_m.setflags(write=False)

        self.H_img_to_arena: np.ndarray = _solve_homography(self.corners, self.arena_corners_m)
        self.H_img_to_arena.setflags(write=False)
        self.H_arena_to_img: np.ndarray = np.linalg.inv(self.H_img_to_arena)
        self.H_arena_to_img.setflags(write=False)

        # Precompute edge vectors for fast half-plane inside-quad tests.
        self._edges: np.ndarray = np.roll(self.corners, -1, axis=0) - self.corners
        self._edges.setflags(write=False)

    # ------------------------------------------------------------------
    # Resolution adaptation & corner edits
    # ------------------------------------------------------------------
    def for_frame_size(self, frame_w: int, frame_h: int) -> ArenaPerspective:
        """Return a perspective scaled to (frame_w, frame_h) if original frame_size differs."""
        if (
            self.frame_size is None
            or frame_w <= 0
            or frame_h <= 0
            or self.frame_size == (frame_w, frame_h)
        ):
            return self
        sx = frame_w / float(self.frame_size[0])
        sy = frame_h / float(self.frame_size[1])
        scaled = np.empty((4, 2), dtype=np.float64)
        scaled[:, 0] = self.corners[:, 0] * sx
        scaled[:, 1] = self.corners[:, 1] * sy
        return ArenaPerspective(
            scaled,
            arena_width_m=self.arena_width_m,
            arena_height_m=self.arena_height_m,
            frame_size=(frame_w, frame_h),
        )

    def with_corner(self, index: int, x: float, y: float) -> ArenaPerspective:
        """Return a new ArenaPerspective with one corner moved to (x, y)."""
        if not (0 <= index < 4):
            raise IndexError(f"Corner index must be 0..3, got {index}")
        updated = self.corners.copy()
        updated[index, 0] = float(x)
        updated[index, 1] = float(y)
        # During drag, enforce strict convexity WITHOUT silently reordering corners
        # so handles never jump between indices mid-drag.
        crosses = _edge_cross_products(updated)
        if not all(c > 1e-6 for c in crosses):
            raise ValueError("Moving corner would make the arena non-convex")
        return ArenaPerspective(
            updated,
            arena_width_m=self.arena_width_m,
            arena_height_m=self.arena_height_m,
            frame_size=self.frame_size,
        )

    def with_dimensions(self, arena_width_m: float, arena_height_m: float) -> ArenaPerspective:
        """Return a new ArenaPerspective with updated physical arena dimensions."""
        return ArenaPerspective(
            self.corners,
            arena_width_m=arena_width_m,
            arena_height_m=arena_height_m,
            frame_size=self.frame_size,
        )

    def rotated_90(self, clockwise: bool = True) -> ArenaPerspective:
        """Cycle the 4 corner assignments by 90 degrees to reorient arena +X/+Y."""
        # Moving TL->TR->BR->BL rotates the mapped arena frame 90 deg CCW or CW.
        rolled = np.roll(self.corners, 1 if clockwise else -1, axis=0)
        return ArenaPerspective(
            rolled,
            arena_width_m=self.arena_height_m,
            arena_height_m=self.arena_width_m,
            frame_size=self.frame_size,
        )

    # ------------------------------------------------------------------
    # Containment & coordinate projection
    # ------------------------------------------------------------------
    def contains_image_point(self, px: float, py: float, eps_px: float = 1e-6) -> bool:
        """Return True iff camera pixel (px, py) lies inside or on the defined arena quad."""
        if not (math.isfinite(px) and math.isfinite(py)):
            return False
        # Convex CW polygon in image space: point is inside iff e_i x (p - p_i) >= 0 for all i.
        for i in range(4):
            ex = float(self._edges[i, 0])
            ey = float(self._edges[i, 1])
            dx = px - float(self.corners[i, 0])
            dy = py - float(self.corners[i, 1])
            if ex * dy - ey * dx < -eps_px:
                return False
        H = self.H_img_to_arena
        w = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
        return w > 1e-6

    def contains_arena_point(self, x_m: float, y_m: float, margin_m: float = 0.0) -> bool:
        """Return True iff flat-plane point (x_m, y_m) lies within the arena bounds."""
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            return False
        return (
            abs(x_m) <= self.half_width_m + margin_m
            and abs(y_m) <= self.half_height_m + margin_m
        )

    def image_to_arena(self, px: float, py: float) -> tuple[float, float]:
        """Project a single camera pixel (px, py) to flat 2D arena meters (x_m, y_m)."""
        H = self.H_img_to_arena
        w = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
        if abs(w) < 1e-9:
            raise ValueError("Point lies on the projective horizon")
        x_m = float((H[0, 0] * px + H[0, 1] * py + H[0, 2]) / w)
        y_m = float((H[1, 0] * px + H[1, 1] * py + H[1, 2]) / w)
        return x_m, y_m

    def image_to_arena_batch(self, pts: np.ndarray) -> np.ndarray:
        """Project an (N, 2) array of camera pixels to (N, 2) flat 2D arena meters."""
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(arr) == 0:
            return np.empty((0, 2), dtype=np.float64)
        ones = np.ones((len(arr), 1), dtype=np.float64)
        hom = np.hstack([arr, ones]) @ self.H_img_to_arena.T
        w = hom[:, 2:3]
        return hom[:, :2] / w

    def arena_to_image(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project a flat 2D arena point (x_m, y_m) back to camera pixels (px, py)."""
        H = self.H_arena_to_img
        w = float(H[2, 0] * x_m + H[2, 1] * y_m + H[2, 2])
        if abs(w) < 1e-9:
            raise ValueError("Arena point lies on inverse projective horizon")
        px = float((H[0, 0] * x_m + H[0, 1] * y_m + H[0, 2]) / w)
        py = float((H[1, 0] * x_m + H[1, 1] * y_m + H[1, 2]) / w)
        return px, py

    def jacobian_img_to_arena(self, px: float, py: float) -> np.ndarray:
        """Analytic 2x2 Jacobian d(x_m, y_m) / d(px, py) at camera pixel (px, py)."""
        H = self.H_img_to_arena
        w = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
        if abs(w) < 1e-9:
            raise ValueError("Point lies on the projective horizon")
        x_m = float((H[0, 0] * px + H[0, 1] * py + H[0, 2]) / w)
        y_m = float((H[1, 0] * px + H[1, 1] * py + H[1, 2]) / w)
        inv_w = 1.0 / w
        return np.array(
            [
                [(H[0, 0] - x_m * H[2, 0]) * inv_w, (H[0, 1] - x_m * H[2, 1]) * inv_w],
                [(H[1, 0] - y_m * H[2, 0]) * inv_w, (H[1, 1] - y_m * H[2, 1]) * inv_w],
            ],
            dtype=np.float64,
        )

    def map_keypoints_to_arena(
        self, fx: float, fy: float, bx: float, by: float
    ) -> tuple[float, float, float]:
        """
        Map YOLO front (fx, fy) and back (bx, by) keypoints into flat 2D arena
        meters and return (cx_m, cy_m, theta_arena_rad).
        """
        H = self.H_img_to_arena
        wf = float(H[2, 0] * fx + H[2, 1] * fy + H[2, 2])
        wb = float(H[2, 0] * bx + H[2, 1] * by + H[2, 2])
        if wf > 1e-6 and wb > 1e-6:
            fx_m = float((H[0, 0] * fx + H[0, 1] * fy + H[0, 2]) / wf)
            fy_m = float((H[1, 0] * fx + H[1, 1] * fy + H[1, 2]) / wf)
            bx_m = float((H[0, 0] * bx + H[0, 1] * by + H[0, 2]) / wb)
            by_m = float((H[1, 0] * bx + H[1, 1] * by + H[1, 2]) / wb)
            cx_m = 0.5 * (fx_m + bx_m)
            cy_m = 0.5 * (fy_m + by_m)
            dx = fx_m - bx_m
            dy = fy_m - by_m
            if dx * dx + dy * dy > 1e-12:
                return cx_m, cy_m, math.atan2(dy, dx)

        # Fallback: transform center and image-space heading vector via local Jacobian.
        cx_px = 0.5 * (fx + bx)
        cy_px = 0.5 * (fy + by)
        theta_img = math.atan2(fy - by, fx - bx)
        cx_m, cy_m = self.image_to_arena(cx_px, cy_px)
        J = self.jacobian_img_to_arena(cx_px, cy_px)
        v = J @ np.array([math.cos(theta_img), math.sin(theta_img)], dtype=np.float64)
        return cx_m, cy_m, math.atan2(float(v[1]), float(v[0]))

    def map_tag_corners_to_arena(
        self,
        corners_list: Sequence[np.ndarray],
        tag_theta_offset: float = math.pi * 0.5,
    ) -> tuple[float, float, float]:
        """
        Map one or more ArUco markers (each 4 image corners TL, TR, BR, BL) into
        flat 2D arena meters and return (mean_x_m, mean_y_m, circular_mean_theta_arena).

        In image coordinates (+y down), adding +tag_theta_offset rotates clockwise.
        In arena-up coordinates (+y up, right-handed), the same physical direction
        is obtained by subtracting tag_theta_offset.
        """
        if not corners_list:
            raise ValueError("corners_list must be non-empty")

        sum_x = 0.0
        sum_y = 0.0
        sum_cos = 0.0
        sum_sin = 0.0
        for corner in corners_list:
            pts_img = np.asarray(corner, dtype=np.float64).reshape(4, 2)
            pts_m = self.image_to_arena_batch(pts_img)
            sum_x += float(np.mean(pts_m[:, 0]))
            sum_y += float(np.mean(pts_m[:, 1]))
            v = pts_m[1] - pts_m[0]  # TL -> TR edge in flat arena meters
            ang = math.atan2(float(v[1]), float(v[0])) - tag_theta_offset
            sum_cos += math.cos(ang)
            sum_sin += math.sin(ang)

        n = float(len(corners_list))
        return sum_x / n, sum_y / n, math.atan2(sum_sin, sum_cos)

    def map_image_state_to_arena(
        self,
        px: float,
        py: float,
        theta_img: float,
        vx_img: float,
        vy_img: float,
        yaw_rate_img: float,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Transform a full robot kinematic state from camera pixels (+x right, +y down)
        into flat 2D arena meters (+X right, +Y up, CCW angles) via homography + Jacobian.
        """
        x_m, y_m = self.image_to_arena(px, py)
        J = self.jacobian_img_to_arena(px, py)

        u = np.array([math.cos(theta_img), math.sin(theta_img)], dtype=np.float64)
        Ju = J @ u
        ju_norm2 = float(Ju[0] * Ju[0] + Ju[1] * Ju[1])
        theta_arena = math.atan2(float(Ju[1]), float(Ju[0])) if ju_norm2 > 1e-18 else -theta_img

        vel_m = J @ np.array([vx_img, vy_img], dtype=np.float64)
        vx_m, vy_m = float(vel_m[0]), float(vel_m[1])

        det_J = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
        yaw_rate_arena = (det_J / ju_norm2) * yaw_rate_img if ju_norm2 > 1e-18 else -yaw_rate_img
        return x_m, y_m, theta_arena, vx_m, vy_m, yaw_rate_arena

    def grid_lines_in_image(
        self, subdivisions: int = 4
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Return interior grid line endpoints projected into camera image pixels."""
        lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
        if subdivisions < 2:
            return lines
        hw, hh = self.half_width_m, self.half_height_m
        for i in range(1, subdivisions):
            frac = i / float(subdivisions)
            x = -hw + frac * self.arena_width_m
            y = -hh + frac * self.arena_height_m
            lines.append((self.arena_to_image(x, -hh), self.arena_to_image(x, hh)))
            lines.append((self.arena_to_image(-hw, y), self.arena_to_image(hw, y)))
        return lines

    # ------------------------------------------------------------------
    # JSON persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "corners": [[float(pt[0]), float(pt[1])] for pt in self.corners],
            "arena_width_m": self.arena_width_m,
            "arena_height_m": self.arena_height_m,
            "frame_size": list(self.frame_size) if self.frame_size is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArenaPerspective:
        frame_size_raw = data.get("frame_size")
        frame_size = (
            (int(frame_size_raw[0]), int(frame_size_raw[1]))
            if frame_size_raw is not None and len(frame_size_raw) == 2
            else None
        )
        return cls(
            corners=data["corners"],
            arena_width_m=float(data.get("arena_width_m", DEFAULT_ARENA_SPAN_M)),
            arena_height_m=float(data.get("arena_height_m", DEFAULT_ARENA_SPAN_M)),
            frame_size=frame_size,
        )

    def save(self, path: Path = DEFAULT_PERSPECTIVE_PATH) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_PERSPECTIVE_PATH) -> Optional[ArenaPerspective]:
        src_path = Path(path)
        if not src_path.exists():
            return None
        data = json.loads(src_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
