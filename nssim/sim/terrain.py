"""Ground under the robots: the field's platform and ramps (or a made-up highland), so a robot can
drive up a ramp and stand on high ground, its chassis tilted with the slope under it.

Heights are world z of the drivable surface on a grid, smoothed over a robot's footprint (its wheels
bridge the kink at the foot and top of a ramp); the slope is that smoothed surface's gradient.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from .assets import TrAssets

# Field elements a robot can drive on (their upward-facing surfaces).
DRIVABLE = [
    "2026_ARC_3v3_long_ramp_and_platform.gltf",
    "2026_ARC_3v3_small_ramp_right.gltf",
    "2026_ARC_3v3_small_ramp_left.gltf",
]
RES = 0.05  # grid spacing, m
FOOTPRINT = 0.4  # a robot's wheelbase, m: the surface is averaged over a square this wide


@dataclass
class Terrain:
    x0: float  # grid origin (cell 0, 0), m
    y0: float
    heights: np.ndarray  # (nx, ny) world z of the surface, already smoothed
    name: str = "terrain"
    raw: np.ndarray | None = None  # the same before smoothing (what blocks a line of sight)

    def _cell(self, xy) -> tuple[int, int, float, float]:
        fx = (float(xy[0]) - self.x0) / RES
        fy = (float(xy[1]) - self.y0) / RES
        nx, ny = self.heights.shape
        fx = min(max(fx, 0.0), nx - 1.001)
        fy = min(max(fy, 0.0), ny - 1.001)
        i, j = int(fx), int(fy)
        return i, j, fx - i, fy - j

    def height(self, xy) -> float:
        return self._sample(self.heights, xy)

    def raw_height(self, xy) -> float:
        return self._sample(self.heights if self.raw is None else self.raw, xy)

    def _sample(self, h: np.ndarray, xy) -> float:
        i, j, u, v = self._cell(xy)
        return float((1 - u) * (1 - v) * h[i, j] + u * (1 - v) * h[i + 1, j] + (1 - u) * v * h[i, j + 1] + u * v * h[i + 1, j + 1])

    def gradient(self, xy) -> np.ndarray:
        """dz/dx, dz/dy of the (smoothed) surface."""
        d = RES
        x, y = float(xy[0]), float(xy[1])
        return np.array([(self.height([x + d, y]) - self.height([x - d, y])) / (2 * d),
                         (self.height([x, y + d]) - self.height([x, y - d])) / (2 * d)])

    def pose(self, xy) -> tuple[float, np.ndarray]:
        """Ground height under xy and the chassis rotation that tilts world up onto the ground's normal."""
        return self.height(xy), tilt_from_gradient(self.gradient(xy))

    @staticmethod
    def flat(floor_z: float) -> "Terrain":
        return Terrain(-10.0, -10.0, np.full((2, 2), floor_z), "flat")

    @staticmethod
    def field(assets: TrAssets, floor_z: float) -> "Terrain":
        """TR's ARC 2026 field: the 0.22 m platform along one end wall and the ramps up to it."""
        x0, y0, raw = _field_grid(str(assets.field_file(DRIVABLE[0]).parent), floor_z)
        return Terrain(x0, y0, _smooth(raw), name="field", raw=raw)

    @staticmethod
    def highland(floor_z: float, height: float = 0.5, slope_deg: float = 20.0, start: tuple = (0.9, -3.0),
                 direction: tuple = (0.0, 1.0), width: float = 2.0, top: float = 2.0) -> "Terrain":
        """A made-up highland (RMUC-like: taller and steeper than the ARC field's platform) on open
        floor: a ramp of slope_deg starting at `start` and climbing along `direction` to `height`,
        a flat top `top` long, and a drop back to the floor. It isn't rendered: robots on it float
        over the floor, which only changes what the camera sees behind them."""
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        across = np.array([-d[1], d[0]])
        ramp = height / np.tan(np.radians(slope_deg))
        xs = np.arange(-4.4, 4.4 + RES, RES)
        ys = np.arange(-6.3, 6.3 + RES, RES)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        along = (X - start[0]) * d[0] + (Y - start[1]) * d[1]
        side = np.abs((X - start[0]) * across[0] + (Y - start[1]) * across[1])
        z = np.clip(along / ramp, 0.0, 1.0) * height
        z[(along > ramp + top) | (side > width / 2)] = 0.0
        return Terrain(xs[0], ys[0], _smooth(floor_z + z), name="highland", raw=floor_z + z)


def tilt_from_gradient(g) -> np.ndarray:
    """The rotation taking world up to the normal of a surface with gradient g (the smallest one,
    about the horizontal axis across the slope)."""
    n = np.array([-g[0], -g[1], 1.0])
    n /= np.linalg.norm(n)
    axis = np.cross([0.0, 0.0, 1.0], n)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return np.eye(3)
    axis /= s
    c = float(n[2])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _smooth(z: np.ndarray) -> np.ndarray:
    k = int(round(FOOTPRINT / RES)) | 1
    pad = k // 2
    p = np.pad(z, pad, mode="edge")
    c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


@functools.lru_cache(maxsize=2)
def _field_grid(field_dir: str, floor_z: float) -> tuple[float, float, np.ndarray]:
    import trimesh
    from pathlib import Path

    xs = np.arange(-4.4, 4.4 + RES, RES)
    ys = np.arange(-6.3, 6.3 + RES, RES)
    H = np.full((len(xs), len(ys)), floor_z)
    for name in DRIVABLE:
        mesh = trimesh.load(Path(field_dir) / name).to_geometry()
        for tri in mesh.triangles[mesh.face_normals[:, 2] > 0.3]:
            lo, hi = tri[:, :2].min(0), tri[:, :2].max(0)
            ix = np.nonzero((xs >= lo[0]) & (xs <= hi[0]))[0]
            iy = np.nonzero((ys >= lo[1]) & (ys <= hi[1]))[0]
            if not len(ix) or not len(iy):
                continue
            P = np.stack(np.meshgrid(xs[ix], ys[iy], indexing="ij"), -1).reshape(-1, 2)
            v0, v1 = tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]
            det = v0[0] * v1[1] - v0[1] * v1[0]
            if abs(det) < 1e-12:
                continue
            w = P - tri[0, :2]
            u = (w[:, 0] * v1[1] - w[:, 1] * v1[0]) / det
            v = (v0[0] * w[:, 1] - v0[1] * w[:, 0]) / det
            inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            z = tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2])
            block = H[np.ix_(ix, iy)].reshape(-1)
            block[inside] = np.maximum(block[inside], z[inside])
            H[np.ix_(ix, iy)] = block.reshape(len(ix), len(iy))
    return float(xs[0]), float(ys[0]), H
