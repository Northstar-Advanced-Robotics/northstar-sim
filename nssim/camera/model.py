"""Triton2 TRT016S-CC (Sony IMX273) with a 6 mm C-mount lens: the camera the sim imitates.

By default it is the calibrated camera (calibration/camera-0.cameramodel, from mrcal): its focal
lengths, principal point and lens distortion. SAPIEN only renders pinhole images, so the scene is
rendered as a slightly larger pinhole image and resampled (bilinear) through the lens model
(distortion_maps); ground truth is projected through the same model (project_optical). With
`supersample` > 1 it renders that much finer and each sensor pixel takes the mean of its block (as
a pixel collects light over its area), at ~4x the render time for 2. How the image is sampled moves
far plates' range by 1-3 cm (their light bars are ~2 px wide): Northstar-CV's bar-end correction
(LIGHT_END_SHRINK_*) has to be fitted to it.
"""

from __future__ import annotations

import ast
import functools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
DEFAULT_CALIBRATION = CALIBRATION_DIR / "camera-0.cameramodel"

# mrcal lens models with OpenCV's distortion, and how many coefficients each has.
_OPENCV_MODELS = {"LENSMODEL_PINHOLE": 0, "LENSMODEL_OPENCV4": 4, "LENSMODEL_OPENCV5": 5,
                  "LENSMODEL_OPENCV8": 8, "LENSMODEL_OPENCV12": 12}


@dataclass
class CameraModel:
    width: int = 1440
    height: int = 1080
    pixel_size_m: float = 3.45e-6
    focal_length_m: float = 6.0e-3
    # OpenCV distortion (k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4]]]); zeros for an ideal lens.
    dist: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    # Optional calibrated override: [fx, fy, cx, cy].
    calibrated: list[float] | None = None
    source: str | None = None  # the calibration file it came from
    # Render this many samples across each pixel (each way) and average them; 1 renders one sample
    # per pixel, as the sim always did for the uncalibrated camera.
    supersample: int = 1

    @staticmethod
    def from_cameramodel(path: str | Path) -> "CameraModel":
        """A camera from an mrcal .cameramodel file (an OpenCV or pinhole lens model)."""
        text = Path(path).read_text()
        model = ast.literal_eval(text[text.index("{"):])
        lens = model["lensmodel"]
        if lens not in _OPENCV_MODELS:
            raise ValueError(f"{path}: lens model {lens} isn't supported (only {', '.join(_OPENCV_MODELS)})")
        fx, fy, cx, cy, *dist = (float(v) for v in model["intrinsics"])
        if len(dist) != _OPENCV_MODELS[lens]:
            raise ValueError(f"{path}: {lens} wants {_OPENCV_MODELS[lens]} distortion coefficients, has {len(dist)}")
        width, height = (int(v) for v in model["imagersize"])
        return CameraModel(width=width, height=height, dist=dist or [0.0] * 5, calibrated=[fx, fy, cx, cy],
                           source=str(path))

    @property
    def fx(self) -> float:
        return self.calibrated[0] if self.calibrated else self.focal_length_m / self.pixel_size_m

    @property
    def fy(self) -> float:
        return self.calibrated[1] if self.calibrated else self.focal_length_m / self.pixel_size_m

    @property
    def cx(self) -> float:
        # OpenCV convention: pixel centers sit on integer coordinates.
        return self.calibrated[2] if self.calibrated else (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return self.calibrated[3] if self.calibrated else (self.height - 1) / 2.0

    @property
    def K(self) -> list[float]:
        return [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]

    @property
    def distorted(self) -> bool:
        return any(d != 0.0 for d in self.dist)

    @property
    def hfov_deg(self) -> float:
        x0, x1, _, _ = self._extent()
        return math.degrees(math.atan(x1) - math.atan(x0))

    @property
    def vfov_deg(self) -> float:
        _, _, y0, y1 = self._extent()
        return math.degrees(math.atan(y1) - math.atan(y0))

    def project_optical(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points in the OpenCV optical frame -> (N, 2) pixels through the lens (NaN behind)."""
        pts = np.atleast_2d(np.asarray(points, np.float64))
        z = pts[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = pts[:, 0] / z, pts[:, 1] / z
        if self.distorted:
            x, y = _distort(x, y, self.dist)
        uv = np.stack([self.fx * x + self.cx, self.fy * y + self.cy], axis=1)
        uv[z <= 1e-6] = np.nan
        return uv

    def render_pinhole(self) -> tuple[int, int, float, float, float, float]:
        """The pinhole image to render so that resampling through the lens fills the sensor:
        (width, height, fx, fy, cx, cy), `supersample` times finer than the sensor."""
        s = self.supersample
        if not self.distorted:
            w, h, fx, fy, cx, cy = self.width, self.height, self.fx, self.fy, self.cx, self.cy
        else:
            x0, x1, y0, y1 = self._extent()
            margin = 2
            fx, fy = self.fx, self.fy
            cx, cy = -x0 * fx + margin, -y0 * fy + margin
            w = int(math.ceil((x1 - x0) * fx)) + 2 * margin + 1
            h = int(math.ceil((y1 - y0) * fy)) + 2 * margin + 1
        # Pixel centers on integer coordinates: fine pixel j's center is at (j + 0.5) / s - 0.5.
        return w * s, h * s, fx * s, fy * s, cx * s + (s - 1) / 2, cy * s + (s - 1) / 2

    def distortion_maps(self) -> tuple[np.ndarray, np.ndarray] | None:
        """cv2.remap maps (float32, the sensor `supersample` times finer): where in the
        render_pinhole() image each fine sample's light comes from. None for an ideal lens."""
        if not self.distorted:
            return None
        _, _, fx, fy, cx, cy = self.render_pinhole()
        x, y = _undistorted_grid(self.width, self.height, tuple(self.K), tuple(self.dist), self.supersample)
        return (x * fx + cx).astype(np.float32), (y * fy + cy).astype(np.float32)

    def _extent(self) -> tuple[float, float, float, float]:
        """Undistorted (normalized) extent of the sensor: x min, x max, y min, y max."""
        if not self.distorted:
            return (-self.cx / self.fx, (self.width - 1 - self.cx) / self.fx,
                    -self.cy / self.fy, (self.height - 1 - self.cy) / self.fy)
        x, y = _undistorted_grid(self.width, self.height, tuple(self.K), tuple(self.dist), self.supersample)
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())


def _distort(x: np.ndarray, y: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV's distortion of normalized image coordinates."""
    d = list(dist) + [0.0] * (12 - len(dist))
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = d
    r2 = x * x + y * y
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) + s1 * r2 + s2 * r2 * r2
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y + s3 * r2 + s4 * r2 * r2
    return xd, yd


@functools.lru_cache(maxsize=2)
def _undistorted_grid(width: int, height: int, K: tuple, dist: tuple, supersample: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Undistorted normalized coordinates of supersample x supersample samples spread over each
    sensor pixel, (height * s, width * s) each."""
    import cv2

    s = supersample
    ys, xs = np.mgrid[0:height * s, 0:width * s]
    pix = (np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64) + 0.5) / s - 0.5
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    und = cv2.undistortPointsIter(pix.reshape(-1, 1, 2), np.asarray(K, np.float64).reshape(3, 3),
                                  np.asarray(dist, np.float64), None, None, criteria).reshape(height * s, width * s, 2)
    return und[..., 0], und[..., 1]


def default_camera() -> CameraModel:
    """The calibrated camera (DEFAULT_CALIBRATION)."""
    return CameraModel.from_cameramodel(DEFAULT_CALIBRATION)


@dataclass
class LinkModel:
    """GigE link between camera and host: sets how long a frame takes to arrive after exposure."""

    gbps: float = 2.5  # 2.5GBASE-T; the Orin Nano devkit port is 1.0
    efficiency: float = 0.95  # GigE Vision payload efficiency
    readout_us: int = 0  # sensor readout; the IMX273 overlaps readout with transfer

    def transfer_us(self, payload_bytes: int) -> int:
        return int(round(payload_bytes * 8 / (self.gbps * 1e9 * self.efficiency) * 1e6)) + self.readout_us
