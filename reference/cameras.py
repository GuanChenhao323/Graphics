"""Cameras in exactly the convention GPS renders them.

3DGS ``cameras.json`` entries: {id, img_name, width, height, position, rotation, fx, fy}
with ``rotation`` the camera-to-world rotation (rows) in the OpenCV convention
(x right, y down, z forward) and ``position`` the camera centre.

GPS (src/utils/camera_loader.cu, CameraLoader::fromCameraState) renders at
  W = --set-target-width (default 1920)
  H = roundf(W * height / width)                     (C roundf: half away from zero)
  fovy = 2 atan(0.5 * height / fy)
with a symmetric perspective (principal point at the image centre) and square
pixels, i.e. fx' = fy' = H / (2 tan(fovy / 2)) = fy * H / height.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    c2w: np.ndarray        # (4, 4) camera-to-world, OpenCV axes
    name: str = ""

    @property
    def w2c(self) -> np.ndarray:
        R = self.c2w[:3, :3]
        t = self.c2w[:3, 3]
        m = np.eye(4)
        m[:3, :3] = R.T
        m[:3, 3] = -R.T @ t
        return m

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


def c_roundf(x: float) -> int:
    return int(np.floor(abs(x) + 0.5) * np.sign(x))


def load_cameras_json(path: str):
    with open(path) as f:
        cams = json.load(f)
    return sorted(cams, key=lambda c: c["id"])  # GPS sorts by id as well


def pose_to_c2w(position, rotation) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(rotation, dtype=np.float64)
    m[:3, 3] = np.asarray(position, dtype=np.float64)
    return m


def gps_camera(entry: dict, target_width: int = 1920, size_from: dict | None = None) -> PinholeCamera:
    """The camera GPS renders for a cameras.json entry with --set-target-width.

    GPS fixes the output resolution once, from the first camera it loads (camera 0,
    ``can_override_resolution``), but takes fovy from every entry; pass that first
    entry as ``size_from`` when cameras.json mixes image sizes."""
    W = int(target_width)
    ref = size_from or entry
    H = c_roundf(np.float32(W) * (np.float32(ref["height"]) / np.float32(ref["width"])))
    fovy = 2.0 * np.arctan(0.5 * entry["height"] / entry["fy"])
    f = H / (2.0 * np.tan(fovy / 2.0))
    return PinholeCamera(W, H, f, f, W / 2.0, H / 2.0,
                         pose_to_c2w(entry["position"], entry["rotation"]), entry.get("img_name", ""))


def with_pose(cam: PinholeCamera, position, rotation) -> PinholeCamera:
    return PinholeCamera(cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy,
                         pose_to_c2w(position, rotation), cam.name)


# ---------------------------------------------------------------------------
# thin lens and shutter
# ---------------------------------------------------------------------------
def lens_camera(cam: PinholeCamera, offset_xy, focus_distance: float):
    """Pinhole camera for one lens sample.

    The camera centre moves by (ax, ay) in its own x/y plane and the principal
    point shifts by f * a / z_f, so the plane at depth z_f projects unchanged
    (this is the 'shear' of the projection). A point at depth z then moves by
    f * a * (1/z_f - 1/z) pixels: the thin-lens circle of confusion
    c(z) = f * A * |1/z - 1/z_f| used by the GPS patch.
    Returns (w2c 4x4, K 3x3).
    """
    ax, ay = float(offset_xy[0]), float(offset_xy[1])
    w2c = cam.w2c.copy()
    w2c[0, 3] -= ax
    w2c[1, 3] -= ay
    K = cam.K.copy()
    K[0, 2] += cam.fx * ax / focus_distance
    K[1, 2] += cam.fy * ay / focus_distance
    return w2c, K


def slerp_rotation(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp
    rots = Rotation.from_matrix(np.stack([R0, R1]))
    return Slerp([0.0, 1.0], rots)([t]).as_matrix()[0]


def interpolate_c2w(c2w_open: np.ndarray, c2w_close: np.ndarray, t: float) -> np.ndarray:
    """Camera pose at shutter time t in [0, 1] (0 = open, 1 = close): lerp + slerp,
    the same interpolation the GPS viewer uses for its shutter-open pose."""
    m = np.eye(4)
    m[:3, :3] = slerp_rotation(c2w_open[:3, :3], c2w_close[:3, :3], t)
    m[:3, 3] = (1 - t) * c2w_open[:3, 3] + t * c2w_close[:3, 3]
    return m


def coc_radius_px(depth, cam: PinholeCamera, aperture_radius: float, focus_distance: float):
    return cam.fy * aperture_radius * np.abs(1.0 / np.asarray(depth) - 1.0 / focus_distance)
