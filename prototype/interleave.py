"""Interleaved lens/shutter sampling (plan v2, docs/plan_v2_interleaved.md Sec. 2).

Python twin of the host/device helpers of patch 0007
(``make_samples``, ``class_of``, ``shifted_mean`` in gps/src/dof/camera_effects.cuh).
This module follows the algorithm finalised with the kernel side; the C++ host code
and this file must agree bit-for-bit (tests/test_camera_effects_parity.py).

All integer arithmetic is unsigned 64-bit and wraps modulo 2^64.

1. PRNG: splitmix64 (Steele, Lea, Flood 2014)::

       state = uint64(uint32(frame_seed))            frame_seed truncated to 32 bits, zero-extended
       next():   state = state + 0x9E3779B97F4A7C15
                 z = state
                 z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
                 z = (z ^ (z >> 27)) * 0x94D049BB133111EB
                 return z ^ (z >> 31)
       uniform() = (next() >> 11) * 2^-53            double in [0, 1), exact

   Known answer: state 0 -> first next() = 0xE220A8397B1DCDAF.

2. make_samples(R, aperture, frame_seed):
       R = 4 if R >= 4 else (2 if R >= 2 else 1);  n = R*R
       (the full sequence below is always drawn, also when aperture == 0)
       sx = uniform(); sy = uniform()                one Cranley-Patterson shift per frame
       for s in 0 .. n-1:
           i = s % R; j = s // R
           jx = uniform(); jy = uniform()
           ux = frac((i + jx) / R + sx);  uy = frac((j + jy) / R + sy)     frac(v) = v - floor(v)
           (dx, dy) = concentric(ux, uy)
           lens[s] = (float32(A * dx), float32(A * dy))
       with A = double(float32(aperture)) (the kernel stores the aperture as a float)
       for k in 0 .. n-1:  tt[k] = (k + uniform()) / n                     jittered shutter strata
       for k in n-1 down to 1:                                             Fisher-Yates
           j = next() % (k + 1);  swap(tt[k], tt[j])
       shutter[s] = float32(tt[s])

   ``concentric`` is Shirley-Chiu (same as reference/lens_sampling.py::concentric_disc)::

       ox = 2 ux - 1; oy = 2 uy - 1
       if ox == 0 and oy == 0:  (0, 0)
       elif |ox| > |oy|:  r = ox; phi = (pi/4) * (oy / ox)
       else:              r = oy; phi = pi/2 - (pi/4) * (ox / oy)
       (dx, dy) = (r cos phi, r sin phi)

   Everything is computed in IEEE double and rounded to float32 only when stored.
   The integer stream and every uniform() are bit-exact across languages; lens values
   can differ only if the platforms' double cos/sin differ in the last ulp (then the
   float32 rounding almost always hides it).

   Lens sample s is used by pixel class s. The CP shift changes the cell a class
   sees from frame to frame, so each class is marginally uniform on the disc while
   the n classes of one frame are stratified. The shutter strata are permuted
   independently of the lens cells, so a_s and t_s are uncorrelated.

3. class_of(x, y, R) = ((x % R) + R) % R + R * (((y % R) + R) % R).

4. shifted_mean(mu, depth, z_f, f_px_xy, a) = mu + f_px_xy * a * (1/z_f - 1/depth),
   per axis, no clamp. a is the lens offset in world units along the OpenCV camera
   axes (x right, y down), the same convention as reference/cameras.py::lens_camera.
   The prototype rasterises in image coordinates (row 0 at the top, y down), so a.y
   is used as is. The CUDA kernel flips a.y internally because GPS's buffer has row 0
   at the bottom.
"""

from __future__ import annotations

import math

import numpy as np

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
INV_2_53 = 1.0 / (1 << 53)


def clamp_R(R) -> int:
    R = int(R)
    return 4 if R >= 4 else (2 if R >= 2 else 1)


# ---------------------------------------------------------------------------
# scalar reference implementation (plain Python integers)
# ---------------------------------------------------------------------------
class SplitMix64:
    def __init__(self, frame_seed: int):
        self.state = int(frame_seed) & 0xFFFFFFFF

    def next(self) -> int:
        self.state = (self.state + GOLDEN) & M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return (self.next() >> 11) * INV_2_53


def concentric(ux: float, uy: float):
    ox = 2.0 * ux - 1.0
    oy = 2.0 * uy - 1.0
    if ox == 0.0 and oy == 0.0:
        return 0.0, 0.0
    if abs(ox) > abs(oy):
        r = ox
        phi = (math.pi / 4.0) * (oy / ox)
    else:
        r = oy
        phi = math.pi / 2.0 - (math.pi / 4.0) * (ox / oy)
    return r * math.cos(phi), r * math.sin(phi)


def _frac(v: float) -> float:
    return v - math.floor(v)


def make_samples(R: int, aperture: float, frame_seed: int):
    """R*R stratified lens samples (radius ``aperture``) and shutter times.

    Returns (lens (R*R, 2) float32, shutter (R*R,) float32); index = pixel class.
    """
    R = clamp_R(R)
    n = R * R
    A = float(np.float32(aperture))     # aperture is a float in CameraEffectsSettings
    rng = SplitMix64(frame_seed)
    sx = rng.uniform()
    sy = rng.uniform()
    lens = np.zeros((n, 2), dtype=np.float32)
    for s in range(n):
        i, j = s % R, s // R
        jx = rng.uniform()
        jy = rng.uniform()
        ux = _frac((i + jx) / R + sx)
        uy = _frac((j + jy) / R + sy)
        dx, dy = concentric(ux, uy)
        lens[s, 0] = np.float32(A * dx)
        lens[s, 1] = np.float32(A * dy)
    tt = [(k + rng.uniform()) / n for k in range(n)]
    for k in range(n - 1, 0, -1):
        j = rng.next() % (k + 1)
        tt[k], tt[j] = tt[j], tt[k]
    return lens, np.asarray(tt, dtype=np.float32)


# ---------------------------------------------------------------------------
# vectorised version over many frames (numpy uint64 wraps modulo 2^64)
# ---------------------------------------------------------------------------
class _SplitMix64Vec:
    def __init__(self, frame_seeds):
        self.state = np.asarray(frame_seeds).astype(np.uint64) & np.uint64(0xFFFFFFFF)

    def next(self):
        with np.errstate(over="ignore"):
            self.state = self.state + np.uint64(GOLDEN)
            z = self.state.copy()
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    def uniform(self):
        return (self.next() >> np.uint64(11)).astype(np.float64) * INV_2_53


def _concentric_vec(ux, uy):
    ox = 2.0 * ux - 1.0
    oy = 2.0 * uy - 1.0
    big = np.abs(ox) > np.abs(oy)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(big, (np.pi / 4.0) * (oy / ox), np.pi / 2.0 - (np.pi / 4.0) * (ox / oy))
    r = np.where(big, ox, oy)
    zero = (ox == 0.0) & (oy == 0.0)
    r = np.where(zero, 0.0, r)
    phi = np.where(zero, 0.0, phi)
    return r * np.cos(phi), r * np.sin(phi)


def make_samples_batch(R: int, aperture: float, frame_seeds):
    """``make_samples`` for an array of frame seeds: lens (F, R*R, 2), shutter (F, R*R), float32."""
    R = clamp_R(R)
    n = R * R
    A = float(np.float32(aperture))     # aperture is a float in CameraEffectsSettings
    rng = _SplitMix64Vec(frame_seeds)
    F = rng.state.shape[0]
    sx = rng.uniform()
    sy = rng.uniform()
    lens = np.zeros((F, n, 2), dtype=np.float32)
    for s in range(n):
        i, j = s % R, s // R
        jx = rng.uniform()
        jy = rng.uniform()
        ux = (i + jx) / R + sx
        uy = (j + jy) / R + sy
        ux = ux - np.floor(ux)
        uy = uy - np.floor(uy)
        dx, dy = _concentric_vec(ux, uy)
        lens[:, s, 0] = (A * dx).astype(np.float32)
        lens[:, s, 1] = (A * dy).astype(np.float32)
    tt = np.stack([(k + rng.uniform()) / n for k in range(n)], axis=1)
    rows = np.arange(F)
    for k in range(n - 1, 0, -1):
        j = (rng.next() % np.uint64(k + 1)).astype(np.int64)
        tk = tt[:, k].copy()
        tt[:, k] = tt[rows, j]
        tt[rows, j] = tk
    return lens, tt.astype(np.float32)


# ---------------------------------------------------------------------------
# pixel classes and per-class means
# ---------------------------------------------------------------------------
def class_of(x, y, R):
    """s = (x mod R) + R (y mod R) with non-negative modulo (scalars or arrays)."""
    if np.isscalar(x) and np.isscalar(y):
        return int(x) % int(R) + int(R) * (int(y) % int(R))
    return np.mod(x, R) + R * np.mod(y, R)


def shifted_mean(mu, depth, z_f, f_px_xy, a):
    """Pinhole mean of a Gaussian seen through lens offset a (world units).

    mu: (..., 2) pinhole screen mean (render-buffer px); depth: view-space z (...);
    f_px_xy: (fx, fy) render-buffer focal lengths; a: (..., 2) lens offset.
    Returns mu + f_px * a * (1/z_f - 1/depth) per axis.
    """
    mu = np.asarray(mu, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    f = np.asarray(f_px_xy, dtype=np.float64)
    k = (1.0 / z_f - 1.0 / np.asarray(depth, dtype=np.float64))
    return mu + f * a * np.asarray(k)[..., None]
