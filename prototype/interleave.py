"""Interleaved lens/shutter sampling (plan v2, docs/plan_v2_interleaved.md Sec. 2).

Python twin of the host/device helpers of patch 0007
(``make_samples``, ``class_of``, ``shifted_mean`` in gps/src/dof/camera_effects.cuh).
The C++ host code must reproduce ``make_samples`` exactly; the algorithm is
specified here precisely enough to be re-implemented line by line.

All integer arithmetic is unsigned and wraps modulo 2^64 (u64) or 2^32 (u32).

1. splitmix64 (Steele, Lea, Flood 2014), stateful::

       GOLDEN = 0x9E3779B97F4A7C15
       next(x):  x = x + GOLDEN                      (u64, x is the state)
                 z = x
                 z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
                 z = (z ^ (z >> 27)) * 0x94D049BB133111EB
                 return z ^ (z >> 31)

2. PCG32 (O'Neill, pcg32_srandom_r / pcg32_random_r, XSH-RR 64/32)::

       x = frame_seed (u64)                          splitmix state
       initstate = splitmix64.next(x)                first output
       initseq   = splitmix64.next(x)                second output
       state = 0;  inc = (initseq << 1) | 1          (u64)
       step();  state = state + initstate;  step()
       step():   state = state * 6364136223846793005 + inc
       next_u32():
             old = state;  step()
             xorshifted = u32(((old >> 18) ^ old) >> 27)
             rot = u32(old >> 59)
             return u32((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31)))
       U():  (next_u32() >> 8) * 2^-24               in [0, 1); exact in float32

   Known-answer vectors: splitmix64 with x = 0 -> first output 0xe220a8397b1dcdaf;
   PCG32 with (initstate, initseq) = (42, 54) -> 0xa15c02b7 0x7b47f409 0xba1d3330
   0x83d2f293 0xbfa4784b 0xcbed606e (O'Neill's pcg32-demo).

3. make_samples(R, aperture, frame_seed), n = R*R. Draw order (one PCG stream):

       sx = U(); sy = U()                            Cranley-Patterson shift
       for k in 0 .. n-1:                            cell k = (i, j), i = k % R, j = k / R
           jx = U(); jy = U()
           u = frac((i + jx) / R + sx);  v = frac((j + jy) / R + sy)
           lens[k] = aperture * concentric(u, v)
       for k in 0 .. n-1:
           t[k] = (k + U()) / n                      jittered shutter stratum k
       for k in n-1 down to 1:                       Fisher-Yates (Durstenfeld)
           m = next_u32() % (k + 1)
           swap(t[k], t[m])
       shutter = t

   frac(x) = x - floor(x). ``concentric`` is Shirley-Chiu (identical to
   reference/lens_sampling.py::concentric_disc)::

       a = 2u - 1; b = 2v - 1
       if a == 0 and b == 0:  return (0, 0)
       if |a| > |b|:  r = a; phi = (pi/4) * (b / a)
       else:          r = b; phi = pi/2 - (pi/4) * (a / b)
       return (r cos phi, r sin phi)

   Floating-point arithmetic after U() is done in IEEE double (float64), in the
   order written above (R, i, j, k, n converted to double). The integer stream
   and every U() value are bit-exact across languages; lens/shutter values
   agree to the last ulp of the platform's cos/sin (they are then rounded to
   float for the kernel). Lens sample k is used by pixel class s = k: the CP
   shift makes the cell seen by a class change from frame to frame, so each
   class is marginally uniform on the disc and the n classes of one frame are
   stratified. Lens and shutter use the same index k but the shutter strata
   are permuted independently, so a_s and t_s are uncorrelated.

4. class_of(x, y, R) = (x mod R) + R * (y mod R) with a non-negative modulo
   (in C++: ((x % R) + R) % R).

5. shifted_mean(mu, depth, z_f, f_px, a) = mu + f_px * a * (1/z_f - 1/depth)
   per axis: a is the lens offset in world units (camera x/y), f_px = (fx, fy)
   in render-buffer pixels. Same direction as reference/cameras.py::lens_camera
   (camera centre moved by +a, principal point by f a / z_f).
"""
from __future__ import annotations

import math

import numpy as np

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
GOLDEN = 0x9E3779B97F4A7C15
PCG_MULT = 6364136223846793005
INV_2_24 = 1.0 / (1 << 24)


# ---------------------------------------------------------------------------
# scalar reference implementation (plain Python integers)
# ---------------------------------------------------------------------------
def _splitmix64_mix(x: int) -> int:
    z = x & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


class SplitMix64:
    def __init__(self, seed: int):
        self.x = seed & M64

    def next(self) -> int:
        self.x = (self.x + GOLDEN) & M64
        return _splitmix64_mix(self.x)


class PCG32:
    """pcg32 (XSH-RR) seeded from a 64-bit frame seed via splitmix64."""

    def __init__(self, frame_seed: int):
        sm = SplitMix64(frame_seed)
        initstate = sm.next()
        initseq = sm.next()
        self.state = 0
        self.inc = ((initseq << 1) | 1) & M64
        self._step()
        self.state = (self.state + initstate) & M64
        self._step()

    def _step(self):
        self.state = (self.state * PCG_MULT + self.inc) & M64

    def next_u32(self) -> int:
        old = self.state
        self._step()
        xorshifted = (((old >> 18) ^ old) >> 27) & M32
        rot = old >> 59
        return ((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31))) & M32

    def uniform(self) -> float:
        return (self.next_u32() >> 8) * INV_2_24


def concentric(u: float, v: float):
    a = 2.0 * u - 1.0
    b = 2.0 * v - 1.0
    if a == 0.0 and b == 0.0:
        return 0.0, 0.0
    if abs(a) > abs(b):
        r = a
        phi = (math.pi / 4.0) * (b / a)
    else:
        r = b
        phi = math.pi / 2.0 - (math.pi / 4.0) * (a / b)
    return r * math.cos(phi), r * math.sin(phi)


def _frac(x: float) -> float:
    return x - math.floor(x)


def make_samples(R: int, aperture: float, frame_seed: int):
    """R*R stratified lens samples (radius ``aperture``) and shutter times.

    Returns (lens (R*R, 2) float64, shutter (R*R,) float64); index = pixel class.
    """
    R = int(R)
    n = R * R
    rng = PCG32(int(frame_seed))
    sx = rng.uniform()
    sy = rng.uniform()
    lens = np.zeros((n, 2), dtype=np.float64)
    Rf = float(R)
    for k in range(n):
        i, j = k % R, k // R
        jx = rng.uniform()
        jy = rng.uniform()
        u = _frac((float(i) + jx) / Rf + sx)
        v = _frac((float(j) + jy) / Rf + sy)
        dx, dy = concentric(u, v)
        lens[k, 0] = aperture * dx
        lens[k, 1] = aperture * dy
    nf = float(n)
    t = [(float(k) + rng.uniform()) / nf for k in range(n)]
    for k in range(n - 1, 0, -1):
        m = rng.next_u32() % (k + 1)
        t[k], t[m] = t[m], t[k]
    return lens, np.asarray(t, dtype=np.float64)


# ---------------------------------------------------------------------------
# vectorised version over many frames (numpy uint64 wraps modulo 2^64)
# ---------------------------------------------------------------------------
def _u64(x):
    return np.asarray(x, dtype=np.uint64)


class _PCG32Vec:
    def __init__(self, frame_seeds):
        with np.errstate(over="ignore"):
            x = _u64(frame_seeds).copy()
            g = np.uint64(GOLDEN)
            x = x + g
            initstate = self._mix(x)
            x = x + g
            initseq = self._mix(x)
            self.inc = (initseq << np.uint64(1)) | np.uint64(1)
            self.state = np.zeros_like(x)
            self._step()
            self.state = self.state + initstate
            self._step()

    @staticmethod
    def _mix(x):
        z = x.copy()
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    def _step(self):
        with np.errstate(over="ignore"):
            self.state = self.state * np.uint64(PCG_MULT) + self.inc

    def next_u32(self):
        old = self.state
        self._step()
        xorshifted = (((old >> np.uint64(18)) ^ old) >> np.uint64(27)) & np.uint64(M32)
        rot = old >> np.uint64(59)
        out = (xorshifted >> rot) | (xorshifted << ((np.uint64(32) - rot) & np.uint64(31)))
        return out & np.uint64(M32)

    def uniform(self):
        return (self.next_u32() >> np.uint64(8)).astype(np.float64) * INV_2_24


def _concentric_vec(u, v):
    a = 2.0 * u - 1.0
    b = 2.0 * v - 1.0
    big_a = np.abs(a) > np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(big_a, (np.pi / 4.0) * (b / a), np.pi / 2.0 - (np.pi / 4.0) * (a / b))
    r = np.where(big_a, a, b)
    zero = (a == 0.0) & (b == 0.0)
    r = np.where(zero, 0.0, r)
    phi = np.where(zero, 0.0, phi)
    return r * np.cos(phi), r * np.sin(phi)


def make_samples_batch(R: int, aperture: float, frame_seeds):
    """``make_samples`` for an array of frame seeds: lens (F, R*R, 2), shutter (F, R*R)."""
    R = int(R)
    n = R * R
    rng = _PCG32Vec(frame_seeds)
    F = rng.state.shape[0]
    sx = rng.uniform()
    sy = rng.uniform()
    lens = np.zeros((F, n, 2), dtype=np.float64)
    Rf = float(R)
    for k in range(n):
        i, j = k % R, k // R
        jx = rng.uniform()
        jy = rng.uniform()
        u = (float(i) + jx) / Rf + sx
        v = (float(j) + jy) / Rf + sy
        u = u - np.floor(u)
        v = v - np.floor(v)
        dx, dy = _concentric_vec(u, v)
        lens[:, k, 0] = aperture * dx
        lens[:, k, 1] = aperture * dy
    nf = float(n)
    t = np.stack([(float(k) + rng.uniform()) / nf for k in range(n)], axis=1) if n else np.zeros((F, 0))
    rows = np.arange(F)
    for k in range(n - 1, 0, -1):
        m = (rng.next_u32() % np.uint64(k + 1)).astype(np.int64)
        tk = t[:, k].copy()
        t[:, k] = t[rows, m]
        t[rows, m] = tk
    return lens, t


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
