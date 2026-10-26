"""A slow but faithful NumPy re-implementation of GPS's per-Gaussian splatting.

Mirrors ``splatGaussianPoint`` / ``preprocessGaussiansKernel`` in
third_party/gaussian-point-splatting/src/core/rendering/passes/gaussian_point_splatting.cu:

  1. expected point count  lambda = 2 pi sqrt|S| Li2(alpha)          (corrected)
                                    2 pi sqrt|S| alpha               (uncorrected)
  2. n ~ Poisson(lambda)
  3. each point: corrected Box-Muller offset, mapped by the lower Cholesky factor
     (c0, c1, c2) exactly as in the CUDA code, then floored to a pixel
  4. rejected if outside the 16-px tile-aligned 3-sigma rectangle
     (``CudaMath::compute2DGaussianBounds3DGS``)
  5. rejected if alpha * G(mu - floor(p)) < cutoff  -- note GPS evaluates the
     Gaussian at the *integer corner* of the pixel, not at the sample position
  6. written with a 64-bit atomicMin of (depth << 36 | rgb36)

Because n is Poisson and points are i.i.d., the probability that a pixel
receives at least one point is exactly 1 - exp(-Lambda(px)), with
Lambda(px) = lambda * P(point lands in px and is accepted). ``expected_coverage``
evaluates this analytically (no Monte Carlo noise), which is what the bias
experiments use; ``sample_coverage`` is the Monte-Carlo sampler used to validate
that the analytic expression and the sampler agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gps_numerics import (
    box_muller_radius,
    corrected_radius,
    gps_poisson_qn3,
    li2,
)

TILE = 16
TRUNC_STD = 3.0
DEPTH_BITS = 28
COLOR_BITS = 36
DEPTH_MAX = (1 << DEPTH_BITS) - 1


@dataclass
class Gaussian2D:
    mean: np.ndarray        # (2,)
    cov: np.ndarray         # (2, 2)
    alpha: float
    cutoff: float = 1.0 / 255.0

    @property
    def sqrt_det(self) -> float:
        return float(np.sqrt(np.linalg.det(self.cov)))

    def chol_gps(self):
        """(c0, c1, c2) exactly as computed in splatGaussianPoint."""
        a, b, c = self.cov[0, 0], self.cov[0, 1], self.cov[1, 1]
        c0 = np.sqrt(a)
        c1 = b / c0
        c2 = np.sqrt(c - c1 * c1)
        return c0, c1, c2

    def value(self, x, y):
        """alpha * G at continuous positions (broadcast arrays)."""
        inv = np.linalg.inv(self.cov)
        dx = x - self.mean[0]
        dy = y - self.mean[1]
        m = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
        return self.alpha * np.exp(-0.5 * m)

    def tile_bounds(self, width: int, height: int):
        """Port of compute2DGaussianBounds3DGS; returns (xmin, ymin, xmax, ymax) or None."""
        ext = np.ceil(TRUNC_STD * np.sqrt([self.cov[0, 0], self.cov[1, 1]])).astype(int)
        mn = self.mean - ext
        mx = self.mean + ext
        tmin = np.floor(mn / TILE).astype(int)
        tmax = np.ceil(mx / TILE).astype(int)
        tiles = np.array([(width + TILE - 1) // TILE, (height + TILE - 1) // TILE])
        if tmax[0] <= 0 or tmax[1] <= 0 or tmin[0] >= tiles[0] or tmin[1] >= tiles[1]:
            return None
        tmin = np.maximum(tmin, 0)
        tmax = np.minimum(tmax, tiles)
        return tmin[0] * TILE, tmin[1] * TILE, tmax[0] * TILE, tmax[1] * TILE


def expected_points(g: Gaussian2D, corrected: bool = True) -> float:
    base = 2.0 * np.pi * g.sqrt_det
    return base * (float(li2(g.alpha)) if corrected else g.alpha)


# ---------------------------------------------------------------------------
# analytic expectation
# ---------------------------------------------------------------------------
def pixel_subsamples(width: int, height: int, sub: int):
    """Midpoint quadrature nodes: returns X, Y of shape (H, W, sub*sub)."""
    o = (np.arange(sub) + 0.5) / sub
    ox, oy = np.meshgrid(o, o)
    xs = np.arange(width)[None, :, None] + ox.reshape(1, 1, -1)
    ys = np.arange(height)[:, None, None] + oy.reshape(1, 1, -1)
    X = np.broadcast_to(xs, (height, width, sub * sub))
    Y = np.broadcast_to(ys, (height, width, sub * sub))
    return X, Y


def neg_log_transmittance(a):
    """-ln(1 - a), safe at a == 1."""
    return -np.log1p(-np.minimum(a, 1.0 - 1e-12))


def accept_mask(g: Gaussian2D, width: int, height: int, use_bounds=True, use_cutoff=True):
    """Per-pixel acceptance as GPS decides it (bounds rectangle and corner cutoff)."""
    acc = np.ones((height, width), dtype=bool)
    if use_bounds:
        b = g.tile_bounds(width, height)
        acc[:] = False
        if b is not None:
            x0, y0, x1, y1 = b
            acc[max(y0, 0):min(y1, height), max(x0, 0):min(x1, width)] = True
    if use_cutoff:
        xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        acc &= g.value(xs, ys) >= g.cutoff
    return acc


def expected_intensity(g: Gaussian2D, width, height, corrected=True, sub=8,
                       use_bounds=True, use_cutoff=True):
    """Lambda(px): expected number of accepted points per pixel."""
    X, Y = pixel_subsamples(width, height, sub)
    a = g.value(X, Y)
    if corrected:
        dens = neg_log_transmittance(a)          # lambda * p(x) = -ln(1 - alpha(x))
    else:
        dens = a                                  # lambda * p(x) = alpha * G(x)
    lam = dens.mean(axis=-1)                      # integral over a unit pixel
    return lam * accept_mask(g, width, height, use_bounds, use_cutoff)


def expected_coverage(g: Gaussian2D, width, height, **kw):
    return 1.0 - np.exp(-expected_intensity(g, width, height, **kw))


# ---------------------------------------------------------------------------
# Monte-Carlo sampler (mirrors the CUDA loop)
# ---------------------------------------------------------------------------
def sample_points(rng, g: Gaussian2D, n_spp: int, corrected=True, exact_li2=True,
                  poisson="exact", k_group: int = 1):
    """Draw GPS points for n_spp independent frames.

    Returns (spp_index, ix, iy) of the points *before* acceptance tests.
    k_group emulates GPS's K = ss^2 point grouping (reduce_point_count): the
    Poisson count is divided by K with stochastic rounding and each thread
    draws K points.
    """
    lam = expected_points(g, corrected)
    if poisson == "exact":
        n = rng.poisson(lam, size=n_spp)
    else:
        n = gps_poisson_qn3(rng, np.full(n_spp, lam))
    if k_group > 1:
        q = n / k_group
        base = np.floor(q)
        n = (base + (rng.random(n_spp) < (q - base))).astype(np.int64) * k_group
    total = int(n.sum())
    spp = np.repeat(np.arange(n_spp), n)
    u0 = rng.random(total)
    u1 = rng.random(total)
    if corrected:
        r = corrected_radius(u0, g.alpha, exact=exact_li2)
    else:
        r = box_muller_radius(u0)
    th = 2 * np.pi * u1
    xx, yy = r * np.cos(th), r * np.sin(th)
    c0, c1, c2 = g.chol_gps()
    px = g.mean[0] + c0 * xx
    py = g.mean[1] + c1 * xx + c2 * yy
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    return spp, ix, iy


def filter_points(g: Gaussian2D, width, height, spp, ix, iy, use_bounds=True, use_cutoff=True):
    keep = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    if use_bounds:
        b = g.tile_bounds(width, height)
        if b is None:
            keep[:] = False
        else:
            x0, y0, x1, y1 = b
            keep &= (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
    if use_cutoff:
        keep &= g.value(ix.astype(np.float64), iy.astype(np.float64)) >= g.cutoff
    return spp[keep], ix[keep], iy[keep]


def sample_coverage(rng, g: Gaussian2D, width, height, n_spp, chunk=2000, **kw):
    """Fraction of frames in which each pixel receives >= 1 point."""
    use_bounds = kw.pop("use_bounds", True)
    use_cutoff = kw.pop("use_cutoff", True)
    hits = np.zeros(height * width, dtype=np.int64)
    done = 0
    while done < n_spp:
        m = min(chunk, n_spp - done)
        spp, ix, iy = sample_points(rng, g, m, **kw)
        spp, ix, iy = filter_points(g, width, height, spp, ix, iy, use_bounds, use_cutoff)
        key = np.unique(spp * (width * height) + iy * width + ix)
        hits += np.bincount(key % (width * height), minlength=width * height)
        done += m
    return (hits / n_spp).reshape(height, width)


# ---------------------------------------------------------------------------
# 64-bit (depth | colour) frame buffer with atomicMin semantics
# ---------------------------------------------------------------------------
def pack(depth01, rgb):
    """GPS packing: 28-bit fixed-point depth above 3 x 12-bit colour (value*255)."""
    d = np.clip(np.asarray(depth01) * DEPTH_MAX, 0, DEPTH_MAX).astype(np.uint64)
    rgb = np.asarray(rgb, dtype=np.float64)
    c = np.clip(rgb * 255.0, 0, 4095).astype(np.uint64)
    col = (c[..., 0] << np.uint64(24)) | (c[..., 1] << np.uint64(12)) | c[..., 2]
    return (d << np.uint64(COLOR_BITS)) | col


def unpack_rgb(val):
    val = np.asarray(val, dtype=np.uint64)
    r = ((val >> np.uint64(24)) & np.uint64(0xFFF)).astype(np.float64) / 255.0
    g = ((val >> np.uint64(12)) & np.uint64(0xFFF)).astype(np.float64) / 255.0
    b = (val & np.uint64(0xFFF)).astype(np.float64) / 255.0
    return np.stack([r, g, b], axis=-1)


def splat_atomic_min(buffer, flat_index, keys):
    """np.minimum.at is an exact emulation of a scatter of 64-bit atomicMin."""
    np.minimum.at(buffer, flat_index, keys)
    return buffer
