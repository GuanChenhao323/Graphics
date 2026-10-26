"""Blurred screen-space footprint of a Gaussian (depth of field + motion blur).

This module is the single Python source of truth for the formulas implemented
in CUDA in ``gps/src/dof/camera_effects.cuh`` (shipped as a patch against GPS).
``tests/cpp/test_camera_effects.cpp`` checks that both agree.

All quantities are in *render-buffer* pixels, i.e. the supersampled buffer that
GPS splats into (``up_width = width * supersampling_factor``).

Thin lens (exactly what the reference renderer integrates, see docs/math.md):
    a lens sample at offset (ax, ay) inside a disc of radius A (world units),
    with the projection re-centred so that the plane at depth z_f stays fixed,
    moves the projection of a point at depth z by  f_px * (ax, ay) * (1/z_f - 1/z).
    Hence the blur kernel is a uniform disc of radius
        c(z) = f_px * A * |1/z - 1/z_f|          (pixels)
    (the planning doc writes K * |1/z - 1/z_f| * z_f with K = f_px * A / z_f).

Moment matching (second moments add under convolution):
    disc of radius c          -> covariance (c^2 / 4) I
    segment from p0 to p1     -> covariance d d^T / 12,  d = p1 - p0, mean (p0 + p1) / 2
    Sigma_b = Sigma + (c^2/4) I + d d^T / 12
    alpha_b = alpha * sqrt(det Sigma / det Sigma_b)      (opacity mass conservation)

Alpha cutoff (new, see docs/math.md Sec. "1/255 cutoff"):
    GPS rejects points where alpha(q) < 1/255. Under blur alpha_b is small and a
    fixed cutoff would discard most of the blurred mass. Scaling the cutoff by
    alpha_b / alpha keeps the *fraction* of discarded mass equal to the pinhole
    case:  tau_b = (1/255) * alpha_b / alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHA_CUTOFF = 1.0 / 255.0


@dataclass
class Footprint:
    mean: np.ndarray       # (..., 2)
    cov: np.ndarray        # (..., 2, 2)
    alpha: np.ndarray      # (...)
    alpha_scale: np.ndarray  # alpha_b / alpha
    alpha_cutoff: np.ndarray  # cutoff to use in the splat kernel


def coc_radius_px(depth, focal_px, aperture_radius, focus_distance, coc_max=None):
    """Circle-of-confusion radius in pixels (render-buffer pixels if focal_px is)."""
    depth = np.asarray(depth, dtype=np.float64)
    c = focal_px * aperture_radius * np.abs(1.0 / depth - 1.0 / focus_distance)
    if coc_max is not None and coc_max > 0:
        c = np.minimum(c, coc_max)
    return c


def blur_footprint(mean, cov, alpha, coc=None, motion=None, scale_cutoff=True, motion_max=None):
    """Return the moment-matched blurred footprint.

    mean:   (..., 2) pixel position of the Gaussian at shutter close / pinhole.
    cov:    (..., 2, 2) screen covariance (after GPS's +0.3*ss^2 dilation).
    alpha:  (...) peak opacity.
    coc:    (...) circle of confusion radius (pixels) or None.
    motion: (..., 2) screen displacement d = p_close - p_open or None.
            The Gaussian sweeps from mean - d to mean during the shutter.
    motion_max: clamp of |d| (pixels), as in CUDA (None/<=0: no clamp).
    """
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    cov_b = cov.copy()
    mean_b = mean.copy()
    if coc is not None:
        coc = np.asarray(coc, dtype=np.float64)
        add = (coc ** 2 / 4.0)[..., None, None] * np.eye(2)
        cov_b = cov_b + add
    if motion is not None:
        d = np.asarray(motion, dtype=np.float64)
        if motion_max is not None and motion_max > 0:
            ln = np.linalg.norm(d, axis=-1, keepdims=True)
            d = np.where(ln > motion_max, d * (motion_max / np.maximum(ln, 1e-30)), d)
        cov_b = cov_b + np.einsum("...i,...j->...ij", d, d) / 12.0
        mean_b = mean_b - 0.5 * d
    det = np.linalg.det(cov)
    det_b = np.linalg.det(cov_b)
    scale = np.sqrt(det / det_b)
    alpha_b = alpha * scale
    cutoff = ALPHA_CUTOFF * scale if scale_cutoff else np.full_like(scale, ALPHA_CUTOFF)
    return Footprint(mean_b, cov_b, alpha_b, scale, cutoff)


def point_count_ratio(alpha, alpha_scale):
    """lambda_b / lambda for the Poisson-corrected point count.

    lambda   = 2 pi sqrt|S|   Li2(alpha)
    lambda_b = 2 pi sqrt|S_b| Li2(alpha_b) = 2 pi sqrt|S| alpha Li2(alpha_b)/alpha_b
    Because Li2(x)/x is increasing, lambda_b <= lambda: blur never increases the
    expected number of points of a Gaussian (it removes Li2 'saturation').
    """
    from gps_numerics import li2

    alpha = np.asarray(alpha, dtype=np.float64)
    alpha_b = alpha * np.asarray(alpha_scale, dtype=np.float64)
    return (alpha * li2(alpha_b) / np.maximum(alpha_b, 1e-300)) / li2(alpha)
