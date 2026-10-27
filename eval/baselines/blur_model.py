"""Per-Gaussian moment-matched blur for the sorted-rasteriser baselines (DOF-GS style).

Backend-agnostic (``xp`` = numpy or torch; only elementwise ops, ``@`` and ``einsum``), so
eval/baselines/dofgs_gsplat.py and eval/tools/time_gsplat.py run it on the GPU with torch
and tests/test_pipeline_cpu.py checks it on the CPU with numpy.

It mirrors the v1 formulas of docs/math.md Sec. 3, lifted to 3D so that gsplat (which takes
3D covariances) can render the result:

    Sigma_b = Sigma + (r_w^2 / 4) I + d d^T / 12     disc of world radius r_w = c z / f
                                                     (c = f A |1/z - 1/z_f|, clamped to coc_max);
                                                     segment d = x_close - x_open (world)
    mu_b    = mu - d / 2                             mu = shutter-close position (rendered state)
    alpha_b = alpha * sqrt(det Sigma2 / det Sigma2_b)  2D EWA footprints (+ eps2d I) before /
                                                     after: opacity-mass conservation on screen

Projected with the EWA Jacobian J at mu_b, J (r_w^2/4 I) J^T = (c^2/4) I exactly on the optical
axis and J d d^T J^T / 12 = d2 d2^T / 12 with d2 = J d the linearised screen motion, i.e. the
screen-space Sec. 3 model up to the perspective terms of J (the same approximation as the
original DoF-only baseline).

Camera motion is expressed as an equivalent world displacement: at shutter open the camera
sees x through w2c_open, which is what the close camera sees at M x with
M = c2w_close @ w2c_open; so x_open = M (x + off_open) and d = (x + off_close) - x_open.
"""
from __future__ import annotations

import numpy as np


def _eye3(xp, like):
    if xp is np:
        return np.eye(3)
    return xp.eye(3, device=like.device, dtype=like.dtype)


def open_to_close(c2w_close, w2c_open):
    """4x4 M with x_open_equiv = M x (identity without camera motion)."""
    return np.asarray(c2w_close, np.float64) @ np.asarray(w2c_open, np.float64)


def motion_displacement(means, M=None, sel=None, off_open=None, off_close=None):
    """World displacement d = x_close - x_open_equiv per Gaussian (N, 3) and x_close.

    M: 3x4/4x4 (same backend as ``means``) mapping open-time points into the close camera's
    world, or None (no camera motion). sel: (N,) 0/1 mask of moving Gaussians (object motion)
    with offsets off_open / off_close (3,), or None."""
    x_close = means
    x_open = means
    if sel is not None:
        s = sel[:, None]
        x_close = means + s * off_close
        x_open = means + s * off_open
    if M is not None:
        x_open = x_open @ M[:3, :3].T + M[:3, 3]
    return x_close - x_open, x_close


def footprint2d(t, S, f):
    """2D EWA covariance entries (c00, c01, c11) of camera-space covariances S (N, 3, 3) at
    camera-space means t (N, 3), focal f (pixels): J S J^T, J = [[f/z, 0, -f x/z^2], [0, f/z, -f y/z^2]]."""
    z = t[:, 2]
    u, v = t[:, 0] / z, t[:, 1] / z
    g = (f / z) ** 2
    c00 = g * (S[:, 0, 0] - 2 * u * S[:, 0, 2] + u * u * S[:, 2, 2])
    c11 = g * (S[:, 1, 1] - 2 * v * S[:, 1, 2] + v * v * S[:, 2, 2])
    c01 = g * (S[:, 0, 1] - u * S[:, 1, 2] - v * S[:, 0, 2] + u * v * S[:, 2, 2])
    return c00, c01, c11


def blurred_gaussians(means, cov3, opac, w2c, f, dof=None, d=None, xp=np, eps2d=0.3, z_min=1e-3):
    """(mu_b, Sigma_b, alpha_b, info) for one view.

    means (N, 3) shutter-close world means; cov3 (N, 3, 3); opac (N,); w2c 4x4 of the close
    camera; f focal length in the pixels of the image being rendered (scale coc_max_px with
    it); dof {aperture_radius, focus_distance, coc_max_px?} or None; d (N, 3) world motion
    (close - open) or None. info: c (CoC px), det2 / det2b (2D footprint determinants)."""
    R, T = w2c[:3, :3], w2c[:3, 3]
    mu = means if d is None else means - 0.5 * d
    cov = cov3
    info = {}
    if d is not None:
        cov = cov + xp.einsum("ni,nj->nij", d, d) / 12.0
    t = mu @ R.T + T
    z = t[:, 2].clip(min=z_min)
    t = t * 1.0
    t[:, 2] = z
    if dof:
        A, zf = float(dof["aperture_radius"]), float(dof["focus_distance"])
        c = f * A * abs(1.0 / z - 1.0 / zf)
        if dof.get("coc_max_px"):
            c = c.clip(max=float(dof["coc_max_px"]))
        rw = c * z / f
        cov = cov + (rw ** 2 / 4.0)[:, None, None] * _eye3(xp, means)
        info["c"] = c
    if d is None and not dof:
        return mu, cov, opac, info
    S0 = xp.einsum("ij,njk,lk->nil", R, cov3, R)
    S1 = xp.einsum("ij,njk,lk->nil", R, cov, R)
    a00, a01, a11 = footprint2d(t, S0, f)
    b00, b01, b11 = footprint2d(t, S1, f)
    det2 = (a00 + eps2d) * (a11 + eps2d) - a01 * a01
    det2b = (b00 + eps2d) * (b11 + eps2d) - b01 * b01
    opac_b = opac * xp.sqrt(det2.clip(min=1e-12) / det2b.clip(min=1e-12))
    info.update({"det2": det2, "det2b": det2b, "cov2": (a00, a01, a11), "cov2b": (b00, b01, b11)})
    return mu, cov, opac_b, info


def covariances(quats, scales, xp=np):
    """3DGS covariances R S S^T R^T from (w, x, y, z) quaternions and scales."""
    q = quats / ((quats ** 2).sum(-1, keepdims=True) ** 0.5) if xp is np else \
        quats / quats.norm(dim=-1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    Rm = (np.stack(rows, -1) if xp is np else xp.stack(rows, -1)).reshape(-1, 3, 3)
    Mx = Rm * scales[:, None, :]
    return Mx @ Mx.transpose(0, 2, 1) if xp is np else Mx @ Mx.transpose(1, 2)


def job_motion(job, cams, cam, means_np):
    """Motion inputs of a job for ``motion_displacement``: (M 4x4 or None, sel (N,) float or
    None, off_open, off_close) as numpy; None everywhere without motion."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                    "reference"))
    from render_reference import job_effects, open_c2w
    _, has_cam_mb, has_obj_mb = job_effects(job)
    M = sel = off_o = off_c = None
    if has_cam_mb:
        c2w_open = open_c2w(job, cams, cam)
        w2c_open = np.linalg.inv(c2w_open)
        M = open_to_close(cam.c2w, w2c_open)
    if has_obj_mb:
        o = job["motion"]["object"]
        sel = np.all((means_np >= np.asarray(o["aabb_min"])) & (means_np <= np.asarray(o["aabb_max"])),
                     axis=1).astype(np.float32)
        off_o = np.asarray(o["offset_open"], np.float32)
        off_c = np.asarray(o["offset_close"], np.float32)
    return M, sel, off_o, off_c
