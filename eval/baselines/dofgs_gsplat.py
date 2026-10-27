"""Baseline 2: DOF-GS-style per-Gaussian blur in a sorted tile rasteriser (gsplat).

Depth of field: every Gaussian's covariance is dilated so that its screen footprint grows
by (c^2/4) I with c = f A |1/z - 1/z_f| (z = depth of the mean), and its opacity is scaled
by sqrt(det Sigma2 / det Sigma2_b) -- the same moment-matched model as GPS v1, but rendered
with depth sorting and per-tile alpha blending. The point of this baseline is (a) image
quality of the same model in a sorted renderer and (b) how the tile-based cost grows with
the CoC on large scenes.

Motion blur (plan v2 E8): the shutter segment d = x_close - x_open of each Gaussian (camera
motion as an equivalent world displacement, object motion from the job's offsets) adds
d d^T / 12 to the covariance and the mean moves to the segment midpoint mu - d/2, with the
same mass-conserving opacity -- docs/math.md Sec. 3, lifted to 3D. DoF and motion compose by
adding the covariance increments. GPS-only clamps (motion_max_px) are not applied; the CoC
clamp coc_max_px is. The math lives in eval/baselines/blur_model.py (numpy/torch).

The dilation is applied in 3D: Sigma3_b = Sigma3 + (r_w^2/4) I + d d^T/12 with r_w = c z / f,
whose projection adds ~ (c^2/4) I + d2 d2^T/12 (exactly on the optical axis).

    python eval/baselines/dofgs_gsplat.py --jobs runs/dof_bicycle/jobs_baseline_dofgs.json \
        --model-path data/models/bicycle --width 1920 --out-dir runs/dof_bicycle/baseline_dofgs --repeats 20

Per-frame GPU timing at the GPS-equivalent resolution is eval/tools/time_gsplat.py (mode dofgs);
the ``ms_median`` here is a wall-clock number at the output resolution (kept for E3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, HERE)


def blur_inputs(job, cams, cam, scene_means, T):
    """Torch tensors for blur_model.motion_displacement (None without motion)."""
    from blur_model import job_motion
    M, sel, off_o, off_c = job_motion(job, cams, cam, scene_means)
    return (T(M) if M is not None else None, T(sel) if sel is not None else None,
            T(off_o) if off_o is not None else None, T(off_c) if off_c is not None else None)


def main():
    import torch
    from gsplat import rasterization
    from blur_model import blurred_gaussians, covariances, motion_displacement
    from cameras import load_cameras_json
    from image_io import write_image_set
    from ply_io import load_3dgs_ply
    from rasterize import FAR_PLANE, NEAR_PLANE
    from render_reference import job_camera, job_effects

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--camera-path", default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    dev = "cuda"
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    cams = load_cameras_json(a.camera_path or os.path.join(a.model_path, "cameras.json"))
    scene = load_3dgs_ply(a.model_path)
    T = lambda x: torch.tensor(np.asarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    means, quats, scales, opac, sh = T(scene.means), T(scene.quats), T(scene.scales), T(scene.opacities), T(scene.sh)
    cov3 = covariances(quats, scales, xp=torch)
    os.makedirs(a.out_dir, exist_ok=True)
    report = []
    for job in jobs:
        cam = job_camera(job, cams, a.width)
        w2c = T(cam.w2c)
        dof = job.get("dof")
        has_dof, has_cam_mb, has_obj_mb = job_effects(job)
        with torch.no_grad():
            d = None
            x_close = means
            if has_cam_mb or has_obj_mb:
                M, sel, off_o, off_c = blur_inputs(job, cams, cam, scene.means, T)
                d, x_close = motion_displacement(means, M, sel, off_o, off_c)
            mu_b, cov_b, opac_b, _ = blurred_gaussians(x_close, cov3, opac, w2c, float(cam.fy),
                                                       dof if has_dof else None, d, xp=torch)

        def render():
            out, _, _ = rasterization(mu_b, quats, scales, opac_b, sh, w2c[None], T(cam.K)[None],
                                      cam.width, cam.height, sh_degree=scene.sh_degree,
                                      near_plane=NEAR_PLANE, far_plane=FAR_PLANE, eps2d=0.3,
                                      covars=cov_b)
            return out
        with torch.no_grad():
            img = render()
            torch.cuda.synchronize()
            ts = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                render()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
        write_image_set(os.path.join(a.out_dir, job["name"]), img[0].float().cpu().numpy())
        rec = {"name": job["name"], "ms_median": float(np.median(ts)), "n_gaussians": len(scene),
               "dof": dof, "motion": bool(d is not None), "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        report.append(rec)
        print(rec)
    with open(os.path.join(a.out_dir, "dofgs_timings.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
