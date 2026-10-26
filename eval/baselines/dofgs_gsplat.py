"""Baseline 2: DOF-GS-style per-Gaussian CoC in a sorted tile rasteriser (gsplat).

Every Gaussian's covariance is dilated so that its screen footprint grows by
(c^2/4) I with c = f A |1/z - 1/z_f| (z = depth of the mean), and its opacity is
scaled by sqrt(det Sigma2 / det Sigma2_b) -- the same moment-matched model as
ours, but rendered with depth sorting and per-tile alpha blending. The point of
this baseline is (a) image quality of the same model in a sorted renderer and
(b) how the tile-based cost grows with the CoC on large scenes.

The dilation is applied in 3D: Sigma3_b = Sigma3 + (r_w^2/4) I with r_w = c z / f,
whose projection adds ~ (c^2/4) I (exactly on the optical axis).

    python eval/baselines/dofgs_gsplat.py --jobs runs/dof_bicycle/jobs_ref.json \
        --model-path data/models/bicycle --width 1920 --out-dir runs/dof_bicycle/baseline_dofgs --repeats 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))


def main():
    import torch
    from gsplat import rasterization
    from cameras import load_cameras_json
    from image_io import write_image_set
    from ply_io import load_3dgs_ply
    from rasterize import FAR_PLANE, NEAR_PLANE
    from render_reference import job_camera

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
    q = quats / quats.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    M = R * scales[:, None, :]
    cov3 = M @ M.transpose(1, 2)
    os.makedirs(a.out_dir, exist_ok=True)
    report = []
    for job in jobs:
        cam = job_camera(job, cams, a.width)
        w2c = T(cam.w2c)
        f = float(cam.fy)
        t = means @ w2c[:3, :3].T + w2c[:3, 3]
        zc = t[:, 2].clamp(min=1e-3)
        dof = job.get("dof")
        cov_b = cov3
        opac_b = opac
        if dof:
            A, zf = float(dof["aperture_radius"]), float(dof["focus_distance"])
            c = f * A * (1.0 / zc - 1.0 / zf).abs()
            if dof.get("coc_max_px"):
                c = c.clamp(max=float(dof["coc_max_px"]))
            rw = c * zc / f
            cov_b = cov3 + (rw ** 2 / 4.0)[:, None, None] * torch.eye(3, device=dev)
            # projected 2D covariances before / after (EWA Jacobian, +0.3 px like gsplat's eps2d)
            J = torch.zeros(len(zc), 2, 3, device=dev)
            J[:, 0, 0] = f / zc
            J[:, 0, 2] = -f * t[:, 0] / zc ** 2
            J[:, 1, 1] = f / zc
            J[:, 1, 2] = -f * t[:, 1] / zc ** 2
            JW = J @ w2c[:3, :3]
            eye2 = 0.3 * torch.eye(2, device=dev)
            c2 = JW @ cov3 @ JW.transpose(1, 2) + eye2
            c2b = JW @ cov_b @ JW.transpose(1, 2) + eye2
            opac_b = opac * torch.sqrt(torch.linalg.det(c2).clamp(min=1e-12) / torch.linalg.det(c2b).clamp(min=1e-12))

        def render():
            out, _, _ = rasterization(means, quats, scales, opac_b, sh, w2c[None], T(cam.K)[None],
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
               "dof": dof, "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        report.append(rec)
        print(rec)
    with open(os.path.join(a.out_dir, "dofgs_timings.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
