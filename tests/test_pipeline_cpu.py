"""Plumbing test of the evaluation pipeline on CPU (no GPU, no GPS binary).

make_jobs -> reference (numpy backend) -> fake GPS outputs (reference + noise,
with a GPS-style JSON report) -> metrics -> summary -> plots.

Run:  python tests/test_pipeline_cpu.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from image_io import read_pfm, write_pfm  # noqa: E402
from ply_io import GaussianScene, write_3dgs_ply  # noqa: E402
import make_jobs  # noqa: E402
import metrics  # noqa: E402
import render_reference  # noqa: E402
import run_eval  # noqa: E402


def synthetic_scene(d, n=150, seed=0):
    rng = np.random.default_rng(seed)
    means = np.stack([rng.uniform(-1, 1, n), rng.uniform(-0.7, 0.7, n), rng.uniform(2.5, 9, n)], -1)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sh = np.zeros((n, 4, 3), np.float32)
    sh[:, 0] = rng.uniform(-1.5, 1.5, (n, 3))
    sh[:, 1:] = rng.normal(0, 0.1, (n, 3, 3))
    s = GaussianScene(means.astype(np.float32), q.astype(np.float32),
                      rng.uniform(0.02, 0.12, (n, 3)).astype(np.float32),
                      rng.uniform(0.3, 1.0, n).astype(np.float32), sh, 1)
    os.makedirs(os.path.join(d, "point_cloud", "iteration_30000"), exist_ok=True)
    write_3dgs_ply(os.path.join(d, "point_cloud", "iteration_30000", "point_cloud.ply"), s)
    cams = []
    for i, x in enumerate([0.0, 0.15]):
        cams.append({"id": i, "img_name": f"c{i}", "width": 800, "height": 600, "position": [x, 0, 0],
                     "rotation": np.eye(3).tolist(), "fx": 700.0, "fy": 700.0})
    with open(os.path.join(d, "cameras.json"), "w") as f:
        json.dump(cams, f)


def main():
    tmp = tempfile.mkdtemp()
    scene_dir = os.path.join(tmp, "scene")
    synthetic_scene(scene_dir)
    cfg = {
        "name": "cpu_pipeline",
        "scene": {"model_path": scene_dir, "width": 96},
        "cameras": [0, 1],
        "gps": {"frames": [1, 4], "samples_per_pixel": 1, "occlusion_culling": False},
        "reference": {"samples": 32, "checkpoints": [8, 32]},
        "effects": [{"name": "pinhole"},
                    {"name": "dof4", "dof": {"focus": "auto", "coc_px": 4, "at_depth_factor": 3.0}},
                    {"name": "mbcam", "motion": {"camera_shift_px": 6}},
                    {"name": "mbobj", "motion": {"object": {"auto_center": True, "half_size_frac": 0.4, "shift_px": 6}}}],
        "variants": [{"name": "ours"}, {"name": "fixedcut", "scale_alpha_cutoff": False}],
    }
    cfg_path = os.path.join(tmp, "cfg.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)
    run = os.path.join(tmp, "run")
    make_jobs.main([cfg_path, "--out", run])
    jobs_gps = json.load(open(os.path.join(run, "jobs_gps.json")))["jobs"]
    jobs_ref = json.load(open(os.path.join(run, "jobs_ref.json")))["jobs"]
    resolved = json.load(open(os.path.join(run, "resolved.json")))
    assert len(jobs_ref) == 8 and len(jobs_gps) == 8 * 2 * 2, (len(jobs_ref), len(jobs_gps))
    r = resolved["cpu_pipeline_c000_dof4"]
    # coc_px = 4 at depth 3 z_f  =>  at 2 z_f the CoC is 4 / (2 (1 - 1/3)) = 3 px
    assert abs(r["coc_px_at_2zf"] - 3.0) < 1e-6, r
    j = next(j for j in jobs_gps if j["name"].endswith("mbobj_ours_f1"))
    assert "object" in j["motion"] and len(j["motion"]["object"]["aabb_min"]) == 3

    render_reference.main(["--jobs", os.path.join(run, "jobs_ref.json"), "--model-path", scene_dir,
                           "--width", "96", "--out-dir", os.path.join(run, "ref"), "--backend", "numpy",
                           "--checkpoints", "8,32"])
    rep = json.load(open(os.path.join(run, "ref", "cpu_pipeline_c000_dof4_ref.json")))
    assert "psnr_n8_vs_n32" in rep
    # fake GPS outputs: reference + noise shrinking with the frame count
    rng = np.random.default_rng(1)
    os.makedirs(os.path.join(run, "gps"))
    for jg in jobs_gps:
        ref_name = jg["name"].rsplit("_", 2)[0]
        ref = read_pfm(os.path.join(run, "ref", ref_name + ".pfm"))
        img = ref + rng.normal(0, 0.05 / np.sqrt(jg["frames"]), ref.shape).astype(np.float32)
        write_pfm(os.path.join(run, "gps", jg["name"] + ".pfm"), img)
        with open(os.path.join(run, "gps", jg["name"] + ".json"), "w") as f:
            json.dump({"gpu_ms_median": 10.0 + (3.0 if "dof" in jg else 0.0), "wall_ms_median": 11.0,
                       "points_mean": 1e6, "stage_ms_mean": {"preprocess": 2, "distribute": 1, "splat": 6, "resolve": 1}}, f)
    rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=False, use_flip=False)
    assert len(rows) == len(jobs_gps), len(rows)
    metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
    run_eval.summarize(rows, run)
    import plots
    plots.curves(os.path.join(run, "metrics.csv"), os.path.join(run, "plots"))
    by = {}
    for r_ in rows:
        by.setdefault((r_["effect"], r_["frames"]), []).append(r_["psnr"])
    assert np.mean(by[("dof4", 4)]) > np.mean(by[("dof4", 1)]) + 4, by   # 4x frames -> ~6 dB
    assert os.path.exists(os.path.join(run, "plots", "psnr_vs_spp.png"))
    shutil.rmtree(tmp)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
