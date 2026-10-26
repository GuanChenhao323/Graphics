"""Emulate a "shared shutter sample per frame" motion-blur estimator with plain GPS.

Every frame renders the whole scene at ONE shutter time t (camera pose lerp, or object
offset at t) with no per-Gaussian blur; averaging the frames converges to the exact
shutter integral. This needs no renderer change: each frame is a pinhole GPS job with a
pose override (camera motion) or a static object offset (object motion).

    python eval/tools/shared_sample_mb.py runs/mb_ablation_bicycle \
        mb_ablation_bicycle_c000_mbcam48 mb_ablation_bicycle_c050_mbobj32 --frames 64 --gpu 4

Prints PSNR(shared-sample average vs reference) next to PSNR(current GPS motion blur at
the same frame count vs reference).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from image_io import read_pfm  # noqa: E402


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))


def make_jobs(run, names, frames):
    ref_jobs = json.load(open(os.path.join(run, "jobs_ref.json")))
    with open(ref_jobs["scene"]["camera_path"]) as f:
        cams = sorted(json.load(f), key=lambda c: c["id"])
    jobs = []
    for name in names:
        j = next(x for x in ref_jobs["jobs"] if x["name"] == name)
        ci, mo = j["camera_index"], j["motion"]
        close_p, rot = np.array(cams[ci]["position"]), cams[ci]["rotation"]
        for k in range(frames):
            t = (k + 0.5) / frames  # stratified shutter times
            g = {"name": f"{name}_t{k:03d}", "camera_index": ci, "frames": 1, "warmup_frames": 0,
                 "seed": 1000 + k, "supersampling_factor": 2, "occlusion_culling": False,
                 "hierarchical_culling": True, "save_pfm": True, "save_png": False}
            if "shutter_open_camera" in mo:
                op = np.array(mo["shutter_open_camera"]["position"])
                g["camera"] = {"position": ((1 - t) * op + t * close_p).tolist(), "rotation": rot}
            else:
                o = mo["object"]
                off = ((1 - t) * np.array(o["offset_open"]) + t * np.array(o["offset_close"])).tolist()
                g["motion"] = {"object": {"aabb_min": o["aabb_min"], "aabb_max": o["aabb_max"],
                                          "offset_open": off, "offset_close": off}}
            jobs.append(g)
    return {"scene": ref_jobs["scene"], "jobs": jobs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run directory of a motion-blur config (needs ref/ and gps/)")
    ap.add_argument("names", nargs="+", help="reference job names (camera or object motion, no DoF)")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default=None, help="scratch directory (default <run>/shared_sample)")
    ap.add_argument("--gps-bin", default=os.path.join(ROOT, "build/gps/build/gps_headless"))
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "shared_sample")
    os.makedirs(out, exist_ok=True)
    jobs = make_jobs(a.run, a.names, a.frames)
    jpath = os.path.join(out, "jobs.json")
    with open(jpath, "w") as f:
        json.dump(jobs, f)
    sc = jobs["scene"]
    subprocess.run([a.gps_bin, "--model-path", sc["model_path"], "--camera-path", sc["camera_path"],
                    "--set-target-width", str(sc["width"]), "--samples-per-pixel", "1",
                    "--jobs", jpath, "--out-dir", os.path.join(out, "frames")],
                   check=True, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu), stdout=subprocess.DEVNULL)
    res = {}
    for name in a.names:
        fs = sorted(glob.glob(os.path.join(out, "frames", f"{name}_t*.pfm")))
        avg = np.mean([read_pfm(f) for f in fs], axis=0)
        ref = read_pfm(os.path.join(a.run, "ref", name + ".pfm"))
        cur = os.path.join(a.run, "gps", f"{name}_ours_f{a.frames}.pfm")
        res[name] = {"frames": len(fs), "psnr_shared_sample": psnr(avg, ref),
                     "psnr_current_gps": psnr(read_pfm(cur), ref) if os.path.exists(cur) else None}
        print(name, res[name])
    with open(os.path.join(out, "shared_sample.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
