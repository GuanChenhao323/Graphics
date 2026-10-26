"""Expand an experiment YAML into job files for gps_headless and the reference.

    python eval/make_jobs.py eval/configs/dof_bicycle.yaml [--out runs/dof_bicycle]

Writes into the run directory
  jobs_gps.json      -> gps_headless --jobs
  jobs_ref.json      -> reference/render_reference.py --jobs
  manifest.json      -> eval/metrics.py --manifest (pairs GPS output <-> reference)
  resolved.json      -> the concrete aperture / focus / motion per camera and effect

Effects (one reference image per camera) are listed under ``effects``; GPS-only
ablations (same reference) under ``variants``. See eval/configs/README.md.

Scene-independent parameters
  dof.focus: auto            -> opacity-weighted median view depth of the visible Gaussians
  dof.coc_px + at_depth_factor k
                             -> aperture A such that a point at depth k * z_f has a CoC
                                radius of coc_px output pixels: A = c z_f / (f (1 - 1/k))
  motion.camera_shift_px P   -> shutter-open camera shifted along its own x axis so that a
                                point at the focus/median depth moves P output pixels
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))
from cameras import gps_camera, load_cameras_json  # noqa: E402
from ply_io import sample_means_opacity  # noqa: E402

GPS_DEFAULTS = {"samples_per_pixel": 1, "supersampling_factor": 2, "frames": [16], "warmup_frames": 4,
                "occlusion_culling": True, "hierarchical_culling": True, "reduce_point_count": True,
                "scale_alpha_cutoff": True, "save_depth": False, "save_png": True}


def resolve_paths(scene):
    mp = scene["model_path"]
    cam = scene.get("camera_path")
    if cam is None:
        base = mp if os.path.isdir(mp) else os.path.dirname(os.path.dirname(os.path.dirname(mp)))
        cam = os.path.join(base, "cameras.json")
    return mp, cam


def visible_depths(xyz, op, cam):
    w2c = cam.w2c
    t = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    z = t[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.fx * t[:, 0] / z + cam.cx
        v = cam.fy * t[:, 1] / z + cam.cy
    vis = (z > 0.2) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    return z[vis], op[vis]


def weighted_quantile(x, w, q):
    if len(x) == 0:
        return float("nan")
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1])])


def resolve_effect(effect, cam, depths, weights):
    """Return the concrete job fields ('dof', 'motion') and a record of what was resolved."""
    out, rec = {}, {}
    med = weighted_quantile(depths, weights, 0.5) if len(depths) else 1.0
    rec["median_depth"] = med
    d = effect.get("dof")
    if d:
        zf = d.get("focus_distance", d.get("focus", "auto"))
        if zf == "auto":
            zf = med
        elif isinstance(zf, str) and zf.startswith("quantile:"):
            zf = weighted_quantile(depths, weights, float(zf.split(":")[1]))
        zf = float(zf)
        if "aperture_radius" in d:
            A = float(d["aperture_radius"])
        else:
            k = float(d.get("at_depth_factor", 3.0))
            c = float(d["coc_px"])
            A = c * zf / (cam.fy * abs(1.0 - 1.0 / k))
        out["dof"] = {"aperture_radius": A, "focus_distance": zf, "coc_max_px": float(d.get("coc_max_px", 64.0))}
        rec.update({"aperture_radius": A, "focus_distance": zf,
                    "coc_px_at_2zf": cam.fy * A * abs(1 / (2 * zf) - 1 / zf),
                    "coc_px_at_median": cam.fy * A * abs(1 / med - 1 / zf)})
    m = effect.get("motion")
    if m:
        mo = {}
        if "camera_shift_px" in m:
            zref = out.get("dof", {}).get("focus_distance", med)
            shift = float(m["camera_shift_px"]) * zref / cam.fx
            right = cam.c2w[:3, 0]
            pos = (cam.c2w[:3, 3] + shift * right).tolist()
            mo["shutter_open_camera"] = {"position": pos, "rotation": cam.c2w[:3, :3].tolist()}
            rec["camera_shift_world"] = shift
        if "open_camera_index" in m:
            mo["shutter_open_camera_index"] = int(m["open_camera_index"])
        if "object" in m:
            o = copy.deepcopy(m["object"])
            if o.get("auto_center"):
                # a box around the point seen at the image centre at the median depth, moving along the
                # camera's x axis by shift_px pixels (at that depth) during the exposure
                zc = float(o.get("depth", med))
                center = cam.c2w[:3, 3] + zc * cam.c2w[:3, 2]
                h = float(o.get("half_size_frac", 0.15)) * zc
                shift = float(o.get("shift_px", 32)) * zc / cam.fx
                axis = cam.c2w[:3, 0] if o.get("direction", "camera_x") == "camera_x" else cam.c2w[:3, 1]
                o = {"aabb_min": (center - h).tolist(), "aabb_max": (center + h).tolist(),
                     "offset_open": (-shift * axis).tolist(), "offset_close": [0.0, 0.0, 0.0]}
                rec["object_shift_world"] = shift
            mo["object"] = o
        if "motion_max_px" in m:
            mo["motion_max_px"] = float(m["motion_max_px"])
        out["motion"] = mo
    return out, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", default=None, help="run directory (default runs/<name>)")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    run = a.out or os.path.join(ROOT, "runs", name)
    os.makedirs(run, exist_ok=True)
    mp, cam_path = resolve_paths(cfg["scene"])
    width = int(cfg["scene"].get("width", 1920))
    entries = load_cameras_json(cam_path)
    cams_cfg = cfg.get("cameras", [0])
    if isinstance(cams_cfg, dict):
        every = int(cams_cfg.get("every", 10))
        cams_idx = list(range(0, len(entries), every))[: int(cams_cfg.get("max", 5))]
    else:
        cams_idx = [int(c) for c in cams_cfg]
    gps = dict(GPS_DEFAULTS, **(cfg.get("gps") or {}))
    frames_list = gps["frames"] if isinstance(gps["frames"], list) else [gps["frames"]]
    ref_cfg = cfg.get("reference") or {}
    effects = cfg.get("effects") or [{"name": "pinhole"}]
    variants = cfg.get("variants") or [{"name": "ours"}]

    need_depth = any(("dof" in e) or ("motion" in e) for e in effects)
    xyz = op = None
    if need_depth:
        xyz, op, n_total = sample_means_opacity(mp)
        print(f"sampled {len(xyz)} of {n_total} Gaussians for depth statistics")

    jobs_gps, jobs_ref, pairs, resolved = [], [], [], {}
    gps_dir = os.path.join(run, "gps")
    ref_dir = os.path.join(run, "ref")
    seed = 0
    for ci in cams_idx:
        cam = gps_camera(entries[ci], width, size_from=entries[0])
        depths, weights = (visible_depths(xyz, op, cam) if need_depth else (np.array([]), np.array([])))
        for eff in effects:
            fields, rec = resolve_effect(eff, cam, depths, weights)
            ref_name = f"{name}_c{ci:03d}_{eff['name']}"
            resolved[ref_name] = rec
            rj = {"name": ref_name, "camera_index": ci, **fields,
                  "reference": {"samples": int(eff.get("reference_samples", ref_cfg.get("samples", 256)))}}
            if "background" in cfg:
                rj["background"] = cfg["background"]
            jobs_ref.append(rj)
            for var in variants:
                for frames in frames_list:
                    seed += 1
                    gname = f"{ref_name}_{var['name']}_f{int(frames)}"
                    gj = {"name": gname, "camera_index": ci, "frames": int(frames),
                          "warmup_frames": int(gps["warmup_frames"]), "seed": seed,
                          "supersampling_factor": int(var.get("supersampling_factor", gps["supersampling_factor"])),
                          "occlusion_culling": bool(var.get("occlusion_culling", gps["occlusion_culling"])),
                          "hierarchical_culling": bool(var.get("hierarchical_culling", gps["hierarchical_culling"])),
                          "reduce_point_count": bool(var.get("reduce_point_count", gps["reduce_point_count"])),
                          "scale_alpha_cutoff": bool(var.get("scale_alpha_cutoff", gps["scale_alpha_cutoff"])),
                          "save_depth": bool(gps["save_depth"]), "save_png": bool(gps["save_png"]),
                          "profile_stages": True}
                    gj.update(copy.deepcopy(fields))
                    if "coc_max_px" in var and "dof" in gj:
                        gj["dof"]["coc_max_px"] = float(var["coc_max_px"])
                    if "motion_max_px" in var and "motion" in gj:
                        gj["motion"]["motion_max_px"] = float(var["motion_max_px"])
                    if var.get("disable_dof") and "dof" in gj:
                        gj.pop("dof")
                    if "background" in cfg:
                        gj["background"] = cfg["background"]
                    jobs_gps.append(gj)
                    spp = int(frames) * int(gps["samples_per_pixel"])
                    pairs.append({"test": os.path.join(gps_dir, gname + ".pfm"),
                                  "ref": os.path.join(ref_dir, ref_name + ".pfm"),
                                  "meta": {"config": name, "camera": ci, "effect": eff["name"],
                                           "variant": var["name"], "frames": int(frames), "spp": spp,
                                           **{k: v for k, v in rec.items() if isinstance(v, (int, float))}}})

    scene_block = {"model_path": mp, "camera_path": cam_path, "width": width,
                   "samples_per_pixel": int(gps["samples_per_pixel"])}
    with open(os.path.join(run, "jobs_gps.json"), "w") as f:
        json.dump({"scene": scene_block, "jobs": jobs_gps}, f, indent=1)
    with open(os.path.join(run, "jobs_ref.json"), "w") as f:
        json.dump({"scene": scene_block, "jobs": jobs_ref}, f, indent=1)
    with open(os.path.join(run, "manifest.json"), "w") as f:
        json.dump({"config": os.path.abspath(a.config), "gps_dir": gps_dir, "ref_dir": ref_dir,
                   "scene": scene_block, "pairs": pairs}, f, indent=1)
    with open(os.path.join(run, "resolved.json"), "w") as f:
        json.dump(resolved, f, indent=1)
    print(f"{len(jobs_gps)} GPS jobs, {len(jobs_ref)} reference jobs -> {run}")
    return run


if __name__ == "__main__":
    main()
