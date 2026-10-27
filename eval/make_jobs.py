"""Expand an experiment YAML into job files for gps_headless and the reference.

    python eval/make_jobs.py eval/configs/dof_bicycle.yaml [--out runs/dof_bicycle]

Writes into the run directory
  jobs_gps.json      -> gps_headless --jobs
  jobs_ref.json      -> reference/render_reference.py --jobs
  manifest.json      -> eval/metrics.py --manifest (pairs GPS output <-> reference)
  resolved.json      -> the concrete aperture / focus / motion per camera and effect
  jobs_baseline_<b>.json  (only with ``baselines``) -> eval/baselines/<script>.py --jobs

Effects (one reference image per camera) are listed under ``effects``; GPS-only
ablations (same reference) under ``variants``; GPS methods (plan v2: interleaved R=1/2/4
vs the moment-matching baseline) under ``methods``. See eval/configs/README.md.

Scene-independent parameters
  dof.focus: auto            -> opacity-weighted median view depth of the visible Gaussians
  dof.coc_px + at_depth_factor k
                             -> aperture A such that a point at depth k * z_f has a CoC
                                radius of coc_px output pixels: A = c z_f / (f (1 - 1/k))
  motion.camera_shift_px P   -> shutter-open camera shifted along its own x axis so that a
                                point at the focus/median depth moves P output pixels

Plan-v2 extensions (all optional; a config without them expands exactly as before)
  methods: [{name, method, interleave, frame_sampler}]
                             -> every GPS job of a blurred effect is fanned out once per
                                method (job fields "method" / "interleave" / "frame_sampler");
                                pinhole effects get one job (method "default"). No ``methods``
                                = no fields passed, the headless default applies, method
                                column "default".
  frame_sampler: ld_fixed_jitter | ld | random
                             -> (top level, patch 0008) written into every GPS job; a method's
                                own ``frame_sampler`` wins. Absent everywhere = the field is
                                omitted and the headless default (ld_fixed_jitter) applies.
  effects[].cameras          -> render this effect only for these camera indices
  crops: [{name, camera, rect: [x0, y0, x1, y1], effects?}]
                             -> output-pixel rectangles (top-down rows, x1/y1 exclusive)
                                attached to the matching manifest pairs; eval/metrics.py
                                reports signed bias / RMSE / PSNR / luminance bias inside them
  baselines: [{name, script, effects?}]
                             -> non-GPS renderers (eval/baselines/<script>.py --jobs ...) whose
                                outputs are paired with the same references (method = name)
  reference_from: [run dirs] -> reuse reference images of earlier runs whose reference job is
                                identical (same scene, camera, resolved dof/motion, samples,
                                background); matching references are symlinked into <run>/ref
  scenes: [{tag, model_path, ...}] + --scene TAG
                             -> one config for several scenes (scaling); the run is <name>_<tag>
"""
from __future__ import annotations

import argparse
import copy
import glob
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

METHOD_KINDS = ("interleaved", "moment")
INTERLEAVE_R = (1, 2, 4)
FRAME_SAMPLERS = ("ld_fixed_jitter", "ld", "random")   # gps_headless "frame_sampler" (patch 0008)
HEADLESS_DEFAULT_R = 2                                 # patch 0008 (0007: 4)
DEFAULT_METHOD = "default"
BASELINE_SCRIPTS = {"dofgs_gsplat": os.path.join(ROOT, "eval", "baselines", "dofgs_gsplat.py"),
                    "postprocess_dof": os.path.join(ROOT, "eval", "baselines", "postprocess_dof.py")}


def parse_methods(cfg):
    """``methods:`` -> [{name, fields, kind, interleave}], or None when absent (old behaviour).

    ``fields`` is what goes into the gps_headless job: {"method": kind} plus {"interleave": R}
    and {"frame_sampler": s} when given. An interleaved method without ``interleave`` uses the
    headless default (R = 2 since patch 0008)."""
    ms = cfg.get("methods")
    if not ms:
        return None
    out, seen = [], set()
    for m in ms:
        if isinstance(m, str):
            m = {"name": m}
        name = str(m["name"])
        if name in seen or name == DEFAULT_METHOD:
            raise ValueError(f"methods: duplicate or reserved name {name!r}")
        seen.add(name)
        kind = m.get("method", "interleaved")
        if kind not in METHOD_KINDS:
            raise ValueError(f"methods[{name}]: method must be one of {METHOD_KINDS}, got {kind!r}")
        fields = {"method": kind}
        R = None
        if m.get("interleave") is not None:
            if kind != "interleaved":
                raise ValueError(f"methods[{name}]: 'interleave' only applies to method 'interleaved'")
            R = int(m["interleave"])
            if R not in INTERLEAVE_R:
                raise ValueError(f"methods[{name}]: interleave must be one of {INTERLEAVE_R}, got {R}")
            fields["interleave"] = R
        if m.get("frame_sampler") is not None:
            fields["frame_sampler"] = parse_frame_sampler(m["frame_sampler"], f"methods[{name}]")
        out.append({"name": name, "fields": fields, "kind": kind,
                    "interleave": R if R is not None else (HEADLESS_DEFAULT_R if kind == "interleaved" else 0)})
    return out


def parse_frame_sampler(v, where="frame_sampler"):
    v = str(v)
    if v not in FRAME_SAMPLERS:
        raise ValueError(f"{where}: frame_sampler must be one of {FRAME_SAMPLERS}, got {v!r}")
    return v


def top_frame_sampler(cfg):
    """Top-level ``frame_sampler:`` (None = omit the job field, headless default)."""
    v = cfg.get("frame_sampler")
    return None if v is None else parse_frame_sampler(v)


def parse_crops(cfg):
    out = []
    for c in cfg.get("crops") or []:
        r = [int(v) for v in c["rect"]]
        if len(r) != 4 or r[2] <= r[0] or r[3] <= r[1] or min(r) < 0:
            raise ValueError(f"crop {c.get('name')}: rect must be [x0, y0, x1, y1] with 0 <= x0 < x1, 0 <= y0 < y1")
        out.append({"name": str(c["name"]), "camera": int(c["camera"]), "rect": r,
                    "effects": list(c["effects"]) if c.get("effects") else None})
    return out


def crops_for(crops, ci, effect_name):
    return [{"name": c["name"], "rect": c["rect"]} for c in crops
            if c["camera"] == ci and (c["effects"] is None or effect_name in c["effects"])]


def parse_baselines(cfg):
    out = []
    for b in cfg.get("baselines") or []:
        script = b.get("script", b["name"])
        path = BASELINE_SCRIPTS.get(script, script if os.path.isabs(script) else os.path.join(ROOT, script))
        out.append({"name": str(b["name"]), "script": path,
                    "effects": list(b["effects"]) if b.get("effects") else None,
                    "need_gb": float(b.get("need_gb", 8))})
    return out


def scene_tags(cfg):
    return [s["tag"] for s in cfg.get("scenes") or []]


def select_scene(cfg, tag=None):
    """Resolve ``scenes:`` (several scenes in one config) to a single-scene config."""
    scenes = cfg.get("scenes")
    if not scenes:
        if tag is not None:
            raise ValueError("--scene given but the config has no 'scenes:' list")
        return cfg
    if tag is None:
        raise ValueError(f"config has scenes {scene_tags(cfg)}: pass --scene TAG")
    sc = next((s for s in scenes if s["tag"] == tag), None)
    if sc is None:
        raise ValueError(f"unknown scene tag {tag!r} (have {scene_tags(cfg)})")
    out = copy.deepcopy(cfg)
    out.pop("scenes")
    out["scene"] = dict(cfg.get("scene") or {}, **{k: v for k, v in sc.items() if k not in ("tag", "resources")})
    out["resources"] = dict(cfg.get("resources") or {}, **(sc.get("resources") or {}))
    out["name"] = f"{cfg['name']}_{tag}"
    return out


def _canon(x):
    if isinstance(x, float):
        return float(f"{x:.7g}")
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


def _norm_path(p):
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(ROOT, p))


def reference_key(scene, job):
    """Everything that determines a reference image (not its name); floats to 7 digits."""
    d = {k: v for k, v in job.items() if k != "name"}
    d["reference"] = {"samples": int((job.get("reference") or {}).get("samples", 256))}
    d["_scene"] = [_norm_path(scene["model_path"]), _norm_path(scene["camera_path"]), int(scene["width"])]
    return json.dumps(_canon(d), sort_keys=True)


def reuse_references(run, sources, verbose=True):
    """Symlink identical reference renders of earlier runs into <run>/ref (``reference_from``).

    A reference is reused only when ``reference_key`` matches exactly; render_reference.py's
    --skip-existing then skips it. Returns {our name: source pfm}; the mapping is also
    written to <run>/ref/reused.json. Idempotent."""
    if not sources:
        return {}
    with open(os.path.join(run, "jobs_ref.json")) as f:
        own = json.load(f)
    ref_dir = os.path.join(run, "ref")
    os.makedirs(ref_dir, exist_ok=True)
    index = {}
    for src in sources:
        sdir = _norm_path(src)
        jp = os.path.join(sdir, "jobs_ref.json")
        if not os.path.exists(jp):
            if verbose:
                print(f"reference_from: {sdir} has no jobs_ref.json, skipped")
            continue
        with open(jp) as f:
            sj = json.load(f)
        for j in sj["jobs"]:
            if os.path.exists(os.path.join(sdir, "ref", j["name"] + ".pfm")):
                index.setdefault(reference_key(sj["scene"], j), (sdir, j["name"]))
    done = {}
    for j in own["jobs"]:
        name = j["name"]
        hit = index.get(reference_key(own["scene"], j))
        if hit is None:
            continue
        sdir, sname = hit
        if os.path.abspath(sdir) == os.path.abspath(run):
            continue
        sref = os.path.join(sdir, "ref")
        files = [(sname + ".pfm", name + ".pfm"), (sname + ".png", name + ".png"),
                 (sname + "_ref.json", name + "_ref.json")]
        files += [(os.path.basename(p), name + os.path.basename(p)[len(sname):])
                  for p in glob.glob(os.path.join(sref, sname + "_n*.pfm"))]
        for a_, b_ in files:
            src_p, dst_p = os.path.join(sref, a_), os.path.join(ref_dir, b_)
            if os.path.exists(src_p) and not os.path.lexists(dst_p):
                os.symlink(os.path.abspath(src_p), dst_p)
        done[name] = os.path.join(sref, sname + ".pfm")
    if done:
        rp = os.path.join(ref_dir, "reused.json")
        prev = {}
        if os.path.exists(rp):
            with open(rp) as f:
                prev = json.load(f)
        prev.update(done)
        with open(rp, "w") as f:
            json.dump(prev, f, indent=1)
    if verbose:
        print(f"reference_from: reused {len(done)} of {len(own['jobs'])} references")
    return done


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
    ap.add_argument("--scene", default=None, help="scene tag of a config with a 'scenes:' list")
    ap.add_argument("--reference-from", default=None,
                    help="comma separated run dirs; replaces the config's reference_from")
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = select_scene(yaml.safe_load(f), a.scene)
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
    methods = parse_methods(cfg)
    frame_sampler = top_frame_sampler(cfg)
    crops = parse_crops(cfg)
    baselines = parse_baselines(cfg)
    ref_from = a.reference_from.split(",") if a.reference_from else list(cfg.get("reference_from") or [])

    need_depth = any(("dof" in e) or ("motion" in e) for e in effects)
    xyz = op = None
    if need_depth:
        xyz, op, n_total = sample_means_opacity(mp)
        print(f"sampled {len(xyz)} of {n_total} Gaussians for depth statistics")

    jobs_gps, jobs_ref, pairs, resolved = [], [], [], {}
    jobs_base = {b["name"]: [] for b in baselines}
    gps_dir = os.path.join(run, "gps")
    ref_dir = os.path.join(run, "ref")
    seed = 0
    for ci in cams_idx:
        cam = gps_camera(entries[ci], width, size_from=entries[0])
        depths, weights = (visible_depths(xyz, op, cam) if need_depth else (np.array([]), np.array([])))
        for eff in effects:
            if eff.get("cameras") is not None and ci not in [int(c) for c in eff["cameras"]]:
                continue
            fields, rec = resolve_effect(eff, cam, depths, weights)
            ref_name = f"{name}_c{ci:03d}_{eff['name']}"
            resolved[ref_name] = rec
            rj = {"name": ref_name, "camera_index": ci, **fields,
                  "reference": {"samples": int(eff.get("reference_samples", ref_cfg.get("samples", 256)))}}
            if "background" in cfg:
                rj["background"] = cfg["background"]
            jobs_ref.append(rj)
            pair_crops = crops_for(crops, ci, eff["name"])
            num_rec = {k: v for k, v in rec.items() if isinstance(v, (int, float))}
            blurred = ("dof" in fields) or ("motion" in fields)
            # methods only matter for blurred effects; a pinhole effect keeps one job (headless default)
            eff_methods = methods if (methods and blurred) else [None]
            for var in variants:
                for meth in eff_methods:
                    for frames in frames_list:
                        seed += 1
                        mtag = f"_{meth['name']}" if meth else ""
                        gname = f"{ref_name}_{var['name']}{mtag}_f{int(frames)}"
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
                        if frame_sampler is not None:
                            gj["frame_sampler"] = frame_sampler
                        if meth:
                            gj.update(meth["fields"])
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
                        meta = {"config": name, "camera": ci, "effect": eff["name"],
                                "variant": var["name"], "frames": int(frames), "spp": spp}
                        if methods is not None:
                            meta.update({"method": meth["name"] if meth else DEFAULT_METHOD,
                                         "method_kind": meth["kind"] if meth else "",
                                         "interleave": meth["interleave"] if meth else ""})
                        meta.update(num_rec)
                        pair = {"test": os.path.join(gps_dir, gname + ".pfm"),
                                "ref": os.path.join(ref_dir, ref_name + ".pfm"), "meta": meta}
                        if meth:
                            pair["expect"] = dict(meth["fields"])  # checked against the GPS JSON echo
                            if "frame_sampler" in gj:
                                pair["expect"]["frame_sampler"] = gj["frame_sampler"]
                        if pair_crops:
                            pair["crops"] = pair_crops
                        pairs.append(pair)
            for b in baselines:
                use = (eff["name"] in b["effects"]) if b["effects"] is not None else ("dof" in fields)
                if not use:
                    continue
                jobs_base[b["name"]].append(copy.deepcopy(rj))
                meta = {"config": name, "camera": ci, "effect": eff["name"], "variant": "baseline",
                        "frames": 1, "spp": 1}
                if methods is not None:
                    meta.update({"method": b["name"], "method_kind": "baseline", "interleave": ""})
                else:
                    meta["variant"] = b["name"]
                meta.update(num_rec)
                pair = {"test": os.path.join(run, f"baseline_{b['name']}", ref_name + ".pfm"),
                        "ref": os.path.join(ref_dir, ref_name + ".pfm"), "meta": meta}
                if pair_crops:
                    pair["crops"] = pair_crops
                pairs.append(pair)

    scene_block = {"model_path": mp, "camera_path": cam_path, "width": width,
                   "samples_per_pixel": int(gps["samples_per_pixel"])}
    with open(os.path.join(run, "jobs_gps.json"), "w") as f:
        json.dump({"scene": scene_block, "jobs": jobs_gps}, f, indent=1)
    with open(os.path.join(run, "jobs_ref.json"), "w") as f:
        json.dump({"scene": scene_block, "jobs": jobs_ref}, f, indent=1)
    man_baselines = []
    for b in baselines:
        if not jobs_base[b["name"]]:
            continue
        jp = os.path.join(run, f"jobs_baseline_{b['name']}.json")
        with open(jp, "w") as f:
            json.dump({"scene": scene_block, "jobs": jobs_base[b["name"]]}, f, indent=1)
        man_baselines.append({"name": b["name"], "script": b["script"], "jobs": jp, "need_gb": b["need_gb"],
                              "out_dir": os.path.join(run, f"baseline_{b['name']}")})
    man = {"config": os.path.abspath(a.config), "gps_dir": gps_dir, "ref_dir": ref_dir,
           "scene": scene_block, "pairs": pairs}
    if methods is not None:
        man["methods"] = [{"name": m["name"], **m["fields"]} for m in methods]
    if frame_sampler is not None:
        man["frame_sampler"] = frame_sampler
    if man_baselines:
        man["baselines"] = man_baselines
    if ref_from:
        man["reference_from"] = ref_from
    with open(os.path.join(run, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    with open(os.path.join(run, "resolved.json"), "w") as f:
        json.dump(resolved, f, indent=1)
    nb = sum(len(v) for v in jobs_base.values())
    print(f"{len(jobs_gps)} GPS jobs, {len(jobs_ref)} reference jobs"
          + (f", {nb} baseline jobs" if nb else "") + f" -> {run}")
    if ref_from:
        reuse_references(run, ref_from)
    return run


if __name__ == "__main__":
    main()
