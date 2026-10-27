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
    # configs without `methods:` pass no method fields and are labelled "default"
    assert all("method" not in j and "interleave" not in j for j in jobs_gps)
    assert {r_["method"] for r_ in rows} == {"default"}

    plan_v2_methods_and_crops(tmp, scene_dir, run, cfg)
    repo_configs_parse()
    if os.environ.get("KEEP_TMP"):
        print(f"outputs kept in {tmp}")
    else:
        shutil.rmtree(tmp)
    print("PASS")
    return 0


CROP = [20, 16, 70, 46]   # x0, y0, x1, y1 in the 96x72 test image
MOMENT_BIAS = 0.08        # what the fake "moment" renderer adds inside the crop (too opaque/bright)


def fake_gps(run, jobs, rng, gpu_ms=lambda j: 10.0):
    """Mock gps_headless: reference + noise ~ 1/sqrt(frames); 'moment' jobs get a bias inside CROP
    (camera 0); the per-job JSON echoes method/interleave like patch 0007's headless."""
    os.makedirs(os.path.join(run, "gps"), exist_ok=True)
    for jg in jobs:
        ref_name = jg["name"].split("_ours")[0]
        ref = read_pfm(os.path.join(run, "ref", ref_name + ".pfm"))
        img = ref + rng.normal(0, 0.05 / np.sqrt(jg["frames"]), ref.shape).astype(np.float32)
        if jg.get("method") == "moment" and jg["camera_index"] == 0:
            img[CROP[1]:CROP[3], CROP[0]:CROP[2]] += MOMENT_BIAS
        write_pfm(os.path.join(run, "gps", jg["name"] + ".pfm"), img)
        rep = {"gpu_ms_median": gpu_ms(jg), "wall_ms_median": 11.0, "points_mean": 1e6,
               "stage_ms_mean": {"preprocess": 2, "distribute": 1, "splat": 6, "resolve": 1}}
        if "dof" in jg or "motion" in jg:   # headless defaults (patch 0008) when the job has no fields
            rep.update({"method": jg.get("method", "interleaved"),
                        "interleave": jg.get("interleave", 2 if jg.get("method", "interleaved") == "interleaved" else 0),
                        "frame_sampler": jg.get("frame_sampler", "ld_fixed_jitter")})
        with open(os.path.join(run, "gps", jg["name"] + ".json"), "w") as f:
            json.dump(rep, f)


def plan_v2_methods_and_crops(tmp, scene_dir, run1, cfg1):
    """methods: fan-out, reference_from reuse, effects[].cameras, crops: metrics, baselines:,
    the per-method plots, the E2 grid and the E0 comparison - all with mocked renderers."""
    import plots
    sys.path.insert(0, os.path.join(ROOT, "eval", "tools"))
    import compare_e0
    import ghosting_grid

    eff = {e["name"]: e for e in cfg1["effects"]}
    cfg = {
        "name": "cpu_methods",
        "scene": {"model_path": scene_dir, "width": 96},
        "cameras": [0, 1],
        "gps": {"frames": [1, 4, 16], "samples_per_pixel": 1, "occlusion_culling": False},
        "reference": {"samples": 32, "checkpoints": [8, 32]},
        "reference_from": [run1],
        "effects": [eff["pinhole"], eff["dof4"], dict(eff["mbcam"], cameras=[1])],
        "methods": [{"name": "r1", "method": "interleaved", "interleave": 1, "frame_sampler": "random"},
                    {"name": "r4", "method": "interleaved", "interleave": 4},
                    {"name": "moment", "method": "moment"}],
        "baselines": [{"name": "dofgs", "script": "dofgs_gsplat", "effects": ["dof4"]}],
        "crops": [{"name": "fg", "camera": 0, "rect": CROP}],
    }
    cfg_path = os.path.join(tmp, "cfg_methods.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)
    run = os.path.join(tmp, "run_methods")
    make_jobs.main([cfg_path, "--out", run])
    jobs = json.load(open(os.path.join(run, "jobs_gps.json")))["jobs"]
    jref = json.load(open(os.path.join(run, "jobs_ref.json")))["jobs"]
    man = json.load(open(os.path.join(run, "manifest.json")))
    # refs: c0 pinhole, dof4; c1 pinhole, dof4, mbcam. GPS: pinhole 2x3 (one 'default' job each),
    # dof4 2 cams x 3 methods x 3 frames, mbcam 1 cam x 3 x 3
    assert len(jref) == 5 and len(jobs) == 6 + 18 + 9, (len(jref), len(jobs))
    for j in jobs:
        if "dof" in j or "motion" in j:
            assert j["method"] in ("interleaved", "moment"), j
            assert j.get("interleave") == {"r1": 1, "r4": 4}.get(j["name"].split("_")[-2]), j
            # frame_sampler only where the config asks for it (else the headless default applies)
            assert j.get("frame_sampler") == {"r1": "random"}.get(j["name"].split("_")[-2]), j
        else:
            assert "method" not in j and "interleave" not in j and "frame_sampler" not in j, j
    assert any(j["name"] == "cpu_methods_c000_dof4_ours_r4_f16" for j in jobs)
    # reference reuse: every reference job equals one of run1's -> all symlinked, nothing to render
    reused = json.load(open(os.path.join(run, "ref", "reused.json")))
    assert len(reused) == 5, reused
    assert all(os.path.exists(os.path.join(run, "ref", j["name"] + ".pfm")) for j in jref)
    assert os.path.islink(os.path.join(run, "ref", "cpu_methods_c001_mbcam.pfm"))
    assert os.path.exists(os.path.join(run, "ref", "cpu_methods_c000_dof4_n8.pfm"))
    # a changed job (other aperture) must not be reused
    cfg_b = dict(cfg, name="cpu_methods_b", effects=[{"name": "dof4", "dof": {"focus": "auto", "coc_px": 5}}])
    with open(os.path.join(tmp, "cfg_b.yaml"), "w") as f:
        yaml.safe_dump(cfg_b, f)
    make_jobs.main([os.path.join(tmp, "cfg_b.yaml"), "--out", os.path.join(tmp, "run_b")])
    assert not os.path.exists(os.path.join(tmp, "run_b", "ref", "reused.json"))
    # crops only on camera 0, baseline only for dof4
    assert all((p["meta"]["camera"] == 0) == bool(p.get("crops")) for p in man["pairs"])
    base = [p for p in man["pairs"] if p["meta"]["variant"] == "baseline"]
    assert len(base) == 2 and {p["meta"]["method"] for p in base} == {"dofgs"}
    assert len(json.load(open(os.path.join(run, "jobs_baseline_dofgs.json")))["jobs"]) == 2

    rng = np.random.default_rng(2)
    fake_gps(run, jobs, rng, gpu_ms=lambda j: 10.0 + (0.5 if j.get("interleave") == 4 else 0.0))
    os.makedirs(os.path.join(run, "baseline_dofgs"))
    for p in base:   # mock DOF-GS: deterministic, biased like moment in the crop
        img = read_pfm(p["ref"]).copy()
        if p["meta"]["camera"] == 0:
            img[CROP[1]:CROP[3], CROP[0]:CROP[2]] += 0.05
        write_pfm(p["test"], img)

    crop_rows = []
    rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=False, use_flip=False,
                                     crop_rows=crop_rows)
    assert len(rows) == len(jobs) + 2, len(rows)
    assert {r["method"] for r in rows} == {"default", "r1", "r4", "moment", "dofgs"}
    assert all(r["method_echo"] == {"r1": "interleaved", "r4": "interleaved", "moment": "moment"}[r["method"]]
               for r in rows if r["method"] in ("r1", "r4", "moment"))
    # frame_sampler column from the GPS report (patch 0008): pinned for r1, headless default otherwise
    assert all(r["frame_sampler"] == ("random" if r["method"] == "r1" else "ld_fixed_jitter")
               for r in rows if r["method"] in ("r1", "r4", "moment"))
    assert all("frame_sampler" not in r for r in rows if r["method"] in ("default", "dofgs"))
    metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
    metrics.write_csv(crop_rows, os.path.join(run, "metrics_crops.csv"))
    # crop rows: camera 0 only (pinhole 3 + dof4 9 + baseline 1)
    assert len(crop_rows) == 3 + 9 + 1, len(crop_rows)
    cb = {(c["effect"], c["method"], c["frames"]): c for c in crop_rows}
    assert abs(cb[("dof4", "moment", 16)]["bias"] - MOMENT_BIAS) < 0.01, cb[("dof4", "moment", 16)]
    assert abs(cb[("dof4", "r4", 16)]["bias"]) < 0.01
    assert abs(cb[("dof4", "dofgs", 1)]["lum_bias"] - 0.05) < 1e-4
    assert cb[("dof4", "moment", 16)]["rmse"] > 3 * cb[("dof4", "r4", 16)]["rmse"]
    mrow = next(r for r in rows if r["test"] == "cpu_methods_c000_dof4_ours_moment_f16.pfm")
    assert abs(mrow["crop_fg_bias"] - MOMENT_BIAS) < 0.01 and "crop_fg_rmse" in mrow
    assert "crop_fg_bias" not in next(r for r in rows if r["camera"] == 1)

    table = run_eval.summarize(rows, run, crop_rows)
    md = open(os.path.join(run, "summary.md")).read()
    assert "| dof4 | ours | moment |" in md and "## Crop regions" in md
    t = {(x["effect"], x["method"], x["frames"]): x for x in table}
    assert abs(t[("dof4", "r4", 16)]["time_ratio_vs_pinhole"] - 1.05) < 1e-9
    assert abs(t[("dof4", "moment", 16)]["time_ratio_vs_pinhole"] - 1.0) < 1e-9

    pdir = os.path.join(run, "plots")
    plots.curves(os.path.join(run, "metrics.csv"), pdir)
    written = plots.methods_plots(os.path.join(run, "metrics.csv"), pdir, ablation_frames=(4, 16))
    plots.crops_plots(os.path.join(run, "metrics_crops.csv"), pdir)
    for fn in ["psnr_vs_frames_by_method.png", "r_ablation.png", "time_ratio_by_method.png", "crop_bias.png"]:
        assert os.path.exists(os.path.join(pdir, fn)), fn
    assert len(written) == 3
    cbj = json.load(open(os.path.join(pdir, "crop_bias.json")))
    assert {(c["method"], c["frames"]) for c in cbj} >= {("moment", 16), ("r4", 16), ("dofgs", 1)}

    # E2 grid: moment | r1 | r4 | dofgs | ref at 1/4/16 frames, crop from the manifest
    outs = ghosting_grid.main([run, "--auto", "--out-dir", os.path.join(run, "grids")])
    assert len(outs) == 2 and all(os.path.exists(o) for o in outs)   # camera 0: (pinhole, dof4) x crop fg
    man2 = ghosting_grid.load_manifest(run)
    grid, cell, cells = ghosting_grid.build_grid(man2, 0, "dof4", CROP, ["moment", "r4", "dofgs", "ref"],
                                                 [1, 4, 16], scale=1)
    assert grid.shape == (3 * 30 + 2 * 4, 4 * 50 + 3 * 4, 3) and cell == (50, 30)
    assert cells[(4, "dofgs")] is not None and cells[(16, "ref")] is not None
    assert cells[(16, "moment")].mean() > cells[(16, "ref")].mean() + 0.05

    # E0 comparison: R=1 vs a shared-sample JSON (same key scheme as results/shared_sample/*.json)
    r1 = {(r["camera"], r["effect"], r["frames"]): r["psnr"] for r in rows if r["method"] == "r1"}
    shared = {f"other_config_c{c:03d}_{e}_f{fr}": {"shared": {"psnr": v + 0.1}} for (c, e, fr), v in r1.items()}
    sp = os.path.join(tmp, "shared.json")
    with open(sp, "w") as f:
        json.dump(shared, f)
    res = compare_e0.compare(run, "r1", 0.3, [sp])
    assert res["pass"] and len(res["cases"]) == len(r1), res
    assert all(abs(c["psnr_diff"] + 0.1) < 1e-9 for c in res["cases"])
    assert all(abs(c["time_ratio_vs_pinhole"] - 1.0) < 1e-9 for c in res["cases"])
    assert not compare_e0.compare(run, "r1", 0.05, [sp])["pass"]

    # scenes: one config, several scenes -> <name>_<tag> runs; scaling plot per method
    cfg_s = {"name": "cpu_scal", "scene": {"model_path": scene_dir, "width": 96},
             "scenes": [{"tag": "a", "model_path": scene_dir}, {"tag": "b", "model_path": scene_dir}],
             "cameras": [0], "gps": {"frames": [2]}, "reference": {"samples": 1},
             "effects": [eff["pinhole"], eff["dof4"]],
             "methods": [{"name": "r4", "method": "interleaved", "interleave": 4}, {"name": "moment", "method": "moment"}],
             "frame_sampler": "ld"}   # top level: written into every GPS job (patch 0008)
    with open(os.path.join(tmp, "cfg_s.yaml"), "w") as f:
        yaml.safe_dump(cfg_s, f)
    runs = run_eval.main([os.path.join(tmp, "cfg_s.yaml"), "--out", os.path.join(tmp, "scal"), "--steps", "jobs"])
    assert [os.path.basename(r_) for r_ in runs] == ["cpu_scal_a", "cpu_scal_b"], runs
    for r_ in runs:
        for j in json.load(open(os.path.join(r_, "jobs_gps.json")))["jobs"]:
            assert j["frame_sampler"] == "ld", j
            os.makedirs(os.path.join(r_, "gps"), exist_ok=True)
            with open(os.path.join(r_, "gps", j["name"] + ".json"), "w") as f:
                json.dump({"gpu_ms_median": 10.0 if "dof" not in j else 11.0}, f)
    plots.scaling(runs, os.path.join(tmp, "scal", "plots"))
    sj = json.load(open(os.path.join(tmp, "scal", "plots", "scaling.json")))
    assert set(sj) == {"pinhole", "dof4/r4", "dof4/moment"}, sj
    rj = json.load(open(os.path.join(tmp, "scal", "plots", "scaling_ratio.json")))
    assert abs(rj["dof4/r4"][0][1] - 1.1) < 1e-9
    print("plan-v2 methods / crops / reuse / baselines / scenes: OK")


def repo_configs_parse():
    """Every committed config parses (methods, crops, baselines, scenes)."""
    import glob
    for p in sorted(glob.glob(os.path.join(ROOT, "eval", "configs", "*.yaml"))):
        cfg = yaml.safe_load(open(p))
        for tag in make_jobs.scene_tags(cfg) or [None]:
            c = make_jobs.select_scene(cfg, tag)
            make_jobs.parse_methods(c)
            make_jobs.parse_crops(c)
            for b in make_jobs.parse_baselines(c):
                assert os.path.exists(b["script"]), b
    e1 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e1_interleave_bicycle.yaml")))
    rnd = {"frame_sampler": "random"}
    assert [(m["name"], m["fields"]) for m in make_jobs.parse_methods(e1)] == [
        ("r1", {"method": "interleaved", "interleave": 1, **rnd}), ("r2", {"method": "interleaved", "interleave": 2, **rnd}),
        ("r4", {"method": "interleaved", "interleave": 4, **rnd}), ("moment", {"method": "moment"}),
        ("r2_ld", {"method": "interleaved", "interleave": 2})]
    # E0/E1/E3 effect definitions must equal the runs whose references they reuse
    t4 = {e["name"]: e for e in yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "t4_dof_bicycle.yaml")))["effects"]}
    mb = {e["name"]: e for e in yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "mb_ablation_bicycle.yaml")))["effects"]}
    # top-level frame_sampler (E0) and the E1 r2_ld variant (patch 0008)
    e0 = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", "e0_interleave_parity.yaml")))
    assert make_jobs.top_frame_sampler(e0) == "random"
    assert make_jobs.top_frame_sampler(e1) is None
    for fn in ["e0_interleave_parity", "e1_interleave_bicycle", "e3_multilayer_bias"]:
        c = yaml.safe_load(open(os.path.join(ROOT, "eval", "configs", fn + ".yaml")))
        for e in c["effects"]:
            src = t4.get(e["name"]) or mb[e["name"]]
            for k in ("dof", "motion"):
                assert e.get(k) == src.get(k), (fn, e["name"], k)
            samples = e.get("reference_samples", c["reference"]["samples"])
            assert samples == (256 if e["name"] in t4 else 128), (fn, e["name"], samples)
    for bad in [{"methods": [{"name": "x", "method": "moment", "interleave": 2}]},
                {"methods": [{"name": "x", "interleave": 3}]},
                {"methods": [{"name": "x", "method": "bogus"}]},
                {"methods": [{"name": "default"}]},
                {"methods": [{"name": "x", "frame_sampler": "sobol"}]}]:
        try:
            make_jobs.parse_methods(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    try:
        make_jobs.top_frame_sampler({"frame_sampler": "sobol"})
        raise AssertionError("accepted frame_sampler sobol")
    except ValueError:
        pass
    print("repo configs parse: OK")


if __name__ == "__main__":
    sys.exit(main())
