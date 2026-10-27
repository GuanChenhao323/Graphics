# Patch 0010 vs 0009 frame time (same jobs, clamps explicit, compaction on), plus 0010 unclamped.
import json, os, subprocess, sys, statistics as st, copy
E1 = "/dev/shm/gpsdof/runs/e1_interleave_bicycle/jobs_gps.json"
BINS = {"b09": "/dev/shm/gpsdof/perf/b0009/gps_headless", "b10": "/data/guanchenhao/gps_dof/Graphics/build/gps/build/gps_headless"}
gpu, OUT, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(E1)); scene = d["scene"]
keep = ("pinhole_ours_f64", "dof16_ours_r2_ld_f64", "dof16_ours_r4_f64", "mbcam48_ours_r2_ld_f64", "mbcam48_ours_r4_f64",
        "mbobj32_ours_r2_ld_f64", "dof16_ours_moment_f64", "mbcam48_ours_moment_f64")
jobs = []
for j in d["jobs"]:
    if j["name"].endswith(keep):
        j = dict(copy.deepcopy(j), save_pfm=False, save_png=False, warmup_frames=8)
        if "motion" in j: j["motion"].setdefault("motion_max_px", 256.0)
        jobs.append(j)
nc = []
for j in jobs:
    if ("dof" in j or "motion" in j) and "interleave" in j and "mbobj" not in j["name"]:
        k = copy.deepcopy(j); k["name"] += "_nc"
        if "dof" in k: k["dof"]["coc_max_px"] = 0.0
        if "motion" in k: k["motion"]["motion_max_px"] = 0.0
        nc.append(k)
os.makedirs(OUT, exist_ok=True)
json.dump({"scene": scene, "jobs": jobs}, open(f"{OUT}/jobs.json", "w"))
json.dump({"scene": scene, "jobs": jobs + nc}, open(f"{OUT}/jobs10.json", "w"))
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
res = {}
for r in range(reps):
    for t in ("b09", "b10"):
        od = f"{OUT}/{t}_{r}"
        subprocess.run([BINS[t], "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
                        "--set-target-width", str(scene["width"]), "--samples-per-pixel", "1", "--supersampling-factor", "2",
                        "--jobs", f"{OUT}/jobs{'10' if t == 'b10' else ''}.json", "--out-dir", od],
                       cwd="/data/guanchenhao/gps_dof/Graphics", env=env, check=True, stdout=subprocess.DEVNULL)
        for f in os.listdir(od):
            if f.endswith(".json") and f != "run_summary.json":
                res.setdefault((t, f[:-5]), []).append(json.load(open(f"{od}/{f}"))["gpu_ms_median"])
json.dump({f"{t}|{n}": v for (t, n), v in res.items()}, open(f"{OUT}/ab_raw.json", "w"), indent=1)
med = lambda t, n: st.median(res[(t, n)]) if (t, n) in res else float("nan")
print(f"{'job':36s} {'0009':>7s} {'0010':>7s} {'10/09':>6s} {'0010 nc':>8s} {'nc/pin':>6s} {'cl/pin':>6s}")
for n in sorted({n for t, n in res if t == "b09"}):
    s = n.replace("e1_interleave_bicycle_", ""); cam = s.split("_")[0]
    pin = med("b10", f"e1_interleave_bicycle_{cam}_pinhole_ours_f64")
    a, b, c = med("b09", n), med("b10", n), med("b10", n + "_nc")
    print(f"{s:36s} {a:7.2f} {b:7.2f} {b/a:6.3f} {c:8.2f} {c/pin:6.3f} {b/pin:6.3f}")
