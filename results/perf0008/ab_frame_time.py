# A/B frame-time bench: patch-0006 binary vs patch-0008 binary, same GPU, alternating reps.
import json, os, subprocess, sys, statistics as st
E1 = "/dev/shm/gpsdof/runs/e1_interleave_bicycle/jobs_gps.json"
OUT = "/dev/shm/gpsdof/perf/ab0008"
BINS = {"p0006": "/dev/shm/gpsdof/perf/old/build/gps_headless",
        "p0008": "/data/guanchenhao/gps_dof/Graphics/build/gps/build/gps_headless"}
gpu = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
d = json.load(open(E1)); scene = d["scene"]
keep = ("pinhole_ours_f64", "dof16_ours_moment_f64", "mbcam48_ours_moment_f64",
        "dof16_ours_r2_f64", "dof16_ours_r2_ld_f64", "dof16_ours_r4_f64",
        "mbcam48_ours_r2_f64", "mbcam48_ours_r2_ld_f64", "mbcam48_ours_r4_f64",
        "mbobj32_ours_moment_f64", "mbobj32_ours_r2_ld_f64")
jobs = []
for j in d["jobs"]:
    if j["name"].endswith(keep):
        j = dict(j, save_png=False, save_pfm=False, warmup_frames=8)
        jobs.append(j)
old_jobs = [dict((k, v) for k, v in j.items() if k not in ("method", "interleave", "frame_sampler"))
            for j in jobs if j["name"].endswith(("pinhole_ours_f64", "moment_f64"))]
os.makedirs(OUT, exist_ok=True)
for tag, js in (("p0006", old_jobs), ("p0008", jobs)):
    json.dump({"scene": scene, "jobs": js}, open(f"{OUT}/jobs_{tag}.json", "w"), indent=1)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
res = {}
for r in range(reps):
    for tag in ("p0006", "p0008"):
        od = f"{OUT}/{tag}_rep{r}"
        cmd = [BINS[tag], "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
               "--set-target-width", str(scene["width"]), "--samples-per-pixel", str(scene["samples_per_pixel"]),
               "--supersampling-factor", "2", "--jobs", f"{OUT}/jobs_{tag}.json", "--out-dir", od]
        subprocess.run(cmd, cwd="/data/guanchenhao/gps_dof/Graphics", env=env, check=True,
                       stdout=subprocess.DEVNULL)
        for f in os.listdir(od):
            if f.endswith("_f64.json"):
                rep = json.load(open(f"{od}/{f}"))
                res.setdefault((tag, f[:-5]), []).append(rep["gpu_ms_median"])
        print(tag, r, "done", flush=True)
out = {f"{t}|{n}": v for (t, n), v in res.items()}
json.dump(out, open(f"{OUT}/ab_raw.json", "w"), indent=1)
# table
def med(t, n): v = res.get((t, n)); return st.median(v) if v else None
names = sorted({n for _, n in res})
rows = []
for n in names:
    short = n.replace("e1_interleave_bicycle_", "")
    a, b = med("p0006", n), med("p0008", n)
    cam = short.split("_")[0]
    pin = med("p0008", f"e1_interleave_bicycle_{cam}_pinhole_ours_f64")
    rows.append((short, a, b, b / a if a else None, b / pin))
print(f"{'job':40s} {'0006 ms':>8s} {'0008 ms':>8s} {'08/06':>6s} {'/pin08':>6s}")
for s, a, b, r, rp in rows:
    print(f"{s:40s} {a if a else float('nan'):8.2f} {b:8.2f} {r if r else float('nan'):6.3f} {rp:6.3f}")
