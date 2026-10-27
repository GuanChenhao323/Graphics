# Patch 0009: compaction on vs off, same binary. mode "pfm": 4-frame jobs with PFMs, byte compare;
# mode "time": 64-frame jobs, alternating reps, gpu_ms_median.
import json, os, subprocess, sys, statistics as st, filecmp
E1 = "/dev/shm/gpsdof/runs/e1_interleave_bicycle/jobs_gps.json"
BIN = os.environ.get("BIN", "/data/guanchenhao/gps_dof/Graphics/build/gps/build/gps_headless")
mode, gpu, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
d = json.load(open(E1)); scene = d["scene"]
if mode == "pfm":
    keep = ("dof16_ours_r2_f4", "mbcam48_ours_r2_f4", "mbobj32_ours_r2_ld_f4", "dof16_ours_r4_f4",
            "mbcam48_ours_r4_f4", "dof4_ours_r2_ld_f4")
    base = [dict(j, save_pfm=True, save_png=False) for j in d["jobs"] if j["name"].endswith(keep)]
else:
    keep = ("pinhole_ours_f64", "dof16_ours_r2_f64", "dof16_ours_r2_ld_f64", "dof16_ours_r4_f64",
            "mbcam48_ours_r2_f64", "mbcam48_ours_r2_ld_f64", "mbcam48_ours_r4_f64", "mbobj32_ours_r2_ld_f64",
            "dof4_ours_r2_ld_f64")
    base = [dict(j, save_pfm=False, save_png=False, warmup_frames=8) for j in d["jobs"] if j["name"].endswith(keep)]
os.makedirs(OUT, exist_ok=True)
tags = {"on": True, "off": False}
for t, v in tags.items():
    json.dump({"scene": scene, "jobs": [dict(j, interleave_compaction=v) for j in base]}, open(f"{OUT}/jobs_{t}.json", "w"), indent=1)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
res = {}
for r in range(reps if mode == "time" else 1):
    for t in ("off", "on"):
        od = f"{OUT}/{t}_rep{r}"
        subprocess.run([BIN, "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
                        "--set-target-width", str(scene["width"]), "--samples-per-pixel", str(scene["samples_per_pixel"]),
                        "--supersampling-factor", "2", "--jobs", f"{OUT}/jobs_{t}.json", "--out-dir", od],
                       cwd="/data/guanchenhao/gps_dof/Graphics", env=env, check=True, stdout=subprocess.DEVNULL)
        for f in sorted(os.listdir(od)):
            if f.endswith(".json") and f != "run_summary.json":
                rep = json.load(open(f"{od}/{f}"))
                res.setdefault((t, f[:-5]), []).append((rep["gpu_ms_median"], rep.get("compacted_kernel")))
        print(t, r, "done", flush=True)
names = sorted({n for _, n in res})
if mode == "pfm":
    for n in names:
        a, b = f"{OUT}/off_rep0/{n}.pfm", f"{OUT}/on_rep0/{n}.pfm"
        same = filecmp.cmp(a, b, shallow=False)
        print(("IDENTICAL " if same else "DIFFERS   ") + n.replace("e1_interleave_bicycle_", ""),
              "compacted:", res[("off", n)][0][1], res[("on", n)][0][1])
else:
    json.dump({f"{t}|{n}": v for (t, n), v in res.items()}, open(f"{OUT}/ab_raw.json", "w"), indent=1)
    med = lambda t, n: st.median(x[0] for x in res[(t, n)])
    print(f"{'job':34s} {'off ms':>7s} {'on ms':>7s} {'on/off':>6s} {'off/pin':>7s} {'on/pin':>6s} kern")
    for n in names:
        s = n.replace("e1_interleave_bicycle_", ""); cam = s.split("_")[0]
        pin = med("on", f"e1_interleave_bicycle_{cam}_pinhole_ours_f64")
        a, b = med("off", n), med("on", n)
        print(f"{s:34s} {a:7.2f} {b:7.2f} {b/a:6.3f} {a/pin:7.3f} {b/pin:6.3f} {res[('on', n)][0][1]}")
