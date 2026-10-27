# Patch 0010 GPU checks (daily 10-27 Sec. 22): byte identity of PFMs.
import json, os, subprocess, sys, filecmp, copy
E1 = "/dev/shm/gpsdof/runs/e1_interleave_bicycle/jobs_gps.json"
B10 = "/data/guanchenhao/gps_dof/Graphics/build/gps/build/gps_headless"
B09 = "/dev/shm/gpsdof/perf/b0009/gps_headless"
gpu, OUT = sys.argv[1], sys.argv[2]
d = json.load(open(E1)); scene = d["scene"]
J = {j["name"].replace("e1_interleave_bicycle_", ""): j for j in d["jobs"]}
def pfm(j, name, **kw):
    j = copy.deepcopy(j); j.update(save_pfm=True, save_png=False, name=name); j.update(kw); return j
def unclamp(j, how):          # how: "zero" | "missing" | "big"
    j = copy.deepcopy(j)
    for key, sub in (("dof", "coc_max_px"), ("motion", "motion_max_px")):
        if key in j:
            if how == "missing": j[key].pop(sub, None)
            else: j[key][sub] = 0.0 if how == "zero" else 100000.0
    return j
base = [k for k in J if k.endswith("_f4") and any(s in k for s in
        ("dof16_ours_r2_f4", "mbcam48_ours_r2_f4", "mbobj32_ours_r2_ld_f4", "dof16_ours_r4_f4", "mbcam48_ours_r4_f4", "dof4_ours_r2_ld_f4"))]
jobs = {"on": [], "off": []}
for k in base:
    for tag, cfg in (("cl", J[k]), ("nc", unclamp(J[k], "zero"))):
        for mode, v in (("on", True), ("off", False)):
            jobs[mode].append(pfm(cfg, f"{k}_{tag}", interleave_compaction=v))
# check 5: missing / 0 / 100000 for two nc jobs (compaction on)
c5 = []
for k in ("c050_dof16_ours_r2_f4", "c000_mbcam48_ours_r2_f4"):
    for how in ("missing", "zero", "big"):
        c5.append(pfm(unclamp(J[k], how), f"{k}_c5{how}"))
# check 3: pinhole and moment jobs, both binaries
c3 = [pfm(J[k], k) for k in J if k.endswith("_f4") and ("pinhole_ours_f4" in k or "moment_f4" in k) and ("dof16" in k or "mbcam48" in k or "pinhole" in k or "mbobj32" in k)]
os.makedirs(OUT, exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
def run(binp, js, od):
    p = f"{OUT}/{od}.json"; json.dump({"scene": scene, "jobs": js}, open(p, "w"))
    subprocess.run([binp, "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
                    "--set-target-width", str(scene["width"]), "--samples-per-pixel", str(scene["samples_per_pixel"]),
                    "--supersampling-factor", "2", "--jobs", p, "--out-dir", f"{OUT}/{od}"],
                   cwd="/data/guanchenhao/gps_dof/Graphics", env=env, check=True, stdout=subprocess.DEVNULL)
run(B10, jobs["on"], "on"); run(B10, jobs["off"], "off")
run(B10, c5, "c5"); run(B10, c3, "c3_0010"); run(B09, c3, "c3_0009")
same = lambda a, b: os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)
n1 = sum(same(f"{OUT}/on/{j['name']}.pfm", f"{OUT}/off/{j['name']}.pfm") for j in jobs["on"])
print(f"[1] compaction on == off: {n1}/{len(jobs['on'])} byte-identical")
for j in jobs["on"]:
    if not same(f"{OUT}/on/{j['name']}.pfm", f"{OUT}/off/{j['name']}.pfm"): print("    DIFFERS", j["name"])
for k in ("c050_dof16_ours_r2_f4", "c000_mbcam48_ours_r2_f4"):
    a, b, c = (f"{OUT}/c5/{k}_c5{h}.pfm" for h in ("missing", "zero", "big"))
    print(f"[5] {k}: missing == 0: {same(a, b)}, 0 == 100000: {same(b, c)}")
n3 = sum(same(f"{OUT}/c3_0010/{j['name']}.pfm", f"{OUT}/c3_0009/{j['name']}.pfm") for j in c3)
print(f"[3] pinhole / moment 0010 == 0009: {n3}/{len(c3)} byte-identical")
for j in c3:
    if not same(f"{OUT}/c3_0010/{j['name']}.pfm", f"{OUT}/c3_0009/{j['name']}.pfm"): print("    DIFFERS", j["name"])
for j in jobs["on"][:2]:
    r = json.load(open(f"{OUT}/on/{j['name']}.json")); print("    report:", j["name"], "coc_max", r.get("effects", {}).get("coc_max_px"), "compacted", r.get("compacted_kernel"))
