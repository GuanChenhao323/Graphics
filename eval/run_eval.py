"""End-to-end experiment driver: jobs -> reference -> GPS -> metrics -> summary/plots.

    python eval/run_eval.py eval/configs/dof_bicycle.yaml                # everything
    python eval/run_eval.py eval/configs/dof_bicycle.yaml --steps gps,metrics
    python eval/run_eval.py CONFIG --parallel                            # ref and GPS on two GPUs at once

GPUs are chosen with eval/gpu_pick.py (enough free memory, <= 4 GPUs total);
pass --ref-gpu / --gps-gpu to pin them. Logs go to <run>/logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gpu_pick  # noqa: E402
import make_jobs  # noqa: E402
import metrics  # noqa: E402

DEFAULT_GPS_BIN = os.path.join(ROOT, "build", "gps", "build", "gps_headless")


def choose_gpu(explicit, need_gb, exclude=()):
    if explicit not in (None, "auto"):
        return str(explicit)
    sel = gpu_pick.pick(need_gb, 1, exclude=exclude)
    if not sel:
        print(f"waiting for a GPU with {need_gb} GB free ...", flush=True)
        while not sel:
            time.sleep(60)
            sel = gpu_pick.pick(need_gb, 1, exclude=exclude)
    return str(sel[0]["index"])


def launch(cmd, gpu, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    print(f"[GPU {gpu}] {' '.join(cmd)}\n  log: {log_path}", flush=True)
    log = open(log_path, "w")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log


def summarize(rows, run):
    """Mean over cameras per (effect, variant, frames) + DoF/pinhole frame-time ratio."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["effect"], r["variant"], int(r["frames"]))].append(r)

    def mean(vals):
        vals = [float(v) for v in vals if v not in (None, "", "None")]
        return sum(vals) / len(vals) if vals else float("nan")

    lines = ["| effect | variant | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |", "|---|---|---|---|---|---|---|---|---|"]
    table = []
    for (eff, var, fr), rs in sorted(groups.items()):
        rec = {"effect": eff, "variant": var, "frames": fr, "spp": rs[0]["spp"],
               "psnr": mean(r["psnr"] for r in rs), "ssim": mean(r["ssim"] for r in rs),
               "lpips": mean(r.get("lpips") for r in rs), "flip": mean(r.get("flip") for r in rs),
               "gpu_ms": mean(r.get("gpu_ms_median") for r in rs), "points": mean(r.get("points_mean") for r in rs)}
        table.append(rec)
        lines.append(f"| {eff} | {var} | {rec['spp']} | {rec['psnr']:.2f} | {rec['ssim']:.4f} | {rec['lpips']:.4f} | "
                     f"{rec['flip']:.4f} | {rec['gpu_ms']:.2f} | {rec['points']:.3g} |")
    # frame-time ratio against the pinhole effect of the same variant / frames (go/no-go T4: < 2)
    pin = {(t["variant"], t["frames"]): t["gpu_ms"] for t in table if t["effect"] == "pinhole"}
    ratios = []
    for t in table:
        p = pin.get((t["variant"], t["frames"]))
        if p and t["effect"] != "pinhole":
            ratios.append(f"| {t['effect']} | {t['variant']} | {t['spp']} | {t['gpu_ms'] / p:.2f} |")
    md = "## Mean over cameras\n\n" + "\n".join(lines) + "\n"
    if ratios:
        md += "\n## Frame time relative to pinhole (T4 requires < 2)\n\n| effect | variant | spp | ratio |\n|---|---|---|---|\n" + "\n".join(ratios) + "\n"
    with open(os.path.join(run, "summary.md"), "w") as f:
        f.write(md)
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(table, f, indent=1)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", default="jobs,ref,gps,metrics,plots")
    ap.add_argument("--gps-bin", default=DEFAULT_GPS_BIN)
    ap.add_argument("--ref-gpu", default="auto")
    ap.add_argument("--gps-gpu", default="auto")
    ap.add_argument("--need-gb-ref", type=float, default=None)
    ap.add_argument("--need-gb-gps", type=float, default=None)
    ap.add_argument("--parallel", action="store_true", help="run reference and GPS at the same time (2 GPUs)")
    ap.add_argument("--ref-backend", default="gsplat")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-flip", action="store_true")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    run = a.out or os.path.join(ROOT, "runs", cfg["name"])
    steps = set(a.steps.split(","))
    need_ref = a.need_gb_ref or float((cfg.get("resources") or {}).get("ref_gb", 8))
    need_gps = a.need_gb_gps or float((cfg.get("resources") or {}).get("gps_gb", 10))

    if "jobs" in steps or not os.path.exists(os.path.join(run, "manifest.json")):
        make_jobs.main([a.config, "--out", run])
    with open(os.path.join(run, "manifest.json")) as f:
        man = json.load(f)
    scene = man["scene"]

    procs = []
    used = []
    if "ref" in steps:
        gpu = choose_gpu(a.ref_gpu, need_ref)
        used.append(int(gpu))
        ck = ",".join(str(c) for c in (cfg.get("reference") or {}).get("checkpoints", []))
        cmd = [sys.executable, os.path.join(ROOT, "reference", "render_reference.py"),
               "--jobs", os.path.join(run, "jobs_ref.json"), "--model-path", scene["model_path"],
               "--camera-path", scene["camera_path"], "--width", str(scene["width"]),
               "--out-dir", os.path.join(run, "ref"), "--backend", a.ref_backend, "--skip-existing"]
        if ck:
            cmd += ["--checkpoints", ck]
        p, log = launch(cmd, gpu, os.path.join(run, "logs", "ref.log"))
        procs.append(("ref", p, log))
        if not a.parallel:
            p.wait()
            log.close()
            if p.returncode != 0:
                sys.exit(f"reference failed, see {run}/logs/ref.log")
            procs.clear()
    if "gps" in steps:
        if not os.path.exists(a.gps_bin):
            sys.exit(f"{a.gps_bin} not found: build it with scripts/build_gps.sh")
        gpu = choose_gpu(a.gps_gpu, need_gps, exclude=used if a.parallel else ())
        g = cfg.get("gps") or {}
        cmd = [a.gps_bin, "--model-path", scene["model_path"], "--camera-path", scene["camera_path"],
               "--set-target-width", str(scene["width"]), "--samples-per-pixel", str(scene["samples_per_pixel"]),
               "--supersampling-factor", str(g.get("supersampling_factor", 2)),
               "--jobs", os.path.join(run, "jobs_gps.json"), "--out-dir", os.path.join(run, "gps")]
        cmd += [str(x) for x in g.get("extra_args", [])]
        p, log = launch(cmd, gpu, os.path.join(run, "logs", "gps.log"))
        procs.append(("gps", p, log))
    for name, p, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0:
            sys.exit(f"{name} failed (exit {p.returncode}), see {run}/logs/{name}.log")

    if "metrics" in steps:
        rows = metrics.evaluate_manifest(os.path.join(run, "manifest.json"), use_lpips=not a.no_lpips,
                                         use_flip=not a.no_flip)
        metrics.write_csv(rows, os.path.join(run, "metrics.csv"))
        if rows:
            summarize(rows, run)
    if "plots" in steps and os.path.exists(os.path.join(run, "metrics.csv")):
        subprocess.run([sys.executable, os.path.join(HERE, "plots.py"), "curves", os.path.join(run, "metrics.csv"),
                        "--out", os.path.join(run, "plots")], check=False)


if __name__ == "__main__":
    main()
