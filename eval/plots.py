"""Figures for the report.

    python eval/plots.py curves runs/dof_bicycle/metrics.csv --out runs/dof_bicycle/plots
        psnr_vs_spp.png      PSNR vs spp per effect (variant 'ours')
        frame_time.png       median GPU frame time per effect and variant
        stages.png           per-stage GPU time (preprocess / distribute / splat / resolve)
        ablation.png         PSNR of every variant at the highest spp

    python eval/plots.py scaling runs/scaling_* --out results/scaling
        frame time vs number of Gaussians (log-log), one line per effect
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference"))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def curves(csv_path, out):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = read_rows(csv_path)
    # with several methods (plan v2) every (variant, method) is its own series "variant/method"
    multi = len({r.get("method") or "default" for r in rows}) > 1

    def series(r):
        return f"{r['variant']}/{r.get('method') or 'default'}" if multi else r["variant"]
    g = defaultdict(list)
    for r in rows:
        g[(r["effect"], series(r), int(r["spp"]))].append(r)
    effects = sorted({k[0] for k in g})
    variants = sorted({k[1] for k in g})
    plain = sorted({r["variant"] for r in rows})
    base = "ours" if "ours" in plain else plain[0]
    base_series = [v for v in variants if v == base or v.startswith(base + "/")]
    base_var = base_series[0]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for e in effects:
        for bs in base_series:
            spps = sorted({k[2] for k in g if k[0] == e and k[1] == bs})
            if not spps:
                continue
            ys = [np.nanmean([fnum(r["psnr"]) for r in g[(e, bs, s)]]) for s in spps]
            ax.plot(spps, ys, marker="o", label=e if len(base_series) == 1 else f"{e} {bs.split('/', 1)[-1]}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("samples per pixel (progressive frames x spp)")
    ax.set_ylabel("PSNR vs reference (dB)")
    ax.set_title(f"Convergence ({base})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "psnr_vs_spp.png"), dpi=150)
    plt.close(fig)

    top = max(k[2] for k in g)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    w = 0.8 / max(len(variants), 1)
    for i, v in enumerate(variants):
        ys = [np.nanmean([fnum(r.get("gpu_ms_median")) for r in g.get((e, v, top), [])] or [np.nan]) for e in effects]
        ax.bar(np.arange(len(effects)) + i * w, ys, w, label=v)
    ax.set_xticks(np.arange(len(effects)) + 0.4 - w / 2, effects, rotation=20, fontsize=8)
    ax.set_ylabel("GPU frame time (ms, median)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "frame_time.png"), dpi=150)
    plt.close(fig)

    stages = ["preprocess", "distribute", "splat", "resolve"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bottom = np.zeros(len(effects))
    for s in stages:
        ys = np.array([np.nanmean([fnum(r.get(f"stage_{s}_ms")) for r in g.get((e, base_var, top), [])] or [np.nan])
                       for e in effects])
        ax.bar(effects, np.nan_to_num(ys), bottom=bottom, label=s)
        bottom += np.nan_to_num(ys)
    ax.set_ylabel("GPU time per frame (ms)")
    ax.set_title(f"Stage breakdown ({base_var}, {top} spp)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stages.png"), dpi=150)
    plt.close(fig)

    if len(variants) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for i, v in enumerate(variants):
            ys = [np.nanmean([fnum(r["psnr"]) for r in g.get((e, v, top), [])] or [np.nan]) for e in effects]
            ax.bar(np.arange(len(effects)) + i * w, ys, w, label=v)
        ax.set_xticks(np.arange(len(effects)) + 0.4 - w / 2, effects, rotation=20, fontsize=8)
        ax.set_ylabel(f"PSNR at {top} spp (dB)")
        ax.set_title("Ablations")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ablation.png"), dpi=150)
        plt.close(fig)
    print(f"plots -> {out}")


def ply_count(path):
    from ply_io import _parse_header, resolve_model_path
    if os.path.isdir(path):
        path = resolve_model_path(path)
    with open(path, "rb") as f:
        return _parse_header(f)[1]


def scaling(run_dirs, out):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    pts = defaultdict(list)  # effect -> [(n, ms)]
    for d in run_dirs:
        for man_path in glob.glob(os.path.join(d, "manifest.json")):
            with open(man_path) as f:
                man = json.load(f)
            n = ply_count(man["scene"]["model_path"])
            by_eff = defaultdict(list)
            for p in man["pairs"]:
                j = os.path.splitext(p["test"])[0] + ".json"
                if os.path.exists(j):
                    with open(j) as f:
                        by_eff[p["meta"]["effect"] + "/" + p["meta"]["variant"]].append(json.load(f)["gpu_ms_median"])
            for e, v in by_eff.items():
                pts[e].append((n, float(np.median(v))))
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for e, v in sorted(pts.items()):
        v.sort()
        ax.plot([x for x, _ in v], [y for _, y in v], marker="o", label=e)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of Gaussians")
    ax.set_ylabel("GPU frame time (ms)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling.png"), dpi=150)
    with open(os.path.join(out, "scaling.json"), "w") as f:
        json.dump(pts, f, indent=1)
    print(f"scaling -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("csv")
    c.add_argument("--out", required=True)
    s = sub.add_parser("scaling")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "curves":
        curves(a.csv, a.out)
    else:
        scaling(a.runs, a.out)


if __name__ == "__main__":
    main()
