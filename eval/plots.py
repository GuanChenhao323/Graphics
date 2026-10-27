"""Figures for the report.

    python eval/plots.py curves runs/dof_bicycle/metrics.csv --out runs/dof_bicycle/plots
        psnr_vs_spp.png      PSNR vs spp per effect (variant 'ours')
        frame_time.png       median GPU frame time per effect and variant
        stages.png           per-stage GPU time (preprocess / distribute / splat / resolve)
        ablation.png         PSNR of every variant at the highest spp

    python eval/plots.py scaling runs/scaling_* --out results/scaling
        frame time vs number of Gaussians (log-log), one line per effect (and method, E4);
        scaling_ratio.png: frame time / pinhole per scene size

Plan v2 (runs with ``methods:``; series colour/marker fixed per method name)
    python eval/plots.py methods runs/e1_interleave_bicycle/metrics.csv --out .../plots
        psnr_vs_frames_by_method.png  (E1) one panel per effect, one line per method, pinhole dashed
        r_ablation.png                PSNR bars per effect x method at 4 and 64 frames
        time_ratio_by_method.png      GPU time / pinhole at the largest frame count (<= 1.15 line)
    python eval/plots.py crops runs/e3_multilayer_bias/metrics_crops.csv --out .../plots
        crop_bias.png                 (E3) signed bias, RMSE, luminance bias per crop and method
    python eval/tools/ghosting_grid.py ...   (E2) crop triptychs, see that file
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


# ---------------------------------------------------------------------------------------------
# plan v2: per-method figures (E1, E3, E4)

# categorical slots in fixed order (dataviz reference palette, light mode); a method keeps its
# colour across every figure because the slot follows the method name, not its rank
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
METHOD_ORDER = ["r1", "r2", "r4", "moment", "dofgs", "default"]
INK, MUTED = "#0b0b0b", "#52514e"


def method_style(name, known):
    order = [m for m in METHOD_ORDER if m in known] + sorted(m for m in known if m not in METHOD_ORDER)
    i = (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER) + order.index(name)) % len(SERIES)
    return {"color": SERIES[i], "marker": MARKERS[i]}


def method_label(name, rows=()):
    kind = next((r.get("method_kind") for r in rows if r.get("method") == name and r.get("method_kind")), "")
    R = next((r.get("interleave") for r in rows if r.get("method") == name and r.get("interleave")), "")
    if kind == "interleaved" and R:
        return f"interleaved R={R}"
    if kind == "moment":
        return "moment (v1)"
    if kind == "baseline":
        return f"{name} (baseline)"
    return name


def _sorted_methods(ms):
    return [m for m in METHOD_ORDER if m in ms] + sorted(m for m in ms if m not in METHOD_ORDER)


def _style_axes(ax):
    ax.grid(alpha=0.25, color=MUTED, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7)


def _mean_by(rows, keyf, val):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(fnum(r.get(val)))
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in g.items()}


def methods_plots(csv_path, out, variant=None, ablation_frames=(4, 64), psnr_target=35.0, time_limit=1.15):
    """E1: psnr_vs_frames_by_method.png, r_ablation.png, time_ratio_by_method.png."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = read_rows(csv_path)
    for r in rows:
        r["method"] = r.get("method") or "default"
    variants = sorted({r["variant"] for r in rows if r["variant"] != "baseline"})
    var = variant or ("ours" if "ours" in variants else variants[0])
    rows = [r for r in rows if r["variant"] in (var, "baseline")]
    effects = sorted({r["effect"] for r in rows if r["effect"] != "pinhole"})
    methods = _sorted_methods({r["method"] for r in rows if r["effect"] != "pinhole"})
    psnr = _mean_by(rows, lambda r: (r["effect"], r["method"], int(r["frames"])), "psnr")
    ms = _mean_by(rows, lambda r: (r["effect"], r["method"], int(r["frames"])), "gpu_ms_median")
    written = []

    # (a) PSNR vs frames, one panel per effect, one line per method (+ pinhole dashed)
    nc = min(3, max(1, len(effects)))
    nr = (len(effects) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.7 * nr), squeeze=False, sharey=True)
    for ax, e in zip(axs.flat, effects):
        for m in methods:
            fr = sorted(k[2] for k in psnr if k[0] == e and k[1] == m)
            if len(fr) < 2:
                continue
            st = method_style(m, methods)
            ax.plot(fr, [psnr[(e, m, f)] for f in fr], color=st["color"], marker=st["marker"], markersize=4,
                    linewidth=1.5, label=method_label(m, rows))
        pf = sorted(k[2] for k in psnr if k[0] == "pinhole")
        if pf:
            ax.plot(pf, [psnr[("pinhole", "default", f)] for f in pf if ("pinhole", "default", f) in psnr],
                    color=MUTED, linestyle="--", linewidth=1, label="pinhole")
        ax.axhline(psnr_target, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_title(e, fontsize=9, color=INK)
        ax.set_xlabel("frames", fontsize=8, color=MUTED)
        _style_axes(ax)
    for ax in axs.flat[len(effects):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("PSNR vs reference (dB)", fontsize=8, color=MUTED)
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = os.path.join(out, "psnr_vs_frames_by_method.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # (b) R ablation: PSNR bars per effect and method at the given frame counts
    fr_avail = sorted({k[2] for k in psnr})
    panels = [f for f in ablation_frames if f in fr_avail] or fr_avail[-1:]
    fig, axs = plt.subplots(1, len(panels), figsize=(max(5.0, 0.9 * len(effects) + 2) * len(panels) / 1.4, 3.4),
                            squeeze=False, sharey=True)
    bm = [m for m in methods if any((e, m, panels[0]) in psnr for e in effects)] or methods
    w = 0.8 / max(len(bm), 1)
    x = np.arange(len(effects))
    for ax, f in zip(axs[0], panels):
        for i, m in enumerate(bm):
            st = method_style(m, methods)
            ys = [psnr.get((e, m, f), np.nan) for e in effects]
            ax.bar(x + (i - (len(bm) - 1) / 2) * w, ys, w * 0.9, color=st["color"], label=method_label(m, rows))
        ax.axhline(psnr_target, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xticks(x, effects, fontsize=7, rotation=20)
        ax.set_title(f"{f} frames", fontsize=9, color=INK)
        _style_axes(ax)
    vals = [psnr.get((e, m, f), np.nan) for e in effects for m in bm for f in panels] + [psnr_target]
    axs[0, 0].set_ylim(max(0.0, np.floor(np.nanmin(vals)) - 3), np.ceil(np.nanmax(vals)) + 1)  # dB, shared
    axs[0, 0].set_ylabel("PSNR vs reference (dB)", fontsize=8, color=MUTED)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    p = os.path.join(out, "r_ablation.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # frame time relative to pinhole at the largest frame count (E1/E4: <= 1.15)
    top = fr_avail[-1]
    pin = ms.get(("pinhole", "default", top))
    if pin and pin == pin:
        fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(effects) + 2), 3.2))
        for i, m in enumerate(bm):
            st = method_style(m, methods)
            ys = [ms.get((e, m, top), np.nan) / pin for e in effects]
            ax.bar(x + (i - (len(bm) - 1) / 2) * w, ys, w * 0.9, color=st["color"], label=method_label(m, rows))
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.axhline(time_limit, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xticks(x, effects, fontsize=7, rotation=20)
        ax.set_ylabel(f"GPU time / pinhole ({top} frames)", fontsize=8, color=MUTED)
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = os.path.join(out, "time_ratio_by_method.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    print("methods plots ->", ", ".join(os.path.basename(p) for p in written))
    return written


def crops_plots(crops_csv, out, frames=None):
    """E3: crop_bias.png - signed bias and RMSE per (effect, crop), one bar per method.

    Each method is taken at its largest frame count (or ``frames`` if given and present;
    baselines have a single deterministic image, frames = 1)."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    rows = read_rows(crops_csv)
    for r in rows:
        r["method"] = r.get("method") or "default"
    methods = _sorted_methods({r["method"] for r in rows})
    groups = sorted({(r["effect"], r["crop"]) for r in rows})
    sel = {}
    for m in methods:
        fr = sorted({int(r["frames"]) for r in rows if r["method"] == m})
        sel[m] = frames if (frames in fr) else fr[-1]
    rs = [r for r in rows if int(r["frames"]) == sel[r["method"]]]
    bias = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "bias")
    rmse = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "rmse")
    lumb = _mean_by(rs, lambda r: (r["effect"], r["crop"], r["method"]), "lum_bias")
    x = np.arange(len(groups))
    w = 0.8 / max(len(methods), 1)
    fig, axs = plt.subplots(1, 3, figsize=(max(9.0, 1.3 * len(groups) * 3), 3.4))
    for ax, (d, title) in zip(axs, [(bias, "signed bias  mean(test - ref)"), (rmse, "RMSE"),
                                    (lumb, "luminance bias (opacity-mass proxy)")]):
        for i, m in enumerate(methods):
            st = method_style(m, methods)
            ys = [d.get((e, c, m), np.nan) for e, c in groups]
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, ys, w * 0.9, color=st["color"],
                   label=f"{method_label(m, rows)} ({sel[m]} fr)")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, [f"{e}\n{c}" for e, c in groups], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK)
        _style_axes(ax)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 5), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p = os.path.join(out, "crop_bias.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    with open(os.path.join(out, "crop_bias.json"), "w") as f:
        json.dump([{"effect": e, "crop": c, "method": m, "frames": sel[m], "bias": bias.get((e, c, m)),
                    "rmse": rmse.get((e, c, m)), "lum_bias": lumb.get((e, c, m))}
                   for e, c in groups for m in methods if (e, c, m) in bias], f, indent=1)
    print(f"crop plots -> {p}")
    return p


def ply_count(path):
    from ply_io import _parse_header, resolve_model_path
    if os.path.isdir(path):
        path = resolve_model_path(path)
    with open(path, "rb") as f:
        return _parse_header(f)[1]


def _series_key(meta):
    """'effect/variant' (old runs) or 'effect/method' (runs with methods; pinhole stays 'pinhole')."""
    m = meta.get("method")
    if m is None:
        return meta["effect"] + "/" + meta["variant"]
    if meta["effect"] == "pinhole" and m == "default":
        return "pinhole" + ("" if meta["variant"] == "ours" else "/" + meta["variant"])
    return meta["effect"] + "/" + m + ("" if meta["variant"] == "ours" else "/" + meta["variant"])


def scaling(run_dirs, out):
    """Frame time vs number of Gaussians, one line per effect and method (E4) or variant (old runs);
    with a pinhole series also the overhead ratio vs pinhole (scaling_ratio.png)."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    pts = defaultdict(list)  # series -> [(n, ms)]
    for d in run_dirs:
        for man_path in glob.glob(os.path.join(d, "manifest.json")):
            with open(man_path) as f:
                man = json.load(f)
            n = ply_count(man["scene"]["model_path"])
            by_eff = defaultdict(list)
            for p in man["pairs"]:
                j = os.path.splitext(p["test"])[0] + ".json"
                if os.path.exists(j) and p["meta"].get("variant") != "baseline":
                    with open(j) as f:
                        by_eff[_series_key(p["meta"])].append(json.load(f)["gpu_ms_median"])
            for e, v in by_eff.items():
                pts[e].append((n, float(np.median(v))))
    keys = sorted(pts)
    methods = sorted({k.split("/")[1] for k in keys if "/" in k})
    effects = sorted({k.split("/")[0] for k in keys})
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k in keys:
        v = sorted(pts[k])
        parts = k.split("/")
        if parts[0] == "pinhole":
            sty = {"color": MUTED, "marker": "o", "linestyle": "--"}
        else:
            st = method_style(parts[1], methods) if len(parts) > 1 else {"color": SERIES[0], "marker": "o"}
            ls = ["-", "-.", ":", (0, (5, 1))][effects.index(parts[0]) % 4]
            sty = {"color": st["color"], "marker": st["marker"], "linestyle": ls}
        ax.plot([x for x, _ in v], [y for _, y in v], markersize=4, linewidth=1.5, label=k, **sty)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of Gaussians")
    ax.set_ylabel("GPU frame time (ms)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling.png"), dpi=150)
    plt.close(fig)
    pin_key = next((k for k in keys if k == "pinhole"), None) or next((k for k in keys if k.startswith("pinhole")), None)
    ratios = {}
    if pin_key:
        pin = dict(pts[pin_key])
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for k in keys:
            if k.startswith("pinhole"):
                continue
            v = sorted((n, ms / pin[n]) for n, ms in pts[k] if n in pin)
            ratios[k] = v
            parts = k.split("/")
            st = method_style(parts[1], methods) if len(parts) > 1 else {"color": SERIES[0], "marker": "o"}
            ls = ["-", "-.", ":", (0, (5, 1))][effects.index(parts[0]) % 4]
            ax.plot([x for x, _ in v], [y for _, y in v], color=st["color"], marker=st["marker"], linestyle=ls,
                    markersize=4, linewidth=1.5, label=k)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.axhline(1.15, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlabel("number of Gaussians")
        ax.set_ylabel(f"GPU time / {pin_key}")
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "scaling_ratio.png"), dpi=150)
        plt.close(fig)
    with open(os.path.join(out, "scaling.json"), "w") as f:
        json.dump(pts, f, indent=1)
    if ratios:
        with open(os.path.join(out, "scaling_ratio.json"), "w") as f:
            json.dump(ratios, f, indent=1)
    print(f"scaling -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("csv")
    c.add_argument("--out", required=True)
    m = sub.add_parser("methods")
    m.add_argument("csv")
    m.add_argument("--out", required=True)
    m.add_argument("--variant", default=None)
    m.add_argument("--ablation-frames", type=int, nargs="+", default=[4, 64])
    k = sub.add_parser("crops")
    k.add_argument("csv", help="metrics_crops.csv")
    k.add_argument("--out", required=True)
    k.add_argument("--frames", type=int, default=None)
    s = sub.add_parser("scaling")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "curves":
        curves(a.csv, a.out)
    elif a.cmd == "methods":
        methods_plots(a.csv, a.out, a.variant, a.ablation_frames)
    elif a.cmd == "crops":
        crops_plots(a.csv, a.out, a.frames)
    else:
        scaling(a.runs, a.out)


if __name__ == "__main__":
    main()
