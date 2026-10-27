"""64-frame error of the patch-0008 frame samplers (docs/math.md Sec. 11.7).

For each R in {1, 2, 4} and each sampler ("random" = patch 0007, "ld", "ld_fixed_jitter"),
renders nothing: it averages test integrands over the R*R lens / shutter samples of
`frames` consecutive frames of `prototype/interleave.make_samples_batch` (headless
conventions: frame index f = 0..frames-1, run offsets = run_offsets(run seed),
frame seeds consecutive) and reports the RMS error over `runs` independent runs, and its
ratio to "random".

    lens integrands (unit disc):  quad  (a_x + 0.3)^2
                                  cos3y cos(3 a_y)
                                  edge  [a_x > 0.2]
                                  disc  [|a - (0.3, 0)| < 0.4]
    shutter integrands ([0, 1)):  sin   sin(2 pi t)
                                  step  [t < 0.37]

Run:  python prototype/ld_study.py [--frames 64] [--runs 96] [--R 1 2 4]
Deterministic (all seeds fixed); runs in about a second.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interleave as il  # noqa: E402

SAMPLERS = ("random", "ld", "ld_fixed_jitter")
LENS = {
    "quad": lambda a: (a[..., 0] + 0.3) ** 2,
    "cos3y": lambda a: np.cos(3.0 * a[..., 1]),
    "edge": lambda a: (a[..., 0] > 0.2).astype(np.float64),
    "disc": lambda a: (np.hypot(a[..., 0] - 0.3, a[..., 1]) < 0.4).astype(np.float64),
}
SHUTTER = {
    "sin": (lambda t: np.sin(2.0 * np.pi * t), 0.0),
    "step": (lambda t: (t < 0.37).astype(np.float64), 0.37),
}


def lens_exact(n=2048):
    r = np.sqrt((np.arange(n) + 0.5) / n)
    th = 2.0 * np.pi * (np.arange(n) + 0.5) / n
    a = np.stack([np.outer(r, np.cos(th)), np.outer(r, np.sin(th))], -1)  # equal-area polar grid
    return {k: float(np.mean(f(a))) for k, f in LENS.items()}


def study(R, frames, runs, exact):
    n = R * R
    err = {}
    for smp in SAMPLERS:
        lens = np.zeros((runs, frames, n, 2))
        t = np.zeros((runs, frames, n))
        for run in range(runs):
            seeds = np.arange(frames, dtype=np.uint64) + np.uint64(run * 100000 + 1)
            L, T = il.make_samples_batch(R, 1.0, seeds, frame_indices=np.arange(frames),
                                         run_offsets=il.run_offsets(run), sampler=smp)
            lens[run], t[run] = L, T
        e = {}
        for k, f in LENS.items():
            e[k] = float(np.sqrt(np.mean((f(lens).mean(axis=(1, 2)) - exact[k]) ** 2)))
        for k, (f, ex) in SHUTTER.items():
            e[k] = float(np.sqrt(np.mean((f(t).mean(axis=(1, 2)) - ex) ** 2)))
        err[smp] = e
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--runs", type=int, default=96)
    ap.add_argument("--R", type=int, nargs="+", default=[1, 2, 4])
    args = ap.parse_args()
    exact = lens_exact()
    keys = list(LENS) + list(SHUTTER)
    print(f"{args.frames}-frame RMS error over {args.runs} runs; (ratio to random)")
    summary = []
    for R in args.R:
        err = study(R, args.frames, args.runs, exact)
        print(f"\nR = {R}")
        print("  " + "sampler".ljust(16) + "".join(k.rjust(18) for k in keys))
        for smp in SAMPLERS:
            cells = [f"{err[smp][k]:.2e} ({err[smp][k] / err['random'][k]:.2f})" for k in keys]
            print("  " + smp.ljust(16) + "".join(c.rjust(18) for c in cells))
        for smp in SAMPLERS:
            rl = [err[smp][k] / err["random"][k] for k in LENS]
            rt = [err[smp][k] / err["random"][k] for k in SHUTTER]
            summary.append((R, smp, min(rl), max(rl), min(rt), max(rt)))
    print("\nsummary (ratio to random, min-max over integrands)")
    print("  R  sampler          lens          shutter")
    for R, smp, a, b, c, d in summary:
        print(f"  {R}  {smp:15s}  {a:.2f}-{b:.2f}     {c:.2f}-{d:.2f}")


if __name__ == "__main__":
    main()
