"""CUDA/Python parity of the blurred-footprint formulas.

Compiles tests/cpp/test_camera_effects.cpp with the host C++ compiler against
the *patched* GPS sources (gps/src/dof/camera_effects.cuh) and compares 2000
random cases with prototype/dof_footprint.py.

Run:  python tests/test_camera_effects_parity.py [--gps-src build/gps/src] [--cxx g++]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prototype"))
from dof_footprint import blur_footprint, coc_radius_px  # noqa: E402


def run(gps_src, cxx="g++", n=2000, seed=0):
    glm = os.path.join(gps_src, "..", "packages", "glm")
    exe = os.path.join(tempfile.mkdtemp(), "tce")
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{gps_src}", f"-I{glm}",
           os.path.join(ROOT, "tests", "cpp", "test_camera_effects.cpp"), "-o", exe]
    subprocess.run(cmd, check=True)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        depth = float(rng.uniform(0.3, 50))
        f = float(rng.uniform(300, 3000))
        A = float(rng.choice([0.0, rng.uniform(0.001, 0.2)]))
        zf = float(rng.uniform(0.5, 30))
        cocmax = float(rng.choice([0.0, rng.uniform(4, 64)]))
        mmax = float(rng.choice([0.0, rng.uniform(4, 64)]))
        m = rng.normal(0, 20, 2) * rng.choice([0, 1])
        mu = rng.uniform(0, 2000, 2)
        sx, sy = rng.uniform(0.6, 30, 2)
        rho = rng.uniform(-0.9, 0.9)
        cxx, cyy, cxy = sx * sx, sy * sy, rho * sx * sy
        sc = int(rng.integers(0, 2))
        dof = int(rng.integers(0, 2))
        rows.append([depth, f, f, A, zf, cocmax, mmax, m[0], m[1], mu[0], mu[1], cxx, cxy, cyy, sc, dof])
    inp = "\n".join(" ".join(f"{v:.9g}" for v in r) for r in rows) + "\n"
    out = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True).stdout
    got = np.array([[float(x) for x in ln.split()] for ln in out.strip().splitlines()])
    worst = 0.0
    for r, g in zip(rows, got):
        depth, f, _, A, zf, cocmax, mmax, mx, my, ux, uy, cxx, cxy, cyy, sc, dof = r
        dof_on = dof and A > 0 and zf > 0
        coc = coc_radius_px(depth, f, A, zf, cocmax if cocmax > 0 else None) if dof_on else None
        fp = blur_footprint(np.array([ux, uy]), np.array([[cxx, cxy], [cxy, cyy]]), 1.0, coc=coc,
                            motion=np.array([mx, my]), scale_cutoff=bool(sc), motion_max=mmax if mmax > 0 else None)
        exp = np.array([fp.mean[0], fp.mean[1], fp.cov[0, 0], fp.cov[0, 1], fp.cov[1, 1],
                        np.linalg.det(fp.cov), float(fp.alpha_scale), float(fp.alpha_cutoff)])
        rel = np.abs(g - exp) / np.maximum(np.abs(exp), 1.0)
        rel[6:] = np.abs(g[6:] - exp[6:]) / np.maximum(np.abs(exp[6:]), 1e-6)
        worst = max(worst, float(rel.max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gps-src", default=os.path.join(ROOT, "build", "gps", "src"))
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = ap.parse_args()
    worst = run(args.gps_src, args.cxx)
    ok = worst < 2e-4
    print(f"max relative deviation CUDA-header vs Python: {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
