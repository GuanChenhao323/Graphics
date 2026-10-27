# gps-dof — Depth of Field & Motion Blur for Gaussian Point Splatting

CG 期末项目（5 人组）：在 SIGGRAPH 2026 的 [Gaussian Point Splatting](https://github.com/JorisAR/gaussian-point-splatting)（GPS，无排序随机点溅射）上实现**实时薄透镜景深与快门运动模糊**。每个高斯的屏幕足迹被替换为“与弥散圆/运动轨迹卷积后”的矩匹配高斯 (Σ_b, μ_b, α_b)，再交给 GPS 原封不动的泊松不透明度修正与采样。

Final project for a graduate computer-graphics course: thin-lens depth of field and
shutter motion blur for GPS. Each Gaussian's screen footprint is replaced by its
moment-matched blurred version (Σ_b = Σ + c²/4·I + d dᵀ/12, α_b = α·√(det Σ / det Σ_b)),
which GPS's unchanged Poisson opacity correction then renders without bias in opacity mass.

> **方案 v2（2026-10-26 起执行）：[`docs/plan_v2_interleaved.md`](docs/plan_v2_interleaved.md)** — 主线方法改为交错镜头/快门采样（无偏），逐高斯矩匹配降为基线。
>
> Method and findings: [`docs/math.md`](docs/math.md) · progress and corrections to the plan:
> [`docs/progress_log.md`](docs/progress_log.md) · GPS code notes: [`docs/gps_notes.md`](docs/gps_notes.md)

## Status (2026-10-27, A100 server — details in [`docs/daily/2026-10-26.md`](docs/daily/2026-10-26.md), [`docs/daily/2026-10-27.md`](docs/daily/2026-10-27.md))

| | | |
|---|---|---|
| T1 build + timing | **PASS**: nvcc build OK; bicycle 1920×1276, 2×2 SS: 5.45 ms/frame (A100); GPS vs gsplat pinhole 36.4 dB | `results/week1/t1/` |
| T2 reference convergence | **PASS**: PSNR(N=64 vs 256) 43.3–59.0 dB on all 12 DoF references | `results/week1/t4/ref_convergence/` |
| T3 prototype bias experiment (CPU) | **PASS** (revised criteria, see below) | `results/bias/` |
| T4 CUDA DoF (v1 moment matching) | speed **PASS** (DoF/pinhole 0.92–1.06); quality: 31.6 / 29.3 / 26.8 dB at CoC 4/8/16 px, **systematic bias** from per-Gaussian blur of stacked opaque Gaussians — resolved by plan v2 (below); v1 is now the DOF-GS-style baseline | `results/week1/` |
| CUDA patches (DoF, motion blur, GUI, headless runner) | compiled with nvcc 12.9 (sm_80); headless runner verified on GPU; viewer not built (no display) | `patches/` |
| Motion blur (camera, object) | speed PASS (0.95–1.03× pinhole); quality 26.5 / 22.8 dB (camera 16 / 48 px), 33.2 dB (object) — same stacked-opacity bias as DoF, stronger. A **shared shutter sample per frame** (emulated with plain GPS) reaches 35–38 dB at 64 frames | `results/mb_ablation/` |
| Ablations (no DoF) | scaled cutoff keeps brightness (fixed 1/255: 8× darker bias); K=1 2× slower; occlusion culling slower on A100 | `results/mb_ablation/summary.md` |
| Scaling (pinhole vs motion blur) | 2.5 M – 98 M Gaussians: 5.3 → 13.6 ms (A100, 1080p, 2×2 SS), motion blur ≤ +7 % | `results/scaling_mb/` |
| Shared-sample estimator (one lens/shutter sample per frame, plain GPS + patch 0006) | 64 frames: 36.0–36.5 dB for every DoF / camera-MB setting (current scheme 22.8–31.6 dB); strong ghosting at 4 frames — motivates a stratified hybrid, see daily notes Sec. 17 | `results/shared_sample/`, `eval/tools/shared_sample.py` |
| **Plan v2: interleaved lens/shutter sampling** (patches 0007+0008) | E0 parity PASS (−0.07/−0.01 dB); E1 quality PASS (R=2: 35.7–36.3 dB at 64 frames, independent of blur); 0007 had a 65–70 % frame-time regression (register pressure) → 0008 splits kernels per mode (pinhole back to 51 registers, 1.000× patch 0006 ✅); **R=2 still 1.5–2.0× pinhole (criterion 1.3) — warp divergence in the accept loop**, see `results/perf0008/`; frame-indexed LD sampling +0.1–0.4 dB at 64 frames; **E3: foreground crops R=2 35–37 dB vs moment 10–19 dB and DOF-GS 13–20 dB** | `patches/0008-*`, `docs/math.md` §11, `results/e0`–`e3`, `results/perf0008` |
| T3b stacked-Gaussian prototype (CPU, 72 configs) | interleaved R=1/2/4: mass ratio 0.99–1.01, RMSE at noise floor (unbiased); v1 moment matching 1.05–2.65× too opaque; per-point offset 1.2–4.5× | `results/multilayer/` |
| E0–E4 experiment pipeline | `methods:` fan-out, crop metrics, per-method plots, `scripts/run_e0_e1.sh` / `run_e3_e4.sh` — E0–E3 done; E4 waits for the R=2 speed fix | `eval/configs/e*_*.yaml` |

T3 in one paragraph: our method conserves opacity mass (0.980–0.997 of the analytic
value in 21 configurations); per-point lens offsets (classic stochastic rasterisation)
are too opaque, increasingly with α (×1.59 at α = 1, c = 8 px) — the Jensen bias;
blowing up Σ without correcting α is off by ×1.4–211; GPS's fixed 1/255 cutoff erases
strongly blurred small Gaussians, so the patch scales it by α_b/α. Moment matching
does have a shape error (soft bokeh), so per-point offsets still win on whole-image RMSE
in 7/21 low-α cases; the exact-disc variant (plan Sec. 5.4) is best in all 21.

![profiles](results/bias/profiles_sigma1.1_alpha1.0_c8.png)

## Quick start

### Anything without a GPU

```bash
git clone --recursive https://github.com/GuanChenhao323/Graphics.git && cd Graphics
pip install numpy scipy matplotlib pyyaml scikit-image pillow imageio
scripts/check_cpu.sh            # unit tests, CUDA syntax check (needs clang++), prototype, quick T3
scripts/check_cpu.sh --full     # regenerates results/proto and results/bias (~4 min)
```

### On the GPU server

```bash
scripts/setup_envs.sh                          # conda envs: gps (CUDA 12.6 + CMake), gpsref (torch + gsplat)
scripts/download_scenes.sh bicycle truck       # pretrained 3DGS models -> data/models/
conda activate gps    && scripts/build_gps.sh  # -> build/gps/build/gps_headless (add --viewer for the GUI)
conda activate gpsref && scripts/run_week1.sh  # T1, T2, T4 -> results/week1/report.md
python eval/gpu_pick.py --list                 # GPUs are chosen by free memory, never more than 4
```

Single experiments: `python eval/run_eval.py eval/configs/<config>.yaml` (configs and schema in
[`eval/configs/README.md`](eval/configs/README.md)); job-file format in
[`docs/headless_jobs.md`](docs/headless_jobs.md).

### Interactive viewer (needs a display / VNC)

```bash
scripts/build_gps.sh --viewer
build/gps/build/GaussianPointSplatting --model-path data/models/bicycle --dof 0.05 4.0
```

Tab **Camera Effects**: aperture radius, focus distance, CoC clamp, camera motion blur
(shutter fraction), object motion blur (AABB, amplitude, frequency, exposure), scaled-cutoff
toggle, per-stage timings. `Esc` unlocks the mouse, **right-click** focuses on the clicked
pixel. Extra flags: `--dof A z_f`, `--coc-max px`, `--camera-motion-blur s`,
`--object-motion minx miny minz maxx maxy maxz ax ay az freq`, `--motion-max px`,
`--fixed-alpha-cutoff`, `--profile-stages`. `--coc-max` / `--motion-max` default to 0 = no
clamp (since patch 0010; they were 64 / 256).

## Repository layout

```
third_party/gaussian-point-splatting/  upstream GPS (submodule, pinned 54d1308, never edited)
patches/                               our changes as git format-patch series (0001 core, 0002 viewer,
                                       0003 headless + CMake, 0004 Linux fix)
scripts/                               apply/export patches, envs, download, build, CPU checks, week-1 runner
prototype/                             NumPy GPS re-implementation, footprint formulas, T3 bias experiment
reference/                             thin-lens / shutter reference renderer (gsplat; numpy for tests)
eval/                                  job generation, metrics, driver, plots, baselines, configs, tools
tests/                                 CPU tests, CUDA/Python parity, clang CUDA syntax check (stub headers)
results/                               small committed results (bias tables, figures, validation JSON)
docs/                                  math, GPS notes, job format, progress log, SSH-agent prompt
```

Why submodule + patches: the upstream tree stays pristine and pinned, the diff is
reviewable in `patches/`, and `scripts/apply_patches.sh` rebuilds `build/gps` (a git
worktree with the patches applied via `git am`) in seconds. To change the renderer, edit and
commit inside `build/gps`, then run `scripts/export_patches.sh`.

## Acknowledgements

* **Gaussian Point Splatting** — J. Rijsdijk, C. Peters, M. Weinmann, R. Marroquim, ACM TOG 45(4), SIGGRAPH 2026,
  BSD 3-Clause. Our renderer is a patch set on top of their code.
* **gsplat** (nerfstudio, Apache-2.0) for the reference renderer and the DOF-GS-style baseline.
* **3D Gaussian Splatting** (Kerbl et al. 2023) pretrained scenes (Mip-NeRF 360, Tanks & Temples).
* Classic stochastic rasterisation (McGuire et al. 2010; Laine et al. 2011) and stochastic
  transparency (Enderton et al. 2010) as the theoretical background.

License: BSD 3-Clause (see `LICENSE`); GPS keeps its own license.
