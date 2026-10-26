# Prompt for the agent that works on the GPU server

Copy everything below the line into the agent that can SSH into the server. Fill in the
password yourself in the conversation — it is deliberately not stored in the repository.

---

# Task: build, run and validate "gps-dof" on the GPU server (week-1 go/no-go T1–T4)

## Context

I am a graduate student; our 5-person computer-graphics final project adds thin-lens
depth of field (DoF) and shutter motion blur to Gaussian Point Splatting (GPS,
SIGGRAPH 2026, https://github.com/JorisAR/gaussian-point-splatting). All code is written;
it has been validated on a CPU-only machine (unit tests, a clang CUDA syntax check with
stub headers, CUDA-header ↔ Python formula parity) but **has never been compiled with
nvcc or run on a GPU**. Your job is to do that, fix what breaks, run the week-1
experiments and record everything in the repository.

* Repository (private): https://github.com/GuanChenhao323/Graphics  — read `README.md`,
  `docs/progress_log.md` (status + corrections to the plan), `docs/math.md` (method),
  `docs/gps_notes.md` (GPS internals), `docs/headless_jobs.md` (job files) first.
* Our changes to GPS live in `patches/0001-0004` on top of the submodule
  `third_party/gaussian-point-splatting` (pinned 54d1308). `scripts/apply_patches.sh`
  creates `build/gps` (a git worktree with the patches applied). **Never edit the
  submodule.** To fix the renderer: edit + commit inside `build/gps`, then run
  `scripts/export_patches.sh` and commit the regenerated `patches/` in the main repo.

## Server and GPU rules

* `ssh guanchenhao@117.148.167.221` — I will give you the password in the chat. Do not write
  it into any file, script, commit or log.
* The server is shared. **Use at most 4 GPUs at any time.** Before launching anything, look
  at `nvidia-smi`; a GPU that someone else is using is fine **if enough memory is free**.
  Use `python eval/gpu_pick.py --list` / `--need-gb N` (it requires free memory ≥ N·1.2 and
  never returns more than 4). Never kill or disturb other people's processes. Avoid OOM:
  if a job OOMs, lower the resolution/points or wait for a freer GPU (`--wait`).
* Rough memory needs: GPS on bicycle (6.1 M Gaussians, 1080p, 2×2 SS) ≈ 3–5 GB;
  gsplat reference on bicycle ≈ 4–8 GB (batch 16; lower `--batch` if needed).
* No sudo is assumed. Put large data (scenes ~14 GB zip) on a disk with space and symlink
  it to `data/` (data/ is git-ignored). Check `df -h` first.

## Steps

1. **Get the code.** `git clone --recursive https://github.com/GuanChenhao323/Graphics.git`.
   The repo is private: if the server has no GitHub credentials, ask me for a token (or
   use `gh auth login` with one I give you); do not leave tokens in files.
2. **Environment.** Check `nvidia-smi` (driver, GPU types), `nvcc --version`,
   `cmake --version`, `gcc --version`, `conda`. Run `scripts/setup_envs.sh` (creates
   `gps` = CUDA 12.6 + CMake ≥ 3.27 + GCC 12, and `gpsref` = torch 2.4 cu124 + gsplat +
   metrics). If the driver is too old for CUDA 12.4/12.6 wheels, pick matching versions
   and note it. If the system already has nvcc ≥ 12 and cmake ≥ 3.27 you may use them.
3. **CPU sanity.** `conda activate gpsref && scripts/check_cpu.sh` — must print
   `ALL CPU CHECKS PASSED` (the clang syntax check is skipped if clang++ is missing).
4. **Build.** `conda activate gps && scripts/build_gps.sh` (headless only; detects the
   GPU architectures). Fix compile/link errors with the *smallest* change, in
   `build/gps`, one commit per fix with a message saying what failed and why; export
   patches. Rules: do not change GPS's splatting/sampling, work distribution, culling or
   temporal accumulation except to fix a real bug, and keep
   `tests/test_camera_effects_parity.py` passing (`--gps-src build/gps/src`). If CMake does
   not find CUDA in the conda env, `-DCUDAToolkit_ROOT=$CONDA_PREFIX` is already passed
   by the script; otherwise investigate.
5. **Data.** `scripts/download_scenes.sh bicycle truck` → `data/models/{bicycle,truck}`.
6. **Sanity of conventions before any experiment** (this is where silent bugs would be):
   run `conda activate gpsref && python eval/run_eval.py eval/configs/t1_bicycle_pinhole.yaml --no-lpips --no-flip`.
   It renders GPS pinhole images (64 frames) and gsplat pinhole images of the same
   cameras and compares them. Expect the images to be aligned (same orientation, field of
   view, no vertical flip, no half-pixel shift) and PSNR in the high 20s–30s dB (GPS has
   known small biases vs 3DGS). Look at a pair of PNGs side by side (copy them to where you
   can view them). If they are flipped/shifted/scaled, fix the convention (see
   `docs/gps_notes.md`: GPS row 0 = bottom; `--set-target-width`, not `--resolution`;
   `reference/cameras.py::gps_camera`) before continuing.
7. **Week 1.** `scripts/run_week1.sh` (or `t1`, `t2`, `t4`, `report` one by one). It writes
   `runs/<config>/{gps,ref,metrics.csv,summary.md,plots}` and `results/week1/report.md`.
   Acceptance:
   * T1: gps_headless builds and renders bicycle at 1920×1080, 2×2 SS; record the median
     GPU frame time (paper: ~8–13 ms on an RTX 4070; faster GPUs should be faster).
   * T2: every reference has PSNR(N=64 vs N=256) > 40 dB (`ref/*_ref.json`). If not,
     report the values; raising the sample counts is allowed.
   * T3: CPU, already PASS (`results/bias/summary.json`); just re-run `scripts/check_cpu.sh --full` once.
   * T4: DoF images visually correct (focus plane sharp, blur grows away from it, no holes /
     transparency in blurred foreground, no NaNs) and DoF frame time < 2× pinhole at the same
     spp (`runs/t4_dof_bicycle/summary.md`). Report PSNR/SSIM/LPIPS vs the reference per CoC size
     and spp.
8. **More experiments if time allows** (each is one `eval/run_eval.py` call):
   `mb_bicycle.yaml`, `ablation_bicycle.yaml` (fixed vs scaled cutoff, occlusion culling,
   CoC clamp, K=1, 1×1 SS), `scaling_truck.yaml`, `scaling_bicycle.yaml`. The paper's large
   scenes are probably not downloadable; build big scenes with
   `python eval/tools/replicate_scene.py data/models/bicycle --grid 4 4 --drop-sh --out data/synthetic/bicycle_x16`
   (and 2×2, 3×3), make scaling configs for them, then
   `python eval/plots.py scaling runs/scaling_* --out results/scaling`.
   Baselines: `eval/baselines/postprocess_dof.py` and `eval/baselines/dofgs_gsplat.py`
   (DOF-GS-style sorted rasteriser, also timed) on the t4 jobs.
9. **Record as you go.** After each milestone: copy small outputs into `results/`
   (`report.md`, `summary.md`, `metrics.csv`, plots, the GPS `*.json` timing files, a few
   PNGs ≤ 1 MB each — never PFM/PLY/large files), append a dated entry to
   `docs/progress_log.md` (what ran, numbers, problems, fixes, GPU type), commit with a
   message that says what was verified and how, and push. Keep `README.md`'s status
   table current.
10. **Optional demo.** If a display/VNC is available, build with `--viewer` and record a
    30-second clip of interactive focusing on bicycle; otherwise render a camera path
    headless (one job per frame) and assemble a video with ffmpeg.

## Final answer to me

Repository link and commit hash; per step: done / failed and why; T1–T4 verdicts with the
key numbers (GPU model, frame times, PSNRs); every code fix you made (file, reason); what
remains and what you recommend next. Be explicit about anything you could not verify.
