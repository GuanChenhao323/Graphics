# E8 main table

| method | dof16 PSNR | dof16 SSIM | dof16 LPIPS | dof16 FLIP | mbcam48 PSNR | mbcam48 SSIM | mbcam48 LPIPS | mbcam48 FLIP | dof16 crop bias (bike_frame / backrest / white_object) | mbcam48 crop bias (bike_frame / backrest / white_object) |
|---|---|---|---|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | 21.57 | 0.5197 | 0.5359 | 0.2054 | 18.26 | 0.4084 | 0.5576 | 0.2878 | +0.0001 / +0.0009 / -0.0156 | +0.0021 / +0.0027 / +0.0263 |
| GPS pinhole | 21.70 | 0.5053 | 0.5671 | 0.2081 | 18.32 | 0.3949 | 0.5870 | 0.2886 | -0.0025 / -0.0039 / -0.0226 | -0.0005 / -0.0021 / +0.0192 |
| 3DGS accumulation buffer N=16 | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref | = ref |
| 3DGS accumulation buffer N=64 | 45.30† | 0.9812† | 0.1655† | 0.0199† | = ref | = ref | = ref | = ref | +0.0000 / +0.0000 / +0.0008 | = ref |
| 3DGS + DOF-GS-style CoC | 26.38 | 0.9326 | 0.2210 | 0.1367 | 23.02 | 0.8538 | 0.2329 | 0.1662 | +0.0262 / -0.0010 / +0.1178 | +0.1020 / +0.0119 / +0.0521 |
| GPS + post-process DoF | 32.38 | 0.9399 | 0.2182 | 0.0871 | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | n.a. (DoF only) | +0.0102 / +0.0007 / +0.0214 | n.a. (DoF only) |
| GPS + v1 moment matching | 26.84 | 0.8315 | 0.4779 | 0.1188 | 22.76 | 0.7694 | 0.4562 | 0.1577 | +0.0451 / +0.0083 / +0.2528 | +0.1291 / +0.0202 / +0.0728 |
| GPS + interleaved R=2 (ours) | 36.20 | 0.8932 | 0.4252 | 0.0515 | 36.46 | 0.9032 | 0.3694 | 0.0488 | -0.0027 / -0.0059 / -0.0085 | -0.0026 / -0.0053 / -0.0075 |
| GPS + interleaved R=4 | 36.16 | 0.8918 | 0.4275 | 0.0511 | 35.89 | 0.8916 | 0.3839 | 0.0487 | -0.0026 / -0.0059 / -0.0080 | -0.0026 / -0.0052 / -0.0077 |

## Speed detail

| method | scene | Gaussians | pinhole ms | dof16 ms | mbcam48 ms | dof16 / GPS pinhole | mbcam48 / GPS pinhole | renders / frame | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|

## Notes

- Quality: mean over the cameras c000, c050, c100 per effect, GPS methods at 64 frames (1 spp each, 2x2 SS), baselines one deterministic image; PSNR/SSIM/LPIPS/FLIP against the accumulation-buffer reference (dof16: 256 samples, mbcam48: 128 samples), 3DGS colour space.
- Crop bias: signed mean(test - ref) inside the E3 foreground crops (backrest, white_object: c050; bike_frame: c000); > 0 = too bright.
- = ref: the accumulation buffer is the reference estimator itself (unbiased; the reference uses N = 256 / 128 Sobol samples), so its quality is the reference by construction; only its speed is measured. †: the reference's own N-sample checkpoint against the full reference (Monte Carlo noise of N samples), where that checkpoint exists.
- Speed: width 1920 (height from the camera aspect: bicycle 1920x1276, i.e. 3840x2552 internal), 2x2 supersampling (gsplat renders at the internal resolution and box-downsamples), occlusion culling off, 8 cameras of the E4 path, 32 timed frames after 8 warm-up frames; cell = median over cameras of the per-camera median GPU ms per frame. Frame definitions: docs/headless_jobs.md 'E8 timing protocol' (GPS: one 1-spp frame of the progressive estimate; accumulation buffer: N renders = one finished image; DOF-GS / 3DGS pinhole: one render = one finished image).
- VRAM: GPS = device memory in use after the job (cudaMemGetInfo, incl. the CUDA context); gsplat rows = torch.cuda.max_memory_allocated (scene + peak transient, excl. context); OOM = the job ran out of memory.
- Post-process DoF: DoF only, the layered gather filter is a CPU reference implementation, so no speed.
