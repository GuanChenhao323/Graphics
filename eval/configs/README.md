# Experiment configs

Each YAML expands (via `eval/make_jobs.py`) into job files for `gps_headless` and the
reference renderer plus a manifest pairing every GPS image with its reference.
`eval/run_eval.py CONFIG` runs everything; results land in `runs/<name>/`.

| config | purpose | steps that matter |
|---|---|---|
| `t1_bicycle_pinhole.yaml` | go/no-go T1: plain GPS frame time on bicycle, 1080p, 2x2 SS | `gps` |
| `t2_reference_convergence.yaml` | go/no-go T2: reference N=64 vs N=256 PSNR > 40 dB | `ref` |
| `t4_dof_bicycle.yaml` | go/no-go T4: DoF quality vs reference and frame time vs pinhole | all |
| `mb_bicycle.yaml` | camera and object motion blur, and DoF + motion | all |
| `ablation_bicycle.yaml` | scaled vs fixed cutoff, occlusion culling, CoC clamp, K=1, 1x1 SS | all |
| `scaling_*.yaml` | frame time vs scene size (truck ... Jastrzebia Gora) | `gps` |

## Schema (abridged)

```yaml
name: run_name                       # -> runs/run_name
scene: {model_path: data/models/bicycle, camera_path: null, width: 1920}
cameras: [0, 40, 80]                 # or {every: 20, max: 5}
resources: {gps_gb: 10, ref_gb: 8}   # free GPU memory needed (gpu_pick adds 20 %)
gps:                                 # defaults for every GPS job
  samples_per_pixel: 1               # GPS --samples-per-pixel (fixed per run)
  supersampling_factor: 2
  frames: [1, 4, 16, 64]             # progressive frames per job (spp = frames * samples_per_pixel)
  warmup_frames: 4
  occlusion_culling: false           # see docs/math.md: biased under strong blur, ablated separately
  hierarchical_culling: true
  extra_args: []                     # appended to the gps_headless command line
reference: {samples: 256, checkpoints: [64, 256]}
effects:                             # one reference per camera and effect
  - {name: pinhole}
  - name: dof8
    dof: {focus: auto, coc_px: 8, at_depth_factor: 3.0, coc_max_px: 64}
  - name: dofA
    dof: {aperture_radius: 0.05, focus_distance: 4.0}
  - name: mbcam
    motion: {camera_shift_px: 24}
  - name: mbobj
    motion: {object: {auto_center: true, half_size_frac: 0.15, shift_px: 32}}
variants:                            # GPS-only ablations against the same reference
  - {name: ours}
  - {name: fixedcut, scale_alpha_cutoff: false}
  - {name: occl, occlusion_culling: true}
  - {name: cocmax16, coc_max_px: 16}
  - {name: k1, reduce_point_count: false}
```

`focus: auto` is the opacity-weighted median view depth of the Gaussians visible from that
camera; `coc_px: c, at_depth_factor: k` sets the aperture so that a point at depth `k * z_f`
has a CoC radius of `c` output pixels. The resolved numbers are written to `runs/<name>/resolved.json`.
