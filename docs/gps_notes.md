# Notes on the GPS code base (commit 54d1308)

Read from `third_party/gaussian-point-splatting` (upstream, unmodified). Paths are
relative to its `src/`. "[patched]" marks what `patches/` changes.

## Frame flow

`main.cu::render()` loop → camera update → `settings.cameraViewMatrix =
scale(1,-1,-1) · camera.getViewMatrix() · sceneMatrix` (OpenCV pose → GL view) →
`RenderServer::renderFrame(settings)` → `GaussianPointSplatting::render(d_colorBuffer[a],
d_depthBuffer[b], settings)` → progressive accumulation / TAA into the PBO → GL quad.

`GaussianPointSplatting::render` (`core/rendering/passes/gaussian_point_splatting.cu`):

1. `update_image_buffers`, clear the 64-bit buffer to `0xFFFFFFF000000000 | background`.
2. `renderPass(first)`: optional BVH culling (`gaussianBVH.update_hierarchical_culling`),
   `launch_preprocessKernel` (per Gaussian), `pointsWorkload->build()` (prefix sum /
   scatter / max-scan, host reads the total), `launch_splatPointsKernel` (per point).
3. If occlusion culling: depth-only resolve, `depthMipChain.build_mipchain`, second
   `renderPass` for Gaussians culled in pass 1 but visible now.
4. `launch_combineKernel<false,false>`: average ss×ss sub-pixels × passes, colour = 12-bit/255.

## Key device functions

```cpp
// per Gaussian, used by BOTH the preprocess kernel and every point thread of the splat kernel
__device__ bool loadAndTransformGaussian(const GPUGaussianScene&, uint32_t g_i,
    const glm::mat4& vpMatrix, const glm::mat4& vMatrix, const glm::vec2& tan_fov,
    const glm::vec2& focal, int up_width, int up_height, int supersampling_factor,
    [patched] const CameraEffectsParams& camFx,
    GaussianGeometry&, glm::vec4& proj_mean, glm::vec2& pixel_mean, glm::vec3& cov2d,
    glm::ivec2& p_min_bounds, glm::ivec2& p_max_bounds, float& det, float& view_z,
    [patched] float& alpha_scale, float& alpha_cutoff);
//  - rejects view depth <= 0.2 and NDC z outside [-1, 1]
//  - cov2d = CudaMath::computeCov2D(...) + 0.3 * ss^2 * I   (render-buffer pixels)
//  - pixel_mean = (ndc.xy * 0.5 + 0.5) * (up_width, up_height)   -> pixel row 0 = bottom
//  - bounds = 3-sigma box rounded out to 16-px tiles (compute2DGaussianBounds3DGS)

__device__ void splatGaussianPoint(uint32_t g_i, uint32_t num_points, const GPUGaussianScene&,
    uint64_t* imageBuffer, uint2& seed, const glm::vec2& pixel_mean, const glm::vec3& cov2d,
    const glm::ivec2& p_min_bounds, const glm::ivec2& p_max_bounds, float det, float view_z,
    int up_width, int up_height, int numPasses, float near_plane, float far_plane,
    bool use_unbiased_2d_splatting, bool reduce_point_count, int supersampling_factor,
    [patched] float opacity_scale, float alpha_cutoff);
//  - K = ss^2 (reduce_point_count) samples per thread per pass
//  - sample: Random::correctedBoxMuller(u0, u1, opacity) mapped by the Cholesky factor
//    c0 = sqrt(S_xx), c1 = S_xy / c0, c2 = sqrt(S_yy - c1^2)
//  - rejected outside the tile box and if opacity * G(pixel_mean - floor(p)) < 1/255
//    (NB: G is evaluated at the pixel's integer corner, not at the sample)
//  - atomicMin on (depth28 << 36 | rgb36); depth = mean depth of the Gaussian

__global__ void preprocessGaussiansKernel(..., const int immediate_splat_threshold,
    [patched] const CameraEffectsParams camFx);
//  importance = 2 pi sqrt(det) Li2(opacity)  (unbiased) | opacity 2 pi sqrt(det)
//  num_points = Random::poisson(seed, importance), then / K with stochastic rounding,
//  clamped to up_width*up_height/(2K); SH evaluated here (scene.set_color)
__global__ void splatGaussianPointsKernel(..., [patched] const CameraEffectsParams camFx);
```

`Random` (`core/random/random.cuh`, `poisson.cuh`): `dilog` (7th-order polynomial +
s·ln s, max abs error 2.5e-4), `inv_dilog` (10th-order, 2.4e-4), `correctedBoxMuller`,
`poisson` = Giles' QN3 normal approximation (`prototype/gps_numerics.py` ports all of
them; QN3 overestimates P(k ≥ 1) for λ ≲ 0.5).

## Data / conventions

* `config.h`: `GAUSSIAN_TRUNCATION_STD 3`, `POINTS_PER_KERNEL 1`, 28-bit depth / 36-bit
  colour, Morton-ordered 64×64 image tiles, `USE_COMPRESSED_GAUSSIANS` (16-byte geometry,
  8-bit opacity, compressed SH) [patched: can be disabled with GPS_DOF_NO_COMPRESSION].
* Colour: `get_color` stores `c * 255` in 12 bits per channel (range [0, 16)); the resolve
  divides by 255. No sRGB conversion anywhere: GPS works in the 3DGS colour space.
* Opacity: `sigmoid(raw)` at load, stored as uint8 (compressed) → α ∈ {k/255}.
* Cameras (`utils/camera_loader.cu`): 3DGS `cameras.json`; `rotation` is the c2w
  rotation (OpenCV axes); resolution = (W, roundf(W·h/w)) with W from
  `--set-target-width` (default 1920); `fovy = 2·atan(h / (2 fy))`; symmetric
  projection, square pixels. **`--resolution` sets `override_camera_settings` and
  makes GPS ignore the camera's fov (45° default)** — the headless runner and
  `reference/cameras.py` therefore use `--set-target-width`.
* Depth buffer handed to the post-process / occlusion code: NDC depth `A + B / z_view`
  of the nearest point, min over sub-pixels; mip chain uses max reduction.
* `RenderServer` alternates colour/depth buffers by `settings.frame % 2`; progressive
  rendering sums frames in `currentColor` and divides by the frame count.

## Portability findings

* `core/gaussians/gaussian_types.cuh` host path used `std::sinf/std::cosf`, which
  libstdc++ only declares from GCC 14 → Linux build failure with GCC ≤ 13 (found by
  `tests/cuda_syntax/check.sh`). Fixed in `patches/0004`.
* `frustum_renderer.cu` launches kernels as `<< <grid, block >> >` (MSVC formatting);
  nvcc accepts it, clang does not (only relevant for our syntax checker).
* The viewer needs GLFW (X11 dev headers) and CUDA–OpenGL interop on the NVIDIA GPU;
  on a headless server use `gps_headless` (patch 0003), which links no GL at all.

## What the patches change (and what they do not)

| file | change |
|---|---|
| `dof/camera_effects.cuh` (new) | settings, POD kernel params, host/device blur math |
| `core/rendering/passes/gaussian_point_splatting.cu/.cuh` | blur in `loadAndTransformGaussian`; α_b and scaled cutoff in `splatGaussianPoint`; params through kernels/launchers; BVH culling off while objects move; optional per-stage events |
| `render_settings.cuh`, `parse_args.cuh` | `CameraEffectsSettings camera_effects`, `profile_stages`, stage times in `Statistics`; CLI flags |
| `core/menu.cpp`, `main.cu`, `core/rendering/render_server.*` | GUI tab, right-click focus (`pick_view_depth`), shutter-open pose, object animation |
| `dof/headless_main.cu`, `dof/headless_stubs.cpp` (new), `CMakeLists.txt`, `config.h` | headless batch renderer, build options |
| `core/gaussians/gaussian_types.cuh` | Linux fix (`sinf/cosf`) |
| **0007** `dof/camera_effects.cuh` | `interleaved`, `interleave_R`; `lens[16]`, `shutter[16]`, `lens_absmax` in the params; host `make_samples` (splitmix64); `class_of`, `shifted_mean`, `tile_bounds`, `interleaved_union_box` |
| **0007** `gaussian_point_splatting.cu` | interleaved branch of `loadAndTransformGaussian` (pinhole footprint, p_open / depth_open, union bounds); `splatGaussianPointInterleaved<R, MOTION>`; per-frame `make_samples`; BVH culling also off under interleaved DoF |
| **0007** `parse_args.cuh`, `core/menu.cpp`, `dof/headless_main.cu` | `--interleave R`, `--no-interleave`; method radio + R combo; job `method` / `interleave`, report fields, occlusion-culling default |
| **0008** `gaussian_point_splatting.cu` | v1 device functions and kernels restored to the 0006 code; interleaved path in separate `loadAndTransformGaussianInterleaved`, `splatGaussianPointInterleaved<R, MOTION, DOF>`, `preprocessGaussiansKernel<true>`, `splatGaussianPointsKernelInterleaved<R, MOTION>`; host dispatch; `__constant__ InterleaveSamples c_interleaveSamples` (one `cudaMemcpyToSymbolAsync` per frame); class-test-first loop |
| **0008** `dof/camera_effects.cuh` | `lens[16]` / `shutter[16]` out of `CameraEffectsParams` into `InterleaveSamples`; default R = 2; `frame_sampler`, `run_seed`, `frame_index`; `make_samples(settings, frame_seed, frame_index, params, table)`; `run_offsets`; `class_point`, `floor_low_bits`, `class_of_pow2` |
| **0008** `parse_args.cuh`, `core/menu.cpp`, `main.cu`, `dof/headless_main.cu` | `--frame-sampler`, `--sampler-seed`; sampler combo; viewer start-up seed; job `frame_sampler`, report `frame_sampler` / `frame_index` / `run_seed` / `run_offsets` |

Untouched: point sampling code path itself (`Random::*`), work distribution
(`core/random/workload/*`), culling (`core/rendering/occlusion/*`; only the decision
*whether* to run BVH culling lives in `gaussian_point_splatting.cu`), temporal
accumulation (`post_processing_kernels.cuh`), loaders.

## Patch 0007 (interleaved sampling): what the code dictated

Read in `build/gps` with patches 0001–0006 applied, before writing 0007.

### The splat loop

* Each thread of `splatGaussianPointsKernel` handles **one** point (`num_points = 1`) of
  one Gaussian and recomputes the whole footprint with `loadAndTransformGaussian`. Its
  inner loop draws `numPasses * K` standard-normal pairs (K = ss² · `POINTS_PER_KERNEL`
  with `reduce_point_count`, else 1); pair p goes to pass layer `p / K`. The immediate-
  splat path of the preprocess kernel (`ENABLE_IMMEDIATE_SPLATTING`, commented out in
  `config.h` by default) calls the same
  `splatGaussianPoint` with `num_points` > 1, so every change has to go through that one
  function and its two callers.
* `Random::correctedBoxMuller(u0, u1, opacity)` depends on the opacity, so the
  interleaved path must sample with the **pinhole** α (v1 samples with α_b). With pinhole
  α the xy distribution is the same for every class, which is what makes one xy usable for
  all R² candidates.
* Per sample: `pixel = floor(mean + L·xy)`, rejection against the tile-aligned bounds,
  then `opacity · G(mean − pixel)` (G at the pixel's integer corner) against 1/255, then a
  non-atomic read `imageBuffer[index] <= depth_bits` as an early out before the 64-bit
  `atomicMin` on `(depth28 << 36) | rgb36`. The depth is the Gaussian's mean depth, so
  under motion each class needs its own depth word (computed only for accepted candidates).
* `CameraEffectsParams` is passed **by value** as a kernel parameter (≈ 360 bytes after
  0007, far below the 4 KB limit). Indexing `lens[s]` with a runtime `s` would make nvcc
  copy the parameter struct to local memory per thread; the class loop is therefore a
  template on R (and on MOTION) and fully unrolled, so all indices are compile-time
  constants. R = 1 hoists mean, bounds and depth out of the sample loop.

### Bounds

* `compute2DGaussianBounds3DGS`: extent `ceil(3·sqrt(Σ_xx))`, `ceil(3·sqrt(Σ_yy))` (no
  eigen-decomposition), box rounded **out** to 16-px tiles, then tile indices clipped to
  `[0, ceil(W/16)]` — so the upper bound can exceed `up_width` by up to 15 px; those writes
  land in the Morton padding and the resolve never reads them. 0007's `tile_bounds`
  reproduces this rounding for an arbitrary box; with the box `mean ± ext` it is identical,
  which makes R = 1 with a zero lens bit-identical to pinhole GPS.
* The bounds returned by `loadAndTransformGaussian` serve two purposes: frustum / occlusion
  culling in preprocessing and rejection in the splat loop. Under interleaving they are the
  union over classes (culling only); the splat loop recomputes per-class bounds around μ_s.
* `-use_fast_math` is on for CUDA (CMakeLists.txt), so 1/z and the lerps are approximate;
  the union box has 1 px slack. The host self-check verifies containment of every class's
  bounds in the union (0 / 22 670 violations).

### posToMemory, numPasses, the class pattern

* `posToMemory(x, y, p, numPasses, W, H)` with `MORTON_ORDER_IMAGE_BUFFER`: 64×64 tiles,
  Morton order inside a tile, and the pass index innermost
  (`(tile · 4096 + morton) · numPasses + p`); the buffer is padded to whole 64-px tiles.
  The class pattern (period R ≤ 4) divides the tile size, so every tile sees the same
  pattern; nothing in the memory layout depends on the class.
* `numPasses` = `render_pass_count` (`--samples-per-pixel`); the resolve averages
  ss² · numPasses words per output pixel. Classes are defined on (x, y) of the
  supersampled buffer only, so all pass layers of a sub-pixel share one lens/shutter
  sample. Making the pass a class dimension (R²·numPasses classes) is plan v2 Sec. 2.5's
  optional extension; it would need the pass index inside the candidate test.
* The render buffer's row 0 is the **bottom** (pixel_mean = (ndc·0.5 + 0.5)·(W, H), NDC y
  up), while the reference's lens offsets are in OpenCV camera axes (y down): the kernel
  uses (a_x, −a_y). The GL view is `scale(1, −1, −1) · view`, so GL x = OpenCV x and the
  clip-space w of the GL perspective is the positive view depth — 0007 reads the
  shutter-open depth as `(vp_open · x).w`. The headless principal-point offset only adds
  to rows 0/1 of the projection, so w is unaffected.

### Seeds

* GPS seeds its kernels with `4 · settings.frame` (+2 for the second culling pass, +1 for
  the splat kernel). `make_samples` uses its own splitmix64 stream seeded with
  `settings.frame` (uint32), so the lens/shutter samples are independent of GPS's point
  sampling. The headless runner writes the per-frame seeds into the report
  (`frame_seeds`), which lets `prototype/interleave.py` replay the exact samples.

### Culling decisions

* **BVH (hierarchical) culling** tests node AABBs against `settings.d_frustumPlanes` of
  the centre camera (`aabb_outside_frustum`) and optionally a projected-AABB occlusion
  test. The union of the sheared lens frusta is not a frustum: each side plane pivots about
  its edge on the focus plane, the gap to the centre frustum is |a|·|1 − z/z_f| and grows
  without bound behind the focus plane, so no fixed outward offset of the planes is
  conservative. 0007 therefore **bypasses BVH culling under interleaved DoF** (as it
  already did under any motion blur); v1 keeps its old behaviour (border loss ≤ c_max).
  The headless report's `hierarchical_culling` shows the effective value.
* **Occlusion culling**: unchanged code; headless jobs that do not set
  `occlusion_culling` now default to off when the job has DoF or motion blur (before
  0007 the default was always on and the eval configs set it explicitly).
* The per-Gaussian near-plane / NDC-z test still uses the shutter-close camera. A lens
  offset moves the camera within its own x/y plane, so view depth — and this test — is the
  same for every class. The shutter-open depth is clamped to the same 0.2 near limit.

## Patch 0008 (kernel split, class test first, frame-indexed sampling)

Motivation (daily 2026-10-26 Sec. 20): 0007 inlined six `splatGaussianPointInterleaved<R,
MOTION>` instances into `splatGaussianPointsKernel`, registers 51 → 152, and the pinhole /
moment path slowed by 65–70 %. Within that binary R = 2 cost 1.7× and R = 4 3.7× the pinhole
although the number of accepted candidates per sample is 1.0007.

### Diagnosis (from the 0007 source; no GPU here)

* The 152 registers are not the sum of six disjoint inlined bodies (ptxas allocates the
  maximum over program points), but loop-invariant code motion inside the R = 4 body: for
  MOTION = false every class's mean `p_close + fg·lens[s]` and its tile bounds
  `tile_bounds(m − ext, m + ext)` are invariant in the sample loop, and with the class loop
  fully unrolled ptxas can hoist all 16 means (32 regs) and 16 bounds (64 regs) out of it.
  The kernel's register count is that of its worst path, so occupancy dropped for every
  mode, the pinhole included. `__noinline__` (139 regs) did not help because the callee
  still has the same live set, plus ABI spills.
* Per candidate 0007 did floor + F2I (quarter-rate conversions) and, for accepted ones, the
  bounds; the bounds work itself is fine (≈ 1 per sample) — the problem was that the
  hoisted values made it look free while costing occupancy.

### What 0008 changes

* **Separate kernels, host dispatch.** `loadAndTransformGaussian`, `splatGaussianPoint` and
  `splatGaussianPointsKernel` are the patch-0006 code token for token (`diff` against 0006
  touches no line of them); the preprocess kernel is `template<bool INTERLEAVED>` whose
  `false` instance is the 0006 kernel (the transform call sits in an `if constexpr`). The
  interleaved path has its own transform (`loadAndTransformGaussianInterleaved`, pinhole
  footprint + p_open / depth_open + union bounds) and its own kernels
  `splatGaussianPointsKernelInterleaved<R, MOTION>` for R ∈ {1, 2, 4}, MOTION ∈ {0, 1}
  (MOTION = camera or object motion this frame). `launch_*` pick the instance on the host
  (`interleaved = camFx.interleaved && any effect on`); without effects or with
  `method: moment` the 0006 kernels run. The only differences the v1 kernels can see are
  three unread fields at the end of the by-value `CameraEffectsParams` (16 bytes).
* **Immediate splatting** (`ENABLE_IMMEDIATE_SPLATTING`, off in `config.h`): the
  interleaved preprocess instance never splats immediately (the class loop would put the
  interleaved live set into the preprocess kernel); those Gaussians get a point weight and
  go through the interleaved splat kernel. The v1 instance keeps the 0006 behaviour.
* **Per-frame table in `__constant__` memory.** `InterleaveSamples` (`lens_px_x/y[16]` =
  f·(a_x, −a_y) in render-buffer pixels per unit of g = 1/z_f − 1/z, `shutter[16]`),
  192 bytes, filled by `GpsDof::make_samples` and uploaded with one
  `cudaMemcpyToSymbolAsync` on the default stream per frame (stream-ordered after the
  previous frame's kernels; pageable source is staged at call time). Only when the
  interleaved kernels run.
* **Class test first.** Per xy: q₀ = base + L·xy once. Per class (unrolled): q_s =
  `GpsDof::class_point(lens_px[s], t[s], q₀)` (explicit fmaf: 2, or 4 under motion), then
  `class_of_pow2<R>(floor_low_bits(q_s))` — floor mod R via one full-rate `FADD.RM` per axis
  (`__fadd_rd(v, 1.5·2²³)`, low mantissa bits = floor(v) mod 2²², exact for |v| < 2²²) — and
  a bit in the accept mask. Then a `while (mask)` loop over the accepted classes (`__ffs`,
  run-time class index): recompute q_s (bit-identical, same fmaf), x, y (F2I), μ_s =
  class_point(base), tile bounds at μ_s, δ, `gaussian_value`, 1/255, depth (MOTION:
  `class_depth(t_s)`), `atomicMin` — GPS's pinhole per-sample code. R = 1 keeps 0007's
  hoisted single candidate (no class test).
* MOTION kernels branch once per thread on `camFx.dof_enabled` into a DOF = true / false
  body (motion-only frames skip g(z_s) and the lens fmaf). MOTION && DOF && R = 4 does not
  unroll the class test (`#pragma unroll (1)`), because g(z_s) per class is loop invariant
  and 16 of them would be hoistable; everywhere else the test is fully unrolled.

### Register budget (expected; the server agent measures with `cuobjdump --dump-resource-usage`)

| kernel | live across the sample loop | expected regs | local memory |
|---|---|---|---|
| `splatGaussianPointsKernel` (pinhole / moment) | 0006 code | **51** (= 0006 binary) | 0 |
| `preprocessGaussiansKernel<false>` | 0006 code | = 0006 binary | 0 |
| `preprocessGaussiansKernel<true>` | no blur_footprint, union box | ≤ `<false>` | 0 |
| `…Interleaved<1, false>` / `<1, true>` | as pinhole + hoisted m0, bounds, depth word | ≈ 51–56 | 0 |
| `…Interleaved<2, false>` | seed 2, opacity 1, conic 3, L 3, base 2, g 1, ext 2, depth word 2, colour 2, buffer ptr 2, p / bound / K 3 ≈ 23; + q₀ 2, mask 1 in the class test | ≈ 52–60 | 0 |
| `…Interleaved<4, false>` | same as R = 2 (the unrolled test adds no live values: constant-bank operands, fmaf with q₀) | ≈ 52–60 | 0 |
| `…Interleaved<2, true>` | + motion 2, dz 1, z_open 1, 1/z_f 1, g_max 1; ≤ 4 hoisted g(z_s) in the DOF body | ≈ 58–68 | 0 |
| `…Interleaved<4, true>` | as `<2, true>`, class test rolled in the DOF body | ≈ 58–66 | 0 |

The per-iteration peak is GPS's own (corrected Box–Muller, `gaussian_value`, Morton
`posToMemory`, the 64-bit compare / atomic), the same as in the v1 loop; the transform
before the loop (`computeCov2D`) is the v1 peak and is shared. Nothing is indexed
dynamically in per-thread storage: the mask is one register, the table is `__constant__`
(LDC with a register offset in the accept loop, constant-bank operands in the unrolled
test), lambdas and glm vectors are scalarised after inlining — so no local memory, unlike
0007's warning about dynamic indexing of the by-value parameter struct. On the A100 (64 K
registers / SM) 56 regs → 36 resident warps, 64 → 32: if an instance exceeds 64, the first
thing to try is `__launch_bounds__(256, 4)` on that instance only.

Expected cost per sample over the pinhole (R² candidates, ≈ 1 accepted): ≈ R²·(2 fmaf + 2
FADD.RM + ~3 int) + one tile-bounds computation (~20 instr); under motion + DoF + 2 fmaf, a
`MUFU.RCP` and 2 clamps per class. No extra memory traffic. This is the "≤ 1.3× pinhole at
R = 2" budget of plan v2 E4; R = 4 has ≈ 4× the class-test work.

### Frame-indexed sampling (docs/math.md Sec. 11.7)

`make_samples(settings, frame_seed, frame_index, params, table)`: frame_seed =
`settings.frame` (unchanged); frame_index = `settings.camera_effects.frame_index` if ≥ 0
(headless: averaged frame 0, 1, …; warm-up frames 0) else `settings.frame` (viewer); run
offsets = `run_offsets(settings.camera_effects.run_seed)` (headless: job `seed`; viewer:
`std::random_device` at start-up, printed, `--sampler-seed` fixes it). `frame_sampler`:
`ld_fixed_jitter` (default; R2 shift with the lens jitter fixed per run), `ld` (per-frame
jitter — improves the shutter dimension only, see math.md 11.7), `random` (= 0007 bit for bit).
