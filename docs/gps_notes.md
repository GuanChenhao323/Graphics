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
| **0010** `dof/camera_effects.cuh`, `gaussian_point_splatting.cu` | explicitly rounded helper set (`fma_rn` … `class_splat`, `depth_quantize`, `open_state`) used by every interleaved schedule; `interleavedNormalPair` (a pinned copy of the pcg2d / Box–Muller glue for the interleaved kernels; `Random::*` itself untouched) |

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

## Patch 0009 (warp-cooperative compaction of the interleaved splat)

Motivation (daily 2026-10-27 Sec. 3, `results/perf0008/`): with 0008, R = 2 costs 1.5–2.0× the
pinhole frame (target ≤ 1.3×). Per xy a lane accepts 0–4 classes (R = 2: 32/42/21/5 %), the
`while (accepted)` loop runs the full splat body once per accepted class, and the warp waits for
its busiest lane: ≈ 2.8–2.9 bodies per draw instead of 1. Diag 1 ("first hit only", biased, not a
candidate) reached 1.00–1.12×, so the class test is cheap and the serialisation is the cost; diag 2
(per-lane work queue) was slower because K = 4 draws per thread do not even out per lane.

### Schedule (`splatGaussianPointInterleavedCompact<R, MOTION, DOF>`, R ∈ {2, 4})

Kernel `splatGaussianPointsKernelInterleaved<R, MOTION, COMPACT>`. `COMPACT = false` is the 0008
kernel unchanged: it is the A/B switch `interleave_compaction` (default true), and R = 1 always uses it.
Per thread (one GPS point, T = numPasses · K draws), per batch of B = `GPSDOF_COMPACT_BATCH` = 2
consecutive draws p, p + 1:

1. **Phase A, per lane** (0008 code): draw xy from the thread's pcg2d stream, q₀ = base + L·xy, class
   test of all R² classes → hit mask. The two draws' masks share one register (bit b·R² + s;
   BITS = 2R² = 8 for R = 2, 32 for R = 4). With an odd T, the last batch has one draw.
2. **Phase B, warp**: `cnt = __popc(mask)`, an inclusive scan over the lanes with 5 `__shfl_up_sync`,
   H = `__shfl_sync(incl, 31)` (warp-uniform, ≤ 32·BITS). The queue is lane-major: lane 0's hits in
   bit order, then lane 1's, and so on. Rounds r = 0, 32, … < H: lane l takes hit j = r + l:
   - `src = compact_source_lane(j)`: a 5-probe lower-bound search, each probe a `__shfl_sync` of incl;
   - (excl, mask) of src in one shuffle (`compact_pack`, R = 2; two shuffles for R = 4);
   - `bit = nth_set_bit(mask_src, j − excl_src)` gives draw slot b = bit / R² and class s = bit mod R²;
   - q₀ of draw b of src (4 shuffles: both draws' q₀, then a select), pass = (p + b) / K.

   Then the 0008 splat body for (src, b, s) with src's constants:
   - q_s = class_point(s, q₀), x, y, μ_s = class_point(s, base);
   - tile bounds at μ_s and the bounds test;
   - δ, `gaussian_value`, the 1/255 test;
   - depth (MOTION: `class_depth(t_s)`; otherwise the staged depth word) and colour;
   - `posToMemory`, read-test, `atomicMin` / `atomicAddColor`.

   All 32 lanes do one hit per round, except in the last round.

The host emulation (`tests/cpp/test_camera_effects.cpp compaction`) gives these splat-body rounds per draw for R = 2:

| warp layout | per-lane loop (0008) | compacted, B = 2 |
|---|---|---|
| mixed warps (runs of 1–6 lanes per Gaussian, culled lanes, partial warps) | 2.80 | **1.10** |
| one defocused Gaussian over the whole warp | 2.55 | 0.99 |

For comparison, B = 1 would give 1.23, and the lower bound "one body per draw with any hit" (about diag 1) is 1.00.
With B = 2, fewer than 1.0 rounds per draw is possible because two draws' hits share the tail round.

**What changed in the loop nesting.** The splats of two draws are deferred until both have been drawn, and other
lanes execute them. Everything else is unchanged:
- the per-thread order of the draws (draw p, then p + 1, from the same seed `makeSeed(idx, frame_seed)`);
- num_points = 1 per thread, K = ss²·POINTS_PER_KERNEL, pass = p / K;
- the per-Gaussian Poisson count (preprocess untouched).

The set of (point, class) splats and their (pixel, pass, depth | colour) words is identical
to 0008's; only the order of the atomics changes. `atomicMin` (unbiased splatting, the default) and
the integer CAS of `atomicAddColor` do not depend on order, so the image is expected to be
**bit-identical** with compaction on and off.

### Getting the Gaussian's data to the consumer: shuffle vs. shared vs. reload

* *Shuffle everything* (q₀, base, g / motion / z_open / dz, extent, conic, opacity, colour, depth).
  This takes 14–18 shuffles per round, and every lane must keep all its constants live for the
  whole sample loop because they are the shuffle source. That is the 0008 live set plus the
  consumer's copies: an estimated +8–12 registers (≈ 57–68; the MOTION instances above 64).
* *Reload from the preprocess output.* GPS stores no projected per-Gaussian data, only point
  weights. Everything except colour / opacity comes from `computeCov2D` in the transform, which is
  too expensive per hit.
* **Chosen**: shuffle only the per-draw state (q₀ of both draws, the scan word(s)), and stage the
  per-thread constants **once per thread** in a static shared array (`GpsDof::CompactStage`):
  - one row of 13 / 15 words per thread, written before the loop and made visible with `__syncwarp()`;
  - the stride is odd, so 32 different source lanes hit 32 different banks and equal sources broadcast;
  - the consumer reads its source's row with ≈ 12 LDS per hit.

  Conic (3), extent (2), colour (2) and the depth word (2) are not needed by Phase A, so they leave
  the registers, and that pays for the scan / q₀ state.

| | words | contents |
|---|---|---|
| no motion | 12 (stride 13) | base.xy, g, ext.xy, conic.xyz, opacity, colour lo / hi, depth word >> 32 (its low 32 bits are 0: DEPTH_SHIFT = 36) |
| motion | 14 (stride 15) | base.xy, motion.xy, z_open, dz, ext.xy, conic.xyz, opacity, colour lo / hi (depth and g(z_s) are per class) |

Shared memory per 256-thread block is 13.3 KB / 15.4 KB. The array has `GPSDOF_COMPACT_MAX_BLOCK`
= 256 rows, so the compacted kernels launch with `cudaOccupancyMaxPotentialBlockSize(..., limit 256)`,
rounded down to a multiple of 32 because the collectives need full warps. Shared memory does not
limit occupancy at ≤ 64 registers:
- A100: 4 blocks × 15 KB = 60 KB of 164 KB;
- sm_86: 6 blocks × 15 KB = 90 KB of 100 KB.

### Inactive lanes and deadlock freedom

No lane returns before the collectives. A lane gets `valid = false` when `idx >= numPoints` (last
warp) or when the transform fails (culled, behind the camera, `det <= 0`). Such a lane has no draws,
mask 0 and no staging row. It still runs the scan and consumes other lanes' hits; in 0008 these lanes
sat idle, so this is a utilisation gain.

The only exit is `if (__ballot_sync(full, valid) == 0) return;`, which is uniform per warp. The rest
of the collective part is safe because:
- all its loop bounds are warp-uniform (T is a kernel argument, H comes from a shuffle);
- every `__shfl_sync` / `__shfl_up_sync` / `__syncwarp` uses the full mask and sits outside divergent
  code: the probes and fetches run for all lanes, also past the end of the queue;
- only the splat body is under `if (j < H)`, and its early outs are plain `continue`s with no
  collective after them;
- MOTION kernels branch on `camFx.dof_enabled`, which is kernel-uniform.

### Register budget (expected; measure with `cuobjdump --dump-resource-usage`)

Live across the sample loop:
- seed 2, opacity 1, L 3, base 2;
- g 1 (no motion), or motion 2 + z_open + dz + 1/z_f + g_max (motion);
- loop counter / T / K 3, staging address 1, lane 1, valid 1.

That is ≈ 15 (no motion) / 20 (motion), about 8 fewer than 0008 (no conic, extent, colour, depth
word). Phase B adds mask / packed 1, incl 1, excl 1, H 1, round 1 and q₀ of two draws 4, ≈ 9. The
splat-body peak is 0008's (q_s, x, y, μ_s, bounds 4, δ, conic 3, α, depth 2, colour 2, index,
pointer 2) plus src / bit / slot / staging pointer.

| kernel | 0008 measured | expected 0009 | shared / block (256) | local |
|---|---|---|---|---|
| `…Interleaved<2, false, true>` | 47 | ≈ 44–54 | 13 312 B | 0 |
| `…Interleaved<4, false, true>` | 47 | ≈ 45–55 (one more shuffled word, nth_set_bit<32>) | 13 312 B | 0 |
| `…Interleaved<2, true, true>` | 55 | ≈ 50–60 | 15 360 B | 0 |
| `…Interleaved<4, true, true>` | 51 | ≈ 50–60 | 15 360 B | 0 |
| `…Interleaved<R, ·, false>` | 46–55 | = 0008 (same code) | 0 | 0 |

No per-thread array is indexed dynamically:
- the hit mask is a scalar;
- the draw slot is a select between two shuffled q₀;
- the class table is `__constant__` (LDC with a register index, as in 0008's accept loop);
- the staging array is in shared memory.

If an instance exceeds 64 registers, try `__launch_bounds__(256, 4)` on the COMPACT instances
first (they never launch more than 256 threads per block).

### Cost model and expected speedup

Extra work on top of 0008:
- per batch (two draws): Phase A as 0008, plus `popc`, 5 `SHFL.UP` and 1 `SHFL`;
- per round: 5 + 1 shuffles (R = 4: 5 + 2) plus 4 for q₀, `nth_set_bit` (3 / 5 popc-select steps),
  and ≈ 12 LDS.

That is roughly 25–35 issue slots on top of the ≈ 80–100 of the splat body (bounds,
`gaussian_value`, Morton `posToMemory`, the 64-bit read / atomic).

Expected result:
- splat stage: with 1.0–1.1 rounds per draw instead of 2.8 and +30 % per round, it should drop from
  0008's 2.3× pinhole (c050 dof16: 10.72 vs 4.70 ms) to ≈ 1.3–1.5×;
- frame, R = 2 dof16 / mbcam48: from 2.02× to **≈ 1.15–1.25× pinhole**. Diag 1's 1.00–1.12× is the
  floor; mbobj32 stays at ≈ 1.1×;
- R = 4: from 2.0–2.9× to ≈ 1.3–1.5×.

This rests on four assumptions:
1. Diag 1 is ≈ one round per draw, so the frame time is roughly linear between diag 1 (1 round) and
   0008 (2.8 rounds).
2. The shuffle / LDS overhead is ≤ 30 % of a round. It is issue cost only, with no global memory traffic.
3. Occupancy is not lower than 0008's: registers within ±5, and shared memory not limiting.
4. Atomics and image-buffer traffic are unchanged, because the splats are the same.

### What the server agent should measure

1. `cuobjdump --dump-resource-usage` on the 0009 binary:
   - REG / SHARED / LOCAL for the four `<R, MOTION, true>` instances: expect ≤ 64 registers,
     13 312 / 15 360 B shared and LOCAL 0;
   - the `<R, MOTION, false>` instances should equal 0008's (46/47, 47/55, 47/51), and the pinhole kernel 51.
2. **Bit identity.** Run the four E1 jobs of `results/perf0008/README.md` Sec. 4 (4 frames: R = 2 dof16,
   mbcam48, mbobj32, plus one R = 4 dof16) with `"interleave_compaction": true` and with `false`, on
   the same binary. The PFMs should be byte-identical. A difference means the consumer's
   recomputation is not bit-identical to the source's class test (e.g. different FMA contraction in
   `gaussian_value`). Report the pixel fraction and max |Δ|; do not accept a difference silently.
3. **Frame time** with `results/perf0008/ab_frame_time.py` (64 frames, warm-up 8, 3 repetitions,
   alternated):
   - jobs: pinhole, R = 2 {dof16, mbcam48, mbobj32} and R = 4 {dof16, mbcam48}, on c000 / c050 / c100,
     each with compaction on and off (the off rows must reproduce 0008's 1.5–2.0×);
   - report `gpu_ms_median` ratios vs pinhole and `stage_ms_mean.splat` (`--profile-stages`);
   - criterion: R = 2 ≤ 1.30× with compaction on, pinhole and moment unchanged vs 0008 (≤ 1.03).
4. If R = 2 misses 1.3×, run Nsight Compute on the splat kernel with compaction on and off:
   - `smsp__thread_inst_executed_per_inst_executed.ratio` (lane utilisation; expect it to rise);
   - `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (expect ≈ 0);
   - `sm__warps_active.avg.pct_of_peak_sustained_active` (occupancy);
   - the issue-slot share of SHFL / LDS.

   Also rebuild with `GPSDOF_COMPACT_BATCH 1` (`camera_effects.cuh`) as a second A/B point. The host
   model predicts 1.23 instead of 1.10 rounds per draw, with 2 fewer shuffles per round.

## Patch 0010 (FMA determinism of the interleaved splat; unclamped defaults)

Motivation (`results/perf0009/README.md` Sec. 2, `docs/experiments_record.md` P9): with 0009, compaction
on vs off gave 11 of 18 E1 PFMs that differ in a handful of pixels (< 0.0001 %, max |Δ| 0.06). Both
modes are deterministic, and `-fmad=false` makes all 18 byte-identical, so the cause is floating-point
contraction, not the schedule logic. `-fmad=false` costs ≈ 5 % everywhere (pinhole included), so 0010
pins the arithmetic of the interleaved path instead.

### Where contraction can differ between the two kernels

GPS builds with `-use_fast_math` (`-fmad=true`). Two compilers may turn `a * b + c` into one FFMA:

1. **nvcc (NVVM)** fuses an `fmul` into a dependent `fadd` / `fsub` when both are in one basic block. Which
   product is fused when both operands of the add are products depends on use counts.
2. **ptxas** may fuse any PTX `mul.f32` / `add.f32` pair that has no rounding modifier (PTX ISA: "mul/add
   sequences with no rounding modifiers may be optimized to use fused-multiply-add"). Such pairs are
   left over where nvcc saw the product and the add in different blocks. Whether ptxas then fuses them
   depends on its scheduling, if-conversion and register allocation.

The two schedules put the same expressions into different surroundings:
- different block structure: Phase A under `if (valid)`, two `draw` calls per batch, a round loop
  with shuffles;
- different operand origins: shared-memory loads and shuffles in the compacted kernel, registers and
  loop-invariant values in the per-lane loop.

So a product can be rounded once in one kernel and twice in the other. A sample within one ulp of
a pixel boundary, a class boundary or the 1/255 threshold then lands differently. That is exactly
the "few pixels per image" signature.

### The pinned expressions

`camera_effects.cuh` gains `GpsDof::fma_rn / mul_rn / add_rn / sub_rn / sqrt_rn`:
- on the device these are `__fmaf_rn / __fmul_rn / __fadd_rn / __fsub_rn / __fsqrt_rn`, i.e. PTX
  `fma.rn / mul.rn / add.rn / sub.rn / sqrt.rn`. An op with an explicit rounding modifier is never
  contracted, split or reassociated, by nvcc or by ptxas;
- on the host they are `std::fma` and plain float ops (the test is built with `-ffp-contract=off`).

Every multiply-add that a splat depends on is written with them, in a helper that both schedules call:

| value | helper (`GpsDof::`) | spelled as | computed by |
|---|---|---|---|
| L = chol(Σ): c0, c1, c2 | `sample_factor` | c0 = sqrt_rn(Σxx); c1 = Σxy / c0; c2 = sqrt_rn(fma(−c1, c1, Σyy)) | every lane, per thread |
| q0 = base + L·xy | `sample_point` | x = fma(c0, u, b.x); y = fma(c2, v, fma(c1, u, b.y)) | producer (Phase A / per-lane loop); the consumer gets the bits by shuffle |
| per-class q_s, mean μ_s | `class_point` (`class_hit`, `class_splat`) | b + t·motion: fma per axis; + lens_px·g: fma per axis; g(z_s) = clamp(sub_rn(1/z_f, 1/z_s)) | q_s: producer (class test) and consumer (recomputed); μ_s: consumer / accept loop |
| shutter interpolation of depth | `class_depth` | z_open + t·dz = fma(t, dz, z_open) | inside `class_point` (MOTION && DOF) and for the depth word |
| motion, dz | `motion_segment`, `sub_rn` | p_close − p_open, z_close − z_open | every lane, staged under compaction |
| class bounds | `class_tile_bounds` | tile_bounds(sub_rn(μ, ext), add_rn(μ, ext)) | consumer / accept loop |
| δ | `pixel_delta` | sub_rn(μ_s, x), sub_rn(μ_s, y) | consumer / accept loop |
| Mahalanobis weight | `gaussian_weight` | q = fma(cx·dx, dx, (cz·dy)·dy); σ = fma(−0.5, q, −(cy·dx)·dy); exp: `__expf` | consumer / accept loop |
| α and the 1/255 test | `splat_accept` | mul_rn(opacity, weight) < 1/255 → reject | consumer / accept loop |
| depth quantisation | `depth_quantize` | (sub_rn(\|z\|, near) / sub_rn(far, near)) clamped to [0, 1], mul_rn by DEPTH_MAX, & DEPTH_MAX | per class (MOTION, consumer) or per thread (staged word) |
| conic, extent | `splat_conic`, `splat_extent` | mul_rn(Σ·, 1/det); ceil(mul_rn(3, sqrt_rn(Σ··))) | every lane, staged under compaction |
| xy (pcg2d → Box–Muller) | `interleavedNormalPair` (.cu) | u1, u2 = mul_rn(float(seed), 2⁻³²); 1 − u1 = fma(−float(seed.x), 2⁻³², 1); dilog's y + s·log s = fma; R, θ, R·cos, R·sin with mul_rn | producer only |
| shutter-close pixel | `ndc_to_pixel` | mul_rn(fma(ndc, 0.5, 0.5), W) | interleaved transform |
| shutter-open state | `open_state` | d = fma(−fma(n_o, 0.5, 0.5), W, p_close); dz = sub_rn(z_close, w_o); clamp (motion_max > 0): \|d\| = sqrt_rn(fma(dx, dx, dy·dy)), p_open = fma(−d, k, p_close), z_open = fma(−dz, k, z_close); otherwise sub_rn | interleaved transform |
| union box | `interleaved_union_box` | sub_rn / add_rn / fma as above | interleaved transform (culling only) |

The fused / unfused choices follow what nvcc does with the patch-0008 source where that is
unambiguous (an add with one product operand fuses it, as LLVM's DAG combiner does), so the
instruction count per splat is unchanged. The image should move only by ulp-level pixel changes
relative to 0009: the pinned order can differ from what 0009's compiler picked in one of its two
kernels.

Not pinned, and why that is safe:
- **Divisions and reciprocals** (c1, 1/det, 1/z, 1/z_f, g_max, the depth quotient, n = clip / w). Under
  `-prec-div=false` they are MUFU-based sequences, approximate but deterministic, and never
  contracted. Every consumer of a quotient is an explicitly rounded op, min / max, a compare or a
  ceil, so there is no add for ptxas to fuse a quotient's internal multiply into.
- **The other MUFU ops** (`__expf`, `__logf`, `__sincosf`): fixed functions of their input.
- **dilog / inv_dilog**: GPS's explicit `fmaf` chains (= `fma.rn`), except the one `y += s log s`,
  which `interleavedDilog` pins.
- **The upstream part of `loadAndTransformGaussianInterleaved`** (`transformPoint4x3`, the projection
  `vp · x`, `computeCov2D`, `det`, the 0.3·ss² dilation). This is GPS code shared with the pinhole
  transform, and copying it would fork the pinhole numerics. It is straight-line code that runs
  first in both kernels, before any schedule-specific code, and each sum of products is fused by
  nvcc inside its own block. Its outputs enter only explicitly rounded ops, ceil / sqrt, or
  compares. If the server still finds a mismatch, the next step is a pinned copy of this prologue,
  or a `__noinline__` interleaved transform so that both kernels call one compiled body.

### Why the result no longer depends on the schedule

1. Each pinned op is one IEEE operation with round-to-nearest on fixed operands. Its result is a
   function of its operand bits only, in every kernel, block and instruction order.
2. The consumer's operands are bit copies of the producer's:
   - q0 is moved by `__shfl_sync` (32-bit moves);
   - the per-thread constants are staged as raw 32-bit words (`stage_word` / `stage_float`) after
     being computed by the same helpers (`sample_factor`, `motion_segment`, `defocus_g`,
     `splat_conic`, `splat_extent`, `depth_quantize`) as in the per-lane kernel;
   - the class table is the same `__constant__` array.
3. The per-lane loop, R = 1 and the compacted consumer run the same helper sequence:
   - class test: `class_hit`;
   - splat body: `class_splat` = class_point(q0) → floor → class_point(base) → class_tile_bounds →
     splat_accept → class_depth;
   - depth word: `depth_quantize`.

   So the consumer's q_s equals the producer's class-test q_s bit for bit. Host check (k) tests
   this for every consumed hit. Every (pixel, pass, depth | colour) word also equals the per-lane
   loop's.
4. The image is a function of the multiset of written words only:
   - `atomicMin` on 64-bit integers is commutative and associative;
   - `atomicAddColor` is an integer CAS accumulation, and integer addition is order independent;
   - the read test `imageBuffer[index] <= depth_bits` only skips atomics that could not change the minimum.

   The order in which the compacted schedule issues the writes therefore cannot change the PFM.

The pinhole / moment code is untouched: `loadAndTransformGaussian`, `splatGaussianPoint`,
`splatGaussianPointsKernel`, `preprocessGaussiansKernel<false>`, `blur_footprint` and `coc_radius`
stay byte-identical to GPS / 0006. Only `loadAndTransformGaussianInterleaved`,
`splatGaussianPointInterleaved{,Compact}` and the GpsDof helpers changed.

Host emulation (`tests/cpp/test_camera_effects.cpp compaction`): the lanes' constants come from the
same helpers (`sample_factor`, `splat_conic`, `splat_extent`, `motion_segment`, `depth_quantize`),
and both schedules call `class_hit` / `class_splat`. (j) still reports 0 differing warps out of 4000,
and the new (k) reports 0 consumer-side class tests that disagree with the source lane.

### Expected cost

The helpers emit the same FFMA / FMUL / FADD count as the fused forms nvcc chose for 0008 / 0009:
- `gaussian_weight`: 4 FMUL + 2 FFMA;
- q0: 3 FFMA;
- class_point: 2–4 FFMA.

The only extras are an IEEE `sqrt_rn` instead of `sqrtf` in the clamped-motion branch of the
transform (once per thread, clamped jobs only), and ptxas losing the freedom to fuse a few cross-block
pairs. Expected frame-time change: **≤ 1 %** (criterion ≤ 2 %, daily §18), versus ≈ 5 % for
`-fmad=false`. Registers: unchanged within ±2 (the values are the same; only their rounding is fixed).

### Unclamped defaults (daily 2026-10-27 §22, item 17)

`CameraEffectsSettings::coc_max_px` and `motion_max_px` now default to 0 = no clamp (were 64 / 256).
The new default applies to:
- the viewer, through the struct default;
- `--coc-max` / `--motion-max`, whose default is the struct value;
- headless jobs: an absent field takes the run default, and `null` or ≤ 0 means no clamp
  (`clamp_px` in `headless_main.cu`).

In the GUI, the sliders show "no clamp" at 0. The clamps remain options for every method.

"≤ 0 = no clamp" holds on every path:

| path | where | test |
|---|---|---|
| moment, CoC | `coc_radius` | `p.coc_max > 0` |
| moment, motion | `blur_footprint` | `p.motion_max > 0` |
| interleaved classes (g clamp) | `defocus_g_max` | `!(p.coc_max > 0)` → 3e38 |
| interleaved union box | `interleaved_union_box` | via `defocus_g_max` |
| interleaved shutter-open state | `open_state` | `motion_max > 0` |

The unclamped case is finite:
- the shutter-close near test (`-view_z > 0.2`) bounds 1/z ≤ 5 and z_open ≥ 0.2, so |g| ≤ 5 + 1/z_f;
- candidates far off screen fail the per-class tile bounds (floor_low_bits misfires only beyond
  2²² px, and those candidates are culled the same way);
- tile_bounds' float → int conversion saturates on the device.

Host check (l) in `test_camera_effects selfcheck` tests the defaults and the "0 = no clamp" behaviour
of `coc_radius`, `blur_footprint`, `defocus_g_max`, `open_state` and `interleaved_union_box`.

What does not change: jobs that set the fields explicitly. `eval/make_jobs.py` writes
`coc_max_px` for every DoF job, using 64 when the effect definition omits it. `motion_max_px` is
written only when the effect sets it, so motion jobs without it go from 256 to unclamped. The
baselines (`dofgs_gsplat.py` through `blur_model.py`, and `postprocess_dof.py`) clamp only for a
truthy `coc_max_px`, so absent, `null` and 0 already mean no clamp there (checked, unchanged).

### What the server agent should measure

1. **Bit identity**: the 18 E1 jobs of `results/perf0009/README.md` Sec. 2 (4 frames) with
   `"interleave_compaction": true` and `false`, on the same 0010 binary, checked with
   `bench_compaction.py pfm`. Expect 18 / 18 byte-identical. Also run the four nc jobs
   (`dof16nc`, `mbcam48nc`; R = 2 and R = 4), because the unclamped path exercises large g and
   off-screen candidates.
2. **Frame time** (`bench_compaction.py time`, 64 frames, warm-up 8, 3 repetitions, alternated):
   - 0010 vs 0009, compaction on, for pinhole, R = 2 {dof16, mbcam48, mbobj32} and R = 4 {dof16, mbcam48};
   - criterion ≤ 2 % per job; pinhole and moment must be unchanged (same code).
3. **Pinhole / moment unchanged**: 0010 vs 0009 PFMs of the pinhole and moment jobs should be
   byte-identical (their device code did not change). Use jobs with explicit `coc_max_px` /
   `motion_max_px`; a moment job that relied on the old 64 / 256 defaults is now unclamped.
4. `cuobjdump --dump-resource-usage`: REG / SHARED / LOCAL of the eight interleaved splat instances
   and `preprocessGaussiansKernel<true>` vs 0009 (expect ±2 registers, LOCAL 0).
5. Interleaved PFMs 0010 vs 0009 (compaction off) should differ only in isolated pixels (ulp-level
   changes of the fusion order). Report the count. Any structured difference would be a bug.
6. **Defaults**: a job without `coc_max_px` / `motion_max_px` (hand-written, not via make_jobs) should
   match the same job with explicit `0`, and its report `effects` should echo 0. A `dof16` job with
   `coc_max_px: 0` should match `dof16nc` (100000) up to the g clamp: 100000 px is never reached, so
   expect byte-identical output.
