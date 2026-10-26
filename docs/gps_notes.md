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

Untouched: point sampling code path itself (`Random::*`), work distribution
(`core/random/workload/*`), culling (`core/rendering/occlusion/*`), temporal
accumulation (`post_processing_kernels.cuh`), loaders.
