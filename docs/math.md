# Depth of field and motion blur for Gaussian Point Splatting — the math

This note is the reference for the method section of the report. Every formula
here is implemented twice — in CUDA (`build/gps/src/dof/camera_effects.cuh`, shipped
as `patches/0001`) and in Python (`prototype/dof_footprint.py`) — and
`tests/test_camera_effects_parity.py` checks that the two agree. Numbers quoted
below come from `results/bias/` (CPU experiment, `prototype/test_bias.py`).

Notation: all screen quantities are in *render-buffer pixels*, i.e. the
supersampled buffer GPS splats into (`up_width = width * ss`). A Gaussian has
screen mean μ, covariance Σ (after GPS's `+0.3·ss²·I` dilation), peak opacity
α and opacity profile α(q) = α·G(q), G(q) = exp(-½ (q-μ)ᵀ Σ⁻¹ (q-μ)).

## 1. What GPS needs from a Gaussian

GPS (Rijsdijk et al. 2026, Sec. 3.3–3.4) splats i.i.d. opaque points. With a
Poisson number of points of mean λ and sampling density p(q), a pixel stays
empty with probability exp(-λ A p(q)). Requiring this to equal 1 − α(q) gives

    λ A p(q) = −ln(1 − α(q)),     λ = (1/A) ∫ −ln(1 − α(q)) dq = 2π √|Σ| Li₂(α) / A,

with the inverse-CDF sampler r = sqrt(−2 ln(Li₂⁻¹((1−u)Li₂(α))/α)) in Mahalanobis
units (`Random::correctedBoxMuller`). Crucially, **nothing in this argument needs α(q)
to be a Gaussian** — only that GPS can evaluate it and sample from −ln(1 − α(q)).

Our NumPy re-implementation (`prototype/gps_proto.py`) reproduces this: a black
α = 1 Gaussian on white converges to 1 − α(q) with max error 0.0005 (closed form)
and 0.0032 (2·10⁵ spp Monte Carlo, noise σ ≈ 0.0011) — `results/proto/`.

## 2. Image formation

Thin lens with aperture radius A (world units) focused at view depth z_f. One lens
sample a = (a_x, a_y), |a| ≤ A, is a pinhole camera whose centre is moved by a in
its own image plane and whose principal point is shifted by f·a/z_f so that the
plane z = z_f projects unchanged. A point at depth z then moves on screen by

    Δ(a) = f · a · (1/z_f − 1/z)            (f = focal length in pixels)

so averaging over the disc blurs it with a **uniform disc of radius**

    c(z) = f · A · |1/z − 1/z_f|.

The planning document writes K·|1/z − 1/z_f|·z_f; that is the same with K = f·A/z_f.
We expose A and z_f because they are physical, and the reference renderer
(`reference/cameras.py::lens_camera`) integrates exactly this camera family.
`tests/test_reference_cpu.py` confirms on the reference that a defocused Gaussian's
second moment grows by exactly c²/4 with this c (6.546 vs 6.511 predicted px²).

Shutter: the image is the time average over t ∈ [0, 1] (0 = shutter open,
1 = shutter close = the rendered state). A point that moves on screen from p₀ to
p₁ is blurred by the segment [p₀, p₁].

Both effects are averages of pinhole images, so **the reference is exact and
computable** with any pinhole 3DGS rasteriser (we use gsplat).

## 3. Moment-matched blurred footprint (our method)

Under defocus a Gaussian's opacity profile becomes α·(G ⊛ U_disc(c)); under motion
α·(G ⊛ U_segment). Neither is Gaussian. We replace it by the Gaussian with the same
mean, covariance and integral:

    Σ_b = Σ + (c²/4)·I + (1/12)·d dᵀ          (disc: c²/4 I; segment of vector d: d dᵀ/12)
    μ_b = μ − d/2                              (d = p_close − p_open; μ is the shutter-close position)
    α_b = α · sqrt(det Σ / det Σ_b)            (∫ α_b G_b = ∫ α G: opacity mass conservation)

and hand (μ_b, Σ_b, α_b) to GPS's unchanged point count, Poisson correction and sampler.
Depth of field and motion blur compose by adding the covariance increments.

**Implementation detail that the plan missed.** GPS computes the screen footprint
in `loadAndTransformGaussian`, which runs in the preprocessing kernel *and again in
every point thread* of the splat kernel, and `splatGaussianPoint` reads the opacity
from the scene. Changing only the preprocessing kernel would make the point count
use (Σ_b, α_b) but the sampler use (Σ, α). The patch therefore modifies
`loadAndTransformGaussian` (both kernels call it, so they stay consistent) and passes
α_b/α and the cutoff (Sec. 5) into `splatGaussianPoint`. Splatting, work
distribution, culling and temporal accumulation are untouched.

## 4. Why per-point lens offsets are biased (Jensen)

Classic stochastic rasterisation (McGuire 2010, Laine 2011) gives every sample its
own lens position. Transplanted to GPS: sample a point from the pinhole Gaussian,
then move it by its own Δ(a). The moved points still form a Poisson process, with
intensity E_a[λ p(q − Δ(a))], so

    P(pixel empty) = exp( E_a[ ln(1 − α(q − Δ(a))) ] )  ≤  E_a[ 1 − α(q − Δ(a)) ]

(Jensen, exp convex). The right side is the correct thin-lens value (each lens
position is a pinhole image; average the coverage), so per-point offsets make
defocused content **systematically too opaque**, independently of spp. The gap is
large where α is close to 1 (−ln(1−α) is strongly nonlinear) and vanishes for
small α (then −ln(1−α) ≈ α is linear).

Measured (`results/bias/bias_table.md`, opacity mass relative to the Gaussian's
α·2π√|Σ|): per-point offsets give 1.01–1.14 at α ≤ 0.5 but **1.14–1.63 at
α ≥ 0.9** (1.59 at α = 1, c = 8); ours gives 0.980–0.997 everywhere; "blow up Σ but keep α" gives
1.4–211 (it multiplies the opacity mass by det Σ_b/det Σ).

**Honest caveat.** Per-point offsets convolve with the *true* disc, while
moment matching replaces the disc by a Gaussian. In 7 of 21 configurations (mostly
α ≤ 0.5, where Jensen's gap is small) per-point offsets have the lower whole-image
RMSE. So the claim to make is: *moment matching is unbiased in opacity mass but has
a shape error; per-point offsets have the right shape but a mass (opacity) bias that
grows with α*. The **exact-disc** variant below has neither and is the best method
in all 21 configurations (RMSE ≤ 0.0010, versus 0.0001–0.0093 for ours and up to
0.029 for per-point offsets).

## 5. The 1/255 cutoff must scale with the blur (new finding)

GPS rejects a point when α(q) < 1/255 at its pixel (like 3DGS skips such
fragments). Under blur α_b = α·√(det Σ/det Σ_b) can be tiny — in 2D the ratio is
roughly σ²/(σ² + c²/4) — and with a fixed cutoff most of the blurred Gaussian is
discarded: for σ² = 1.21 (the smallest footprint at 2×2 SS) and c = 16, α_b ≤ 0.018,
a fixed cutoff keeps only 58 % of the opacity mass at α = 0.5; at c = 32 and
α = 0.2 it keeps **0 %** (the Gaussian vanishes). Blurry foreground made of small
Gaussians would turn transparent.

The reference applies the cutoff per lens sample to the *unblurred* Gaussian, which
removes a fraction 1/(255 α) of the mass (for a 2D Gaussian, the mass above level τ
is a fraction 1 − τ/α). Using

    τ_b = (1/255) · α_b / α

removes the same fraction from the blurred Gaussian. It equals 1/255 without blur,
so pinhole rendering is bit-identical to GPS. Measured mass with the scaled cutoff:
0.980 at α = 0.2, c = 32 (the expected 1 − 1/(255·0.2) = 0.980).

## 6. Blur does not increase the point count (correction to the plan)

The plan expected the number of points to grow with c² and proposed the CoC clamp
c_max mainly against point explosion. With mass conservation,

    λ_b = 2π √|Σ_b| Li₂(α_b) = 2π √|Σ| α · Li₂(α_b)/α_b,

and since Li₂(x)/x is increasing, **λ_b ≤ λ**: blur removes the Li₂ "saturation"
overhead of opaque Gaussians (up to π²/6 − 1 = 64.5 %) and never adds points
(`results/bias/point_count_ratio.png`: λ_b/λ between 0.61 and 1). The costs that do
grow are elsewhere: larger tile rectangles (more rejected samples near the
3σ bounds), less effective occlusion culling (blurred foreground no longer occludes),
and scattered memory writes. c_max is still useful to bound the Gaussian
approximation error and the tile rectangles, but it is not needed against point
explosion. The CUDA frame-time measurements (T4, scaling) will show which of these
dominates.

## 7. Exact disc (planning doc Sec. 5.4)

Because GPS only needs α_b(q) and samples from −ln(1−α_b(q)), we can use the true
convolution α_b(q) = α·(G ⊛ U_disc(c))(q) and sample it by rejection from the
moment-matched proposal (accept with probability ∝ true/proposal density;
λ_b = (1/A)∫ −ln(1 − α_b) from a table in (α, c/σ)). The CPU experiment computes
this variant in closed form and it is the best method everywhere (Sec. 4), which
makes it the strongest candidate for the "first exact stochastic-rasterisation
DoF for Gaussian splats" claim. Not implemented in CUDA yet (W4 in the plan).

## 8. Colour space (correction to the plan)

The plan says to average the reference in linear light and convert to sRGB.
GPS — like 3DGS — blends in the 3DGS colour space (the SH output, trained against
sRGB images) and its stochastic transparency converges to the average of 3DGS
renders *in that space*. To measure the error of our *method*, the reference must
average in the same space (`render_reference.py` default; metrics in the same space).
A linear-light average is the more physical camera model; it is available as
`--linear-average` and the difference between the two is itself a (small) result,
but it is not what GPS computes.

## 9. Interaction with GPS's culling

* **Occlusion culling** tests Gaussians against a max-reduced depth pyramid built
  from the per-pixel *nearest* point depth. Blurred foreground is semi-transparent,
  yet a pixel's nearest depth is the foreground as soon as one of its 2×2 sub-samples
  received a foreground point, so small background Gaussians behind blur can be culled
  (bias: too little background behind bokeh). Quality experiments therefore run with
  occlusion culling off and an `occl` ablation measures the effect.
* **Hierarchical (BVH) culling** uses node bounds of the static scene and the
  shutter-close frustum. The patch bypasses it under object *and* camera motion blur;
  for DoF only Gaussians just outside the frustum whose blur would reach inside are
  lost (a border of width ≤ c_max). The per-Gaussian near-plane / NDC-depth rejection
  also uses the shutter-close camera, so a Gaussian that is behind the near plane at
  shutter close contributes no streak, and one whose shutter-open position is behind
  the camera gets no motion blur.

## 10. Known approximations (discussion section)

1. Moment matching (Sec. 3/4): soft instead of hard bokeh; fixed by Sec. 7.
2. Mean depth: GPS gives every point of a Gaussian the depth of its mean
   (billboard behaviour, GPS paper Sec. 4.3), so the CoC is constant within a
   Gaussian. Large Gaussians spanning a depth range get one blur radius.
3. Motion is linear in screen space (Σ uses the shutter-close projection), while the
   reference interpolates poses (lerp/slerp); differences are second order in the
   rotation per exposure.
4. CoC and motion clamps (c_max, motion_max) truncate extreme blur; measured by the
   `cocmax*` ablations.
5. GPS's own approximations stay: the QN3 Poisson sampler overestimates the
   probability of ≥ 1 point for λ ≲ 0.5 (P(k ≥ 1) = 0.15 instead of 0.049 at
   λ = 0.05 — `results/proto/gps_proto_validation.json`), K = ss² point grouping makes
   the point count non-Poisson, opacities are quantised to 8 bit, positions are
   quantised (USE_COMPRESSED_GAUSSIANS; `GPS_DOF_NO_COMPRESSION=ON` turns it off).
   These shift GPS's pinhole image away from 3DGS and are measured as the
   "GPS pinhole vs gsplat pinhole" baseline error.
