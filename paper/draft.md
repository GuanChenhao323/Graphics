# Interleaved Lens and Shutter Sampling: Unbiased Depth of Field and Motion Blur for Gaussian Point Splatting

*Draft v0.2 — 2026-10-28. All tables and figures now use the unclamped (patch 0010) reruns. Course final report (graduate computer graphics), written in paper format. Every number in this draft is taken from `docs/experiments_record.md` and the CSV/JSON files under `results/`. Items that still depend on server runs are marked **[PENDING: …]**; items that need a human check are marked **[VERIFY: …]**.*

*Authors: [PENDING: team member names and affiliations]*

---

## Abstract

Physically based camera effects such as thin-lens depth of field and shutter motion blur are essential for photorealistic and cinematic rendering, yet they remain poorly supported by 3D Gaussian Splatting (3DGS). Existing approaches enlarge each Gaussian by its circle of confusion and composite the blurred Gaussians in sorted order. We show that this *blur-then-composite* strategy is systematically biased: for the stacked, nearly opaque Gaussians that make up typical 3DGS surfaces, it computes the product of per-Gaussian expectations instead of the expectation of the product, which makes defocused and moving foreground objects too opaque and hides what lies behind them. The error does not vanish with more samples. We introduce **interleaved lens and shutter sampling**, an unbiased stochastic rasterization scheme built on the sorting-free Gaussian Point Splatting (GPS) renderer. Our method assigns one stratified lens/shutter sample to each sub-pixel class of a small repeating pattern and splats every stochastic GPS point only to the candidate position whose class matches the sample that produced it. Each class is then exactly a pinhole GPS rendering under one shared lens offset, so GPS's Poisson opacity correction and stochastic transparency remain valid and the estimator converges to the thin-lens and shutter integrals. The expected number of splats per point is unchanged, and a warp-cooperative compaction scheme removes the divergence that the per-candidate tests would otherwise cause. On scenes with up to 98 million Gaussians, our method converges to the reference with 36.3–36.5 dB PSNR after 64 frames regardless of the blur size, while for strong blur blur-then-composite baselines plateau at 22.8–26.8 dB and render blurred foreground objects as solid blobs. Its per-frame cost is 1.19–1.34× that of pinhole GPS for typical blur sizes, independent of the number of Gaussians, and at most 1.5× when circles of confusion reach hundreds of pixels, whereas a tile-based per-Gaussian blur baseline grows to 22× at 98 million Gaussians. On the largest scene our method reaches a given image quality faster than an accumulation buffer over a sorted rasterizer. Code and all experiment logs are available at https://github.com/GuanChenhao323/Graphics.

![Fig. 1](../results/paper_figs/fig_teaser.jpg)

**Figure 1.** Interleaved lens and shutter sampling adds physically correct depth of field and motion blur to Gaussian Point Splatting. Same view of *bicycle*: pinhole 3DGS, ours with near and far focus and with camera motion blur (256 accumulated frames each), and the defocused foreground (yellow box) zoomed in for the DOF-GS-style per-Gaussian blur, ours, and the accumulation-buffer reference. Blurring each Gaussian before compositing makes the foreground too opaque; ours converges to the reference.

---

## 1 Introduction

Depth of field and motion blur are among the most recognisable properties of real photographs. A finite lens aperture spreads out-of-focus points into discs, and a finite exposure time smears moving points along their trajectories. Both effects carry perceptual cues about depth and motion, and both are standard in offline production rendering [Cook et al. 1984; Potmesil and Chakravarty 1981] and in real-time game engines. As 3D Gaussian Splatting (3DGS) [Kerbl et al. 2023] becomes a common representation for captured scenes in virtual production, digital twins and interactive viewers, the ability to render these camera effects correctly and efficiently on Gaussian scenes becomes increasingly important.

Rendering a physically correct thin-lens image requires integrating the radiance over the lens aperture, and rendering motion blur requires integrating over the shutter interval. For a 3DGS scene both integrals have an exact discrete reference: average many pinhole renderings taken from points on the lens or at instants within the exposure. This *accumulation buffer* [Haeberli and Akeley 1990] is unbiased but costs one full rendering per sample. Recent work on 3DGS therefore takes a cheaper route [Wang et al. 2025 (DOF-GS); DoF-Gaussian 2025; Cinematic Gaussians 2024]: each Gaussian's screen-space footprint is convolved with its circle of confusion (or its motion segment), and the enlarged Gaussians are then sorted and alpha-blended as usual. This is attractive because it needs only one rendering pass.

We observe that this *blur-then-composite* strategy is biased in a way that matters for real 3DGS scenes. A thin lens shifts **all** Gaussians at a given depth by the **same** amount for a given lens sample, so the visibility of stacked Gaussians is strongly correlated across the aperture. Blurring each Gaussian independently replaces the expectation of the product of transmittances by the product of the per-Gaussian expectations. Because optimised 3DGS surfaces consist of many overlapping, nearly opaque Gaussians, this systematically makes defocused foreground objects too opaque: in our experiments a defocused white object on a bench is rendered as a solid white blob, while in the reference it is a translucent haze through which the background is visible (Fig. 3). The error is a bias, not noise, and it does not decrease with more samples. The same holds for motion blur, where the error is even larger.

The accumulation buffer avoids this bias but its cost grows linearly with the number of samples. A second difficulty is scale: in tile-based rasterizers a blurred Gaussian covers more tiles, so per-tile Gaussian lists grow quadratically with the blur radius and the cost explodes on large scenes. Gaussian Point Splatting (GPS) [Rijsdijk et al. 2026] offers a different starting point. It renders 3DGS scenes stochastically by sampling pixel-sized opaque points from each Gaussian and splatting them with 64-bit atomics, without sorting and with perfect load balancing, and it scales to hundreds of millions of Gaussians. GPS is already a Monte Carlo renderer that converges over frames, which makes it a natural host for stochastic camera effects. However, the obvious transfer of classic 5D stochastic rasterization [Cook et al. 1984; Akenine-Möller et al. 2007; McGuire et al. 2010] does not work: in a point splatter the target pixel of a point depends on its lens sample, while in interleaved stochastic rasterization the lens sample is chosen by the target pixel. Giving each point an independent lens offset is also biased, for the same Jensen-type reason as per-Gaussian blur.

To address these challenges, we propose **interleaved lens and shutter sampling** for GPS. We partition the (super-sampled) render buffer into $R^2$ sub-pixel classes by $(x \bmod R, y \bmod R)$ and draw one stratified lens and shutter sample per class and frame, in the spirit of interleaved sampling [Keller and Heidrich 2001]. For every point that GPS samples from a Gaussian, we compute its $R^2$ candidate screen positions, one per class sample, and splat the point only to those candidates that fall on a pixel of the matching class. This resolves the circular dependency between target pixel and lens sample exactly. Restricted to one class, the splatted points form exactly the point process of a pinhole GPS rendering with the camera shifted by that class's lens offset; GPS's Poisson opacity correction and stochastic transparency therefore remain exact, and averaging over classes and frames converges to the thin-lens and shutter integrals. Since each point is accepted by one candidate in expectation, the number of splats does not change. We further add cross-frame low-discrepancy stratification at zero cost, and a GPU implementation that splits kernels by mode and compacts accepted candidates across the warp, which keeps the per-frame overhead at 1.19–1.34× of pinhole GPS for realistic blur on scenes from 2.5 to 98 million Gaussians.

**Contributions.** Our main contributions are:

- We identify and analyse a systematic bias of blur-then-composite depth of field and motion blur for Gaussian scenes, show that it arises from correlated visibility of stacked Gaussians, and quantify it against exact references: blurred foreground regions lose up to 25 dB and are rendered too opaque by up to +0.25 in luminance.
- We propose interleaved lens and shutter sampling, a stochastic rasterization scheme for point-splatting renderers that is unbiased with respect to the thin-lens and shutter integrals, keeps the expected number of splats unchanged, and reduces to the shared-sample estimator for $R=1$.
- We provide an efficient GPU implementation on top of Gaussian Point Splatting, including per-mode kernels, a class-test-first loop and warp-cooperative compaction, and an evaluation against 3DGS, GPS, the accumulation buffer, a DOF-GS-style per-Gaussian blur and post-process depth of field on scenes with up to 98 million Gaussians.

---

## 2 Related Work

**Gaussian Splatting and Its Rasterizers.** 3D Gaussian Splatting [Kerbl et al. 2023] represents a scene by anisotropic 3D Gaussians and renders them with a tile-based software rasterizer that sorts Gaussians by depth and alpha-blends them front to back. Many works accelerate or improve this pipeline, for example with tighter tile bounds and load balancing [Feng et al. 2025 (FlashGS); Hanson et al. 2025 (Speedy-Splat)], hierarchical level of detail for large scenes [Kerbl et al. 2024], per-pixel resorting to remove popping [Radl et al. 2024 (StopThePop)], or hybrid and order-independent transparency [Hahlbohm et al. 2025; Hou et al. 2025]. Stochastic formulations remove sorting altogether: StochasticSplats [Kheradmand et al. 2025] estimates the volume rendering equation with stochastic transparency [Enderton et al. 2010], and Gaussian Point Splatting (GPS) [Rijsdijk et al. 2026] samples pixel-sized opaque points from each Gaussian, derives the point count and density that keep each Gaussian's opacity exact under collisions, and splats the points with 64-bit atomics [Schütz et al. 2021]. GPS renders hundreds of millions of Gaussians interactively and converges over frames; follow-up work denoises its stochastic output [SteadySplats 2026; Ultra-fast Stochastic GS Denoising 2026]. All of these renderers use a pinhole camera. We build on GPS and extend it to thin-lens and shutter integration while keeping its estimator unbiased; denoisers are orthogonal and can be applied to our frames unchanged.

**Camera Effects for Gaussian Scenes.** Several recent methods add depth of field to 3DGS by convolving each Gaussian's 2D footprint with its circle of confusion and blending the enlarged Gaussians in sorted order, mostly with the goal of reconstructing all-in-focus scenes from defocused photographs and refocusing them afterwards [Wang et al. 2025 (DOF-GS); DoF-Gaussian 2025; Cinematic Gaussians 2024] **[VERIFY: author lists of DoF-Gaussian (arXiv 2503.00746) and Cinematic Gaussians (arXiv 2406.07329)]**. These per-Gaussian approximations are fast but, as we show, biased for stacked Gaussians, and in tile-based rasterizers their cost grows with the blurred footprint. Ray-tracing-based Gaussian renderers [Moenne-Loccoz et al. 2024 (3DGRT); Wu et al. 2025 (3DGUT); 4D-GRT 2025] can integrate over lens and shutter samples exactly but require ray-tracing hardware or run offline. Our method is a rasterization approach that is exact in expectation, runs on top of an existing stochastic splatter, and keeps a constant per-frame overhead as the scene grows.

**Stochastic Rasterization and Interleaved Sampling.** Distribution ray tracing [Cook et al. 1984] integrates depth of field and motion blur by Monte Carlo sampling of the lens and shutter. Stochastic rasterization transfers this idea to the rasterization pipeline by giving each visibility sample its own lens position and time and testing which primitives cover it [Akenine-Möller et al. 2007; McGuire et al. 2010; Laine et al. 2011]; the accumulation buffer [Haeberli and Akeley 1990] is the simplest unbiased alternative. Interleaved sampling [Keller and Heidrich 2001] distributes a small set of sample patterns over a repeating tile of pixels so that neighbouring pixels see different samples, trading per-pixel cost for structured noise that a reconstruction filter removes. Our class pattern is interleaved sampling in exactly this sense. What is new is the setting: in a point splatter a point is generated first and its target pixel is determined by its lens sample, so the classical "pixel chooses sample" order cannot be applied directly. We resolve this by enumerating all class candidates per point and accepting only consistent ones, which keeps the estimator exact for every class. Screen-space post-process depth of field, widely used in games [Potmesil and Chakravarty 1981; Jimenez 2014] **[VERIFY: choose the game-DoF reference]**, blurs a pinhole image with a depth-dependent kernel; it is cheap but cannot recover occluded content and is biased at depth discontinuities.

---

## 3 Preliminaries

**3D Gaussian Splatting.** A 3DGS scene is a set of Gaussians $\{G_i\}$, each with a mean $\boldsymbol\mu_i\in\mathbb R^3$, covariance $\boldsymbol\Sigma_i = \mathbf R_i \mathbf S_i \mathbf S_i^\top \mathbf R_i^\top$, opacity $o_i$ and view-dependent colour $\mathbf c_i$ from spherical harmonics. For a camera, each Gaussian is projected to a 2D Gaussian with mean $\mathbf m_i$ and covariance $\boldsymbol\Sigma'_i$ via the local affine approximation of the projection [Zwicker et al. 2001], with screen-space opacity

$$
\alpha_i(\mathbf q) = o_i \exp\!\Big(-\tfrac12 (\mathbf q - \mathbf m_i)^\top \boldsymbol\Sigma_i'^{-1} (\mathbf q - \mathbf m_i)\Big). \tag{1}
$$

The pixel colour is obtained by front-to-back alpha compositing of the depth-sorted Gaussians,

$$
\mathbf C(\mathbf q) = \sum_i \mathbf c_i\,\alpha_i(\mathbf q) \prod_{j<i}\big(1-\alpha_j(\mathbf q)\big). \tag{2}
$$

**Gaussian Point Splatting.** GPS [Rijsdijk et al. 2026] estimates Eq. (2) without sorting. Each Gaussian emits a Poisson-distributed number of pixel-sized opaque points whose positions follow a density $p_i(\mathbf q)$; each point is written into a 64-bit framebuffer word holding depth in the high bits and colour in the low bits with `atomicMin`, so the closest point wins. Because independently sampled points may collide on the same (sub-)pixel, GPS chooses the density and the expected count $\lambda_i$ such that the probability that **no** point of $G_i$ lands on a sub-pixel of area $A$ at $\mathbf q$ equals exactly $1-\alpha_i(\mathbf q)$:

$$
p_i(\mathbf q) = -\frac{\ln\!\big(1-\alpha_i(\mathbf q)\big)}{\lambda_i A},\qquad
\lambda_i = \frac{2\pi\sqrt{|\boldsymbol\Sigma'_i|}\,\mathrm{Li}_2(o_i)}{A}, \tag{3}
$$

where $\mathrm{Li}_2$ is the dilogarithm. Points are sampled by drawing a standard normal-like pair $\mathbf u$ through an inverse CDF and setting $\mathbf q = \mathbf m_i + \mathbf L_i \mathbf u$ with $\mathbf L_i\mathbf L_i^\top=\boldsymbol\Sigma'_i$. Since the points of different Gaussians form independent Poisson processes, the closest-point rule realises stochastic transparency [Enderton et al. 2010] and the expected sub-pixel colour equals Eq. (2) up to GPS's billboard depth (each point takes the depth of its Gaussian's mean). GPS renders at $2\times2$ supersampling, resolves sub-pixels with a box filter, and converges over frames by temporal accumulation. A distribution of the per-Gaussian point counts to threads via prefix sums gives perfect load balancing, so GPS's frame time grows sublinearly with the number of Gaussians.

---

## 4 Method

### 4.1 Problem Statement

Given a 3DGS scene, a camera, a thin lens with aperture radius $A$ focused at depth $z_f$, and an exposure interval during which the camera and/or a subset of Gaussians move, we want to render the physically correct image

$$
\mathbf I(\mathbf q) = \mathbb E_{\mathbf a\sim\mathcal U(\mathcal D_A),\,t\sim\mathcal U[0,1]}\big[\mathbf C_{\mathbf a,t}(\mathbf q)\big], \tag{4}
$$

where $\mathcal D_A$ is the lens disc and $\mathbf C_{\mathbf a,t}$ is the pinhole image (Eq. 2) seen from lens position $\mathbf a$ at time $t$. A lens sample $\mathbf a$ corresponds to a pinhole camera whose centre is shifted by $\mathbf a$ in its image plane and whose principal point is shifted by $f\mathbf a/z_f$, so that the focal plane projects unchanged. A point at depth $z$ then moves on screen by

$$
\boldsymbol\delta(\mathbf a, z) = f\,\mathbf a\Big(\frac1{z_f}-\frac1z\Big), \tag{5}
$$

and averaging over the aperture blurs it by a disc of radius $c(z)=fA\,|1/z-1/z_f|$, the circle of confusion. Motion blur is analogous with screen-space displacement linear in $t$. Eq. (4) is exactly what an accumulation buffer computes, which gives us a reference for evaluation.

### 4.2 Why Blur-then-Composite Is Biased

The common approximation [DOF-GS; our v1 baseline] replaces every projected Gaussian by its expected footprint over the aperture: the 2D Gaussian is convolved with the disc (or motion segment) and moment-matched,

$$
\boldsymbol\Sigma_b = \boldsymbol\Sigma' + \tfrac{c^2}{4}\mathbf I + \tfrac1{12}\mathbf d\mathbf d^\top,\qquad
\alpha_b = \alpha\sqrt{|\boldsymbol\Sigma'|/|\boldsymbol\Sigma_b|}, \tag{6}
$$

which conserves each Gaussian's opacity mass, and the blurred Gaussians are then composited by Eq. (2). Consider the coverage of a sub-pixel, $1-\prod_i(1-\alpha_i)$. The physically correct coverage is the aperture average of this product evaluated with the **same** lens sample for all Gaussians,

$$
\text{physical: } 1-\mathbb E_{\mathbf a}\Big[\prod_i\big(1-\alpha_i(\mathbf q-\boldsymbol\delta_i(\mathbf a))\big)\Big],\qquad
\text{blur-then-composite: } 1-\prod_i\Big(1-\mathbb E_{\mathbf a}\big[\alpha_i(\mathbf q-\boldsymbol\delta_i(\mathbf a))\big]\Big). \tag{7}
$$

The two agree when there is a single Gaussian, which is why per-Gaussian tests (including our own early prototype, T3 in the experiment log) report no bias. They differ as soon as Gaussians overlap. When the transmittance factors $1-\alpha_i(\cdot)$ are similarly ordered functions of $\mathbf a$ — the typical case for the stacked, roughly aligned Gaussians that form a 3DGS surface, which shift together because they lie at similar depth — Chebyshev's sum inequality gives $\mathbb E[\prod_i(1-\alpha_i)]\ge\prod_i\mathbb E[1-\alpha_i]$, so blur-then-composite **over-estimates coverage**. Two coincident opaque layers that each cover a pixel for a fraction $b$ of the aperture make the point: the physical coverage is $b$, blur-then-composite gives $1-(1-b)^2$. In images this appears as blurred foreground objects that are too opaque, hide the background, and keep a sharp-looking core with a halo. The bias is independent of the number of samples. Giving each GPS point an independent lens offset, the direct transfer of per-sample stochastic rasterization, is biased in the same direction because it again averages each Gaussian's footprint before GPS's collision model is applied (a Jensen gap of $\exp$). We quantify both in Sec. 5.3.

![Fig. bias](../results/paper_figs/fig_bias_1d.png)

**Figure 3a. Why blur-then-composite is biased (1D illustration).** (a) A defocused foreground made of four coincident layers with α = 0.6 each; one lens sample shifts all of them together. (b) Opacity across the object for a CoC radius of 14 px: the reference averages composites over the lens, $\mathbb E[1-\prod_k(1-\alpha_k)]$; blur-then-composite composites averaged layers, $1-\prod_k(1-\mathbb E[\alpha_k])$, which is larger wherever the layers are partially covered (shaded), so the blurred edge is too opaque and too wide (0.54 vs. 0.40 at the edge). Applying one lens sample to the whole stack and averaging (ours) reproduces the reference. Script: `eval/tools/paper_diagrams.py`.

The only way to keep the correlation is to apply **one** lens sample to all Gaussians that contribute to a given sample location. Rendering a full GPS frame per lens sample (the shared-sample estimator) does this and is unbiased, but with one sample per frame it shows ghosted copies of the scene at low frame counts (supplementary Fig. S2). We therefore want several lens samples per frame, distributed over the screen, while each pixel still sees a consistent pinhole rendering.

### 4.3 Interleaved Lens and Shutter Sampling

**Sub-pixel classes.** Let the render buffer be GPS's supersampled buffer. For an integer $R\ge1$, each sub-pixel $(x,y)$ belongs to the class

$$
s(x,y) = (x \bmod R) + R\,(y \bmod R)\ \in\ \{0,\dots,R^2-1\}. \tag{8}
$$

Each frame draws one lens sample $\mathbf a_s$ and one shutter time $t_s$ per class (Sec. 4.5). The intent is that class-$s$ sub-pixels show the pinhole rendering for $(\mathbf a_s,t_s)$. For $R=2$ and GPS's default $2\times2$ supersampling, the four sub-pixels of every output pixel belong to the four classes, so every output pixel receives four lens/shutter samples per frame.

**Candidate splatting.** GPS samples a point of Gaussian $G_i$ as $\mathbf q_0=\mathbf m_i+\mathbf L_i\mathbf u$. Under sample $s$ the Gaussian's projected mean moves to $\mathbf m_{i,s}=\mathbf m_i+\boldsymbol\delta_{i,s}$, with $\boldsymbol\delta_{i,s}=\boldsymbol\delta(\mathbf a_s,z_i)$ from Eq. (5) for depth of field and the interpolated screen position at $t_s$ for motion blur. We therefore evaluate, for every class,

$$
\mathbf q_s = \big\lfloor \mathbf q_0 + \boldsymbol\delta_{i,s}\big\rfloor,\qquad\text{and splat the point to } \mathbf q_s \text{ iff } s(\mathbf q_s)=s. \tag{9}
$$

An accepted candidate is splatted exactly as GPS would splat a point of the pinhole Gaussian with mean $\mathbf m_{i,s}$: the same tile-aligned bounds, the same Mahalanobis weight and $1/255$ rejection, the depth of the Gaussian at time $t_s$, and the same 64-bit `atomicMin`. The Gaussian's covariance, opacity, Poisson count $\lambda_i$ and sampling stream are GPS's pinhole values; we neither blur footprints nor rescale opacities. A point may be accepted by zero, one or several classes.

![Fig. method](../results/paper_figs/fig_method_overview.png)

**Figure 3b. Interleaved lens and shutter sampling (R = 2).** (a) Each frame draws $R^2=4$ stratified lens samples (or shutter times). (b) Sub-pixels are assigned to classes by $(x \bmod 2, y \bmod 2)$; class $s$ shows the pinhole image of the camera shifted by $\mathbf a_s$. (c) A point sample of a Gaussian is tried in every class at $\mathbf q_s=\mathbf m_{i,s}+\mathbf L_i\mathbf u$ and splatted only where the candidate falls on a sub-pixel of its own class (✓); about one candidate is kept per point. (d) Over frames the sample set is shifted by a low-discrepancy sequence, and GPS's temporal accumulation averages the frames.

**Unbiasedness.** Fix a frame and its samples $\{(\mathbf a_s,t_s)\}$. For Gaussian $G_i$, GPS's points $\{\mathbf q_0\}$ form a Poisson process with intensity $\lambda_i p_i(\cdot)$. For class $s$, the map $\mathbf q_0\mapsto\mathbf q_0+\boldsymbol\delta_{i,s}$ is a translation, so the translated points form a Poisson process with intensity $\lambda_i p_i(\cdot-\boldsymbol\delta_{i,s})$ — exactly the process GPS would generate for the pinhole Gaussian with mean $\mathbf m_{i,s}$. Keeping only the points that land on class-$s$ sub-pixels is a deterministic restriction of this process to a set of sub-pixels, which leaves its law on those sub-pixels unchanged. Points of different Gaussians remain independent. Hence, on class-$s$ sub-pixels, the probability that no point of $G_i$ lands is $1-\alpha_i(\mathbf q-\boldsymbol\delta_{i,s})$ for every $i$ jointly, and the `atomicMin` compositing yields in expectation the pinhole GPS image for $(\mathbf a_s,t_s)$ — the same lens sample for **all** Gaussians, which is exactly what Eq. (7, left) requires. Different classes reuse the same points and are therefore dependent, but expectation is linear: averaging over classes (the resolve filter), over frames, and over the distribution of $(\mathbf a_s,t_s)$ converges to Eq. (4). For $R=1$ every candidate is accepted and the method reduces to the shared-sample estimator.

**Cost.** The candidates $\mathbf q_s$ of one point land on effectively random classes once the Gaussian's footprint spans a few sub-pixels, so each candidate is accepted with probability $\approx 1/R^2$ and the expected number of accepted candidates per point is $\approx 1$ (measured: 1.0007). The number of `atomicMin` operations — GPS's dominant cost — is therefore unchanged. The extra work is the class test: two additions, a floor and a modulo per class. In focus ($\boldsymbol\delta_{i,s}\approx0$) all candidates coincide and exactly one is accepted, so the method degrades gracefully to pinhole GPS.

### 4.4 Remaining Approximations

Our kernel moves each Gaussian's projected mean by $\boldsymbol\delta_{i,s}$ but keeps the projected covariance and the spherical-harmonics colour of the centre camera, whereas a true lens shift changes both by $O(|\mathbf a|/z)$. Like GPS, each point carries the depth of its Gaussian's mean, so the circle of confusion is constant within a Gaussian. Both approximations are shared with the shared-sample estimator up to the covariance/colour term, and our parity test against a full camera shift shows no measurable effect at 64 frames (−0.07 dB for depth of field, −0.01 dB for motion blur, Sec. 5.5). Finally, quality at interactive frame rates relies on GPS's temporal accumulation: our contribution is that accumulation converges to the correct thin-lens image, not that a single frame is noise-free.

### 4.5 Sample Generation and Cross-Frame Stratification

Within a frame the $R^2$ lens samples are stratified: the unit square is split into an $R\times R$ grid, each cell receives a jittered sample, the grid is shifted toroidally by a Cranley–Patterson rotation [Cranley and Patterson 1976] and mapped to the disc with the concentric map [Shirley and Chiu 1997]. Shutter times are stratified into $R^2$ intervals and randomly permuted against the lens samples to avoid correlating aperture position and time. Across frames we index the Cranley–Patterson shift by the frame number with the $R_2$ low-discrepancy sequence [Roberts 2018] and advance the shutter phase by the golden ratio. An important detail is that the within-cell jitter must stay fixed for a run: if it is re-drawn each frame, the lens samples of different frames are independent regardless of the shift and cross-frame stratification has no effect. Per-run random jitter keeps the estimator unbiased over runs. A deterministic integer PRNG (SplitMix64) drives all draws so that the C++ kernel and a Python reference produce bit-identical samples.

### 4.6 GPU Implementation

We implement the method as patches to the public GPS code base; GPS's preprocessing, Poisson point counts, work distribution, culling and temporal accumulation are unchanged. Three implementation choices matter for performance.

**Per-mode kernels.** A first version that branched between pinhole, moment-matching and interleaved paths inside one splat kernel raised its register count from 51 to 152 and slowed even pinhole rendering by 65–70% through lost occupancy. We instead instantiate separate kernels per mode, $R\in\{1,2,4\}$ and with/without motion, and dispatch on the host; the pinhole kernel is byte-identical to GPS's and runs at 1.000× its original speed. The per-frame class table lives in `__constant__` memory.

**Class test first.** Each point computes $\mathbf q_0$ once, evaluates Eq. (9) for all classes using only additions and a floor, and runs the expensive splat body (bounds, Gaussian weight, depth, atomic) only for accepted candidates.

**Warp-cooperative compaction.** Because the number of accepted candidates per point varies between 0 and $R^2$, lanes of a warp diverge and the warp waits for its busiest lane; this made $R=2$ cost 1.5–2.0× pinhole GPS. We therefore gather the accepted (lane, draw, class) triples of a whole warp into a dense queue using `__ballot_sync`, a warp-level prefix sum and `__shfl_sync`, and let all 32 lanes execute the splat body on consecutive queue entries; per-Gaussian constants are staged in shared memory. The set of splats is identical to the per-lane loop, only the execution order changes, so the estimator is unaffected. This brings $R=2$ to 1.19–1.34× pinhole GPS (Sec. 5.4). To make the compacted and the per-lane schedule bit-identical we evaluate all arithmetic of the splat path with explicitly rounded intrinsics (`__fmaf_rn` etc.) so that the compiler cannot contract multiply-adds differently in the two paths; with this, compaction on and off produce byte-identical images in all 36 test renderings at no measurable cost (0.996–1.007× frame time).

---

## 5 Experiments

### 5.1 Experimental Setup

**Scenes.** We use the pretrained 3DGS models of Mip-NeRF 360 *bicycle* (6.13 M Gaussians) and Tanks and Temples *truck* (2.54 M) released with 3DGS, without retraining. For scalability we tile *bicycle* 1/4/9/16 times (keeping zeroth-order SH) to obtain scenes with 6.1, 24.5, 55.2 and 98.1 million Gaussians. Quality is evaluated on three *bicycle* cameras (c000, c050, c100); speed on 8 cameras per scene. **[PENDING: one self-captured tabletop scene with a strong near/far depth range.]** The large scenes used by GPS (Opole, St. Sebastian, Jastrzębia Góra) are not public.

**Effects.** For depth of field we focus at the opacity-weighted median depth $z_f$ of the visible Gaussians and set the aperture so that the circle-of-confusion radius at depth $3z_f$ is $N$ output pixels (dof4/8/16; dof16 corresponds to a 12 px radius at $2z_f$), with a 64 px clamp. For camera motion blur the camera translates along its $x$ axis during the exposure so that points at the focal (median) depth move by $N$ pixels (mbcam16/48). For object motion blur a box of Gaussians around the image centre moves 32 px (mbobj32).

**Reference.** References are accumulation-buffer renderings with gsplat [Ye et al. 2025]: 256 scrambled Sobol lens samples for depth of field and 128 stratified shutter samples for motion blur, composited over the background in the 3DGS colour space. The reference has converged: 64 vs. 256 samples agree to 43.3–59.0 dB.

**Metrics.** We report PSNR, SSIM, LPIPS (VGG) and FLIP [Andersson et al. 2020] on full frames, and the signed mean luminance error (positive = too bright/opaque), RMSE and PSNR in three hand-placed crops containing defocused or moving foreground: the bench backrest and a white object on the bench (c050) and the bicycle frame (c000). Because our method is stochastic, GPS-based rows report the image accumulated over $N$ frames of one sample per pixel each; deterministic baselines are a single image. All renderings are at 1920×1276 with 2×2 supersampling.

**Timing.** All methods run on one NVIDIA A100-SXM4-80GB with the scene resident on the GPU, 8 warm-up frames and 32 timed frames per camera; we report the median over frames and then over cameras. A "frame" means one 1-spp stochastic frame for GPS-based methods, $N$ full renderings for the accumulation buffer, and one full rendering for 3DGS and the DOF-GS-style baseline. Occlusion culling is disabled for all GPS runs (it was slower on the A100). **[PENDING: consumer-GPU timing (RTX 40 series), if available.]**

**Baselines.** (1) *3DGS pinhole* and (2) *GPS pinhole* render without effects and serve as quality lower bounds and speed references. (3) *3DGS accumulation buffer* with $N=16/64$ samples is the reference estimator itself. (4) *3DGS + DOF-GS-style CoC* convolves each Gaussian with its circle of confusion (and motion segment) as in Eq. (6) and renders with gsplat's sorted rasterizer, following DOF-GS [Wang et al. 2025]. (5) *GPS + post-process DoF* applies a layered depth-dependent gather blur to the converged GPS pinhole image. (6) *GPS + moment matching* applies Eq. (6) inside GPS (our earlier design, used as an ablation of blur-then-composite on the same renderer). Ours uses $R=2$ with cross-frame stratification unless stated otherwise.

### 5.2 Main Results

**Table 1.** Quality at 64 frames (mean over 3 cameras) and per-frame time on the largest scene. PSNR/SSIM/LPIPS/FLIP on full frames; crop bias is the signed luminance error in the bike-frame / backrest / white-object crops (dof16). Best in **bold**; the accumulation buffer is the reference estimator and is listed for completeness.

| Method | dof16 PSNR↑ / SSIM↑ / LPIPS↓ / FLIP↓ | mbcam48 PSNR↑ / SSIM↑ / LPIPS↓ / FLIP↓ | dof16 crop bias (→0) | ms/frame @98.1M (dof16 / mbcam48) |
|---|---|---|---|---|
| 3DGS pinhole (no effect) | 21.57 / 0.520 / 0.536 / 0.205 | 18.26 / 0.408 / 0.558 / 0.288 | +0.000 / +0.001 / −0.016 | 30.2 |
| GPS pinhole (no effect) | 21.70 / 0.505 / 0.567 / 0.208 | 18.32 / 0.395 / 0.587 / 0.289 | −0.003 / −0.004 / −0.023 | 12.4 |
| 3DGS accumulation buffer, N=64 | 45.30 / 0.981 / 0.166 / 0.020 (vs. N=256) | 54.61 / 0.998 / 0.032 / 0.005 | ≈ 0 | 2052 / 1912 |
| 3DGS + DOF-GS-style CoC | 26.41 / 0.933 / 0.220 / 0.136 | 23.02 / 0.854 / 0.233 / 0.166 | +0.026 / −0.000 / +0.118 | 275 / 300 |
| GPS + post-process DoF | 32.39 / **0.940** / **0.218** / 0.087 | n/a | +0.010 / +0.001 / +0.021 | — |
| GPS + moment matching (blur-then-composite) | 26.84 / 0.831 / 0.478 / 0.119 | 22.76 / 0.770 / 0.456 / 0.157 | +0.045 / +0.008 / +0.252 | 27.2 / 13.4 |
| **Ours (GPS + interleaved, R=2)** | **36.29** / 0.893 / 0.425 / **0.051** | **36.45 / 0.904** / 0.369 / **0.050** | **−0.003 / −0.005 / −0.008** | 18.7 / 17.2 |

Our method achieves the highest PSNR and the lowest FLIP for both effects, and it is the only fast method without crop bias: its residual −0.003 to −0.008 equals the colour-quantisation bias of pinhole GPS itself. The blur-then-composite methods lose 9–14 dB of PSNR and show large positive bias on the white object (+0.118 for DOF-GS-style, +0.252 for moment matching). Post-process DoF reaches 32.4 dB and the best SSIM/LPIPS at 64 frames because it is deterministic and noise-free, but it is biased at depth discontinuities (Fig. 2, right column) and cannot handle motion blur.

![Fig. 2](../results/paper_figs/fullframe_c050_dof16.jpg)

**Figure 2. Depth of field, camera c050, dof16.** Top: reference; ours after 64 and 1024 frames; moment matching; DOF-GS-style CoC; post-process DoF. Bottom: signed luminance error (red = too bright/opaque). Blur-then-composite methods render the defocused white object and the bench as opaque blobs; ours shows almost no structured error. All methods use the unclamped circle of confusion, as the reference does; the clamped version of this figure, in which a 64 px clamp produces a visible error on the near plant at the lower left, is in the supplementary material.

![Fig. 2b](../results/paper_figs/fullframe_c000_mbcam48.jpg)

**Figure 2b. Camera motion blur, camera c000, mbcam48.** Same layout without post-process DoF. Moment matching and the DOF-GS-style baseline keep the white bicycle frame solid and widened; in the reference and ours it becomes a translucent streak.

**Bias versus variance.** Table 1 mixes two kinds of error. Deterministic baselines have no noise but a fixed bias; our method is unbiased but noisy at a finite frame count, and SSIM and LPIPS penalise fine grain more than structural errors. Fig. 4 separates the two by extending the GPS rows to 256 and 1024 frames. Our PSNR keeps increasing (dof16: 36.29 → 40.49 → 43.06 dB; mbcam48: 36.45 → 40.65 → 43.13 dB), our SSIM overtakes post-process DoF at 256 frames (0.968 vs. 0.940) and our LPIPS overtakes all baselines at 1024 frames (dof16: 0.183 vs. 0.218/0.220; mbcam48: 0.097 vs. 0.233). Moment matching stays at its bias floor (27.3 / 23.0 dB), its SSIM/LPIPS improving only because its noise decreases. At about 43 dB our error approaches the Monte Carlo noise of the reference itself.

![Fig. 4](../results/e8/quality_vs_frames.png)

**Figure 4. Quality versus number of accumulated frames.** GPS-based methods are curves; deterministic baselines are horizontal lines.

**Time to quality.** Because a GPS frame is a single stochastic sample while a sorted-rasterizer frame is a finished image, per-frame times are not comparable. Fig. 5 therefore plots image quality against the total GPU time spent producing that image: frames × per-frame time for GPS-based methods, $N$ × pinhole time for the accumulation buffer, and one rendering for DOF-GS-style. All methods use the unclamped circle of confusion and motion, as the reference does.

On the 6.1 M scene the accumulation buffer and our method are comparable for the first ≈25 ms (4 frames, 24.8 dB vs. $N=4$, 28.5 dB at 45 ms), after which the accumulation buffer leads in PSNR: to produce a still image of ≈36 dB, $N=16$ takes 181 ms (36.7 dB) and our method 64 frames, 408 ms (36.3 dB). This is inherited from GPS, whose 1-spp frames are fast but need accumulation, while gsplat renders a converged pinhole image in one 11 ms pass. On the 98.1 M scene the curves cross. For depth of field our method is ahead along the whole curve, in PSNR and FLIP: 16 frames reach 30.9 dB in 369 ms vs. 30.6 dB in 546 ms for $N=16$, and 64 frames reach 36.4 dB in 1.48 s vs. 37.0 dB in 2.18 s for $N=64$. For camera motion blur our method leads up to about one second, after which the accumulation buffer catches up. The DOF-GS-style baseline needs 286 ms for a single image of 19–20 dB, and moment matching plateaus at 20–22 dB. In short, our method is the better choice for interactive, progressive viewing and for very large scenes, and the accumulation buffer remains the faster way to produce a single converged still image of a small scene.

![Fig. 5a](../results/paper_figs/time_to_quality_98M.png)

**Figure 5. Time to quality on 98.1 M Gaussians** (bicycle ×16; top: PSNR, bottom: FLIP; left: depth of field, right: camera motion blur). Numbers next to markers are frames (ours, moment matching) or samples $N$ (accumulation buffer). The 6.1 M version is `results/paper_figs/time_to_quality_6M.png`; clamped variants are in the supplementary material.

### 5.3 Analysis of Multi-Layer Bias

Table 2 reports the crops where foreground objects are defocused or moving. These are the regions where stacked Gaussians make blur-then-composite fail.

**Table 2.** Crop PSNR (dB) after 64 frames, signed luminance error in parentheses (positive = too opaque).

| Crop | Moment matching | DOF-GS-style | **Ours, R=2** | Ours, R=4 |
|---|---|---|---|---|
| c050 dof16 white object | 10.06 (+0.243) | 12.67 (+0.114) | **35.20** (−0.008) | 34.94 (−0.009) |
| c050 dof16 backrest | 18.34 (+0.003) | 19.48 (−0.003) | **36.63** (−0.005) | 36.54 (−0.005) |
| c000 dof16 bike frame | 18.92 (+0.044) | 19.54 (+0.025) | **36.46** (−0.003) | 36.33 (−0.003) |
| c050 mbcam48 white object | 17.30 (+0.070) | — | **36.09** (−0.008) | 35.37 (−0.007) |
| c050 mbcam48 backrest | 17.66 (+0.019) | — | **36.67** (−0.005) | 36.08 (−0.005) |
| c000 mbcam48 bike frame | 12.26 (+0.128) | — | **36.25** (−0.004) | 34.85 (−0.004) |

Ours is 17–25 dB better in every crop. The moment-matching bias on the white object is +0.243 at 1 frame and still +0.243 at 64 frames, confirming that it is a bias. Fig. 3 shows the corresponding crops over frames.

![Fig. 3](../results/e3/grids/grid_c050_dof16_white_object.jpg)

**Figure 3. Defocused white object (c050, dof16).** Columns: moment matching, ours R=2, ours R=4, DOF-GS-style, reference; rows: 1, 4, 16, 64 frames. Blur-then-composite methods are wrong from the first frame and stay wrong; ours converges to the translucent reference.

**Controlled prototype.** To isolate the effect from renderer differences, we implemented GPS and all estimators in a CPU prototype and rendered 72 configurations of $N\in\{2,4,8\}$ stacked Gaussians (coincident or offset by $0.5\sigma$), opacity $\{0.5,0.9,1.0\}$, CoC $\{8,16\}$ px and $\sigma\in\{1.1,3.0\}$ px, against a reference computed by analytic compositing over 2048 lens samples (Table 3). Interleaved sampling has an opacity-mass ratio of 0.99–1.01 and an RMSE equal to its Monte Carlo standard error (pooled $\mathrm{RMSE}^2/\mathrm{SE}^2 = 1.01$), i.e. no detectable bias. Moment matching is too opaque in all 72 configurations (mass ratio 1.05–2.65) and per-point lens offsets even more so (1.20–4.48); both have an error floor that does not decrease with frames.

**Table 3.** CPU prototype, 72 stacked-Gaussian configurations.

| Method | RMSE median / max | Opacity mass min / median / max | PSNR at 4 / 16 / 64 frames |
|---|---|---|---|
| Moment matching | 0.0115 / 0.0670 | 1.052 / 1.410 / 2.647 | 32.3 / 36.0 / 38.2 |
| Per-point lens offset | 0.0183 / 0.1118 | 1.200 / 1.845 / 4.479 | 30.3 / 33.4 / 35.2 |
| Shared sample (R=1) | 0.0009 / 0.0012 | 0.997 / 1.000 / 1.007 | 31.6 / 37.6 / 43.7 |
| **Interleaved R=2** | 0.0009 / 0.0011 | 0.994 / 1.000 / 1.013 | **35.4 / 41.5 / 47.5** |
| Interleaved R=4 | 0.0009 / 0.0011 | 0.992 / 1.001 / 1.013 | 35.1 / 41.1 / 47.1 |

### 5.4 Scalability

**Table 4.** Per-frame GPU time (ms), dof16 / mbcam48, on scenes of increasing size, with the opacity-weighted 95th percentile of the circle-of-confusion radius per scene, and VRAM on the largest scene. All methods unclamped. Ratios to GPS pinhole in parentheses for ours and DOF-GS-style.

| Method | truck 2.5 M (CoC p95 25 px) | ×1 6.1 M (20 px) | ×4 24.5 M (205 px) | ×9 55.2 M (358 px) | ×16 98.1 M (407 px) | VRAM ×16 |
|---|---|---|---|---|---|---|
| 3DGS pinhole (gsplat) | 8.9 | 10.5 | 17.7 | 23.9 | 30.2 | 12.3 GB |
| GPS pinhole | 7.6 | 4.46 | 6.56 | 8.99 | 12.4 | 10.1 GB |
| 3DGS accumulation buffer N=16 | 137 / 138 | 162 / 162 | 281 / 281 | 367 / 355 | 502 / 482 | 12.3 GB |
| 3DGS + DOF-GS-style CoC | 16.4 / 17.6 (2.2×) | 26.3 / 28.3 (5.9×) | 74.5 / 90.8 (11.4×) | 153 / 175 (17.0×) | **275 / 300 (22.3× / 24.2×)** | 28.5 GB |
| GPS + moment matching | 7.1 / 6.9 | 4.44 / 4.36 | 9.28 / 6.93 | 15.4 / 9.43 | 27.2 / 13.4 | 10.1 GB |
| **Ours, R=2** | 9.6 / 10.1 (1.28× / 1.34×) | 5.33 / 5.68 (1.19× / 1.27×) | 8.84 / 8.87 (1.35× / 1.35×) | 13.2 / 12.2 (1.46× / 1.36×) | **18.7 / 17.2 (1.51× / 1.39×)** | 10.1 GB |
| Ours, R=4 | 11.1 / 11.5 | 5.91 / 6.20 | 10.6 / 9.92 | 15.9 / 13.4 | 24.3 / 18.7 | 10.1 GB |

The cost of our method does not depend on the number of Gaussians but on the size of the blur. For realistic blur (the two real scenes, CoC p95 of 20–25 px), the overhead over GPS pinhole is 1.19–1.34×; truck has 2.4× fewer Gaussians than bicycle but the same overhead. The tiled scenes have an extreme depth range — the automatic focus lies at $z_f$ = 46–91 while the nearest content is at $z\approx3$ — so circles of confusion reach a 95th percentile of 200–400 px, and the overhead rises to 1.35–1.51× (depth of field) and 1.35–1.39× (motion). Under the same conditions moment matching, whose point count grows with the blurred footprint, reaches 2.2×, and the DOF-GS-style baseline grows from 2.2× to 22× because blurred Gaussians overlap many more tiles; at 98 M Gaussians it needs 275–300 ms per frame and 28.5 GB, against 17–19 ms and 10.1 GB for ours. (Part of the baseline's memory overhead comes from storing enlarged 3D covariances in our implementation.) Fig. 6 shows the ratios.

![Fig. 6](../results/paper_figs/fig_scaling_ms.png)

**Figure 6. Per-frame time versus number of Gaussians** (log–log; left: depth of field, right: camera motion blur; unclamped). Labels give each scene's 95th-percentile CoC radius and our overhead over GPS pinhole; the increase on the tiled scenes follows the blur size (Table 4), not the Gaussian count. A GPS frame is one 1-spp stochastic frame, a gsplat frame one finished image. The ratio-only plot for R=2 / R=4 / moment matching is `results/e4/scaling_ratio.png`.

### 5.5 Ablation Studies

**Implementation correctness.** Our kernel with $R=1$ is equivalent to rendering one full GPS frame per lens/shutter sample with the camera physically moved. With matched samplers and several seeds, the two agree within noise after 64 frames: 32.74 ± 0.47 vs. 32.80 ± 0.43 dB for depth of field and 34.78 ± 0.90 vs. 34.79 ± 0.54 dB for camera motion (single-camera runs). This also bounds the effect of the mean-only shift of Sec. 4.4.

**Number of classes $R$.** Table 5 shows that all $R$ converge to about 36 dB at 64 frames independently of blur size, while moment matching degrades with blur. $R=2$ is clearly better than $R=1$ at low frame counts (dof16 at 4 frames: 24.76 vs. 22.45 dB) because it stratifies samples over the screen, and $R=4$ brings no further gain while costing more. We use $R=2$. Visually, $R\ge2$ produces fine structured grain at low frame counts instead of the ghosted copies of the shared-sample estimator (supplementary Fig. S2).

**Table 5.** PSNR (dB) at 64 frames, mean over 3 cameras. "r2-iid" uses independent samples per frame; "r2" uses cross-frame stratification. GPS pinhole at 64 frames: 35.72 dB.

| Effect | R=1 (iid) | R=2 (iid) | **R=2** | R=4 (iid) | Moment matching |
|---|---|---|---|---|---|
| dof4 | 35.43 | 35.99 | **36.20** | 35.75 | 31.64 |
| dof8 | 35.10 | 36.06 | **36.31** | 35.73 | 29.32 |
| dof16 | 34.37 | 35.77 | **36.16** | 35.47 | 26.84 |
| mbcam16 | 35.06 | 36.27 | **36.39** | 36.05 | 26.52 |
| mbcam48 | 33.90 | 36.09 | **36.47** | 35.81 | 22.76 |
| mbobj32 | 35.61 | 35.73 | **35.74** | 35.72 | 33.24 |

**Cross-frame stratification.** Stratifying the per-frame Cranley–Patterson shift and shutter phase across frames improves every setting by a consistent +0.1–0.4 dB at 64 frames at no cost. The gain is modest because at 64 frames the remaining error is dominated by GPS's own splatting noise rather than by lens/shutter sampling error.

**Warp-cooperative compaction.** Table 6 reports the frame-time ratio of $R=2$ to GPS pinhole with and without compaction. Compaction removes most of the warp-divergence overhead for depth of field and camera motion; object motion, where few Gaussians move, is unaffected.

**Table 6.** Frame-time ratio R=2 / GPS pinhole (cameras c000 / c050 / c100, 64 frames).

| Effect | Without compaction | **With compaction** |
|---|---|---|
| dof16 | 1.79 / 2.02 / 1.67 | **1.23 / 1.31 / 1.19** |
| mbcam48 | 1.61 / 1.73 / 1.53 | **1.32 / 1.37 / 1.28** |
| mbobj32 | 1.15 / 1.15 / 1.14 | 1.19 / 1.21 / 1.16 |

---

## 6 Limitations and Discussion

**Convergence time.** Our method inherits GPS's trade-off between per-frame speed and noise. For a single converged still frame, an accumulation buffer over a sorted rasterizer is currently about 2× faster on scenes of 6–98 M Gaussians. The advantage of our approach lies in interactive, progressive viewing — every 5–15 ms frame refines an unbiased estimate — and in its constant overhead on very large scenes where tile-based per-Gaussian blur becomes impractical. Spatio-temporal denoisers developed for stochastic splatting [SteadySplats 2026] apply directly to our frames, because each frame is an ordinary GPS stochastic frame, and would address the noise-sensitive SSIM/LPIPS results at low frame counts.

**Blur-dependent cost.** Our cost is independent of the number of Gaussians but not of the blur size: when circles of confusion reach hundreds of pixels (95th percentile 200–400 px on our tiled scenes) the per-frame overhead grows to 1.35–1.51×, presumably because the per-Gaussian bounding region over all classes grows and writes become less coherent. Clamping the circle of confusion to 64 px restores ≈1.25× but biases the result in the clamped regions (supplementary), so we do not clamp by default and leave it as a user option for interactive viewing.

**Approximations.** We shift only projected means, not covariances or view-dependent colour, and points carry their Gaussian's mean depth; very large apertures or close-up views would expose these approximations. Our motion model is linear in screen space between shutter open and close.

**Evaluation scope.** Our scenes are pretrained Mip-NeRF 360 and Tanks and Temples models and synthetic tilings of *bicycle*; the large real scenes used by GPS are not public. All timings are on an A100; on this GPU occlusion culling did not pay off, unlike the consumer GPU used by GPS. Our DOF-GS-style baseline reimplements the rendering model of DOF-GS rather than running the authors' code, and post-process DoF is a CPU reference implementation, so we do not report its speed.

---

## 7 Conclusion

We showed that the common way of adding depth of field and motion blur to Gaussian scenes — blurring each Gaussian and compositing — is biased for stacked Gaussians, and that this bias produces visibly wrong, too opaque foregrounds that do not improve with more samples. Interleaved lens and shutter sampling resolves the problem inside the sorting-free Gaussian Point Splatting renderer: by enumerating per-class candidate positions for every stochastic point, each sub-pixel class becomes an exact pinhole rendering under its own lens and shutter sample, so the renderer converges to the physically correct image with a per-frame overhead of 1.19–1.34× for realistic blur, independent of the number of Gaussians, and reaches a given quality faster than an accumulation buffer on very large scenes. We hope that this view of camera effects as sampling rather than filtering will carry over to other stochastic Gaussian renderers.

---

## Acknowledgements

Our implementation builds on Gaussian Point Splatting by Rijsdijk, Peters, Weinmann and Marroquim (BSD-3-Clause) and uses gsplat (Apache-2.0) for references and baselines. Scenes are the pretrained models released with 3D Gaussian Splatting (Inria) for Mip-NeRF 360 and Tanks and Temples. **[PENDING: course/compute acknowledgements.]**

---

## References

*(Author-year style; entries marked [VERIFY] need bibliographic details checked before submission.)*

- Akenine-Möller, T., Munkberg, J., Hasselgren, J. 2007. Stochastic Rasterization using Time-Continuous Triangles. *Graphics Hardware*.
- Andersson, P., Nilsson, J., Akenine-Möller, T., Oskarsson, M., Åström, K., Fairchild, M. D. 2020. FLIP: A Difference Evaluator for Alternating Images. *Proc. ACM CGIT* 3(2).
- Cinematic Gaussians: Real-Time HDR Radiance Fields with Depth of Field. 2024. arXiv:2406.07329. **[VERIFY: authors, venue]**
- Cook, R. L., Porter, T., Carpenter, L. 1984. Distributed Ray Tracing. *SIGGRAPH*.
- Cranley, R., Patterson, T. N. L. 1976. Randomization of Number Theoretic Methods for Multiple Integration. *SIAM J. Numer. Anal.* 13(6).
- DoF-Gaussian: Controllable Depth-of-Field for 3D Gaussian Splatting. 2025. arXiv:2503.00746. **[VERIFY: authors, venue]**
- 4D-GRT: Every Camera Effect, Every Time, All at Once — 4D Gaussian Ray Tracing for Physics-based Camera Effect Data Generation. 2025. arXiv:2509.10759. **[VERIFY: title, authors]**
- Enderton, E., Sintorn, E., Shirley, P., Luebke, D. 2010. Stochastic Transparency. *I3D*.
- Feng, G., et al. 2025. FlashGS: Efficient 3D Gaussian Splatting for Large-scale and High-resolution Rendering. *CVPR*.
- Haeberli, P., Akeley, K. 1990. The Accumulation Buffer: Hardware Support for High-Quality Rendering. *SIGGRAPH*.
- Hahlbohm, F., et al. 2025. Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency. *Computer Graphics Forum* 44(2).
- Hanson, A., et al. 2025. Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives. *CVPR*.
- Hou, Q., et al. 2025. Sort-free Gaussian Splatting via Weighted Sum Rendering. *ICLR*.
- Jimenez, J. 2014. Next Generation Post Processing in Call of Duty: Advanced Warfare. *SIGGRAPH Advances in Real-Time Rendering course*. **[VERIFY: or replace with another post-process DoF reference]**
- Keller, A., Heidrich, W. 2001. Interleaved Sampling. *Eurographics Workshop on Rendering*.
- Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. 2023. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. *ACM TOG* 42(4).
- Kerbl, B., Meuleman, A., Kopanas, G., Wimmer, M., Lanvin, A., Drettakis, G. 2024. A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets. *ACM TOG* 43(4).
- Kheradmand, S., Vicini, D., Kopanas, G., Lagun, D., Yi, K. M., Matthews, M., Tagliasacchi, A. 2025. StochasticSplats: Stochastic Rasterization for Sorting-Free 3D Gaussian Splatting. *ICCV*.
- Laine, S., Aila, T., Karras, T., Lehtinen, J. 2011. Clipless Dual-Space Bounds for Faster Stochastic Rasterization. *ACM TOG* 30(4).
- McGuire, M., Enderton, E., Shirley, P., Luebke, D. 2010. Real-Time Stochastic Rasterization on Conventional GPU Architectures. *HPG*.
- Moenne-Loccoz, N., et al. 2024. 3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes. *ACM TOG* 43(6). **[VERIFY]**
- Potmesil, M., Chakravarty, I. 1981. A Lens and Aperture Camera Model for Synthetic Image Generation. *SIGGRAPH*.
- Radl, L., Steiner, M., Parger, M., Weinrauch, A., Kerbl, B., Steinberger, M. 2024. StopThePop: Sorted Gaussian Splatting for View-Consistent Real-time Rendering. *ACM TOG* 43(4).
- Rijsdijk, J., Peters, C., Weinmann, M., Marroquim, R. 2026. Gaussian Point Splatting. *ACM TOG* 45(4) (SIGGRAPH).
- Roberts, M. 2018. The Unreasonable Effectiveness of Quasirandom Sequences. Blog post, extremelearning.com.au.
- Schütz, M., Kerbl, B., Wimmer, M. 2021. Rendering Point Clouds with Compute Shaders and Vertex Order Optimization. *Computer Graphics Forum* 40(4).
- Shirley, P., Chiu, K. 1997. A Low Distortion Map Between Disk and Square. *Journal of Graphics Tools* 2(3).
- SteadySplats. Windisch, F., Köhler, T., Radl, L., Wyman, C., Kopanas, G., Kerbl, B., Steinberger, M. 2026. arXiv:2610.05576. **[VERIFY: full title]**
- Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising. 2026. arXiv:2609.25604. **[VERIFY: authors]**
- Wang, Y., et al. 2025. DOF-GS: Adjustable Depth-of-Field 3D Gaussian Splatting for Post-Capture Refocusing, Defocus Rendering and Blur Removal. *CVPR*. **[VERIFY: author list]**
- Wu, Q., et al. 2025. 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting. *CVPR*. **[VERIFY]**
- Ye, V., Li, R., Kerr, J., Turkulainen, M., Yi, B., Pan, Z., Seiskari, O., Ye, J., Hu, J., Tancik, M., Kanazawa, A. 2025. gsplat: An Open-Source Library for Gaussian Splatting. *JMLR* 26.
- Zwicker, M., Pfister, H., van Baar, J., Gross, M. 2001. EWA Volume Splatting. *IEEE Visualization*.

---

## Supplementary Material (planned)

- **S1** Per-camera tables for E1/E3/E8 (`results/e1/summary.md`, `results/e3/`, `results/e8/main_table.md`).
- **S2** Low-frame-count appearance: shared sample (ghosting) vs. interleaved R=2/R=4 (`results/shared_sample/ghosting_*.jpg`, `results/e2/grid_*.jpg`).
- **S3** CPU prototype convergence and profiles (`results/multilayer/convergence.png`, `profiles_*.png`) and the single-Gaussian study that motivated the cutoff scaling of moment matching (`results/bias/`).
- **S4** GPS base ablations (cutoff, K, occlusion culling, supersampling; `results/mb_ablation/summary.md`).
- **S5** Kernel engineering: register counts, divergence analysis and compaction A/B (`results/perf0008/`, `results/perf0009/`).
- **S6** Effect of clamping the circle of confusion: clamped tables (`results/clamped_0009/`), E9 clamped curves (`results/paper_figs/time_to_quality_*_clamped.png`) and the spot check (`results/paper_figs/spot_check_c050_dof16.png`).
- **S7** Video: interactive refocusing and motion blur on the 98 M-Gaussian scene **[PENDING: E6 demo]**.
- **S8** Gallery of 10 demo views on *bicycle* and *truck* (near / far focus, camera and object motion blur): 3DGS pinhole, GPS pinhole, DOF-GS-style, ours and the reference, with zoomed insets (`results/demo/gallery.jpg`, `results/demo/sheet_*.jpg`, PSNRs in `results/demo/psnr.md`).

---

## Open items before the final report

| Item | Owner | Status |
|---|---|---|
| E9 time-to-quality curves (6.1 M, 98.1 M) | server | done (unclamped; clamped in supplement) |
| FMA fix → byte-identical compaction on/off (patch 0010) | kernel + server | done (36/36 identical) |
| Fig. 2 red spot | server | resolved: figure regenerated unclamped, spot gone |
| Unclamped reruns of E3 / E8 / E4 (Tables 1, 2, 4; Figs. 2–4, 6) | server | done |
| Self-captured tabletop scene | team (E) | pending |
| Demo video (E6) | team (D) + server | pending |
| Consumer-GPU timing (E7) | server, optional | pending |
| Teaser figure (Fig. 1), method overview and bias diagrams | server | done (`results/paper_figs/fig_teaser.jpg`, `fig_method_overview.png`, `fig_bias_1d.png`) |
| Reference verification ([VERIFY] items) | team | pending |
