// Host-side check of gps/src/dof/camera_effects.cuh (compiled with a plain C++
// compiler, no CUDA needed). tests/test_camera_effects_parity.py drives it.
//
//   test_camera_effects [footprint]   (v1 moment matching) one case per stdin line:
//       depth fx fy aperture focus coc_max motion_max mx my  mean_x mean_y  cxx cxy cyy  scale_cutoff dof_on
//     -> mean_x mean_y cov_xx cov_xy cov_yy det alpha_scale alpha_cutoff
//   test_camera_effects samples       stdin "R aperture frame_seed frame_index sampler ox oy u" per line
//       (sampler 0 = "ld", 1 = "random"; ox oy u = run offsets, doubles)
//     -> R*R lines "lens_x lens_y shutter" (GpsDof::make_samples_raw), then a line "end"
//   test_camera_effects offsets       stdin "run_seed" per line -> "ox oy u" (GpsDof::run_offsets, %.17g)
//   test_camera_effects prng          stdin "seed count" per line -> count splitmix64 outputs (decimal)
//   test_camera_effects shifted       stdin "mu_x mu_y depth z_f f_x f_y a_x a_y" -> "m_x m_y" (shifted_mean)
//   test_camera_effects class         stdin "x y R" -> class_of(x, y, R)
//   test_camera_effects selfcheck     host emulation of the interleaved splat loop of
//       gaussian_point_splatting.cu (splatGaussianPointInterleaved<R, MOTION, DOF>, patch 0008
//       ordering: q0 = base + L xy once, class test on floor(q0 + off_s) first, full splat only
//       for accepted classes), using the same GpsDof::class_point / class_of_pow2 helpers and
//       the InterleaveSamples table that make_samples uploads; prints a report and returns
//       non-zero if a property fails:
//         (a) every class's tile bounds lie inside the union bounds used for culling
//         (b) in-focus Gaussians: exactly one candidate is accepted per xy (= pinhole GPS)
//         (c) defocused / moving Gaussians: mean accepted candidates per xy ~= 1 (both samplers)
//         (d) R = 1 with a zero lens and no motion reproduces the pinhole mean bit for bit
//         (e) the table-based class means equal patch 0007's definition
//             shifted_mean(lerp(p_open, p_close, t_s), z_s, z_f, f, (a.x, -a.y), g_max) up to rounding
//         (f) the FADD-based class test equals floor-then-class_of, and every accepted
//             candidate lies in its class
//         (g) the table is f * (a.x, -a.y) / t of make_samples_raw, zero / one past R*R
//         (l) [patch 0010] coc_max_px = motion_max_px = 0 by default, and 0 means no clamp (moment
//             footprint, interleaved g_max / union box, shutter-open state)
//   test_camera_effects compaction    [patch 0009] host emulation of one 32-lane warp of the R >= 2
//       splat kernel, patch 0008's per-lane accept loop vs the warp-compacted schedule (popc +
//       shfl_up scan, rounds of 32, GpsDof::compact_source_lane / nth_set_bit / compact_pack, q0 taken
//       from the source lane, splat constants read back from the GpsDof::CompactStage words):
//         (h) nth_set_bit, popc32, compact_source_lane against brute force
//         (i) the queue holds every (lane, draw, class) hit exactly once
//         (j) both schedules produce the same multiset of splats (lane, draw, class, pixel, pass,
//             depth | colour) for random frames / Gaussians, culled lanes, partial last warps and
//             odd numbers of draws per thread; also prints splat-body rounds per draw
//         (k) [patch 0010] the consumer's class test, recomputed from the shuffled q0 and the staged
//             words, reproduces the source lane's hit for every consumed hit
//       [patch 0010] Both schedules call the kernels' explicitly rounded helpers (GpsDof::sample_factor,
//       sample_point, class_hit, class_splat, splat_conic / splat_extent, motion_segment,
//       depth_quantize), i.e. the same arithmetic as the device code, with std::fma for fma_rn.
//
// Build with -ffp-contract=off (tests/test_camera_effects_parity.py does): the host versions of
// GpsDof::mul_rn / add_rn / sub_rn are plain float operations and must not be fused by the compiler.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include "dof/camera_effects.cuh"

namespace {

int run_footprint() {
	float depth, fx, fy, A, zf, cocmax, mmax, mx, my, ux, uy, cxx, cxy, cyy;
	int scale_cutoff, dof_on;
	while (std::cin >> depth >> fx >> fy >> A >> zf >> cocmax >> mmax >> mx >> my >> ux >> uy >> cxx >> cxy >> cyy >> scale_cutoff >> dof_on) {
		CameraEffectsSettings s;
		s.dof_enabled = dof_on != 0;
		s.aperture_radius = A;
		s.focus_distance = zf;
		s.coc_max_px = cocmax;     // supersampling factor 1 below -> render-buffer px
		s.motion_max_px = mmax;
		s.scale_alpha_cutoff = scale_cutoff != 0;
		CameraEffectsParams p = GpsDof::make_params(s, glm::vec2(fx, fy), 1);
		glm::vec2 mean(ux, uy);
		glm::vec3 cov(cxx, cxy, cyy);
		float det = cxx * cyy - cxy * cxy;
		float scale = 1.0f, cutoff = GPSDOF_ALPHA_CUTOFF;
		GpsDof::blur_footprint(p, depth, glm::vec2(mx, my), mean, cov, det, scale, cutoff);
		std::printf("%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", mean.x, mean.y, cov.x, cov.y, cov.z, det, scale, cutoff);
	}
	return 0;
}

int run_samples() {
	int R, sampler;
	float A;
	unsigned long long seed, frame_index;
	double off[3];
	while (std::cin >> R >> A >> seed >> frame_index >> sampler >> off[0] >> off[1] >> off[2]) {
		glm::vec2 lens[GPSDOF_MAX_CLASSES];
		float shutter[GPSDOF_MAX_CLASSES];
		GpsDof::make_samples_raw(R, A, static_cast<uint32_t>(seed), static_cast<uint32_t>(frame_index), off,
			sampler, lens, shutter);
		const int n = GpsDof::clamp_interleave_R(R) * GpsDof::clamp_interleave_R(R);
		for (int s = 0; s < n; ++s) std::printf("%.9g %.9g %.9g\n", lens[s].x, lens[s].y, shutter[s]);
		std::printf("end\n");
	}
	return 0;
}

int run_offsets() {
	unsigned long long seed;
	while (std::cin >> seed) {
		double off[3];
		GpsDof::run_offsets(static_cast<uint32_t>(seed), off);
		std::printf("%.17g %.17g %.17g\n", off[0], off[1], off[2]);
	}
	return 0;
}

int run_prng() {
	unsigned long long seed;
	int count;
	while (std::cin >> seed >> count) {
		GpsDof::SplitMix64 rng(static_cast<uint32_t>(seed));
		for (int k = 0; k < count; ++k) std::printf("%llu%c", static_cast<unsigned long long>(rng.next()), k + 1 < count ? ' ' : '\n');
	}
	return 0;
}

int run_shifted() {
	float mux, muy, depth, zf, fx, fy, ax, ay;
	while (std::cin >> mux >> muy >> depth >> zf >> fx >> fy >> ax >> ay) {
		const glm::vec2 m = GpsDof::shifted_mean(glm::vec2(mux, muy), depth, zf, glm::vec2(fx, fy), glm::vec2(ax, ay));
		std::printf("%.9g %.9g\n", m.x, m.y);
	}
	return 0;
}

int run_class() {
	int x, y, R;
	while (std::cin >> x >> y >> R) std::printf("%d\n", GpsDof::class_of(x, y, R));
	return 0;
}

// ---- host emulation of the kernel's interleaved candidate loop (patch 0008 ordering) ----
struct Case {
	CameraEffectsParams p;
	InterleaveSamples T;                     // what render() uploads to c_interleaveSamples
	glm::vec2 lens[GPSDOF_MAX_CLASSES];      // raw samples (world units) of the same frame
	float shutter[GPSDOF_MAX_CLASSES];
	glm::vec2 p_close, p_open;
	float z_close, z_open;
	glm::vec3 cov;
	int W, H;
	bool motion;                             // kernel instance MOTION (per frame in GPS)
};

// [patch 0010] the kernels' extent helper (GAUSSIAN_TRUNCATION_STD = 3)
glm::vec2 ext_of(const glm::vec3& cov) {
	return GpsDof::splat_extent(cov, 3.0f);
}

// the kernel's per-Gaussian constants and its class_point lambda
struct Kern {
	const Case& c;
	bool dof;
	float g_max, inv_zf, g, dz;
	glm::vec2 base, motion;
	explicit Kern(const Case& cc) : c(cc) {
		dof = c.p.dof_enabled != 0;
		g_max = GpsDof::defocus_g_max(c.p);
		inv_zf = 1.0f / c.p.focus_distance;
		base = c.motion ? c.p_open : c.p_close;
		motion = c.motion ? GpsDof::motion_segment(c.p_open, c.p_close) : glm::vec2(0.0f);
		dz = c.motion ? GpsDof::sub_rn(c.z_close, c.z_open) : 0.0f;
		g = (!c.motion && dof) ? GpsDof::defocus_g(inv_zf, c.z_close, g_max) : 0.0f;
	}
	glm::vec2 point(const int s, const glm::vec2& b) const {
		const float lx = c.T.lens_px_x[s], ly = c.T.lens_px_y[s], t = c.T.shutter[s];
		if (c.motion && dof) return GpsDof::class_point<true, true>(lx, ly, t, b, g, motion, c.z_open, dz, inv_zf, g_max);
		if (c.motion) return GpsDof::class_point<true, false>(lx, ly, t, b, g, motion, c.z_open, dz, inv_zf, g_max);
		return GpsDof::class_point<false, true>(lx, ly, t, b, g, motion, c.z_open, dz, inv_zf, g_max);
	}
};

int class_test(const int R, const int x, const int y) {
	if (R == 4) return GpsDof::class_of_pow2<4>(x, y);
	if (R == 2) return GpsDof::class_of_pow2<2>(x, y);
	return GpsDof::class_of_pow2<1>(x, y);
}

// patch 0007's definition of the class mean (reference for (e))
glm::vec2 class_mean_0007(const Case& c, const int s) {
	const float t = c.shutter[s];
	const float z = c.z_open + t * (c.z_close - c.z_open);
	const glm::vec2 base = c.p_open + t * (c.p_close - c.p_open);
	return GpsDof::shifted_mean(base, z, c.p.focus_distance, c.p.focal, glm::vec2(c.lens[s].x, -c.lens[s].y),
		GpsDof::defocus_g_max(c.p));
}

int fail_class = 0;

// number of accepted candidates for one standard-normal pair (bounds only; the 1/255 test is
// the pinhole test of the accepted class and does not change the count statistics)
int accepted(const Case& c, const glm::vec2& off) {
	const int R = c.p.R, N = R * R;
	const glm::vec2 ext = ext_of(c.cov);
	const Kern k(c);
	if (N == 1) { // single candidate, hoisted per Gaussian
		const glm::vec2 m0 = k.point(0, k.base);
		glm::ivec2 bmin, bmax;
		if (!GpsDof::tile_bounds(m0 - ext, m0 + ext, c.W, c.H, bmin, bmax)) return 0;
		const glm::vec2 q = glm::floor(m0 + off);
		return (q.x >= bmin.x && q.x < bmax.x && q.y >= bmin.y && q.y < bmax.y) ? 1 : 0;
	}
	const glm::vec2 q0 = k.base + off;
	uint32_t mask = 0u;
	for (int s = 0; s < N; ++s) { // (1) class test only
		const glm::vec2 q = k.point(s, q0);
		const int cls = class_test(R, GpsDof::floor_low_bits(q.x), GpsDof::floor_low_bits(q.y));
		if (cls != GpsDof::class_of(GpsDof::floor_to_int(q.x), GpsDof::floor_to_int(q.y), R)) ++fail_class;
		mask |= (cls == s ? 1u : 0u) << s;
	}
	int n = 0;
	while (mask) { // (2) full splat for the accepted classes
		int s = 0;
		while (!((mask >> s) & 1u)) ++s;
		mask &= mask - 1u;
		const glm::vec2 q = k.point(s, q0);
		const int x = GpsDof::floor_to_int(q.x), y = GpsDof::floor_to_int(q.y);
		if (GpsDof::class_of(x, y, R) != s) ++fail_class;
		const glm::vec2 m = k.point(s, k.base);
		glm::ivec2 bmin, bmax;
		if (!GpsDof::class_tile_bounds(m, ext, c.W, c.H, bmin, bmax)) continue;
		if (x < bmin.x || x >= bmax.x || y < bmin.y || y >= bmax.y) continue;
		++n;
	}
	return n;
}

int run_selfcheck() {
	std::mt19937 rng(1234);
	std::uniform_real_distribution<float> U(0.0f, 1.0f);
	std::normal_distribution<float> G(0.0f, 1.0f);
	int fail_union = 0, fail_focus = 0, fail_pinhole = 0, fail_table = 0, n_union = 0;
	double worst_mean = 0.0;
	double acc_sum[3] = { 0.0, 0.0, 0.0 };   // per frame sampler (ld, random, ld_fixed_jitter)
	long long acc_n[3] = { 0, 0, 0 };
	for (int it = 0; it < 6000; ++it) {
		CameraEffectsSettings s;
		const bool dof = (it % 5) != 4;          // every 5th case: motion blur only (the DOF = false body)
		s.dof_enabled = dof;
		s.aperture_radius = 0.001f + 0.2f * U(rng);
		s.focus_distance = 0.5f + 20.0f * U(rng);
		s.coc_max_px = (it % 3 == 0) ? 0.0f : 8.0f + 120.0f * U(rng);
		s.interleaved = true;
		s.interleave_R = (it % 3 == 0) ? 1 : ((it % 3 == 1) ? 2 : 4);
		s.frame_sampler = (it / 3) % 3; // GPSDOF_SAMPLER_LD, _RANDOM, _LD_FIXED_JITTER
		s.run_seed = static_cast<uint32_t>(it * 31u + 5u);
		const float f = 400.0f + 3000.0f * U(rng);
		Case c;
		c.p = GpsDof::make_params(s, glm::vec2(f, 0.9f * f), 2);
		GpsDof::make_samples(s, static_cast<uint32_t>(it * 7919u + 17u), static_cast<uint32_t>(it / 7), c.p, c.T, c.lens, c.shutter);
		c.W = 1600; c.H = 1100;
		c.p_close = glm::vec2(-100.0f + 1800.0f * U(rng), -100.0f + 1300.0f * U(rng));
		c.motion = !dof || ((it % 4) >= 2);
		c.z_close = 0.3f + 40.0f * U(rng);
		c.p_open = c.motion ? c.p_close + glm::vec2(60.0f * G(rng), 60.0f * G(rng)) : c.p_close;
		c.z_open = c.motion ? std::fmax(0.2f, c.z_close + 2.0f * G(rng)) : c.z_close;
		if (c.motion && (it % 11) == 0) { c.p_open = c.p_close; c.z_open = c.z_close; } // static Gaussian, MOTION kernel
		const float sx = 0.8f + 12.0f * U(rng), sy = 0.8f + 12.0f * U(rng), rho = -0.8f + 1.6f * U(rng);
		c.cov = glm::vec3(sx * sx, rho * sx * sy, sy * sy);
		const glm::vec2 ext = ext_of(c.cov);
		const Kern k(c);
		const int N = c.p.R * c.p.R;

		// (g) table contents
		for (int j = 0; j < GPSDOF_MAX_CLASSES; ++j) {
			const bool used = j < N;
			const float ex = used ? c.p.focal.x * c.lens[j].x : 0.0f;
			const float ey = used ? c.p.focal.y * -c.lens[j].y : 0.0f;
			const float et = used ? c.shutter[j] : 1.0f;
			if (c.T.lens_px_x[j] != ex || c.T.lens_px_y[j] != ey || c.T.shutter[j] != et) ++fail_table;
			if (!dof && (c.T.lens_px_x[j] != 0.0f || c.T.lens_px_y[j] != 0.0f)) ++fail_table;
		}

		// (a) per-class bounds inside the union bounds, (e) class means vs patch 0007's definition
		glm::vec2 lo, hi;
		GpsDof::interleaved_union_box(c.p, c.p_open, c.p_close, c.z_open, c.z_close, ext, lo, hi);
		glm::ivec2 umin, umax;
		const bool uvis = GpsDof::tile_bounds(lo, hi, c.W, c.H, umin, umax);
		for (int j = 0; j < N; ++j) {
			const glm::vec2 m = k.point(j, k.base);
			const glm::vec2 mr = class_mean_0007(c, j);
			const double scale = 1.0 + std::fabs(mr.x) + std::fabs(mr.y) + std::fabs(m.x - k.base.x) + std::fabs(m.y - k.base.y);
			worst_mean = std::fmax(worst_mean, std::fmax(std::fabs(m.x - mr.x), std::fabs(m.y - mr.y)) / scale);
			glm::ivec2 bmin, bmax;
			if (!GpsDof::class_tile_bounds(m, ext, c.W, c.H, bmin, bmax)) continue;
			++n_union;
			if (!uvis || bmin.x < umin.x || bmin.y < umin.y || bmax.x > umax.x || bmax.y > umax.y) ++fail_union;
		}

		// (c) mean number of accepted candidates per xy, Gaussian well inside the screen
		Case cc = c;
		cc.p_close = glm::vec2(800.0f, 550.0f);
		cc.p_open = cc.p_close + (c.p_open - c.p_close) * 0.3f;
		const float L0 = std::sqrt(cc.cov.x), L1 = cc.cov.y / L0, L2 = std::sqrt(cc.cov.z - L1 * L1);
		for (int j = 0; j < 64; ++j) {
			const float a = G(rng), b = G(rng);
			acc_sum[s.frame_sampler] += accepted(cc, glm::vec2(L0 * a, L1 * a + L2 * b));
			++acc_n[s.frame_sampler];
		}

		// (b) in focus, no motion: exactly the pinhole decision (one candidate unless the
		//     sample falls outside GPS's tile-aligned 3-sigma box, then none)
		if (dof) {
			Case cf = cc;
			cf.motion = false;
			cf.p_open = cf.p_close;
			cf.z_close = cf.z_open = cf.p.focus_distance;
			glm::ivec2 pmin(0), pmax(0);
			GpsDof::tile_bounds(cf.p_close - ext, cf.p_close + ext, cf.W, cf.H, pmin, pmax);
			for (int j = 0; j < 16; ++j) {
				const float a = G(rng), b = G(rng);
				const glm::vec2 off(L0 * a, L1 * a + L2 * b);
				const glm::vec2 q = glm::floor(cf.p_close + off);
				const int pin = (q.x >= pmin.x && q.x < pmax.x && q.y >= pmin.y && q.y < pmax.y) ? 1 : 0;
				if (accepted(cf, off) != pin) ++fail_focus;
			}
		}

		// (d) zero lens, no motion, R = 1: the class mean is the pinhole mean
		Case cp = c;
		cp.p.R = 1;
		cp.p.dof_enabled = 1;
		cp.T.lens_px_x[0] = cp.T.lens_px_y[0] = 0.0f;
		cp.motion = false;
		cp.p_open = cp.p_close; cp.z_open = cp.z_close;
		const glm::vec2 m0 = Kern(cp).point(0, cp.p_close);
		if (m0.x != cp.p_close.x || m0.y != cp.p_close.y) ++fail_pinhole;
	}
	// (l) [patch 0010] unclamped defaults: coc_max_px = motion_max_px = 0, and 0 means no clamp in the moment
	//     path (coc_radius, blur_footprint), the interleaved classes / union box (defocus_g_max) and the
	//     shutter-open state (open_state)
	int fail_defaults = 0;
	{
		CameraEffectsSettings d;
		if (d.coc_max_px != 0.0f || d.motion_max_px != 0.0f) ++fail_defaults;
		d.dof_enabled = true;
		d.aperture_radius = 0.5f;
		d.focus_distance = 50.0f;
		const CameraEffectsParams p = GpsDof::make_params(d, glm::vec2(3000.0f, 3000.0f), 2);
		if (!(GpsDof::defocus_g_max(p) >= 1e38f)) ++fail_defaults;
		const glm::vec2 c = GpsDof::coc_radius(p, 0.25f); // f A |1/z - 1/z_f| = 5970 px, far above the old 64 * 2
		if (std::fabs(c.x - 3000.0f * 0.5f * std::fabs(1.0f / 0.25f - 1.0f / 50.0f)) > 1e-2f) ++fail_defaults;
		glm::vec2 mean(100.0f, 100.0f);
		glm::vec3 cov(1.0f, 0.0f, 1.0f);
		float det = 1.0f, as, ac;
		GpsDof::blur_footprint(p, 0.25f, glm::vec2(4000.0f, 0.0f), mean, cov, det, as, ac); // 4000 px > old 256 * 2
		if (std::fabs(mean.x - (100.0f - 2000.0f)) > 1e-2f) ++fail_defaults;
		glm::vec2 po;
		float zo;
		GpsDof::open_state(glm::vec4(-0.9f * 5.0f, 0.0f, 0.0f, 5.0f), glm::vec2(3000.0f, 500.0f), 4.0f, p.motion_max, 3200, 1000, po, zo);
		if (std::fabs(po.x - 0.05f * 3200.0f) > 1e-2f || zo != 5.0f) ++fail_defaults;
		const glm::vec2 pc(800.0f, 500.0f);
		glm::vec2 lo, hi;
		CameraEffectsParams pi = p;
		pi.lens_absmax = glm::vec2(0.5f, 0.5f);
		GpsDof::interleaved_union_box(pi, pc, pc, 0.25f, 0.25f, glm::vec2(3.0f), lo, hi);
		if (!(hi.x - pc.x > 5000.0f)) ++fail_defaults; // the box covers the unclamped CoC
	}
	const double mean_ld = acc_sum[0] / static_cast<double>(acc_n[0]);
	const double mean_rnd = acc_sum[1] / static_cast<double>(acc_n[1]);
	const double mean_fix = acc_sum[2] / static_cast<double>(acc_n[2]);
	const bool ok_acc = std::fabs(mean_ld - 1.0) < 0.03 && std::fabs(mean_rnd - 1.0) < 0.03 && std::fabs(mean_fix - 1.0) < 0.03;
	const bool ok_mean = worst_mean < 1e-6;
	std::printf("(a) union bounds contain every class's bounds: %d / %d violations\n", fail_union, n_union);
	std::printf("(b) in-focus Gaussians, candidates != pinhole decision: %d\n", fail_focus);
	std::printf("(c) mean accepted candidates per xy: ld %.4f, random %.4f, ld_fixed_jitter %.4f over %lld / %lld / %lld draws (expect 1)\n",
		mean_ld, mean_rnd, mean_fix, acc_n[0], acc_n[1], acc_n[2]);
	std::printf("(d) R=1 zero-lens mean differs from the pinhole mean: %d\n", fail_pinhole);
	std::printf("(e) class mean vs patch 0007 definition: max deviation %.2e (relative to coordinate scale, limit 1e-6)\n", worst_mean);
	std::printf("(f) class-test / class_of mismatches: %d\n", fail_class);
	std::printf("(g) class-table entries differing from make_samples_raw: %d\n", fail_table);
	std::printf("(l) unclamped defaults / 0 = no clamp violations: %d\n", fail_defaults);
	const bool ok = fail_union == 0 && fail_focus == 0 && fail_pinhole == 0 && ok_acc && ok_mean && fail_class == 0 && fail_table == 0
		&& fail_defaults == 0;
	std::printf("selfcheck %s\n", ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// [patch 0009] host emulation of one 32-lane warp of splatGaussianPointsKernelInterleaved<R >= 2,
// MOTION, COMPACT>: patch 0008's per-lane accept loop vs the warp-compacted schedule (Phase A per
// lane, popc + shfl_up scan, rounds of 32 hits, compact_source_lane / nth_set_bit / compact_pack, q0
// "shuffled" from the source lane, splat constants read back from the CompactStage staging words).
// Both schedules run the same splat body; the compacted one only sees what the kernel transports.
// ---------------------------------------------------------------------------------------------

constexpr int kDepthShift = 36;                          // DEPTH_SHIFT of GPS's config.h (COLOR_BITS)
constexpr uint64_t kDepthMax = (1ull << 28) - 1;         // DEPTH_MAX of GPS's config.h
constexpr float kNear = 0.2f, kFar = 10000.0f;           // GPS's near / far plane

// [patch 0010] the kernels' depth word: GpsDof::depth_quantize << DEPTH_SHIFT
uint64_t depth_word(const float z) {
	return GpsDof::depth_quantize(z, kNear, kFar, kDepthMax) << kDepthShift;
}

struct WFrame {
	CameraEffectsParams p;
	InterleaveSamples T;
	int R, W, H, K, numPasses;
	bool motion, dof;
	float g_max, inv_zf;
	glm::vec2 point(const int s, const glm::vec2& b, const float g, const glm::vec2& mot, const float zo, const float dz) const {
		const float lx = T.lens_px_x[s], ly = T.lens_px_y[s], t = T.shutter[s];
		if (motion && dof) return GpsDof::class_point<true, true>(lx, ly, t, b, g, mot, zo, dz, inv_zf, g_max);
		if (motion) return GpsDof::class_point<true, false>(lx, ly, t, b, g, mot, zo, dz, inv_zf, g_max);
		return GpsDof::class_point<false, true>(lx, ly, t, b, g, mot, zo, dz, inv_zf, g_max);
	}
	// [patch 0010] the kernels' class test, GpsDof::class_hit<R, MOTION, DOF>
	template<int RR>
	bool hit_r(const int s, const glm::vec2& q0, const float g, const glm::vec2& mot, const float zo, const float dz) const {
		const float lx = T.lens_px_x[s], ly = T.lens_px_y[s], t = T.shutter[s];
		if (motion && dof) return GpsDof::class_hit<RR, true, true>(lx, ly, t, s, q0, g, mot, zo, dz, inv_zf, g_max);
		if (motion) return GpsDof::class_hit<RR, true, false>(lx, ly, t, s, q0, g, mot, zo, dz, inv_zf, g_max);
		return GpsDof::class_hit<RR, false, true>(lx, ly, t, s, q0, g, mot, zo, dz, inv_zf, g_max);
	}
	bool hit(const int s, const glm::vec2& q0, const float g, const glm::vec2& mot, const float zo, const float dz) const {
		return R == 4 ? hit_r<4>(s, q0, g, mot, zo, dz) : hit_r<2>(s, q0, g, mot, zo, dz);
	}
	// [patch 0010] the kernels' splat body, GpsDof::class_splat<MOTION, DOF>
	bool splat(const int s, const glm::vec2& q0, const glm::vec2& base, const float g, const glm::vec2& mot, const float zo,
		const float dz, const glm::vec2& ext, const glm::vec3& conic, const float opacity, int& x, int& y, float& z_s) const {
		const float lx = T.lens_px_x[s], ly = T.lens_px_y[s], t = T.shutter[s];
		if (motion && dof)
			return GpsDof::class_splat<true, true>(lx, ly, t, q0, base, g, mot, zo, dz, inv_zf, g_max, ext, conic, opacity, W, H, x, y, z_s);
		if (motion)
			return GpsDof::class_splat<true, false>(lx, ly, t, q0, base, g, mot, zo, dz, inv_zf, g_max, ext, conic, opacity, W, H, x, y, z_s);
		return GpsDof::class_splat<false, true>(lx, ly, t, q0, base, g, mot, zo, dz, inv_zf, g_max, ext, conic, opacity, W, H, x, y, z_s);
	}
};

// one lane's Gaussian and the kernel's per-thread constants
struct WLane {
	bool valid = false;
	GpsDof::SampleFactor L{ 0.0f, 0.0f, 0.0f };
	float g = 0, dz = 0, z_open = 0, opacity = 0;
	glm::vec2 base{ 0.0f }, motion{ 0.0f }, ext{ 0.0f };
	glm::vec3 conic{ 0.0f };
	uint64_t color = 0, depth_close = 0;
	std::vector<glm::vec2> xy; // this thread's draws in pcg2d order
};

struct SplatRec {
	int lane, draw, s, x, y, pass;
	uint64_t word;
	bool operator<(const SplatRec& o) const {
		if (lane != o.lane) return lane < o.lane;
		if (draw != o.draw) return draw < o.draw;
		if (s != o.s) return s < o.s;
		if (x != o.x) return x < o.x;
		if (y != o.y) return y < o.y;
		if (pass != o.pass) return pass < o.pass;
		return word < o.word;
	}
	bool operator==(const SplatRec& o) const {
		return lane == o.lane && draw == o.draw && s == o.s && x == o.x && y == o.y && pass == o.pass && word == o.word;
	}
};

// [patch 0010] q0 = base + L xy, GpsDof::sample_point as in both kernels
glm::vec2 q0_of(const WLane& L, const glm::vec2& xy) {
	return GpsDof::sample_point(L.base, L.L, xy.x, xy.y);
}

uint32_t class_mask(const WFrame& F, const WLane& L, const glm::vec2& q0) {
	uint32_t m = 0u;
	for (int s = 0; s < F.R * F.R; ++s)
		m |= (F.hit(s, q0, L.g, L.motion, L.z_open, L.dz) ? 1u : 0u) << s;
	return m;
}

// the splat body of the accept loop (GpsDof::class_splat, then the depth word), for explicit Gaussian
// constants; returns true and fills rec if the candidate reaches the depth test / atomic
bool splat_body(const WFrame& F, const int s, const glm::vec2& q0, const glm::vec2& base, const float g, const glm::vec2& mot,
	const float zo, const float dz, const glm::vec2& ext, const glm::vec3& conic, const float opacity,
	const uint64_t depth_close, const uint64_t color, const int pass, SplatRec& rec) {
	int x, y;
	float z_s;
	if (!F.splat(s, q0, base, g, mot, zo, dz, ext, conic, opacity, x, y, z_s)) return false;
	const uint64_t depth = F.motion ? depth_word(z_s) : depth_close;
	rec.s = s; rec.x = x; rec.y = y; rec.pass = pass; rec.word = depth | color;
	return true;
}

// patch 0008: every lane loops over its own accepted classes; the warp runs max_l popc(mask_l) bodies per draw
void schedule_per_lane(const WFrame& F, const std::vector<WLane>& lanes, std::vector<SplatRec>& out, long long& rounds) {
	const int T = F.numPasses * F.K;
	for (int p = 0; p < T; ++p) {
		int warp_max = 0;
		for (int l = 0; l < 32; ++l) {
			const WLane& L = lanes[l];
			if (!L.valid) continue;
			const glm::vec2 q0 = q0_of(L, L.xy[p]);
			uint32_t acc = class_mask(F, L, q0);
			warp_max = std::max(warp_max, GpsDof::popc32(acc));
			while (acc) {
				int s = 0;
				while (!((acc >> s) & 1u)) ++s;
				acc &= acc - 1u;
				SplatRec r;
				if (splat_body(F, s, q0, L.base, L.g, L.motion, L.z_open, L.dz, L.ext, L.conic, L.opacity, L.depth_close,
					L.color, p / F.K, r)) {
					r.lane = l; r.draw = p;
					out.push_back(r);
				}
			}
		}
		rounds += warp_max;
	}
}

// patch 0009: the kernel's compacted schedule, lane by lane in lock step
template<int BITS>
void schedule_compact(const WFrame& F, const std::vector<WLane>& lanes, std::vector<SplatRec>& out, long long& rounds,
	long long& rounds_b1, int& fail_queue, int& fail_recompute) {
	constexpr int B = GPSDOF_COMPACT_BATCH;
	constexpr bool PACK = BITS <= 16;
	const int N = F.R * F.R;
	const int T = F.numPasses * F.K;
	// staging (written once per thread), read back by consumers only through the words
	const bool MOT = F.motion;
	const int STRIDE = MOT ? GpsDof::CompactStage<true>::STRIDE : GpsDof::CompactStage<false>::STRIDE;
	std::vector<uint32_t> stage(32 * STRIDE, 0xDEADBEEFu);
	for (int l = 0; l < 32; ++l) {
		const WLane& L = lanes[l];
		if (!L.valid) continue;
		uint32_t* st = &stage[l * STRIDE];
		if (MOT) {
			using ST = GpsDof::CompactStage<true>;
			st[ST::BASE_X] = GpsDof::stage_word(L.base.x); st[ST::BASE_Y] = GpsDof::stage_word(L.base.y);
			st[ST::MOTION_X] = GpsDof::stage_word(L.motion.x); st[ST::MOTION_Y] = GpsDof::stage_word(L.motion.y);
			st[ST::Z_OPEN] = GpsDof::stage_word(L.z_open); st[ST::DZ] = GpsDof::stage_word(L.dz);
			st[ST::EXT_X] = GpsDof::stage_word(L.ext.x); st[ST::EXT_Y] = GpsDof::stage_word(L.ext.y);
			st[ST::CONIC_X] = GpsDof::stage_word(L.conic.x); st[ST::CONIC_Y] = GpsDof::stage_word(L.conic.y);
			st[ST::CONIC_Z] = GpsDof::stage_word(L.conic.z); st[ST::OPACITY] = GpsDof::stage_word(L.opacity);
			st[ST::COLOR_LO] = static_cast<uint32_t>(L.color); st[ST::COLOR_HI] = static_cast<uint32_t>(L.color >> 32);
		}
		else {
			using ST = GpsDof::CompactStage<false>;
			st[ST::BASE_X] = GpsDof::stage_word(L.base.x); st[ST::BASE_Y] = GpsDof::stage_word(L.base.y);
			st[ST::G] = GpsDof::stage_word(L.g);
			st[ST::DEPTH_HI] = static_cast<uint32_t>(L.depth_close >> 32);
			st[ST::EXT_X] = GpsDof::stage_word(L.ext.x); st[ST::EXT_Y] = GpsDof::stage_word(L.ext.y);
			st[ST::CONIC_X] = GpsDof::stage_word(L.conic.x); st[ST::CONIC_Y] = GpsDof::stage_word(L.conic.y);
			st[ST::CONIC_Z] = GpsDof::stage_word(L.conic.z); st[ST::OPACITY] = GpsDof::stage_word(L.opacity);
			st[ST::COLOR_LO] = static_cast<uint32_t>(L.color); st[ST::COLOR_HI] = static_cast<uint32_t>(L.color >> 32);
		}
	}
	for (int p = 0; p < T; p += B) {
		uint32_t mask[32];
		glm::vec2 qa[32], qb[32];
		int h1[2] = { 0, 0 }; // per-draw warp totals, for the B = 1 round count
		for (int l = 0; l < 32; ++l) { // Phase A
			const WLane& L = lanes[l];
			mask[l] = 0u; qa[l] = qb[l] = glm::vec2(0.0f);
			if (!L.valid) continue;
			qa[l] = q0_of(L, L.xy[p]);
			mask[l] = class_mask(F, L, qa[l]);
			h1[0] += GpsDof::popc32(mask[l]);
			if (B == 2 && p + 1 < T) {
				qb[l] = q0_of(L, L.xy[p + 1]);
				const uint32_t m = class_mask(F, L, qb[l]);
				h1[1] += GpsDof::popc32(m);
				mask[l] |= m << N;
			}
		}
		rounds_b1 += (h1[0] + 31) / 32 + (h1[1] + 31) / 32;
		// Phase B: popc + Hillis-Steele scan with __shfl_up_sync semantics (lane < d keeps its value)
		int cnt[32], incl[32], excl[32];
		for (int l = 0; l < 32; ++l) incl[l] = cnt[l] = GpsDof::popc32(mask[l]);
		for (int d = 1; d < 32; d <<= 1) {
			int nxt[32];
			for (int l = 0; l < 32; ++l) nxt[l] = incl[l] + (l >= d ? incl[l - d] : 0);
			std::memcpy(incl, nxt, sizeof(incl));
		}
		uint32_t packed[32];
		for (int l = 0; l < 32; ++l) {
			excl[l] = incl[l] - cnt[l];
			packed[l] = mask[l];
			if constexpr (PACK) packed[l] = GpsDof::compact_pack<BITS>(excl[l], mask[l]);
		}
		const int total = incl[31];
		int sum = 0;
		for (int l = 0; l < 32; ++l) sum += cnt[l];
		if (sum != total) ++fail_queue;
		std::vector<int> seen(32 * 32, 0); // (src lane, bit)
		for (int r = 0; r < total; r += 32) {
			++rounds;
			for (int l = 0; l < 32; ++l) { // consumer lane l
				const int j = r + l;
				const int src = GpsDof::compact_source_lane(j, [&](const int k) { return incl[k]; });
				int excl_src;
				uint32_t mask_src;
				if constexpr (PACK) GpsDof::compact_unpack<BITS>(packed[src], excl_src, mask_src);
				else { mask_src = packed[src]; excl_src = excl[src]; }
				const int bit = GpsDof::nth_set_bit<BITS>(mask_src, j - excl_src);
				const int slot = bit / N, s = bit & (N - 1);
				const glm::vec2 q0 = slot ? qb[src] : qa[src];
				if (j >= total) continue;
				if (src < 0 || src > 31 || !((mask[src] >> bit) & 1u) || seen[src * 32 + bit]++) { ++fail_queue; continue; }
				const uint32_t* st = &stage[src * STRIDE];
				glm::vec2 base, mot(0.0f), ext;
				glm::vec3 conic;
				float g = 0.0f, zo = 0.0f, dz = 0.0f, op;
				uint64_t color, depth_close = 0;
				if (MOT) {
					using ST = GpsDof::CompactStage<true>;
					base = glm::vec2(GpsDof::stage_float(st[ST::BASE_X]), GpsDof::stage_float(st[ST::BASE_Y]));
					mot = glm::vec2(GpsDof::stage_float(st[ST::MOTION_X]), GpsDof::stage_float(st[ST::MOTION_Y]));
					zo = GpsDof::stage_float(st[ST::Z_OPEN]); dz = GpsDof::stage_float(st[ST::DZ]);
					ext = glm::vec2(GpsDof::stage_float(st[ST::EXT_X]), GpsDof::stage_float(st[ST::EXT_Y]));
					conic = glm::vec3(GpsDof::stage_float(st[ST::CONIC_X]), GpsDof::stage_float(st[ST::CONIC_Y]), GpsDof::stage_float(st[ST::CONIC_Z]));
					op = GpsDof::stage_float(st[ST::OPACITY]);
					color = static_cast<uint64_t>(st[ST::COLOR_LO]) | (static_cast<uint64_t>(st[ST::COLOR_HI]) << 32);
				}
				else {
					using ST = GpsDof::CompactStage<false>;
					base = glm::vec2(GpsDof::stage_float(st[ST::BASE_X]), GpsDof::stage_float(st[ST::BASE_Y]));
					g = GpsDof::stage_float(st[ST::G]);
					depth_close = static_cast<uint64_t>(st[ST::DEPTH_HI]) << 32;
					ext = glm::vec2(GpsDof::stage_float(st[ST::EXT_X]), GpsDof::stage_float(st[ST::EXT_Y]));
					conic = glm::vec3(GpsDof::stage_float(st[ST::CONIC_X]), GpsDof::stage_float(st[ST::CONIC_Y]), GpsDof::stage_float(st[ST::CONIC_Z]));
					op = GpsDof::stage_float(st[ST::OPACITY]);
					color = static_cast<uint64_t>(st[ST::COLOR_LO]) | (static_cast<uint64_t>(st[ST::COLOR_HI]) << 32);
				}
				// [patch 0010] the consumer's class test with the transported q0 and the staged constants
				// reproduces the source lane's (same helper, bit-identical arguments)
				if (!F.hit(s, q0, g, mot, zo, dz)) ++fail_recompute;
				SplatRec rec;
				if (splat_body(F, s, q0, base, g, mot, zo, dz, ext, conic, op, depth_close, color, (p + slot) / F.K, rec)) {
					rec.lane = src; rec.draw = p + slot;
					out.push_back(rec);
				}
			}
		}
		for (int l = 0; l < 32; ++l) // every hit consumed exactly once
			for (int b = 0; b < BITS; ++b)
				if (((mask[l] >> b) & 1u) && seen[l * 32 + b] != 1) ++fail_queue;
	}
}

int run_compaction() {
	std::mt19937 rng(9009);
	std::uniform_real_distribution<float> U(0.0f, 1.0f);
	std::normal_distribution<float> G(0.0f, 1.0f);
	int fail_multiset = 0, fail_queue = 0, fail_bits = 0, fail_recompute = 0, n_warps = 0;
	long long n_splats = 0, n_draws = 0;
	// [scenario][0: per-lane loop, 1: compacted B, 2: compacted B = 1, 3: lower bound = any hit]
	long long rounds[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
	long long draws_sc[2] = { 0, 0 };

	// nth_set_bit / compact_source_lane against brute force
	for (int it = 0; it < 20000; ++it) {
		const uint32_t m = static_cast<uint32_t>(rng());
		const int c = GpsDof::popc32(m);
		int ref = 0;
		for (int b = 0; b < 32; ++b) ref += (m >> b) & 1u;
		if (c != ref) ++fail_bits;
		if (c == 0) continue;
		const int r = static_cast<int>(rng() % static_cast<uint32_t>(c));
		int k = -1, seen = -1;
		while (seen < r) { ++k; seen += (m >> k) & 1u; }
		if (GpsDof::nth_set_bit<32>(m, r) != k) ++fail_bits;
		const uint32_t m8 = m & 0xFFu;
		if (m8) {
			const int r8 = static_cast<int>(rng() % static_cast<uint32_t>(GpsDof::popc32(m8)));
			int k8 = -1, s8 = -1;
			while (s8 < r8) { ++k8; s8 += (m8 >> k8) & 1u; }
			if (GpsDof::nth_set_bit<8>(m8, r8) != k8) ++fail_bits;
		}
		int incl[32], acc = 0;
		for (int l = 0; l < 32; ++l) { acc += static_cast<int>(rng() % 5u) * static_cast<int>(rng() % 2u); incl[l] = acc; }
		if (acc == 0) continue;
		const int j = static_cast<int>(rng() % static_cast<uint32_t>(acc));
		int lref = 0;
		while (incl[lref] <= j) ++lref;
		if (GpsDof::compact_source_lane(j, [&](const int k2) { return incl[k2]; }) != lref) ++fail_bits;
	}

	for (int it = 0; it < 4000; ++it) {
		const int scenario = it % 2;          // 0: mixed lanes, 1: one defocused Gaussian over the whole warp
		CameraEffectsSettings s;
		const int kind = (it / 2) % 4;        // 0, 1: DoF; 2: DoF + motion; 3: motion only
		s.dof_enabled = kind != 3;
		s.aperture_radius = 0.005f + 0.2f * U(rng);
		s.focus_distance = 0.5f + 20.0f * U(rng);
		s.coc_max_px = (it % 3 == 0) ? 0.0f : 8.0f + 120.0f * U(rng);
		s.interleaved = true;
		s.interleave_R = (it % 5 < 3) ? 2 : 4;
		s.frame_sampler = (it / 3) % 3;
		s.run_seed = static_cast<uint32_t>(it * 13u + 1u);
		const float f = 400.0f + 3000.0f * U(rng);
		WFrame F;
		F.p = GpsDof::make_params(s, glm::vec2(f, 0.9f * f), 2);
		glm::vec2 lens[GPSDOF_MAX_CLASSES];
		float shut[GPSDOF_MAX_CLASSES];
		GpsDof::make_samples(s, static_cast<uint32_t>(it * 7919u + 3u), static_cast<uint32_t>(it / 5), F.p, F.T, lens, shut);
		F.R = F.p.R; F.W = 1600; F.H = 1100;
		F.motion = kind >= 2;
		F.dof = F.p.dof_enabled != 0;
		F.g_max = GpsDof::defocus_g_max(F.p);
		F.inv_zf = 1.0f / F.p.focus_distance;
		const int Ks[3] = { 1, 2, 4 };
		F.K = Ks[it % 3];
		F.numPasses = 1 + static_cast<int>(rng() % 3u);
		if (it % 7 == 0) { F.K = 4; F.numPasses = 1; } // the default (ss = 2, 1 spp)
		const int T = F.K * F.numPasses;

		// lanes: runs of lanes sharing a Gaussian (the workload distributor's layout), culled lanes,
		// and a partial last warp (lanes >= n_active have idx >= numPoints)
		std::vector<WLane> lanes(32);
		const int n_active = (it % 4 == 1) ? 1 + static_cast<int>(rng() % 32u) : 32;
		int l = 0;
		while (l < 32) {
			const int run = scenario == 1 ? 32 : 1 + static_cast<int>(rng() % 6u);
			WLane L;
			L.valid = (scenario == 1) || (rng() % 8u) != 0u;
			const glm::vec2 p_close(800.0f + 300.0f * G(rng), 550.0f + 200.0f * G(rng));
			const float z_close = (scenario == 0 && rng() % 4u == 0u) ? s.focus_distance : 0.3f + 30.0f * U(rng);
			const glm::vec2 p_open = F.motion ? p_close + glm::vec2(30.0f * G(rng), 30.0f * G(rng)) : p_close;
			const float z_open = F.motion ? std::fmax(0.2f, z_close + 1.0f * G(rng)) : z_close;
			const float sx = 0.8f + 10.0f * U(rng), sy = 0.8f + 10.0f * U(rng), rho = -0.8f + 1.6f * U(rng);
			const glm::vec3 cov(sx * sx, rho * sx * sy, sy * sy);
			const float det = cov.x * cov.z - cov.y * cov.y;
			// [patch 0010] the per-thread constants exactly as both kernels compute them (GpsDof helpers)
			L.L = GpsDof::sample_factor(cov);
			L.base = F.motion ? p_open : p_close;
			L.motion = F.motion ? GpsDof::motion_segment(p_open, p_close) : glm::vec2(0.0f);
			L.dz = F.motion ? GpsDof::sub_rn(z_close, z_open) : 0.0f;
			L.z_open = z_open;
			L.g = (!F.motion && F.dof) ? GpsDof::defocus_g(F.inv_zf, z_close, F.g_max) : 0.0f;
			L.conic = GpsDof::splat_conic(cov, det);
			L.ext = ext_of(cov);
			L.opacity = 0.02f + 0.98f * U(rng);
			L.color = (static_cast<uint64_t>(rng()) << 4 ^ static_cast<uint64_t>(rng())) & ((1ull << 36) - 1);
			L.depth_close = depth_word(z_close);
			for (int k = 0; k < run && l < 32; ++k, ++l) {
				WLane Lk = L;
				Lk.valid = L.valid && l < n_active;
				Lk.xy.resize(T);
				for (int p = 0; p < T; ++p) Lk.xy[p] = glm::vec2(G(rng), G(rng)); // each thread its own stream
				lanes[l] = Lk;
			}
		}

		std::vector<SplatRec> a, b;
		long long r_lane = 0, r_c = 0, r_b1 = 0;
		schedule_per_lane(F, lanes, a, r_lane);
		const int BITS = F.R * F.R * GPSDOF_COMPACT_BATCH;
		if (BITS == 4) schedule_compact<4>(F, lanes, b, r_c, r_b1, fail_queue, fail_recompute);
		else if (BITS == 8) schedule_compact<8>(F, lanes, b, r_c, r_b1, fail_queue, fail_recompute);
		else if (BITS == 16) schedule_compact<16>(F, lanes, b, r_c, r_b1, fail_queue, fail_recompute);
		else schedule_compact<32>(F, lanes, b, r_c, r_b1, fail_queue, fail_recompute);
		std::sort(a.begin(), a.end());
		std::sort(b.begin(), b.end());
		if (!(a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()))) ++fail_multiset;
		// lower bound: one body per draw that has any hit in the warp (diag 1's cost)
		long long r_lb = 0;
		for (int p = 0; p < T; ++p) {
			bool any = false;
			for (int k = 0; k < 32 && !any; ++k)
				if (lanes[k].valid && class_mask(F, lanes[k], q0_of(lanes[k], lanes[k].xy[p]))) any = true;
			r_lb += any ? 1 : 0;
		}
		if (F.R == 2) {
			rounds[scenario][0] += r_lane; rounds[scenario][1] += r_c; rounds[scenario][2] += r_b1; rounds[scenario][3] += r_lb;
			draws_sc[scenario] += T;
		}
		n_splats += static_cast<long long>(a.size());
		n_draws += T;
		++n_warps;
	}
	std::printf("(h) nth_set_bit / popc32 / compact_source_lane vs brute force: %d mismatches\n", fail_bits);
	std::printf("(i) compacted queue: hits lost / duplicated / scan errors: %d\n", fail_queue);
	std::printf("(j) warps whose compacted splat multiset (lane, draw, class, pixel, pass, depth|colour) differs from "
		"patch 0008's per-lane loop: %d / %d (%lld splats, %lld draws per lane in total)\n", fail_multiset, n_warps, n_splats, n_draws);
	std::printf("(k) consumer-side class test (transported q0, staged constants) != source lane's hit: %d\n", fail_recompute);
	const char* names[2] = { "mixed lanes (runs of 1-6 lanes per Gaussian, culled lanes, partial warps)",
		"one defocused Gaussian per warp" };
	for (int sc = 0; sc < 2; ++sc) {
		const double d = static_cast<double>(draws_sc[sc]);
		std::printf("    R=2 %s: splat-body rounds per draw: per-lane loop %.3f, compacted B=%d %.3f, B=1 %.3f, "
			"lower bound (any hit) %.3f\n", names[sc], rounds[sc][0] / d, GPSDOF_COMPACT_BATCH, rounds[sc][1] / d,
			rounds[sc][2] / d, rounds[sc][3] / d);
	}
	const bool ok = fail_bits == 0 && fail_queue == 0 && fail_multiset == 0 && fail_recompute == 0;
	std::printf("compaction %s\n", ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
	const std::string mode = argc > 1 ? argv[1] : "footprint";
	if (mode == "footprint") return run_footprint();
	if (mode == "samples") return run_samples();
	if (mode == "offsets") return run_offsets();
	if (mode == "prng") return run_prng();
	if (mode == "shifted") return run_shifted();
	if (mode == "class") return run_class();
	if (mode == "selfcheck") return run_selfcheck();
	if (mode == "compaction") return run_compaction();
	std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
	return 2;
}
