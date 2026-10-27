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

glm::vec2 ext_of(const glm::vec3& cov) {
	return glm::vec2(std::ceil(3.0f * std::sqrt(cov.x)), std::ceil(3.0f * std::sqrt(cov.z)));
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
		motion = c.motion ? c.p_close - c.p_open : glm::vec2(0.0f);
		dz = c.motion ? c.z_close - c.z_open : 0.0f;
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
		if (!GpsDof::tile_bounds(m - ext, m + ext, c.W, c.H, bmin, bmax)) continue;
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
			if (!GpsDof::tile_bounds(m - ext, m + ext, c.W, c.H, bmin, bmax)) continue;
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
	const bool ok = fail_union == 0 && fail_focus == 0 && fail_pinhole == 0 && ok_acc && ok_mean && fail_class == 0 && fail_table == 0;
	std::printf("selfcheck %s\n", ok ? "PASS" : "FAIL");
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
	std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
	return 2;
}
