// Host-side check of gps/src/dof/camera_effects.cuh (compiled with a plain C++
// compiler, no CUDA needed). tests/test_camera_effects_parity.py drives it.
//
//   test_camera_effects [footprint]   (v1 moment matching) one case per stdin line:
//       depth fx fy aperture focus coc_max motion_max mx my  mean_x mean_y  cxx cxy cyy  scale_cutoff dof_on
//     -> mean_x mean_y cov_xx cov_xy cov_yy det alpha_scale alpha_cutoff
//   test_camera_effects samples       stdin "R aperture frame_seed" per line
//     -> R*R lines "lens_x lens_y shutter" (GpsDof::make_samples_raw), then a line "end"
//   test_camera_effects prng          stdin "seed count" per line -> count splitmix64 outputs (decimal)
//   test_camera_effects shifted       stdin "mu_x mu_y depth z_f f_x f_y a_x a_y" -> "m_x m_y" (shifted_mean)
//   test_camera_effects class         stdin "x y R" -> class_of(x, y, R)
//   test_camera_effects selfcheck     host emulation of the interleaved splat loop of
//       gaussian_point_splatting.cu (splatGaussianPointInterleaved); prints a report and
//       returns non-zero if a property fails:
//         (a) every class's tile bounds lie inside the union bounds used for culling
//         (b) in-focus Gaussians: exactly one candidate is accepted per xy (= pinhole GPS)
//         (c) defocused / moving Gaussians: mean accepted candidates per xy ~= 1
//         (d) R = 1 with a zero lens and no motion reproduces the pinhole bounds bit for bit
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
	int R;
	float A;
	unsigned long long seed;
	while (std::cin >> R >> A >> seed) {
		glm::vec2 lens[GPSDOF_MAX_CLASSES];
		float shutter[GPSDOF_MAX_CLASSES];
		GpsDof::make_samples_raw(R, A, static_cast<uint32_t>(seed), lens, shutter);
		const int n = GpsDof::clamp_interleave_R(R) * GpsDof::clamp_interleave_R(R);
		for (int s = 0; s < n; ++s) std::printf("%.9g %.9g %.9g\n", lens[s].x, lens[s].y, shutter[s]);
		std::printf("end\n");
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

// ---- host emulation of the kernel's interleaved candidate loop ----
struct Case {
	CameraEffectsParams p;
	glm::vec2 p_close, p_open;
	float z_close, z_open;
	glm::vec3 cov;
	int W, H;
};

glm::vec2 ext_of(const glm::vec3& cov) {
	return glm::vec2(std::ceil(3.0f * std::sqrt(cov.x)), std::ceil(3.0f * std::sqrt(cov.z)));
}

// mirrors class_mean() in splatGaussianPointInterleaved
void class_mean(const Case& c, const int s, glm::vec2& m, float& z) {
	const float t = c.p.shutter[s];
	z = c.z_open + t * (c.z_close - c.z_open);
	const glm::vec2 base = c.p_open + t * (c.p_close - c.p_open);
	m = GpsDof::shifted_mean(base, z, c.p.focus_distance, c.p.focal, GpsDof::gps_pixel_lens(c.p, s), GpsDof::defocus_g_max(c.p));
}

// number of accepted candidates for one standard-normal pair (bounds only; the 1/255 test is
// the pinhole test of the accepted class and does not change the count statistics)
int accepted(const Case& c, const glm::vec2& off) {
	const int R = c.p.R, N = R * R;
	const glm::vec2 ext = ext_of(c.cov);
	int k = 0;
	for (int s = 0; s < N; ++s) {
		glm::vec2 m; float z;
		class_mean(c, s, m, z);
		const glm::vec2 q = glm::floor(m + off);
		const int x = static_cast<int>(q.x), y = static_cast<int>(q.y);
		if (((x & (R - 1)) + R * (y & (R - 1))) != s) continue;
		if (GpsDof::class_of(x, y, R) != s) { std::printf("class_of mismatch\n"); std::exit(3); }
		glm::ivec2 bmin, bmax;
		if (!GpsDof::tile_bounds(m - ext, m + ext, c.W, c.H, bmin, bmax)) continue;
		if (x < bmin.x || x >= bmax.x || y < bmin.y || y >= bmax.y) continue;
		++k;
	}
	return k;
}

int run_selfcheck() {
	std::mt19937 rng(1234);
	std::uniform_real_distribution<float> U(0.0f, 1.0f);
	std::normal_distribution<float> G(0.0f, 1.0f);
	int fail_union = 0, fail_focus = 0, fail_pinhole = 0, n_union = 0;
	double acc_sum = 0.0; long long acc_n = 0;
	for (int it = 0; it < 4000; ++it) {
		CameraEffectsSettings s;
		s.dof_enabled = true;
		s.aperture_radius = 0.001f + 0.2f * U(rng);
		s.focus_distance = 0.5f + 20.0f * U(rng);
		s.coc_max_px = (it % 3 == 0) ? 0.0f : 8.0f + 120.0f * U(rng);
		s.interleaved = true;
		s.interleave_R = (it % 3 == 0) ? 1 : ((it % 3 == 1) ? 2 : 4);
		const float f = 400.0f + 3000.0f * U(rng);
		Case c;
		c.p = GpsDof::make_params(s, glm::vec2(f, f), 2);
		GpsDof::make_samples(s, static_cast<uint32_t>(it * 7919u + 17u), c.p);
		c.W = 1600; c.H = 1100;
		c.p_close = glm::vec2(-100.0f + 1800.0f * U(rng), -100.0f + 1300.0f * U(rng));
		const bool motion = (it % 2) == 1;
		c.z_close = 0.3f + 40.0f * U(rng);
		c.p_open = motion ? c.p_close + glm::vec2(60.0f * G(rng), 60.0f * G(rng)) : c.p_close;
		c.z_open = motion ? std::fmax(0.2f, c.z_close + 2.0f * G(rng)) : c.z_close;
		const float sx = 0.8f + 12.0f * U(rng), sy = 0.8f + 12.0f * U(rng), rho = -0.8f + 1.6f * U(rng);
		c.cov = glm::vec3(sx * sx, rho * sx * sy, sy * sy);
		const glm::vec2 ext = ext_of(c.cov);

		// (a) per-class bounds inside the union bounds
		glm::vec2 lo, hi;
		GpsDof::interleaved_union_box(c.p, c.p_open, c.p_close, c.z_open, c.z_close, ext, lo, hi);
		glm::ivec2 umin, umax;
		const bool uvis = GpsDof::tile_bounds(lo, hi, c.W, c.H, umin, umax);
		for (int k = 0; k < c.p.R * c.p.R; ++k) {
			glm::vec2 m; float z;
			class_mean(c, k, m, z);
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
			acc_sum += accepted(cc, glm::vec2(L0 * a, L1 * a + L2 * b));
			++acc_n;
		}

		// (b) in focus, no motion: exactly the pinhole decision (one candidate unless the
		//     sample falls outside GPS's tile-aligned 3-sigma box, then none)
		Case cf = cc;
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

		// (d) zero lens, no motion, R = 1: bounds identical to compute2DGaussianBounds3DGS
		Case cp = c;
		cp.p.R = 1;
		cp.p.lens[0] = glm::vec2(0.0f);
		cp.p_open = cp.p_close; cp.z_open = cp.z_close;
		glm::vec2 m0; float z0;
		class_mean(cp, 0, m0, z0);
		if (m0.x != cp.p_close.x || m0.y != cp.p_close.y) ++fail_pinhole;
	}
	const double mean_acc = acc_sum / static_cast<double>(acc_n);
	const bool ok_acc = std::fabs(mean_acc - 1.0) < 0.03;
	std::printf("(a) union bounds contain every class's bounds: %d / %d violations\n", fail_union, n_union);
	std::printf("(b) in-focus Gaussians, candidates != pinhole decision: %d\n", fail_focus);
	std::printf("(c) mean accepted candidates per xy: %.4f over %lld draws (expect 1)\n", mean_acc, acc_n);
	std::printf("(d) R=1 zero-lens mean differs from the pinhole mean: %d\n", fail_pinhole);
	const bool ok = fail_union == 0 && fail_focus == 0 && fail_pinhole == 0 && ok_acc;
	std::printf("selfcheck %s\n", ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
	const std::string mode = argc > 1 ? argv[1] : "footprint";
	if (mode == "footprint") return run_footprint();
	if (mode == "samples") return run_samples();
	if (mode == "prng") return run_prng();
	if (mode == "shifted") return run_shifted();
	if (mode == "class") return run_class();
	if (mode == "selfcheck") return run_selfcheck();
	std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
	return 2;
}
