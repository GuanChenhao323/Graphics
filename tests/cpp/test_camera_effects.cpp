// Host-side check of gps/src/dof/camera_effects.cuh (compiled with a plain C++
// compiler, no CUDA needed). Reads one case per line from stdin:
//   depth fx fy aperture focus coc_max motion_max mx my  mean_x mean_y  cxx cxy cyy  scale_cutoff dof_on
// and prints:
//   mean_x mean_y cov_xx cov_xy cov_yy det alpha_scale alpha_cutoff
// tests/test_camera_effects_parity.py compares the output with prototype/dof_footprint.py.
#include <cstdio>
#include <iostream>
#include "dof/camera_effects.cuh"

int main() {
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
