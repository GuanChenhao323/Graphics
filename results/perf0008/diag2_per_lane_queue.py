import sys
f = sys.argv[1]; s = open(f).read()
a = s.index("\tfor (uint32_t pt = 0; pt < num_points; ++pt) {\n\t\tfor (int p = 0; p < numPasses * K; ++p) {\n\t\t\tfloat2 u = Random::pcg2d(seed);\n\t\t\tfloat2 xy;\n\t\t\tif (use_unbiased_2d_splatting) {\n\t\t\t\txy = Random::correctedBoxMuller(u.x, u.y, opacity);")
# only the interleaved function's loop (contains 'if constexpr (N == 1)') -- pick the occurrence followed by it
while "if constexpr (N == 1) {\n\t\t\t\tconst glm::vec2 q = glm::floor" not in s[a:a+800]:
    a = s.index("\tfor (uint32_t pt = 0; pt < num_points; ++pt) {", a + 10)
b = s.index("\n}\n", a)
new = r'''	// DIAG2: per-lane work queue. Draw xy (cheap class test) until a class is accepted, then do ONE
	// full splat per iteration, so the expensive part runs (total accepted per lane) times instead
	// of K * (max accepted per xy over the warp). Same RNG stream and same splats -> same image.
	if constexpr (N == 1) {
		for (uint32_t pt = 0; pt < num_points; ++pt) {
			for (int p = 0; p < numPasses * K; ++p) {
				float2 u = Random::pcg2d(seed);
				float2 xy = use_unbiased_2d_splatting ? Random::correctedBoxMuller(u.x, u.y, opacity) : Random::boxMuller(u.x, u.y);
				const glm::vec2 q = glm::floor(glm::vec2(m0.x + c0 * xy.x, m0.y + c1 * xy.x + c2 * xy.y));
				splat_at(m0, bmin0, bmax0, depth_bits0, static_cast<int>(q.x), static_cast<int>(q.y), p / K);
			}
		}
	}
	else {
		const int P = static_cast<int>(num_points) * numPasses * K;
		int p = 0;
		uint32_t pending = 0u;
		glm::vec2 q0(0.0f);
		int pass = 0;
		while (true) {
			while (pending == 0u && p < P) {
				float2 u = Random::pcg2d(seed);
				float2 xy = use_unbiased_2d_splatting ? Random::correctedBoxMuller(u.x, u.y, opacity) : Random::boxMuller(u.x, u.y);
				pass = (p % (numPasses * K)) / K;
				++p;
				q0 = glm::vec2(base.x + c0 * xy.x, base.y + c1 * xy.x + c2 * xy.y);
#pragma unroll (CLASS_TEST_UNROLL)
				for (int s = 0; s < N; ++s) {
					const glm::vec2 q = class_point(s, q0);
					const int cls = GpsDof::class_of_pow2<R>(GpsDof::floor_low_bits(q.x), GpsDof::floor_low_bits(q.y));
					pending |= (cls == s ? 1u : 0u) << s;
				}
			}
			if (pending == 0u) break;
			const int s = __ffs(pending) - 1;
			pending &= pending - 1u;
			const glm::vec2 q = class_point(s, q0);
			const int x = GpsDof::floor_to_int(q.x);
			const int y = GpsDof::floor_to_int(q.y);
			const glm::vec2 m = class_point(s, base);
			glm::ivec2 bmin, bmax;
			if (!GpsDof::tile_bounds(m - ext, m + ext, up_width, up_height, bmin, bmax)) continue;
			uint64_t depth_bits = depth_bits_close;
			if constexpr (MOTION)
				depth_bits = CudaMath::convert_view_depth(GpsDof::class_depth(c_interleaveSamples.shutter[s], depth_open, dz),
					near_plane, far_plane) << DEPTH_SHIFT;
			splat_at(m, bmin, bmax, depth_bits, x, y, pass);
		}
	}'''
s = s[:a] + new + s[b:]
open(f, "w").write(s)
print("patched", a, b)
