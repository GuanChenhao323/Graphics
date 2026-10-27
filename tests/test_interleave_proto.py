"""Unit tests of the plan-v2 interleaved sampling prototype (prototype/interleave.py,
prototype/gps_proto.py interleaved mode).

Run:  python tests/test_interleave_proto.py      (or collect with pytest)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prototype"))
sys.path.insert(0, os.path.join(ROOT, "reference"))

from cameras import PinholeCamera, lens_camera  # noqa: E402
from gps_proto import LensCamera, Splat, render_frames  # noqa: E402
from interleave import (  # noqa: E402
    SplitMix64,
    clamp_R,
    class_of,
    make_samples,
    make_samples_batch,
    shifted_mean,
)

SEEDS = [0, 1, 7, 12345, 2 ** 31 + 5, 2 ** 32 - 1, 2 ** 40 + 3]


def _inverse_concentric(x, y):
    """Inverse of the Shirley-Chiu map (unit disc -> [0,1)^2)."""
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    q = math.pi / 4
    if -q <= th <= q:                      # right: r = a, phi = q b / a
        a = r
        b = a * th / q
    elif q < th <= 3 * q:                  # top: r = b, phi = 2q - q a / b
        b = r
        a = (2 * q - th) / q * b
    elif th > 3 * q or th < -3 * q:        # left: r = a < 0
        ph = th - math.pi if th > 0 else th + math.pi
        a = -r
        b = a * ph / q
    else:                                  # bottom: r = b < 0
        ph = th + math.pi
        b = -r
        a = (2 * q - ph) / q * b
    return (a + 1) / 2, (b + 1) / 2


def test_known_answer_vectors():
    sm = SplitMix64(0)
    assert sm.next() == 0xE220A8397B1DCDAF
    assert SplitMix64(2 ** 32 + 7).state == 7               # frame_seed is truncated to 32 bits
    u = SplitMix64(0).uniform()
    assert u == (0xE220A8397B1DCDAF >> 11) * 2.0 ** -53
    l0, t0 = make_samples(4, 0.3, 5)
    l1, t1 = make_samples(4, 0.3, 2 ** 32 + 5)
    assert np.array_equal(l0, l1) and np.array_equal(t0, t1)


def test_R_clamp_and_dtypes():
    assert [clamp_R(r) for r in (-1, 0, 1, 2, 3, 4, 5, 16)] == [1, 1, 1, 2, 2, 4, 4, 4]
    lens, t = make_samples(3, 1.0, 9)
    assert lens.shape == (4, 2) and t.shape == (4,)
    assert lens.dtype == np.float32 and t.dtype == np.float32
    lens0, t0 = make_samples(4, 0.0, 9)                    # aperture 0 still draws the full sequence
    assert np.all(lens0 == 0) and np.array_equal(t0, make_samples(4, 1.0, 9)[1])


def test_lens_stratified_one_per_cell_inside_disc():
    for R in (1, 2, 4):
        for seed in SEEDS:
            A = 0.37
            lens, _ = make_samples(R, A, seed)
            assert lens.shape == (R * R, 2)
            r = np.hypot(lens[:, 0].astype(np.float64), lens[:, 1].astype(np.float64))
            assert np.all(r <= A * (1 + 1e-6))
            rng = SplitMix64(seed)                  # the Cranley-Patterson shift = first two uniform()
            sx, sy = rng.uniform(), rng.uniform()
            for k in range(R * R):
                u, v = _inverse_concentric(float(lens[k, 0]) / A, float(lens[k, 1]) / A)
                fu = ((u - sx) % 1.0) * R
                fv = ((v - sy) % 1.0) * R
                # float32 storage: allow a sample within 1e-5 of a cell edge to fall either side
                ok_i = any(int(math.floor(fu + e)) % R == k % R for e in (-1e-5, 0, 1e-5))
                ok_j = any(int(math.floor(fv + e)) % R == k // R for e in (-1e-5, 0, 1e-5))
                assert ok_i and ok_j, (R, seed, k, fu, fv)


def test_shutter_one_per_interval_and_permuted():
    perms = set()
    for R in (1, 2, 4):
        n = R * R
        for seed in SEEDS + list(range(100, 140)):
            _, t = make_samples(R, 1.0, seed)
            assert t.shape == (n,)
            t = t.astype(np.float64)
            assert np.all((t >= 0) & (t <= 1))
            cells = np.minimum(np.floor(t * n), n - 1).astype(int)
            assert sorted(cells.tolist()) == list(range(n))
            if R == 4:
                perms.add(tuple(cells))
    assert len(perms) > 40                          # a fresh permutation per frame


def test_lens_and_shutter_uncorrelated_marginally_uniform():
    lens, t = make_samples_batch(4, 1.0, np.arange(4000, dtype=np.uint64))
    lens, t = lens.astype(np.float64), t.astype(np.float64)
    r2 = (lens ** 2).sum(-1)
    for s in (0, 5, 15):                            # every class is uniform on the disc
        assert abs(r2[:, s].mean() - 0.5) < 0.02
        assert abs(lens[:, s, 0].mean()) < 0.03 and abs(lens[:, s, 1].mean()) < 0.03
        assert abs(t[:, s].mean() - 0.5) < 0.02
    c = np.corrcoef(lens[..., 0].ravel(), t.ravel())[0, 1]
    assert abs(c) < 0.03, c


def test_scalar_and_batch_bit_identical():
    seeds = np.array(SEEDS, dtype=np.uint64)
    for R in (1, 2, 3, 4):
        L, T = make_samples_batch(R, 0.05, seeds)
        for f, sd in enumerate(SEEDS):
            l1, t1 = make_samples(R, 0.05, sd)
            assert np.array_equal(l1, L[f]) and np.array_equal(t1, T[f])


def test_class_of():
    assert class_of(0, 0, 1) == 0 and class_of(17, -5, 1) == 0
    assert class_of(1, 0, 2) == 1 and class_of(0, 1, 2) == 2 and class_of(3, 3, 2) == 3
    assert class_of(-1, -1, 4) == 15 and class_of(-4, 5, 4) == 4
    for R in (2, 4):
        ys, xs = np.mgrid[-R:3 * R, -R:3 * R]
        s = class_of(xs, ys, R)
        assert s.min() == 0 and s.max() == R * R - 1
        assert all(int(class_of(int(x), int(y), R)) == int(v) for x, y, v in zip(xs.ravel(), ys.ravel(), s.ravel()))
        blk = s[R:2 * R, 2 * R:3 * R]               # any aligned R x R block holds every class once
        assert sorted(blk.ravel().tolist()) == list(range(R * R))


def test_shifted_mean_matches_lens_camera():
    rng = np.random.default_rng(3)
    from scipy.spatial.transform import Rotation
    for _ in range(20):
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        c2w[:3, 3] = rng.normal(0, 2, 3)
        cam = PinholeCamera(1280, 720, 900.0, 900.0, 640.0, 360.0, c2w)
        depth = float(rng.uniform(0.5, 20))
        p_cam = np.array([rng.uniform(-1, 1) * depth * 0.5, rng.uniform(-1, 1) * depth * 0.3, depth])
        X = c2w[:3, :3] @ p_cam + c2w[:3, 3]
        z_f = float(rng.uniform(1, 10))
        a = rng.normal(0, 0.07, 2)

        def project(w2c, K):
            pc = w2c[:3, :3] @ X + w2c[:3, 3]
            return (K @ pc)[:2] / pc[2], pc[2]

        mu0, z0 = project(cam.w2c, cam.K)
        mu1, _ = project(*lens_camera(cam, a, z_f))
        pred = shifted_mean(mu0, z0, z_f, (cam.fx, cam.fy), a)
        assert np.allclose(pred, mu1, atol=1e-8, rtol=0), (pred, mu1)
        # the sign matters: a point nearer than focus moves opposite to the lens offset
        if depth < z_f:
            assert np.all(np.sign(mu1 - mu0) == -np.sign(a))


def _scene():
    sp = []
    for k in range(3):
        sp.append(Splat(mean=np.array([23.3 + 1.5 * k, 24.8]), cov=np.array([[4.0, 0.8], [0.8, 2.5]]),
                        alpha=[1.0, 0.9, 0.5][k], depth=0.5 + 0.01 * k,
                        color=np.array([[0.9, 0.1, 0.1], [0.1, 0.3, 0.9], [0.2, 0.7, 0.2]][k])))
    return sp


def test_interleaved_aperture0_equals_pinhole_bitwise():
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.0)
    ref, hit_ref = render_frames(_scene(), 48, 48, 300, mode="pinhole", cam=cam, seed=11, chunk=128)
    for R in (1, 2, 4):
        img, hit = render_frames(_scene(), 48, 48, 300, mode="interleaved", R=R, cam=cam, seed=11, chunk=128)
        assert np.array_equal(img, ref) and np.array_equal(hit, hit_ref), R
    img, _ = render_frames(_scene(), 48, 48, 300, mode="shared", cam=cam, seed=11, chunk=128)
    assert np.array_equal(img, ref)


def test_shared_alias_is_interleaved_R1():
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.01)
    a, _ = render_frames(_scene(), 48, 48, 64, mode="shared", cam=cam, seed=5, frame_seed0=9)
    b, _ = render_frames(_scene(), 48, 48, 64, mode="interleaved", R=1, cam=cam, seed=5, frame_seed0=9)
    assert np.array_equal(a, b)


def test_interleaved_classes_see_their_own_lens_sample():
    """A single tiny opaque Gaussian far from focus: in frame f, a class-s pixel can only be
    hit near mu_s = shifted_mean(mu, lens_s), i.e. the classes really use different samples."""
    from interleave import make_samples as ms
    cam = LensCamera(f_px=(1000.0, 1000.0), focus=1.0, aperture=0.01)
    sp = [Splat(mean=np.array([40.2, 40.7]), cov=np.eye(2) * 0.36, alpha=1.0, depth=0.4,
                color=np.array([0.0, 0.0, 0.0]))]
    R = 2
    _, hit = render_frames(sp, 80, 80, 40, mode="interleaved", R=R, cam=cam, seed=2, frame_seed0=77)
    for f in range(40):
        lens, _ = ms(R, cam.aperture, 77 + f)
        mus = shifted_mean(sp[0].mean[None], 0.4, 1.0, cam.f_px, lens)
        ys, xs = np.nonzero(hit[f])
        for x, y in zip(xs, ys):
            s = class_of(int(x), int(y), R)
            assert np.hypot(x + 0.5 - mus[s, 0], y + 0.5 - mus[s, 1]) < 3.5, (f, x, y, s)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
