import numpy as np

from backend import center_image
from data import (Camera, camera_from_projection, perturb, perturbation, pixels,
                  srgb_to_linear, linear_to_u8)
from geometry import composite, depth_metrics, reprojection, triangulate, injection_fixture
from matching import Matches, verify
from photometry import apply, fit


def camera(x=0.0, width=64, height=48):
    K = np.array([[80., 0., (width-1)/2], [0., 83., (height-1)/2], [0., 0., 1.]])
    return Camera(K, np.eye(3), np.array([-x, 0., 0.]), width, height)


def test_linear_roundtrip_and_recoverable_exposure():
    original = np.arange(256, dtype=np.uint8).reshape(1, 256, 1).repeat(3, axis=-1)
    zero, clip = perturb(original, 0, np.ones(3))
    assert np.array_equal(original, zero)
    assert not clip.any()
    assert np.array_equal(linear_to_u8(srgb_to_linear(original / 255)), original)
    out, clipped = perturb(original, 1, np.ones(3))
    expected = 2 * srgb_to_linear(original / 255)
    valid = ~clipped
    assert np.max(np.abs(srgb_to_linear(out[valid] / 255) - expected[valid])) < 0.005


def test_seed_and_anchor_are_independent_of_call_order():
    a = perturbation(53, 1, 8, 18, "E4", .8, .24)
    assert perturbation(53, 1, 18, 18, "E4", .8, .24)[0] == 0
    b = perturbation(53, 1, 8, 18, "E4", .8, .24)
    assert a[0] == b[0]
    assert np.array_equal(a[1], b[1])
    assert np.isclose(np.prod(a[1]), 1)


def test_attenuation_only_has_no_new_highlight_clipping():
    image = np.full((16, 16, 3), 255, dtype=np.uint8)
    for i in range(5):
        ev, wb = perturbation(53, 1, i, 18, "E1", .45, .24, "attenuation_only")
        assert -.45 <= ev <= 0
        assert not perturb(image, ev, wb)[1].any()


def test_projection_units_and_pixel_resize():
    cam = camera(.25)
    P = cam.P.copy()
    P[:, -1] *= 1000
    recovered = camera_from_projection(-3 * P, cam.width, cam.height)
    points = np.array([[.2, .1, 3.], [.4, -.1, 2.]])
    p, z = recovered.project(points)
    assert np.allclose(recovered.backproject(p, z), points)
    assert np.allclose(recovered.center, cam.center)
    reduced = recovered.resized(32, 24)
    assert np.allclose(reduced.project(points)[0], (p+.5)/2-.5)
    image = np.arange(64*48*3, dtype=np.uint8).reshape(48, 64, 3)
    centered, _, valid = center_image(image, cam)
    assert valid.all()
    assert np.array_equal(centered, image)


def test_match_identity_translation_and_FB():
    a = camera()
    for dx in (0., 4.):
        uv = pixels(a.height, a.width)
        scale = [a.width, a.height]
        fields = {"ab_warp": (uv + [dx, 0] + .5)/scale*2-1,
                  "ba_warp": (uv - [dx, 0] + .5)/scale*2-1,
                  "ab_overlap": np.ones(uv.shape[:2]), "ba_overlap": np.ones(uv.shape[:2])}
        match, info = verify(0, 1, a, a, fields, 2, .4, .1, 1.5)
        assert np.allclose(match.target-match.uv, [dx, 0])
        assert np.max(info["fb"][info["accepted"]]) < 1e-9
        assert len(match.uv) == (a.width-int(dx))*a.height//4


def test_anchored_global_recovers_gains_and_preserves_unconnected_view():
    image = np.random.default_rng(1).uniform(.04, .30, (48, 64, 3))
    gains = np.array([1.3, .8, 1.15])
    obs = {0: image, 1: image*gains, 2: image*1.12}
    clip = {i: np.zeros(im.shape[:2], dtype=bool) for i, im in obs.items()}
    p = pixels(48, 64).reshape(-1, 2)
    edge = Matches(0, 1, p, p.copy(), np.ones(len(p)))
    transforms, state = fit(obs, clip, [edge], 0, penalty=1e-8)
    corrected, _, _ = apply(obs, transforms)
    assert np.allclose(np.exp(transforms[1][0]), 1/gains, rtol=1e-6)
    assert np.array_equal(corrected[0], linear_to_u8(image))
    assert np.array_equal(corrected[2], linear_to_u8(obs[2]))
    assert state["disconnected"] == [2]


def test_local_improves_a_smooth_known_field():
    image = np.random.default_rng(5).uniform(.05, .3, (72, 96, 3))
    xy = pixels(72, 96)
    gain = np.exp(.42*(2*xy[..., :1]/95-1))
    obs = {0: image, 1: image*gain}
    p = xy.reshape(-1, 2)
    edges = [Matches(0, 1, p, p.copy(), np.ones(len(p)))]
    clip = {i: np.zeros(a.shape[:2], dtype=bool) for i, a in obs.items()}
    g, _ = fit(obs, clip, edges, 0, penalty=.004)
    l, _ = fit(obs, clip, edges, 0, grid=5, penalty=.012, smooth=.08)
    global_image = apply(obs, g)[0][1].astype(float)
    local_image = apply(obs, l, 5)[0][1].astype(float)
    target = linear_to_u8(image)
    assert np.mean(np.abs(local_image-target)) < .35 * np.mean(np.abs(global_image-target))


def test_geometry_missing_depth_and_non_degenerate_reprojection():
    a, b, c = camera(), camera(.24), camera(-.35)
    source = np.array([[30., 23.], [34., 22.], [25., 20.]])
    xyz = a.backproject(source, np.full(len(source), 2.))
    target, _ = b.project(xyz)
    third, _ = c.project(xyz)
    out, keep, _ = triangulate([a, b, c], np.stack((source, target, third), axis=1))
    assert keep.all()
    assert np.max(np.abs(out - xyz)) < 1e-11
    constant = np.full((48, 64), 2.)
    assert np.nanmax(reprojection(a, b, source, target, constant)) < 1e-12
    assert np.nanmin(reprojection(a, b, source, target, constant+.25)) > 1
    assert np.isnan(reprojection(a, a, source, source, constant)).all()
    missing = constant.copy()
    missing[:24] = np.nan
    assert depth_metrics(missing, constant)["coverage"] == 0.5


def test_free_space_masks_order_threshold_and_support():
    reference = np.array([2., 2., np.nan])
    alpha = np.array([[.7, 0], [.7, .4], [.7, .6]])
    out, _, _ = composite(np.array([2., 1.]), alpha, reference, .1)
    assert np.allclose(out[:2], [0, .4])
    assert np.isnan(out[2])
    out, _, _ = composite(np.array([2., 1.]), alpha, reference, 1.01)
    assert np.allclose(out[:2], 0)
    metrics, _ = injection_fixture()
    assert metrics["clean_opacity"]["mean"] == 0 and metrics["injected_opacity"]["mean"] > 0
    assert metrics["false_negative"] == 1 and metrics["assessed"][-2:] == [False, False]
