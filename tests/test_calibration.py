"""Calibration and geometry tests (synthetic data with known ground truth)."""
import cv2
import numpy as np
import pytest

from src.calibration import (Region, contact_points, fit_calibration, fit_vanishing_point_calibration,
                             rectifying_homography, similarity_from_two_points, validate_parallel_lines,
                             vanishing_point)
from src.geometry import (DegenerateConfigurationError, apply_homography, compose, dlt_homography,
                          preserves_orientation, reprojection_errors)

RNG = np.random.default_rng(0)
H_TRUE = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [2e-4, 5e-4, 1.0]])


def test_dlt_recovers_known_homography_exactly():
    src = RNG.uniform(0, 1000, (12, 2))
    dst, _ = apply_homography(H_TRUE, src)
    H = dlt_homography(src, dst)
    assert np.allclose(H, H_TRUE, atol=1e-8)


def test_dlt_matches_opencv_least_squares_with_noise():
    src = RNG.uniform(0, 1000, (40, 2))
    dst = apply_homography(H_TRUE, src)[0] + RNG.normal(0, 0.5, (40, 2))
    ours = dlt_homography(src, dst)
    cv, _ = cv2.findHomography(src, dst, 0)
    probe = RNG.uniform(0, 1000, (50, 2))
    # algebraic (ours) vs OpenCV's refined solution: mapped points agree to sub-pixel
    assert np.max(np.linalg.norm(apply_homography(ours, probe)[0] - apply_homography(cv, probe)[0], axis=1)) < 0.5


@pytest.mark.parametrize("src", [
    np.array([[0, 0], [1, 0], [2, 0]], float),                    # fewer than 4
    np.array([[0, 0], [1, 1], [2, 2], [3, 3]], float),            # all collinear
    np.array([[0, 0], [1, 0], [1, 1], [1, 1]], float),            # duplicate
    np.array([[0, 0], [1, 0], [1, np.nan], [0, 1]], float),       # NaN
    np.array([[0, 0], [1, 0], [2, 0], [0, 1]], float),            # 3 of 4 collinear
])
def test_degenerate_correspondences_are_rejected(src):
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)[:len(src)]
    with pytest.raises(DegenerateConfigurationError):
        dlt_homography(src, dst)


def test_fit_calibration_rejects_reflection():
    img = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    with pytest.raises(DegenerateConfigurationError):
        fit_calibration(img, img[:, ::-1])                       # swapping axes mirrors the plane


def test_fit_calibration_four_points_has_zero_redundancy():
    img = np.array([[0, 0], [100, 0], [110, 90], [-5, 100]], float)
    out = fit_calibration(img, [[0, 0], [1, 0], [1, 1], [0, 1]])
    assert out["dof_redundancy"] == 0 and out["reprojection_error_plane"]["max"] < 1e-9


def test_apply_homography_flags_points_beyond_horizon():
    H = np.array([[1, 0, 0], [0, 1, 0], [0, 0.01, 1.0]])        # line at infinity: y = -100
    pts, valid = apply_homography(H, np.array([[0, 0], [0, 50], [0, -100], [0, -300]], float))
    assert valid.tolist() == [True, True, False, False] and np.isnan(pts[2:]).all()


def test_compose_applies_rightmost_first():
    A = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1.0]]); B = np.array([[1, 0, 5], [0, 1, 0], [0, 0, 1.0]])
    p = apply_homography(compose(A, B), np.array([[1.0, 1.0]]))[0][0]
    assert np.allclose(p, [12, 2])                               # translate then scale


# ---- synthetic camera for the vanishing-point method --------------------------------
F, PP, W, H_IMG = 1000.0, (960.0, 540.0), 1920, 1080


def project_ground(XZ, pitch_deg=35.0, height=10.0):
    """Level camera (x right, y down, z forward) pitched down; ground plane y = height."""
    t = np.radians(pitch_deg)
    R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])  # camera axes in level coords
    P = np.c_[XZ[:, 0], np.full(len(XZ), height), XZ[:, 1]] @ R.T
    return np.c_[F * P[:, 0] / P[:, 2] + PP[0], F * P[:, 1] / P[:, 2] + PP[1]]


def test_vanishing_point_rectification_keeps_squares_square():
    # lines X = -4 and X = 3 along Z (parallel on the ground) -> vanishing point -> horizon
    l1 = project_ground(np.array([[-4.0, 8], [-4.0, 30]])); l2 = project_ground(np.array([[3.0, 8], [3.0, 30]]))
    vp, dist = vanishing_point([l1, l2])
    assert vp[1] < PP[1] and max(dist) < 1e-6
    ref = project_ground(np.array([[0.0, 20], [0.0, 10]]))       # far point -> (0,0), near -> (0,1)
    cal = {"parallel_lines_px": [l1.tolist(), l2.tolist()], "focal_px": F, "principal_point_px": list(PP),
           "reference_points_px": ref.tolist(), "reference_points_plane": [[0, 0], [0, 1]]}
    out = fit_vanishing_point_calibration(cal, (W, H_IMG))
    Hc = np.array(out["H_cal"])
    # unit squares on the ground must map to congruent squares (side 0.1 nu, since 1 nu = 10 m)
    for x0, z0 in [(-3, 9), (2, 14), (0, 25)]:
        sq = project_ground(np.array([[x0, z0], [x0 + 1, z0], [x0 + 1, z0 + 1], [x0, z0 + 1]], float))
        q = apply_homography(Hc, sq)[0]
        sides = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
        assert np.allclose(sides, 0.1, atol=1e-6)
        assert abs(np.dot(q[1] - q[0], q[3] - q[0])) < 1e-9     # right angle


def test_wrong_focal_length_distorts_shape_but_preserves_incidence():
    l1 = project_ground(np.array([[-4.0, 8], [-4.0, 30]])); l2 = project_ground(np.array([[3.0, 8], [3.0, 30]]))
    vp, _ = vanishing_point([l1, l2])
    Hr = rectifying_homography(1300.0, PP, vp[1])              # 30 % focal error
    sq = project_ground(np.array([[0, 10], [1, 10], [1, 11], [0, 11]], float))
    q = apply_homography(Hr, sq)[0]; s = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    assert abs(s[0] / s[1] - 1) > 0.05                          # aspect is now wrong ...
    assert preserves_orientation(Hr, sq)                        # ... but no fold-over


def test_parallel_line_validation_reports_spread():
    Hc = np.eye(3)
    rep = validate_parallel_lines(Hc, {"g": [[[0, 0], [10, 0]], [[0, 5], [10, 6]]]}, {"g": 0.0})
    assert 5.0 < rep["g"]["max_pairwise_dev_deg"] < 6.0


def test_similarity_from_two_points():
    S = similarity_from_two_points((10, 10), (10, 30), (0, 0), (0, 1))
    p = apply_homography(S, np.array([[10, 10], [10, 30], [30, 10]], float))[0]
    assert np.allclose(p, [[0, 0], [0, 1], [1, 0]])            # (0,20)->(0,1) so (20,0)->(1,0): no reflection
    with pytest.raises(DegenerateConfigurationError):
        similarity_from_two_points((1, 1), (1, 1), (0, 0), (0, 1))


def test_contact_points_modes():
    b = np.array([[10, 20, 30, 60]], float)
    assert contact_points(b, "bottom_center").tolist() == [[20, 60]]
    assert contact_points(b, "center").tolist() == [[20, 40]]
    with pytest.raises(ValueError):
        contact_points(b, "top")


def test_region_roi_and_exclusions():
    r = Region([[0, 0], [100, 0], [100, 100], [0, 100]], [[[40, 40], [60, 40], [60, 60], [40, 60]]])
    got = r.contains(np.array([[10, 10], [50, 50], [150, 10], [np.nan, 5]], float))
    assert got.tolist() == [True, False, False, False]


def test_reprojection_error_inf_for_invalid_points():
    H = np.array([[1, 0, 0], [0, 1, 0], [0, 0.01, 1.0]])
    src = np.array([[0, 0], [0, 10], [0, -200]], float)       # majority of points in front of the horizon
    e = reprojection_errors(H, src, apply_homography(H, src[:2])[0].tolist() + [[0, 0]])
    assert e[0] == 0 and e[1] < 1e-12 and np.isinf(e[2])
