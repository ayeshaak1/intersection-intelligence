"""Registration tests on a synthetic textured scene with a known warp."""
import cv2
import numpy as np

from src.registration import Registrar, RegistrationParams, build_static_mask, validate_homography

W, H = 960, 540


def textured_scene(seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 90, np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, W), rng.integers(0, H)
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(3, 20)), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


PARAMS = RegistrationParams(scale=0.5, n_features=3000, min_inliers=50, min_inlier_ratio=0.25)


def test_recovers_known_warp():
    ref = textured_scene()
    G = np.array([[1.02, 0.01, 12.0], [-0.015, 0.99, -8.0], [1e-5, -2e-5, 1.0]])   # ref -> frame
    frame = cv2.warpPerspective(ref, G, (W, H))
    rec = Registrar(ref, np.zeros((0, 4)), PARAMS).estimate(frame, np.zeros((0, 4)))
    assert rec["status"] == "ok", rec["reason"]
    Hreg = np.array(rec["H_reg"])                                    # frame -> ref, should be G^-1
    probe = np.array([[100, 100], [800, 120], [480, 270], [150, 450]], float)
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(probe[None], G), Hreg)[0]
    assert np.max(np.linalg.norm(back - probe, axis=1)) < 1.5         # pixels
    assert rec["residual_px_median"] < 1.5


def test_failure_never_returns_identity():
    ref = textured_scene(1)
    other = textured_scene(2)                                        # unrelated image
    rec = Registrar(ref, np.zeros((0, 4)), PARAMS).estimate(other, np.zeros((0, 4)))
    assert rec["status"] == "failed" and rec["H_reg"] is None and rec["reason"]


def test_blank_frame_fails_with_reason():
    rec = Registrar(textured_scene(), np.zeros((0, 4)), PARAMS).estimate(np.zeros((H, W, 3), np.uint8), np.zeros((0, 4)))
    assert rec["status"] == "failed" and rec["H_reg"] is None and rec["reason"] == "too_few_keypoints"


def test_static_mask_excludes_boxes_and_polygons():
    m = build_static_mask((100, 200), np.array([[10, 10, 30, 30]]), 2, [[[100, 50], [150, 50], [150, 90], [100, 90]]])
    assert m[20, 20] == 0 and m[9, 9] == 0 and m[5, 5] == 255          # box + margin masked
    assert m[70, 120] == 0 and m[70, 190] == 255


def test_validate_homography_gates():
    p = RegistrationParams()
    assert validate_homography(np.eye(3), W, H, p)[0]
    assert validate_homography(None, W, H, p)[1] == "no_homography"
    assert validate_homography(np.diag([1.5, 1.5, 1.0]), W, H, p)[1] == "implausible_scale_change"
    T = np.array([[1, 0, 400.0], [0, 1, 0], [0, 0, 1]])
    assert validate_homography(T, W, H, p)[1] == "implausible_corner_shift"
    P = np.array([[1, 0, 0], [0, 1, 0], [0, -0.003, 1.0]])           # horizon crosses the image
    assert validate_homography(P, W, H, p)[1] == "corner_maps_to_infinity"
