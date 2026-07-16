"""Geometry tests.

These target the edge cases that produce *silent* corruption rather than a
stack trace: an IoU of NaN, a box that grew past the frame edge, a Kalman
round-trip that drifts. Bugs here do not crash -- they just put boxes in the
wrong place, which is far more expensive to notice.
"""

import numpy as np
import pytest

from facevision.geometry import (
    Detection, clip_boxes, expand_box, iou_matrix, nms, xyxy_to_z, z_to_xyxy,
)


def test_iou_identical_boxes_is_one():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[50, 50, 60, 60]], dtype=np.float32)
    assert iou_matrix(a, b)[0, 0] == pytest.approx(0.0)


def test_iou_half_overlap():
    # Two 10x10 boxes overlapping in a 5x10 strip: 50 / (100+100-50) = 1/3.
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[5, 0, 15, 10]], dtype=np.float32)
    assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3, abs=1e-5)


def test_iou_empty_input_returns_shaped_empty():
    # The tracker hits this on every frame with no detections.
    out = iou_matrix(np.zeros((0, 4)), np.array([[0, 0, 1, 1]]))
    assert out.shape == (0, 1)


def test_iou_degenerate_box_does_not_nan():
    a = np.array([[5, 5, 5, 5]], dtype=np.float32)  # zero area
    b = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert np.isfinite(iou_matrix(a, b)).all()


def test_iou_matrix_shape():
    a = np.random.rand(3, 4) * 10
    a[:, 2:] += 10
    b = np.random.rand(5, 4) * 10
    b[:, 2:] += 10
    assert iou_matrix(a, b).shape == (3, 5)


def test_nms_suppresses_duplicate_and_keeps_best():
    dets = [
        Detection(np.array([0, 0, 10, 10]), 0.9),
        Detection(np.array([1, 1, 11, 11]), 0.6),   # ~same face, weaker
        Detection(np.array([50, 50, 60, 60]), 0.8),  # different face
    ]
    kept = nms(dets, 0.45)
    assert len(kept) == 2
    assert kept[0].score == pytest.approx(0.9)


def test_nms_empty():
    assert nms([], 0.5) == []


def test_clip_boxes_clamps_to_frame():
    out = clip_boxes(np.array([[-20, -20, 500, 500]]), 100, 80)
    assert out.tolist() == [[0.0, 0.0, 99.0, 79.0]]


def test_expand_box_grows_and_clips():
    out = expand_box(np.array([10, 10, 20, 20]), 0.5, 100, 100)
    assert out.tolist() == [5.0, 5.0, 25.0, 25.0]
    edge = expand_box(np.array([0, 0, 10, 10]), 1.0, 100, 100)
    assert edge[0] == 0.0 and edge[1] == 0.0  # clipped, not negative


def test_kalman_measurement_roundtrip_is_lossless():
    box = np.array([12.0, 30.0, 58.0, 90.0], dtype=np.float32)
    np.testing.assert_allclose(z_to_xyxy(xyxy_to_z(box)), box, atol=1e-3)


def test_z_to_xyxy_survives_negative_scale():
    # A diverging filter can produce s < 0; it must not emit NaN into the render.
    out = z_to_xyxy(np.array([10, 10, -5, 1], dtype=np.float32))
    assert np.all(np.isfinite(out))


def test_detection_properties():
    d = Detection(np.array([0, 0, 10, 20]), 0.5)
    assert (d.width, d.height, d.area) == (10.0, 20.0, 200.0)
    assert d.center == (5.0, 10.0)


def test_detection_coerces_list_input():
    d = Detection([0, 0, 4, 4], 0.5)
    assert isinstance(d.xyxy, np.ndarray) and d.xyxy.dtype == np.float32
