"""Tracker tests.

Each test encodes one claim made in the notebook's write-up. If the claim
"the tracker rides through a detector dropout" is worth making, it is worth
having a test that fails when it stops being true.
"""

import numpy as np
import pytest

from facevision.config import TrackerConfig
from facevision.geometry import Detection
from facevision.tracking import FaceTracker


def det(x1, y1, x2, y2, score=0.9):
    return Detection(np.array([x1, y1, x2, y2], dtype=np.float32), score)


@pytest.fixture
def tracker():
    return FaceTracker(TrackerConfig(min_hits=1, max_age=5, smoothing=0.0))


def test_single_face_keeps_one_stable_id(tracker):
    ids = set()
    for i in range(20):
        tracks = tracker.update([det(100 + i, 100, 150 + i, 160)])
        ids.update(t.track_id for t in tracks)
    assert ids == {1}, "a single face moving smoothly must not spawn new IDs"


def test_two_faces_get_distinct_ids(tracker):
    tracks = tracker.update([det(0, 0, 50, 50), det(300, 300, 350, 350)])
    for _ in range(3):
        tracks = tracker.update([det(0, 0, 50, 50), det(300, 300, 350, 350)])
    assert len({t.track_id for t in tracks}) == 2


def test_track_coasts_through_a_detector_dropout(tracker):
    """The headline claim: a missed detection must not blank the box."""
    for _ in range(5):
        tracker.update([det(100, 100, 150, 150)])

    tracks = tracker.update([])  # detector misses this frame
    assert len(tracks) == 1
    assert tracks[0].is_coasting
    assert tracks[0].track_id == 1


def test_track_dies_after_max_age(tracker):
    for _ in range(5):
        tracker.update([det(100, 100, 150, 150)])
    for _ in range(tracker.cfg.max_age + 2):
        tracks = tracker.update([])
    assert tracks == [], "a face that left frame must not leave a ghost box"


def test_min_hits_suppresses_one_frame_false_positive():
    t = FaceTracker(TrackerConfig(min_hits=3, max_age=5))
    # Warm past the startup grace window, which intentionally waives min_hits.
    for _ in range(4):
        t.update([det(0, 0, 30, 30)])

    blip = t.update([det(0, 0, 30, 30), det(500, 500, 540, 540)])
    assert 500 not in [tr.xyxy[0] for tr in blip], "a 1-frame blip must not be drawn"


def test_ids_survive_two_faces_crossing():
    """Hungarian vs greedy: the case that justifies scipy as a dependency.

    Two faces converge, meet, and separate. Greedy nearest-IoU can hand both
    detections to one track at the crossing; the optimal assignment does not.
    """
    t = FaceTracker(TrackerConfig(min_hits=1, max_age=5, smoothing=0.0))
    left_id = right_id = None
    for step in range(12):
        a = 100 + step * 12   # moving right
        b = 220 - step * 12   # moving left
        tracks = t.update([det(a, 100, a + 60, 160), det(b, 100, b + 60, 160)])
        if step == 0:
            left_id = min(tr.track_id for tr in tracks)
            right_id = max(tr.track_id for tr in tracks)
    assert {tr.track_id for tr in tracks} == {left_id, right_id}
    assert len(tracks) == 2


def test_smoothing_reduces_jitter_versus_raw():
    """EMA smoothing must measurably reduce frame-to-frame box movement."""
    noisy = [det(100 + (i % 2) * 8, 100, 160 + (i % 2) * 8, 160) for i in range(30)]

    def total_movement(smoothing):
        t = FaceTracker(TrackerConfig(min_hits=1, smoothing=smoothing))
        prev, moved = None, 0.0
        for d in noisy:
            tr = t.update([d])[0]
            box = tr.smoothed_xyxy
            if prev is not None:
                moved += float(np.abs(box - prev).sum())
            prev = box.copy()
        return moved

    assert total_movement(0.8) < total_movement(0.0)


def test_disabled_tracker_passes_detections_through():
    t = FaceTracker(TrackerConfig(enabled=False))
    tracks = t.update([det(0, 0, 10, 10), det(20, 20, 30, 30)])
    assert len(tracks) == 2
    assert t.update([]) == []  # no memory when disabled


def test_reset_clears_state(tracker):
    tracker.update([det(0, 0, 10, 10)])
    tracker.reset()
    assert tracker.tracks == [] and tracker.frame_count == 0
    assert tracker.update([det(0, 0, 10, 10)])[0].track_id == 1


def test_no_detections_ever_is_safe(tracker):
    for _ in range(10):
        assert tracker.update([]) == []


def test_track_boxes_stay_finite_under_erratic_motion(tracker):
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = float(rng.integers(0, 400))
        for t in tracker.update([det(x, x, x + 40, x + 40)]):
            assert np.all(np.isfinite(t.xyxy))
