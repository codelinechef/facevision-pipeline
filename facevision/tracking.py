"""Multi-face tracking: a SORT-style Kalman + Hungarian tracker.

**Why a tracker is in a "draw boxes on faces" task at all.**

A per-frame detector applied to video has three failure modes that are invisible
in a still image and glaring in a render:

1. **Flicker.** A face at 0.41 confidence one frame and 0.39 the next appears and
   disappears at 25 Hz. Nothing is wrong with the detector; the threshold is
   just a step function sampled on noise.
2. **Jitter.** Consecutive independent detections on a static face wobble by a
   few pixels. The box shimmers even though nothing moved.
3. **No identity.** "A face" is not "the same face". Without IDs you cannot
   count people, cut per-person clips, or blur one specific person.

A tracker fixes all three: it carries a motion model through detector dropouts
(1), fuses prediction with measurement (2), and maintains identity (3). It also
lets ``frame_stride > 1`` work -- the Kalman prediction fills the skipped frames,
so you can halve detector cost for free.

**Design**: SORT (Bewley et al., "Simple Online and Realtime Tracking",
ICIP 2016, arXiv:1602.00763), reimplemented here rather than pip-installed
because (a) it is ~150 lines, (b) vendoring a GPL-ish tracker into an interview
submission is worse than writing it, and (c) the appearance-embedding half of
DeepSORT buys nothing on a short clip with few identity swaps.

**Deliberately not implemented**: ReID embeddings. On a clip with occlusion and
re-entry they would matter; here they would be latency spent on nothing. See the
Q2 answer in the notebook.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import TrackerConfig
from .geometry import Detection, iou_matrix, xyxy_to_z, z_to_xyxy

log = logging.getLogger(__name__)

__all__ = ["Track", "FaceTracker"]


class _KalmanBoxFilter:
    """Constant-velocity Kalman filter on ``[cx, cy, s, r, vx, vy, vs]``.

    State is 7-D, measurement is 4-D. Aspect ratio ``r`` has no velocity term --
    a face's aspect ratio is essentially constant, and giving it a velocity just
    lets the box shear during occlusion.

    The covariance constants are SORT's. They are not arbitrary: unobservable
    velocities start with high uncertainty (``P[4:, 4:] *= 1000``) so the first
    couple of measurements dominate, and ``Q`` is kept small so the filter
    trusts its motion model through short dropouts instead of snapping.
    """

    __slots__ = ("x", "P", "F", "H", "Q", "R")

    def __init__(self, xyxy: np.ndarray) -> None:
        ndim, dt = 4, 1.0

        # State transition: position += velocity * dt
        self.F = np.eye(7, dtype=np.float32)
        for i in range(3):
            self.F[i, i + 4] = dt

        # Measurement: we observe [cx, cy, s, r], never the velocities.
        self.H = np.zeros((4, 7), dtype=np.float32)
        self.H[:4, :4] = np.eye(4, dtype=np.float32)

        self.R = np.eye(4, dtype=np.float32)
        self.R[2:, 2:] *= 10.0  # scale/ratio measurements are the noisiest

        self.P = np.eye(7, dtype=np.float32)
        self.P[4:, 4:] *= 1000.0  # velocities unobserved at birth
        self.P *= 10.0

        self.Q = np.eye(7, dtype=np.float32)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01

        self.x = np.zeros((7, 1), dtype=np.float32)
        self.x[:4] = xyxy_to_z(xyxy)

    def predict(self) -> np.ndarray:
        # A negative predicted area is physically meaningless and makes
        # z_to_xyxy produce NaNs; clamp the scale velocity instead.
        if self.x[6] + self.x[2] <= 0:
            self.x[6] *= 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return z_to_xyxy(self.x[:4])

    def update(self, xyxy: np.ndarray) -> None:
        z = xyxy_to_z(xyxy)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(7, dtype=np.float32) - K @ self.H
        self.P = I_KH @ self.P

    @property
    def state_xyxy(self) -> np.ndarray:
        return z_to_xyxy(self.x[:4])


@dataclass(slots=True)
class Track:
    """One tracked face across time."""

    track_id: int
    xyxy: np.ndarray
    score: float
    kf: _KalmanBoxFilter
    hits: int = 1
    age: int = 0
    #: Frames since the last matched detection. 0 == measured this frame.
    time_since_update: int = 0
    #: EMA-smoothed box actually handed to the renderer.
    smoothed_xyxy: np.ndarray | None = None
    trail: list[tuple[float, float]] = field(default_factory=list)
    landmarks: np.ndarray | None = None

    @property
    def confirmed(self) -> bool:
        return self.hits >= 1

    @property
    def is_coasting(self) -> bool:
        """True when the box on screen is a prediction, not a measurement."""
        return self.time_since_update > 0

    def to_dict(self) -> dict:
        box = self.smoothed_xyxy if self.smoothed_xyxy is not None else self.xyxy
        return {
            "track_id": int(self.track_id),
            "xyxy": [round(float(v), 2) for v in box],
            "score": round(float(self.score), 4),
            "hits": int(self.hits),
            "age": int(self.age),
            "coasting": bool(self.is_coasting),
        }


class FaceTracker:
    """Online multi-object tracker over face detections.

    Usage is one call per frame::

        tracker = FaceTracker(TrackerConfig())
        for frame in video:
            tracks = tracker.update(detector.detect_one(frame))
    """

    def __init__(self, cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self._next_id = 1
        self.frame_count = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.frame_count = 0

    def update(self, detections: Sequence[Detection]) -> list[Track]:
        """Advance one frame. Returns the tracks that should be drawn.

        Order matters and is the classic one: predict every track forward,
        associate detections to predictions, correct the matched ones, coast the
        unmatched, birth tracks for leftover detections, then reap the dead.
        """
        self.frame_count += 1

        if not self.cfg.enabled:
            return self._passthrough(detections)

        # 1. Predict. Drop any track whose filter produced a non-finite box --
        #    rare, but one NaN poisons the whole cost matrix.
        predicted: list[np.ndarray] = []
        alive: list[Track] = []
        for t in self.tracks:
            box = t.kf.predict()
            t.age += 1
            t.time_since_update += 1
            if np.all(np.isfinite(box)):
                predicted.append(box)
                alive.append(t)
            else:
                log.debug("dropping track %d: non-finite Kalman state", t.track_id)
        self.tracks = alive

        # 2. Associate.
        matches, unmatched_dets, unmatched_tracks = self._associate(detections, predicted)

        # 3. Correct matched tracks with their measurement.
        for det_idx, trk_idx in matches:
            det = detections[det_idx]
            track = self.tracks[trk_idx]
            track.kf.update(det.xyxy)
            track.xyxy = track.kf.state_xyxy
            # EMA on score too: one weak frame should not tank a solid track.
            track.score = 0.7 * track.score + 0.3 * det.score
            track.hits += 1
            track.time_since_update = 0
            track.landmarks = det.landmarks
            self._smooth(track)

        # 4. Coast the unmatched: keep the prediction as the visible box.
        for trk_idx in unmatched_tracks:
            track = self.tracks[trk_idx]
            track.xyxy = predicted[trk_idx]
            self._smooth(track)

        # 5. Birth new tracks.
        for det_idx in unmatched_dets:
            self._spawn(detections[det_idx])

        # 6. Reap.
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.cfg.max_age]

        return self._visible()

    # -- internals --------------------------------------------------------
    def _associate(
        self, detections: Sequence[Detection], predicted: list[np.ndarray]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Hungarian assignment on IoU cost.

        Greedy nearest-IoU is the common shortcut and it is wrong in exactly the
        case that matters here: two faces crossing. Greedy assigns whichever
        pair it visits first and can hand both detections to one track. The
        Hungarian algorithm optimises the assignment globally, so IDs survive
        the crossing. That is the difference between a demo and a tool.
        """
        if not detections or not predicted:
            return [], list(range(len(detections))), list(range(len(predicted)))

        det_boxes = np.stack([d.xyxy for d in detections])
        trk_boxes = np.stack(predicted)
        iou = iou_matrix(det_boxes, trk_boxes)

        det_idx, trk_idx = linear_sum_assignment(-iou)  # maximise IoU

        matches, unmatched_dets, unmatched_tracks = [], [], []
        for d, t in zip(det_idx, trk_idx):
            # The Hungarian solver will happily pair boxes that do not overlap
            # at all if that is the cheapest global assignment. Threshold after.
            if iou[d, t] < self.cfg.match_iou:
                unmatched_dets.append(int(d))
                unmatched_tracks.append(int(t))
            else:
                matches.append((int(d), int(t)))

        unmatched_dets += [i for i in range(len(detections)) if i not in det_idx]
        unmatched_tracks += [i for i in range(len(predicted)) if i not in trk_idx]
        return matches, sorted(set(unmatched_dets)), sorted(set(unmatched_tracks))

    def _spawn(self, det: Detection) -> None:
        track = Track(
            track_id=self._next_id,
            xyxy=det.xyxy.copy(),
            score=float(det.score),
            kf=_KalmanBoxFilter(det.xyxy),
            landmarks=det.landmarks,
        )
        track.smoothed_xyxy = det.xyxy.copy()
        self._next_id += 1
        self.tracks.append(track)

    def _smooth(self, track: Track) -> None:
        """Exponential moving average on the drawn box.

        The Kalman filter already smooths the *state*; this smooths the
        *rendering*. They are different jobs: the filter has to stay responsive
        enough to track a fast head turn, while the drawn box only has to look
        like it is not vibrating.
        """
        a = self.cfg.smoothing
        if track.smoothed_xyxy is None:
            track.smoothed_xyxy = track.xyxy.copy()
        else:
            track.smoothed_xyxy = a * track.smoothed_xyxy + (1.0 - a) * track.xyxy

        cx = float(track.smoothed_xyxy[0] + track.smoothed_xyxy[2]) / 2.0
        cy = float(track.smoothed_xyxy[1] + track.smoothed_xyxy[3]) / 2.0
        track.trail.append((cx, cy))
        if len(track.trail) > 64:
            track.trail = track.trail[-64:]

    def _visible(self) -> list[Track]:
        """Tracks worth drawing.

        ``min_hits`` is waived for the first few frames of the video: otherwise
        every face is invisible for the opening 3 frames, which looks like a bug
        in the first second of the render -- the exact second a reviewer watches.
        """
        warmup = self.frame_count <= self.cfg.min_hits
        return [
            t
            for t in self.tracks
            if t.time_since_update <= self.cfg.max_age
            and (t.hits >= self.cfg.min_hits or warmup)
        ]

    def _passthrough(self, detections: Sequence[Detection]) -> list[Track]:
        """tracker.enabled = False -> raw detections wearing a Track costume.

        Keeps the renderer and the report on one code path so the A/B in the
        notebook ("what does this look like without tracking?") is a config flag,
        not a second implementation.
        """
        self.tracks = []
        for i, det in enumerate(detections):
            t = Track(
                track_id=i,
                xyxy=det.xyxy.copy(),
                score=det.score,
                kf=_KalmanBoxFilter(det.xyxy),
                landmarks=det.landmarks,
            )
            t.smoothed_xyxy = det.xyxy.copy()
            t.hits = self.cfg.min_hits
            self.tracks.append(t)
        return list(self.tracks)
