"""Box geometry primitives.

Everything downstream (detectors, tracker, drawing) speaks one dialect:
an axis-aligned box in **absolute pixel coordinates**, ``(x1, y1, x2, y2)``,
top-left origin, ``x2 > x1`` and ``y2 > y1``.

Keeping this in a single module means the tracker never has to guess whether a
detector handed it normalised coords, xywh, or cxcywh -- the adapter at the
detector boundary is the only place that conversion happens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

__all__ = [
    "Detection",
    "iou_matrix",
    "nms",
    "clip_boxes",
    "expand_box",
    "xyxy_to_z",
    "z_to_xyxy",
]


@dataclass(slots=True)
class Detection:
    """A single face detection in one frame.

    Attributes
    ----------
    xyxy:
        Absolute pixel box ``(x1, y1, x2, y2)``.
    score:
        Detector confidence in ``[0, 1]``.
    label:
        Class name. Always ``"face"`` here, but kept so the same pipeline can be
        pointed at a multi-class detector without a schema change.
    landmarks:
        Optional ``(N, 2)`` array of keypoints (eyes, nose, mouth corners).
        BlazeFace and RetinaFace both give these away for free; YOLO does not.
    """

    xyxy: np.ndarray
    score: float
    label: str = "face"
    landmarks: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32).reshape(4)

    @property
    def width(self) -> float:
        return float(self.xyxy[2] - self.xyxy[0])

    @property
    def height(self) -> float:
        return float(self.xyxy[3] - self.xyxy[1])

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)


@dataclass(slots=True)
class FrameResult:
    """Per-frame output record. Serialised straight to the JSON sidecar."""

    frame_index: int
    timestamp_ms: float
    detections: list[Detection] = field(default_factory=list)
    tracks: list[dict] = field(default_factory=list)
    detect_ms: float = 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised pairwise IoU.

    Parameters
    ----------
    a: ``(N, 4)`` xyxy
    b: ``(M, 4)`` xyxy

    Returns
    -------
    ``(N, M)`` IoU in ``[0, 1]``. Empty inputs give a correctly-shaped empty
    array rather than an exception -- the tracker calls this on frames with zero
    detections constantly.
    """
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    # Broadcast to (N, M, ...) and take the intersection rectangle.
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def nms(dets: Iterable[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Greedy non-maximum suppression.

    Most modern detectors NMS internally, so this is a safety net for two cases:
    (1) the ensemble backend, which unions boxes from two models, and
    (2) tiled/upscaled inference, where the same face is found in two tiles.
    """
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    keep: list[Detection] = []
    for det in dets:
        if not keep:
            keep.append(det)
            continue
        ious = iou_matrix(det.xyxy[None, :], np.stack([k.xyxy for k in keep]))[0]
        if float(ious.max()) < iou_threshold:
            keep.append(det)
    return keep


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clamp boxes to the frame. Detectors near the border routinely emit
    negative coords; drawing those silently corrupts the output frame."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width - 1)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height - 1)
    return boxes


def expand_box(xyxy: np.ndarray, ratio: float, width: int, height: int) -> np.ndarray:
    """Grow a box by ``ratio`` on every side, clipped to the frame.

    BlazeFace returns a tight crop around the facial features; a small expansion
    makes the drawn box read as "a face" rather than "a pair of eyes".
    """
    x1, y1, x2, y2 = np.asarray(xyxy, dtype=np.float32)
    dw, dh = (x2 - x1) * ratio, (y2 - y1) * ratio
    return clip_boxes(
        np.array([x1 - dw, y1 - dh, x2 + dw, y2 + dh], dtype=np.float32),
        width,
        height,
    )[0]


def xyxy_to_z(xyxy: np.ndarray) -> np.ndarray:
    """xyxy -> Kalman measurement ``[cx, cy, s, r]``.

    ``s`` is scale (area) and ``r`` is aspect ratio. This is the SORT
    parameterisation: it lets a face move and grow smoothly while the aspect
    ratio stays near-constant, which is exactly how faces behave in video.
    """
    x1, y1, x2, y2 = np.asarray(xyxy, dtype=np.float32)
    w = max(float(x2 - x1), 1e-6)
    h = max(float(y2 - y1), 1e-6)
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w * h, w / h], dtype=np.float32).reshape(4, 1)


def z_to_xyxy(z: np.ndarray) -> np.ndarray:
    """Inverse of :func:`xyxy_to_z`, guarding against a negative scale that a
    diverging Kalman state can produce."""
    cx, cy, s, r = np.asarray(z, dtype=np.float32).reshape(4)[:4]
    s = max(float(s), 1e-6)
    r = max(float(r), 1e-6)
    w = float(np.sqrt(s * r))
    h = s / max(w, 1e-6)
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)
