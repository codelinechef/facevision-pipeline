"""MediaPipe BlazeFace backend -- the default.

Why this is the default rather than the flashier option:

* It is a ~1.5 MB single-shot detector designed for mobile GPUs. On a Colab CPU
  it clears real-time on 1080p, so the pipeline is demonstrable without a GPU
  allocation -- which matters when a reviewer runs the notebook on whatever
  runtime they happen to get.
* It returns 6 keypoints (eyes, ears, nose, mouth) for free, which gives the
  renderer something to draw and a downstream alignment step something to use.
* It is genuinely SOTA-adjacent for *frontal, in-focus* faces, which is the
  regime this video is in.

Its known weakness -- profile and heavily-occluded faces -- is precisely what
the tracker in ``facevision.tracking`` is there to paper over, and what the YOLO
backend is there to beat if accuracy matters more than latency.

MediaPipe shipped two Python APIs. 0.10.x moved to the Tasks API and requires an
explicit ``.tflite`` bundle; <=0.9 exposed ``mp.solutions.face_detection`` with
the model vendored in the wheel. Both are supported here, because "works on the
reviewer's mediapipe version" is a feature.

Reference: Bazarevsky et al., "BlazeFace: Sub-millisecond Neural Face Detection
on Mobile GPUs", CVPR Workshops 2019. arXiv:1907.05047
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np

from ..geometry import Detection
from .base import FaceDetector, register

log = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_CACHE_DIR = Path(os.environ.get("FACEVISION_CACHE", Path.home() / ".cache" / "facevision"))


def _fetch_model() -> Path:
    """Download the BlazeFace bundle once and cache it.

    Downloads to a temp name and renames on success: a half-written .tflite that
    looks complete is a much worse failure than a missing one, and two notebook
    cells racing the same download is not hypothetical.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = _CACHE_DIR / "blaze_face_short_range.tflite"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(".tflite.part")
    log.info("downloading BlazeFace weights -> %s", dst)
    urllib.request.urlretrieve(_MODEL_URL, tmp)
    tmp.replace(dst)
    return dst


@register("blazeface")
class BlazeFaceDetector(FaceDetector):
    model_name = "MediaPipe BlazeFace (short-range)"

    def _setup(self) -> None:
        import mediapipe as mp

        self._mode = "tasks" if not hasattr(mp, "solutions") else "legacy"
        # Prefer the modern API when both exist; the legacy path is a fallback.
        if hasattr(mp, "tasks"):
            try:
                self._setup_tasks(mp)
                self._mode = "tasks"
                return
            except Exception as exc:  # pragma: no cover - env dependent
                if not hasattr(mp, "solutions"):
                    raise
                log.warning("Tasks API unavailable (%s); falling back to mp.solutions", exc)
        self._setup_legacy(mp)
        self._mode = "legacy"

    def _setup_tasks(self, mp) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = str(_fetch_model())
        opts = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            # Threshold at 0 and let base.detect() apply cfg.score_threshold, so
            # the knob lives in exactly one place for every backend.
            min_detection_confidence=0.0,
        )
        self._detector = vision.FaceDetector.create_from_options(opts)
        self._mp = mp

    def _setup_legacy(self, mp) -> None:  # pragma: no cover - old mediapipe only
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=self.cfg.extra.get("model_selection", 1),
            min_detection_confidence=0.0,
        )
        self._mp = mp

    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        # BlazeFace is single-image; the loop is the batch. Kept behind the same
        # batched signature so the pipeline never special-cases a backend.
        return [self._infer_one(f) for f in frames]

    def _infer_one(self, frame_bgr: np.ndarray) -> list[Detection]:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]

        if self._mode == "tasks":
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._detector.detect(image)
            return [self._from_tasks(d, w, h) for d in result.detections]

        result = self._detector.process(rgb)  # pragma: no cover
        if not result.detections:
            return []
        return [self._from_legacy(d, w, h) for d in result.detections]

    @staticmethod
    def _from_tasks(det, w: int, h: int) -> Detection:
        """Tasks API: bounding_box is absolute pixels, keypoints are normalised.

        That asymmetry is real and undocumented -- mixing them up puts every
        landmark in the top-left corner, so the scaling is explicit here.
        """
        bb = det.bounding_box
        xyxy = np.array(
            [bb.origin_x, bb.origin_y, bb.origin_x + bb.width, bb.origin_y + bb.height],
            dtype=np.float32,
        )
        score = float(det.categories[0].score) if det.categories else 0.0
        kps = getattr(det, "keypoints", None)
        lms = np.array([[k.x * w, k.y * h] for k in kps], dtype=np.float32) if kps else None
        return Detection(xyxy=xyxy, score=score, landmarks=lms)

    @staticmethod
    def _from_legacy(det, w: int, h: int) -> Detection:  # pragma: no cover
        """Legacy solutions API is normalised xywh."""
        rbb = det.location_data.relative_bounding_box
        x1, y1 = rbb.xmin * w, rbb.ymin * h
        xyxy = np.array([x1, y1, x1 + rbb.width * w, y1 + rbb.height * h], dtype=np.float32)
        kps = det.location_data.relative_keypoints
        lms = np.array([[k.x * w, k.y * h] for k in kps], dtype=np.float32) if kps else None
        return Detection(xyxy=xyxy, score=float(det.score[0]), landmarks=lms)

    def close(self) -> None:
        detector = getattr(self, "_detector", None)
        if detector is not None and hasattr(detector, "close"):
            detector.close()
        self._detector = None
