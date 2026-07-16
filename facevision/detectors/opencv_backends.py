"""Zero-extra-dependency backends: OpenCV DNN ResNet-SSD, Haar cascade, and a
scripted stub used by the tests.

These exist for three reasons:

1. **Reproducibility.** If a reviewer's runtime has no GPU, no ultralytics, and
   a mediapipe version that refuses to install, ``backend="opencv_ssd"`` still
   produces the deliverable. A pipeline that only runs on your machine is not a
   pipeline.
2. **A baseline to beat.** Q2 in the task asks what a better approach looks
   like. "Better" is a claim you have to measure against something, and Haar
   (Viola-Jones, 2001) is the honest floor.
3. **Testability.** ``StubDetector`` replays a scripted list of boxes, so the
   tracker and renderer can be tested deterministically, in milliseconds,
   without a single model weight on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..geometry import Detection
from .base import FaceDetector, register

log = logging.getLogger(__name__)


@register("opencv_ssd")
class OpenCVSSDDetector(FaceDetector):
    """ResNet-10 SSD, the model behind ``cv2.dnn`` face samples.

    Needs ``deploy.prototxt`` + ``res10_300x300_ssd_iter_140000.caffemodel``,
    pointed at via ``DetectorConfig.extra``. Runs on the OpenCV DNN backend, so
    no torch, no tensorflow, no mediapipe.
    """

    model_name = "OpenCV DNN ResNet-10 SSD (300x300)"

    def _setup(self) -> None:
        proto = self.cfg.extra.get("prototxt")
        weights = self.cfg.extra.get("caffemodel")
        if not proto or not weights or not Path(proto).exists() or not Path(weights).exists():
            raise FileNotFoundError(
                "opencv_ssd needs extra={'prototxt': ..., 'caffemodel': ...}. "
                "Get them from the OpenCV samples repo: "
                "samples/dnn/face_detector/deploy.prototxt and the res10 caffemodel."
            )
        self._net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        if self._resolve_device() == "cuda":  # pragma: no cover - GPU only
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        # The SSD has a fixed 300x300 input, so this resize is the model's, not
        # ours -- it happens regardless of cfg.inference_size.
        blob = cv2.dnn.blobFromImages(
            list(frames), scalefactor=1.0, size=(300, 300),
            mean=(104.0, 177.0, 123.0), swapRB=False, crop=False,
        )
        self._net.setInput(blob)
        raw = self._net.forward()  # (1, 1, N, 7): [img_id, cls, conf, x1, y1, x2, y2] normalised

        h, w = frames[0].shape[:2]
        out: list[list[Detection]] = [[] for _ in frames]
        for row in raw[0, 0]:
            img_id, _cls, conf = int(row[0]), int(row[1]), float(row[2])
            if img_id >= len(frames) or conf <= 0.0:
                continue
            box = row[3:7] * np.array([w, h, w, h], dtype=np.float32)
            out[img_id].append(Detection(xyxy=box.astype(np.float32), score=conf))
        return out


@register("haar")
class HaarDetector(FaceDetector):
    """Viola-Jones cascade. The 2001 baseline, bundled with OpenCV.

    Kept as the "before" in the before/after: no confidence scores, no profile
    faces, brittle to lighting. ``levelWeights`` from the multiscale variant are
    squashed into a pseudo-confidence via a logistic so the rest of the pipeline
    (which assumes a score in [0, 1]) does not need a special case.
    """

    model_name = "Haar cascade (Viola-Jones, 2001)"

    def _setup(self) -> None:
        path = self.cfg.extra.get(
            "cascade", cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._cascade = cv2.CascadeClassifier(str(path))
        if self._cascade.empty():
            raise FileNotFoundError(f"could not load cascade: {path}")

    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        out: list[list[Detection]] = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)  # cascades are very sensitive to contrast
            rects, _rejects, weights = self._cascade.detectMultiScale3(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30),
                outputRejectLevels=True,
            )
            dets = []
            for (x, y, w, h), lw in zip(rects, weights):
                score = float(1.0 / (1.0 + np.exp(-float(lw))))
                dets.append(
                    Detection(
                        xyxy=np.array([x, y, x + w, y + h], dtype=np.float32), score=score
                    )
                )
            out.append(dets)
        return out


@register("stub")
class StubDetector(FaceDetector):
    """Replays a scripted schedule of boxes. Test/demo only.

    ``extra["script"]`` maps frame index -> list of ``(x1, y1, x2, y2, score)``.
    Frames without an entry return nothing, which is how you test that the
    tracker coasts through a detector dropout.
    """

    model_name = "Scripted stub (testing)"

    def _setup(self) -> None:
        self._script: dict[int, list[tuple]] = self.cfg.extra.get("script", {})
        self._cursor = 0

    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        out = []
        for _ in frames:
            entries = self._script.get(self._cursor, [])
            out.append(
                [
                    Detection(xyxy=np.array(e[:4], dtype=np.float32), score=float(e[4]))
                    for e in entries
                ]
            )
            self._cursor += 1
        return out

    def detect(self, frames):
        # The stub scripts boxes in native coordinates, so bypass the resize /
        # rescale round-trip in the base class and keep the tests exact.
        h, w = frames[0].shape[:2]
        from ..geometry import clip_boxes

        results = self._infer(list(frames))
        return [
            [
                Detection(xyxy=clip_boxes(d.xyxy[None, :], w, h)[0], score=d.score)
                for d in dets
                if d.score >= self.cfg.score_threshold
            ]
            for dets in results
        ]
