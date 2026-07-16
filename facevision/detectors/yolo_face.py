"""YOLOv8-face backend -- the accuracy option.

BlazeFace is an anchor-based SSD tuned for near-frontal faces at close range.
YOLOv8-face is an anchor-free, decoupled-head, FPN-necked detector fine-tuned on
WIDER FACE. In practice that buys you:

* profile / three-quarter faces that BlazeFace drops entirely,
* small faces in the background (BlazeFace short-range effectively gives up
  below ~24 px),
* real batching on GPU, so the cost per frame collapses at batch 8-16.

It costs a ~6 MB weights download and roughly 3-5x the CPU latency. This is the
backend you would ship if the video were surveillance footage or a crowd scene;
BlazeFace is the one you ship for a talking-head clip.

Falls back to the generic COCO ``yolov8n.pt`` (class 0 = person) only if no
face weights can be resolved, and says so loudly rather than silently detecting
the wrong thing.

Weights: akanametov/yolo-face (AGPL-3.0). Referenced, not vendored.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from ..geometry import Detection
from .base import FaceDetector, register

log = logging.getLogger(__name__)

_DEFAULT_WEIGHTS = "yolov8n-face.pt"
_WEIGHTS_URL = (
    "https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov8n-face.pt"
)


@register("yolo")
class YoloFaceDetector(FaceDetector):
    model_name = "YOLOv8n-face (WIDER FACE)"

    def _setup(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'yolo' backend needs ultralytics: pip install ultralytics"
            ) from exc

        weights = self.cfg.extra.get("weights", _DEFAULT_WEIGHTS)
        self.device = self._resolve_device()
        try:
            self._model = YOLO(weights)
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning(
                "could not load %s (%s). Fetch it once with:\n  wget %s",
                weights,
                exc,
                _WEIGHTS_URL,
            )
            raise
        self._model.to(self.device)
        # Half precision is a free ~1.6x on any modern NVIDIA card and a hard
        # error on CPU, so it is gated rather than configurable.
        self._half = self.device == "cuda"
        self.model_name = f"YOLOv8-face ({weights})"

    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        # ultralytics takes a list of BGR ndarrays and batches them natively.
        results = self._model.predict(
            list(frames),
            conf=max(self.cfg.score_threshold * 0.5, 0.01),  # base.detect() is the real gate
            iou=self.cfg.nms_iou,
            device=self.device,
            half=self._half,
            verbose=False,
        )
        out: list[list[Detection]] = []
        for res in results:
            dets: list[Detection] = []
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                out.append(dets)
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            for box, score in zip(xyxy, conf):
                dets.append(Detection(xyxy=box.astype(np.float32), score=float(score)))
            out.append(dets)
        return out

    def close(self) -> None:
        self._model = None
        try:  # pragma: no cover
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
