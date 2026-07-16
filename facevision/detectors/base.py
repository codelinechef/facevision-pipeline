"""Detector interface + registry.

The pipeline knows nothing about MediaPipe, YOLO, or OpenCV's DNN module. It
knows :class:`FaceDetector`: give it a list of BGR frames, get back a list of
``list[Detection]``. Swapping the model is a one-line config change, and a new
backend is a subclass plus a decorator -- no pipeline edits, which is the whole
point of doing it this way.

Every backend is responsible for normalising its own quirks (coordinate
convention, RGB/BGR order, letterbox padding) before returning. Anything past
this boundary is guaranteed absolute-pixel xyxy.
"""

from __future__ import annotations

import abc
import logging
from typing import Callable, Iterable, Sequence

import numpy as np

from ..config import DetectorConfig
from ..geometry import Detection, clip_boxes, expand_box, nms

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type["FaceDetector"]] = {}


def register(name: str) -> Callable[[type["FaceDetector"]], type["FaceDetector"]]:
    """Class decorator that adds a backend to the registry under ``name``."""

    def _wrap(cls: type["FaceDetector"]) -> type["FaceDetector"]:
        if name in _REGISTRY:
            raise ValueError(f"detector backend {name!r} already registered")
        _REGISTRY[name] = cls
        cls.backend_name = name
        return cls

    return _wrap


def available_backends() -> list[str]:
    return sorted(_REGISTRY)


def build_detector(cfg: DetectorConfig) -> "FaceDetector":
    """Factory. Raises a message a human can act on, not a KeyError."""
    if cfg.backend not in _REGISTRY:
        raise ValueError(
            f"unknown backend {cfg.backend!r}. Available: {available_backends()}. "
            "Backends self-register on import -- check that facevision.detectors "
            "was imported and that the backend's dependency is installed."
        )
    return _REGISTRY[cfg.backend](cfg)


class FaceDetector(abc.ABC):
    """Base class for all face detection backends."""

    backend_name: str = "base"
    #: Human-readable model identity, surfaced in the HUD and the JSON report.
    model_name: str = "unknown"

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self._setup()

    # -- subclass hooks ---------------------------------------------------
    def _setup(self) -> None:
        """Load weights / build the graph. Called once at construction."""

    @abc.abstractmethod
    def _infer(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Run the model on already-resized frames.

        Boxes must be returned in the coordinate space of the frames handed in
        (i.e. resized space). Rescaling back to native resolution is handled by
        :meth:`detect`, so no backend has to reimplement it.
        """

    # -- public API -------------------------------------------------------
    def detect(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Detect faces in a batch of BGR frames (native resolution in, native
        resolution out).

        Handles, once, for every backend:
        letterbox-free resize -> inference -> rescale -> threshold -> NMS ->
        box expansion -> clip to frame.
        """
        if not frames:
            return []

        h, w = frames[0].shape[:2]
        scaled, scale = self._resize_batch(frames)
        raw = self._infer(scaled)

        out: list[list[Detection]] = []
        for dets in raw:
            kept: list[Detection] = []
            for d in dets:
                if d.score < self.cfg.score_threshold:
                    continue
                if scale != 1.0:
                    d.xyxy = d.xyxy / scale
                    if d.landmarks is not None:
                        d.landmarks = d.landmarks / scale
                d.xyxy = clip_boxes(d.xyxy[None, :], w, h)[0]
                if d.area < 1.0:  # degenerate box, drop it
                    continue
                if self.cfg.box_expand:
                    d.xyxy = expand_box(d.xyxy, self.cfg.box_expand, w, h)
                kept.append(d)
            out.append(nms(kept, self.cfg.nms_iou))
        return out

    def detect_one(self, frame: np.ndarray) -> list[Detection]:
        return self.detect([frame])[0]

    def close(self) -> None:
        """Release native handles. Idempotent."""

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- internals --------------------------------------------------------
    def _resize_batch(self, frames: Sequence[np.ndarray]) -> tuple[list[np.ndarray], float]:
        """Uniform-scale resize so the long edge equals ``inference_size``.

        A single scalar scale (no letterboxing) keeps the inverse transform a
        division instead of a division-and-offset -- fewer places to get an
        off-by-one that silently shifts every box by a few pixels.
        """
        target = self.cfg.inference_size
        h, w = frames[0].shape[:2]
        long_edge = max(h, w)
        if target is None or long_edge <= target:
            return list(frames), 1.0

        import cv2

        scale = target / float(long_edge)
        new_wh = (int(round(w * scale)), int(round(h * scale)))
        return [cv2.resize(f, new_wh, interpolation=cv2.INTER_LINEAR) for f in frames], scale

    def _resolve_device(self) -> str:
        if self.cfg.device != "auto":
            return self.cfg.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} model={self.model_name!r} device={self._resolve_device()}>"
