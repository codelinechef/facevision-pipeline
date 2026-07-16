"""Detector backends.

Importing this package registers every backend whose dependencies are present.
A backend whose dependency is missing is skipped with a debug log rather than
crashing the import -- otherwise not having ultralytics installed would make
``import facevision`` fail, which would be an absurd coupling.
"""

from __future__ import annotations

import logging

from .base import FaceDetector, available_backends, build_detector, register

log = logging.getLogger(__name__)

# opencv backends have no optional deps beyond cv2, which is a hard requirement.
from . import opencv_backends  # noqa: E402,F401

for _mod in ("blazeface", "yolo_face"):
    try:
        __import__(f"{__name__}.{_mod}", fromlist=["*"])
    except Exception as exc:  # pragma: no cover - env dependent
        log.debug("backend %r unavailable: %s", _mod, exc)

__all__ = ["FaceDetector", "build_detector", "available_backends", "register"]
