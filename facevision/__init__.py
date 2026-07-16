"""facevision -- production-shaped face detection & tracking for video.

    from facevision import detect_faces_in_video
    result = detect_faces_in_video("test_video.mp4", "annotated.mp4")

Author: Anant Sharma
License: MIT
"""

from __future__ import annotations

import logging

from .config import DetectorConfig, PipelineConfig, RenderConfig, TrackerConfig
from .detectors import available_backends, build_detector
from .drawing import Renderer
from .geometry import Detection
from .pipeline import FaceDetectionPipeline, PipelineResult, detect_faces_in_video
from .tracking import FaceTracker, Track
from .video_io import VideoReader, VideoWriter

__version__ = "1.0.0"

__all__ = [
    "DetectorConfig",
    "TrackerConfig",
    "RenderConfig",
    "PipelineConfig",
    "FaceDetectionPipeline",
    "PipelineResult",
    "detect_faces_in_video",
    "FaceTracker",
    "Track",
    "Detection",
    "Renderer",
    "VideoReader",
    "VideoWriter",
    "build_detector",
    "available_backends",
    "setup_logging",
]

# A library should never configure the root logger on import -- that is the
# application's call. NullHandler keeps "No handlers could be found" quiet
# without stealing the decision from the caller.
logging.getLogger(__name__).addHandler(logging.NullHandler())


def setup_logging(level: int = logging.INFO) -> None:
    """Opt-in console logging, for notebooks and the CLI."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
