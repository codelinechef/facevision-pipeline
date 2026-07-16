"""Typed configuration.

One frozen dataclass tree, constructed once at the entrypoint and threaded
through the pipeline. No module-level globals, no `os.environ` reads buried
three call-frames deep -- a config object you can print is a config object you
can reproduce a run from.

``PipelineConfig.to_dict()`` is written verbatim into the JSON report, so every
output video carries the exact settings that produced it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["DetectorConfig", "TrackerConfig", "RenderConfig", "PipelineConfig"]

Backend = Literal["blazeface", "yolo", "opencv_ssd", "haar", "stub"]


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    backend: Backend = "blazeface"
    #: Minimum confidence to keep a raw detection. Deliberately low: the tracker
    #: is the second gate, and it is much better at rejecting one-frame false
    #: positives than a threshold is.
    score_threshold: float = 0.4
    #: IoU for the safety-net NMS applied after the backend's own NMS.
    nms_iou: float = 0.45
    #: Fraction to grow each box on every side (see geometry.expand_box).
    box_expand: float = 0.06
    #: Long-edge the frame is resized to before inference. None = native.
    #: 640 is the sweet spot for BlazeFace/YOLO-n on 1080p input.
    inference_size: int | None = 640
    #: Frames per inference batch. Only the YOLO backend truly batches; the
    #: others loop internally but keep the same interface.
    batch_size: int = 8
    device: Literal["auto", "cpu", "cuda"] = "auto"
    #: Backend-specific escape hatch (e.g. YOLO weights path).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    enabled: bool = True
    #: IoU below which a detection may not be assigned to an existing track.
    match_iou: float = 0.3
    #: How many consecutive frames a track survives without a detection. At
    #: 25 fps, 12 frames ~= half a second -- long enough to ride through a
    #: profile turn or a hand passing over the face, short enough that a face
    #: that has genuinely left frame does not leave a ghost box behind.
    max_age: int = 12
    #: Consecutive hits before a track is drawn. Kills one-frame false positives.
    min_hits: int = 3
    #: EMA factor for the drawn box. 0 = raw Kalman output (jittery),
    #: 1 = frozen. 0.6 removes visible shimmer without adding visible lag.
    smoothing: float = 0.6


@dataclass(frozen=True, slots=True)
class RenderConfig:
    #: Corner-bracket boxes read as "computer vision", full rectangles read as
    #: "screenshot from a 2014 tutorial".
    style: Literal["bracket", "rect"] = "bracket"
    thickness: int = 2
    draw_label: bool = True
    draw_score: bool = True
    draw_track_id: bool = True
    draw_landmarks: bool = False
    draw_trail: bool = True
    trail_length: int = 24
    draw_hud: bool = True
    #: Per-track colours cycle through this palette (BGR, OpenCV order).
    palette: tuple[tuple[int, int, int], ...] = (
        (255, 191, 0),
        (0, 214, 255),
        (135, 84, 255),
        (99, 255, 160),
        (255, 122, 190),
        (0, 165, 255),
    )


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    input_path: str
    output_path: str = "output.mp4"
    #: JSON sidecar with every box, every frame. The video is for humans; this
    #: is the machine-readable artifact you would actually ship to a downstream
    #: consumer (blur service, analytics, labelling review).
    report_path: str | None = "detections.json"
    #: Process every Nth frame and interpolate the rest via the tracker.
    #: 1 = every frame. 2 nearly halves detector cost with no visible loss.
    frame_stride: int = 1
    #: Stop after N processed frames. For quick smoke tests on long videos.
    max_frames: int | None = None
    #: Copy the original audio track onto the render with ffmpeg.
    keep_audio: bool = True
    #: Emit an FPS/latency breakdown at the end.
    profile: bool = True
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
