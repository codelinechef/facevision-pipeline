"""Run metrics and the machine-readable report.

The annotated video is the *demo*. This JSON is the *product*: it is what a
downstream consumer (a face-blur service, an analytics job, a labelling review
tool) would actually consume. Shipping only a rendered MP4 means every
downstream user has to re-run your model to get the numbers back out of pixels.

Timings are broken out per stage (decode / detect / track / draw / encode)
because "the pipeline runs at 22 fps" is not actionable and "detect is 78% of
the frame budget" is.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["StageTimer", "RunMetrics", "write_report"]


class StageTimer:
    """Accumulates wall-clock per named stage.

    Used as a context manager::

        with timer("detect"):
            dets = detector.detect(frames)

    ``perf_counter`` rather than ``time.time``: the latter is subject to NTP
    steps and has ~ms resolution on some platforms, which is the same order as
    the thing being measured.
    """

    def __init__(self) -> None:
        self._totals: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._samples: dict[str, list[float]] = defaultdict(list)

    def __call__(self, stage: str) -> "_StageContext":
        return _StageContext(self, stage)

    def record(self, stage: str, seconds: float) -> None:
        self._totals[stage] += seconds
        self._counts[stage] += 1
        # Cap the sample buffer: on a 100k-frame video an uncapped list of
        # floats is a real (if small) leak, and percentiles do not need it.
        s = self._samples[stage]
        if len(s) < 5000:
            s.append(seconds)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        grand = sum(self._totals.values()) or 1e-9
        for stage, total in sorted(self._totals.items(), key=lambda kv: -kv[1]):
            samples = self._samples[stage]
            out[stage] = {
                "total_s": round(total, 3),
                "calls": self._counts[stage],
                "mean_ms": round(1000 * total / max(self._counts[stage], 1), 3),
                "p50_ms": round(1000 * statistics.median(samples), 3) if samples else 0.0,
                "p95_ms": round(
                    1000 * sorted(samples)[int(0.95 * (len(samples) - 1))], 3
                ) if samples else 0.0,
                "share_pct": round(100 * total / grand, 1),
            }
        return out


@dataclass(slots=True)
class _StageContext:
    timer: StageTimer
    stage: str
    _t0: float = 0.0

    def __enter__(self) -> "_StageContext":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.timer.record(self.stage, time.perf_counter() - self._t0)


@dataclass(slots=True)
class RunMetrics:
    frames_processed: int = 0
    frames_detected_on: int = 0
    total_detections: int = 0
    unique_tracks: int = 0
    max_concurrent_faces: int = 0
    wall_time_s: float = 0.0
    faces_per_frame: list[int] = field(default_factory=list)

    @property
    def throughput_fps(self) -> float:
        return self.frames_processed / self.wall_time_s if self.wall_time_s > 0 else 0.0

    @property
    def mean_faces(self) -> float:
        return (
            statistics.fmean(self.faces_per_frame) if self.faces_per_frame else 0.0
        )

    @property
    def detection_rate(self) -> float:
        """Fraction of frames with at least one face. A useful sanity number:
        near 0 means the model is wrong for this footage, near 1.0 on a video
        with cutaways means false positives."""
        if not self.faces_per_frame:
            return 0.0
        return sum(1 for n in self.faces_per_frame if n > 0) / len(self.faces_per_frame)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frames_processed,
            "frames_detected_on": self.frames_detected_on,
            "total_detections": self.total_detections,
            "unique_faces_tracked": self.unique_tracks,
            "max_concurrent_faces": self.max_concurrent_faces,
            "mean_faces_per_frame": round(self.mean_faces, 3),
            "frames_with_a_face_pct": round(100 * self.detection_rate, 1),
            "wall_time_s": round(self.wall_time_s, 2),
            "throughput_fps": round(self.throughput_fps, 2),
        }

    def pretty(self) -> str:
        d = self.to_dict()
        width = max(len(k) for k in d)
        rows = "\n".join(f"  {k.ljust(width)}  {v}" for k, v in d.items())
        return f"Run metrics\n{rows}"


def write_report(
    path: str | Path,
    config: dict,
    video_meta: dict,
    metrics: RunMetrics,
    timings: dict,
    frames: list[dict],
) -> Path:
    """Write the JSON sidecar.

    Includes the environment and the full config so a run is reproducible from
    the artifact alone -- "it worked on my machine" is answerable by diffing two
    of these.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "config": config,
        "video": video_meta,
        "metrics": metrics.to_dict(),
        "timings": timings,
        "frames": frames,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path
