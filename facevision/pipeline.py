"""The pipeline: video in, annotated video + JSON out.

    decode -> [stride gate] -> detect -> track -> render -> encode

Three decisions worth defending:

**Streaming.** Nothing accumulates. Frames are decoded in batches, annotated,
written, and dropped. Peak RAM is O(batch_size), not O(video length), so the
same code path handles the 30-second test clip and a 2-hour file.

**Stride + tracker interpolation.** With ``frame_stride=2`` the detector sees
half the frames and the Kalman filter predicts the rest. The detector dominates
the frame budget, so this is close to a 2x speedup, and on 25 fps footage the
output is visually identical -- a face does not move meaningfully in 40 ms. This
is only possible *because* there is a tracker; it is the concrete payoff for
that complexity.

**Fail soft on a frame, fail loud on a run.** One corrupt frame that kills the
detector should not lose 40 minutes of completed work; the frame is passed
through un-annotated, counted, and the run continues. A detector that fails on
*every* frame is a real error and is raised.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import PipelineConfig
from .detectors import build_detector
from .drawing import Renderer
from .geometry import Detection
from .reporting import RunMetrics, StageTimer, write_report
from .tracking import FaceTracker
from .video_io import VideoReader, VideoWriter, remux_audio

log = logging.getLogger(__name__)

__all__ = ["FaceDetectionPipeline", "PipelineResult"]


class PipelineResult:
    """Everything a caller (notebook cell, CLI, service) needs after a run."""

    def __init__(self, cfg, meta, metrics, timings, report_path, frames):
        self.config = cfg
        self.video = meta
        self.metrics = metrics
        self.timings = timings
        self.report_path = report_path
        self.frames = frames

    @property
    def output_path(self) -> str:
        return self.config.output_path

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"<PipelineResult {Path(self.config.output_path).name} "
            f"frames={m.frames_processed} faces={m.unique_tracks} "
            f"{m.throughput_fps:.1f}fps>"
        )


class FaceDetectionPipeline:
    """Orchestrates detector + tracker + renderer over a video file.

    Example
    -------
    >>> cfg = PipelineConfig(input_path="test_video.mp4", output_path="out.mp4")
    >>> result = FaceDetectionPipeline(cfg).run()
    >>> result.metrics.unique_tracks
    3
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.detector = build_detector(cfg.detector)
        self.tracker = FaceTracker(cfg.tracker)
        self.renderer = Renderer(cfg.render)
        self.timer = StageTimer()
        self.metrics = RunMetrics()
        self._frame_records: list[dict] = []
        self._consecutive_failures = 0

    def run(self, progress: Callable[[int, int], None] | None = None) -> PipelineResult:
        cfg = self.cfg
        t_start = time.perf_counter()

        with VideoReader(cfg.input_path) as reader:
            meta = reader.meta
            log.info("input  | %s", meta.summary())
            log.info("model  | %s", self.detector.model_name)

            total = meta.frame_count if cfg.max_frames is None else min(
                meta.frame_count or cfg.max_frames, cfg.max_frames
            )

            # Render to a temp file when we need to remux audio: ffmpeg cannot
            # read and write the same path, and clobbering the user's output on
            # a failed remux would be worse than no audio.
            needs_mux = cfg.keep_audio
            render_path = (
                str(Path(cfg.output_path).with_suffix(".tmp.mp4"))
                if needs_mux
                else cfg.output_path
            )

            writer = VideoWriter(render_path, meta.width, meta.height, meta.fps)
            try:
                self._process(reader, writer, meta, total, progress)
            finally:
                writer.close()
                self.detector.close()

            if needs_mux:
                Path(render_path).replace(cfg.output_path)
                with self.timer("remux"):
                    ok = remux_audio(cfg.output_path, cfg.input_path)
                log.info("audio  | %s", "copied from source" if ok else "none")

        self.metrics.wall_time_s = time.perf_counter() - t_start
        self.metrics.unique_tracks = max(self.tracker._next_id - 1, 0)

        report_path = None
        if cfg.report_path:
            report_path = write_report(
                cfg.report_path,
                cfg.to_dict(),
                {
                    "path": meta.path, "resolution": meta.resolution, "fps": meta.fps,
                    "frame_count": meta.frame_count, "duration_s": round(meta.duration_s, 2),
                    "source_codec": meta.fourcc,
                },
                self.metrics,
                self.timer.summary(),
                self._frame_records,
            )
            log.info("report | %s", report_path)

        if cfg.profile:
            log.info("\n%s", self.metrics.pretty())

        return PipelineResult(
            cfg, meta, self.metrics, self.timer.summary(), report_path, self._frame_records
        )

    # -- internals --------------------------------------------------------
    def _process(self, reader, writer, meta, total, progress) -> None:
        cfg = self.cfg
        batch_size = max(1, cfg.detector.batch_size)
        window_t0, window_frames, live_fps = time.perf_counter(), 0, 0.0

        for batch in reader.batches(batch_size, cfg.max_frames):
            indices = [i for i, _ in batch]
            frames = [f for _, f in batch]

            # Stride gate: only these frames reach the detector. The rest are
            # covered by the tracker's motion model.
            to_detect = [
                k for k, idx in enumerate(indices) if idx % cfg.frame_stride == 0
            ]

            det_results: dict[int, list[Detection]] = {}
            if to_detect:
                with self.timer("detect"):
                    det_results = self._safe_detect(
                        [frames[k] for k in to_detect], to_detect
                    )
                self.metrics.frames_detected_on += len(to_detect)

            for k, (idx, frame) in enumerate(batch):
                dets = det_results.get(k, [])
                self.metrics.total_detections += len(dets)

                with self.timer("track"):
                    tracks = self.tracker.update(dets)

                self.metrics.faces_per_frame.append(len(tracks))
                self.metrics.max_concurrent_faces = max(
                    self.metrics.max_concurrent_faces, len(tracks)
                )

                with self.timer("render"):
                    self.renderer.draw(
                        frame,
                        tracks,
                        hud={
                            "model": self.detector.model_name,
                            "tracker": "SORT (Kalman + Hungarian)"
                            if cfg.tracker.enabled else "off",
                            "frame": idx + 1,
                            "total": total,
                            "fps": live_fps,
                            "faces": len(tracks),
                            "total_tracks": max(self.tracker._next_id - 1, 0),
                        },
                    )

                with self.timer("encode"):
                    writer.write(frame)

                self._frame_records.append(
                    {
                        "frame_index": int(idx),
                        "timestamp_ms": round(1000.0 * idx / meta.fps, 1),
                        "num_faces": len(tracks),
                        "tracks": [t.to_dict() for t in tracks],
                    }
                )
                self.metrics.frames_processed += 1

            # Live FPS over a sliding window, not a cumulative average -- a
            # cumulative number lags so badly it is useless as a HUD readout.
            window_frames += len(batch)
            elapsed = time.perf_counter() - window_t0
            if elapsed >= 0.5:
                live_fps = window_frames / elapsed
                window_t0, window_frames = time.perf_counter(), 0

            if progress:
                progress(self.metrics.frames_processed, total)

    def _safe_detect(self, frames, keys) -> dict[int, list[Detection]]:
        """Run the detector, degrading to empty results on a per-batch failure.

        A run where *every* batch fails is a broken configuration, not bad luck,
        so we raise after a few consecutive failures instead of silently
        producing a video with no boxes on it -- which is the single most
        misleading way this pipeline could fail.
        """
        try:
            results = self.detector.detect(frames)
            self._consecutive_failures = 0
            return dict(zip(keys, results))
        except Exception as exc:
            self._consecutive_failures += 1
            log.warning(
                "detector failed on a batch (%s of 5 allowed): %s",
                self._consecutive_failures, exc,
            )
            if self._consecutive_failures >= 5:
                raise RuntimeError(
                    "detector failed on 5 consecutive batches; aborting rather "
                    "than emitting a video with no detections."
                ) from exc
            return {k: [] for k in keys}


def detect_faces_in_video(
    input_path: str, output_path: str = "output.mp4", **overrides
) -> PipelineResult:
    """One-liner entrypoint for notebook use.

    >>> detect_faces_in_video("test_video.mp4", "annotated.mp4", backend="yolo")
    """
    from .config import DetectorConfig, RenderConfig, TrackerConfig

    det_keys = {f.name for f in DetectorConfig.__dataclass_fields__.values()}
    trk_keys = {f.name for f in TrackerConfig.__dataclass_fields__.values()}
    rnd_keys = {f.name for f in RenderConfig.__dataclass_fields__.values()}

    det = {k: v for k, v in overrides.items() if k in det_keys}
    trk = {k: v for k, v in overrides.items() if k in trk_keys and k not in det_keys}
    rnd = {k: v for k, v in overrides.items() if k in rnd_keys and k not in det_keys | trk_keys}
    top = {
        k: v for k, v in overrides.items()
        if k not in det_keys | trk_keys | rnd_keys
    }

    cfg = PipelineConfig(
        input_path=input_path,
        output_path=output_path,
        detector=DetectorConfig(**det),
        tracker=TrackerConfig(**trk),
        render=RenderConfig(**rnd),
        **top,
    )
    return FaceDetectionPipeline(cfg).run()
