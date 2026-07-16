"""End-to-end pipeline tests.

Runs the real pipeline -- real decode, real tracker, real render, real encode --
against a synthetic video and the scripted ``stub`` backend. No model weights,
no network, ~2 seconds. That is the point: the parts that break in CI are the
plumbing, and the plumbing is testable without a GPU.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from facevision.config import DetectorConfig, PipelineConfig, RenderConfig, TrackerConfig
from facevision.pipeline import FaceDetectionPipeline
from facevision.video_io import VideoReader


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """30 frames, 320x240, with a rectangle drifting left to right."""
    path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        x = 20 + i * 6
        cv2.rectangle(frame, (x, 80), (x + 60, 150), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()
    assert path.exists()
    return path


def script_for_moving_box(n=30, miss_frames=()):
    """Boxes that follow the synthetic rectangle, optionally dropping frames."""
    return {
        i: [] if i in miss_frames else [(20 + i * 6, 80, 20 + i * 6 + 60, 150, 0.95)]
        for i in range(n)
    }


def make_cfg(src, out, script, **kw):
    return PipelineConfig(
        input_path=str(src),
        output_path=str(out),
        report_path=str(Path(out).with_suffix(".json")),
        keep_audio=False,  # synthetic clip has no audio track
        detector=DetectorConfig(backend="stub", inference_size=None, extra={"script": script}),
        tracker=TrackerConfig(min_hits=1, max_age=8),
        render=RenderConfig(),
        **kw,
    )


def test_pipeline_produces_a_readable_video(synthetic_video, tmp_path):
    out = tmp_path / "out.mp4"
    cfg = make_cfg(synthetic_video, out, script_for_moving_box())
    result = FaceDetectionPipeline(cfg).run()

    assert out.exists() and out.stat().st_size > 0
    assert result.metrics.frames_processed == 30
    # The output must be decodable at the source resolution -- this is the check
    # that catches the mp4v/H.264 class of failure.
    with VideoReader(str(out)) as r:
        assert (r.meta.width, r.meta.height) == (320, 240)


def test_pipeline_tracks_one_identity_across_the_clip(synthetic_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = FaceDetectionPipeline(make_cfg(synthetic_video, out, script_for_moving_box())).run()
    assert result.metrics.unique_tracks == 1
    assert result.metrics.max_concurrent_faces == 1


def test_pipeline_bridges_detector_dropouts(synthetic_video, tmp_path):
    """Detector misses frames 10-13; the render must still show a box, with the
    same ID, and the JSON must mark those frames as coasting."""
    out = tmp_path / "out.mp4"
    script = script_for_moving_box(miss_frames={10, 11, 12, 13})
    result = FaceDetectionPipeline(make_cfg(synthetic_video, out, script)).run()

    assert result.metrics.unique_tracks == 1, "a dropout must not create a new identity"
    for rec in result.frames:
        if rec["frame_index"] in (10, 11, 12, 13):
            assert rec["num_faces"] == 1
            assert rec["tracks"][0]["coasting"] is True


def test_report_is_valid_and_self_describing(synthetic_video, tmp_path):
    out = tmp_path / "out.mp4"
    result = FaceDetectionPipeline(make_cfg(synthetic_video, out, script_for_moving_box())).run()

    payload = json.loads(Path(result.report_path).read_text())
    assert payload["schema_version"] == "1.0"
    assert len(payload["frames"]) == 30
    assert payload["metrics"]["frames_processed"] == 30
    # The config is embedded so a run is reproducible from the artifact alone.
    assert payload["config"]["detector"]["backend"] == "stub"
    assert set(payload["timings"]) >= {"detect", "track", "render", "encode"}


def test_frame_stride_reduces_detector_calls_without_losing_the_face(
    synthetic_video, tmp_path
):
    out = tmp_path / "out.mp4"
    cfg = make_cfg(synthetic_video, out, script_for_moving_box(), frame_stride=2)
    result = FaceDetectionPipeline(cfg).run()

    assert result.metrics.frames_detected_on == 15  # half the work
    assert result.metrics.frames_processed == 30    # all frames still rendered
    assert result.metrics.unique_tracks == 1        # tracker filled the gaps


def test_max_frames_stops_early(synthetic_video, tmp_path):
    out = tmp_path / "out.mp4"
    cfg = make_cfg(synthetic_video, out, script_for_moving_box(), max_frames=10)
    assert FaceDetectionPipeline(cfg).run().metrics.frames_processed == 10


def test_missing_input_raises_clearly(tmp_path):
    cfg = make_cfg(tmp_path / "nope.mp4", tmp_path / "o.mp4", {})
    with pytest.raises(FileNotFoundError):
        FaceDetectionPipeline(cfg).run()


def test_two_faces_both_survive_the_pipeline(synthetic_video, tmp_path):
    out = tmp_path / "out.mp4"
    script = {
        i: [(20 + i * 6, 80, 80 + i * 6, 150, 0.95), (200, 30, 260, 100, 0.9)]
        for i in range(30)
    }
    result = FaceDetectionPipeline(make_cfg(synthetic_video, out, script)).run()
    assert result.metrics.unique_tracks == 2
    assert result.metrics.max_concurrent_faces == 2
