"""Command-line entrypoint.

    python -m facevision --input test_video.mp4 --output annotated.mp4
    python -m facevision -i in.mp4 --backend yolo --stride 2 --no-audio

A CLI matters more than it looks: it is the seam between "a notebook someone
ran once" and "a thing that can go in a cron job, a Docker CMD, or a batch
worker" without a single line changing.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, setup_logging
from .config import DetectorConfig, PipelineConfig, RenderConfig, TrackerConfig
from .detectors import available_backends
from .pipeline import FaceDetectionPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="facevision",
        description="Detect, track and annotate faces in a video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"facevision {__version__}")

    io = p.add_argument_group("io")
    io.add_argument("-i", "--input", required=True, help="input video path")
    io.add_argument("-o", "--output", default="output.mp4", help="annotated output path")
    io.add_argument("--report", default="detections.json", help="JSON sidecar path")
    io.add_argument("--no-report", action="store_true")
    io.add_argument("--no-audio", action="store_true", help="do not copy the audio track")

    det = p.add_argument_group("detector")
    det.add_argument(
        "--backend", default="blazeface", choices=available_backends(),
        help="detection backend",
    )
    det.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    det.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    det.add_argument("--imgsz", type=int, default=640, help="inference long-edge (0 = native)")
    det.add_argument("--batch", type=int, default=8, help="frames per inference batch")
    det.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    det.add_argument("--weights", default=None, help="weights path (yolo backend)")

    trk = p.add_argument_group("tracker")
    trk.add_argument("--no-track", action="store_true", help="raw per-frame detections")
    trk.add_argument("--match-iou", type=float, default=0.3)
    trk.add_argument("--max-age", type=int, default=12, help="frames a track may coast")
    trk.add_argument("--min-hits", type=int, default=3, help="hits before a track is drawn")
    trk.add_argument("--smoothing", type=float, default=0.6, help="EMA factor, 0-1")

    rnd = p.add_argument_group("render")
    rnd.add_argument("--style", default="bracket", choices=["bracket", "rect"])
    rnd.add_argument("--no-hud", action="store_true")
    rnd.add_argument("--no-trail", action="store_true")
    rnd.add_argument("--landmarks", action="store_true", help="draw facial keypoints")

    run = p.add_argument_group("run")
    run.add_argument("--stride", type=int, default=1, help="detect every Nth frame")
    run.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    run.add_argument("-v", "--verbose", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    extra = {"weights": args.weights} if args.weights else {}
    return PipelineConfig(
        input_path=args.input,
        output_path=args.output,
        report_path=None if args.no_report else args.report,
        frame_stride=max(1, args.stride),
        max_frames=args.max_frames,
        keep_audio=not args.no_audio,
        detector=DetectorConfig(
            backend=args.backend,
            score_threshold=args.conf,
            nms_iou=args.nms,
            inference_size=args.imgsz or None,
            batch_size=args.batch,
            device=args.device,
            extra=extra,
        ),
        tracker=TrackerConfig(
            enabled=not args.no_track,
            match_iou=args.match_iou,
            max_age=args.max_age,
            min_hits=args.min_hits,
            smoothing=args.smoothing,
        ),
        render=RenderConfig(
            style=args.style,
            draw_hud=not args.no_hud,
            draw_trail=not args.no_trail,
            draw_landmarks=args.landmarks,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    if not Path(args.input).exists():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2

    try:
        result = FaceDetectionPipeline(config_from_args(args)).run()
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        logging.getLogger("facevision").exception("pipeline failed: %s", exc)
        return 1

    m = result.metrics
    print(
        f"\n{args.output}  |  {m.frames_processed} frames  |  "
        f"{m.unique_tracks} unique faces  |  {m.throughput_fps:.1f} fps"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
