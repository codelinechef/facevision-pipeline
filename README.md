# facevision

**Face detection, tracking and annotation for video.** Pluggable detector
backends, a SORT tracker, streaming I/O, a JSON sidecar, a CLI, and tests.

Built as a submission for an AI engineering task: *"given the input video file,
localize and draw bounding boxes around the face of characters."*

---

## The short version

The literal task is ~15 lines of MediaPipe. That version has four problems that
only show up once you point it at real video:

| Problem | What you see | Fix here |
|---|---|---|
| Confidence noise crosses the threshold | Boxes flicker at 25 Hz | Kalman tracker coasts through dropouts |
| Independent per-frame detections | Boxes jitter on a static face | Kalman + EMA smoothing |
| No identity | Cannot count or follow people | Hungarian association → stable track IDs |
| `frames = list(video)` | OOM past ~1 min of 1080p | Streaming reader, O(batch) memory |

So the deliverable is the pipeline, not the detector call.

## Install

```bash
pip install -r requirements.txt          # numpy, opencv, scipy, mediapipe
pip install ultralytics                  # optional: the yolo backend
```

`ffmpeg` on PATH is strongly recommended — without it, output falls back to the
`mp4v` fourcc, which browsers refuse to play inline.

## Use

```python
from facevision import detect_faces_in_video

result = detect_faces_in_video("test_video.mp4", "annotated.mp4")
print(result.metrics.pretty())
```

```bash
python -m facevision -i test_video.mp4 -o annotated.mp4
python -m facevision -i test_video.mp4 --backend yolo --stride 2 --device cuda
python -m facevision -i test_video.mp4 --no-track --no-hud    # raw detections, for A/B
```

Full control:

```python
from facevision import *

cfg = PipelineConfig(
    input_path="test_video.mp4",
    output_path="annotated.mp4",
    report_path="detections.json",
    frame_stride=2,                                  # detect every 2nd frame
    detector=DetectorConfig(backend="yolo", score_threshold=0.35, batch_size=16),
    tracker=TrackerConfig(max_age=12, min_hits=3, smoothing=0.6),
    render=RenderConfig(style="bracket", draw_landmarks=True),
)
result = FaceDetectionPipeline(cfg).run()
```

## Architecture

```
                  ┌─────────────┐
  video.mp4 ─────▶│ VideoReader │  streaming, batched, O(batch) RAM
                  └──────┬──────┘
                         │ frames
                  ┌──────▼──────┐
                  │ stride gate │  detect every Nth frame
                  └──────┬──────┘
                         │
                  ┌──────▼───────────────┐
                  │ FaceDetector         │  ◀── registry: swap via config
                  │  blazeface (default) │
                  │  yolo   opencv_ssd   │
                  │  haar   stub         │
                  └──────┬───────────────┘
                         │ list[Detection]  (absolute xyxy, always)
                  ┌──────▼──────┐
                  │ FaceTracker │  Kalman predict → Hungarian match →
                  └──────┬──────┘  update / coast / birth / reap
                         │ list[Track]  (stable IDs, smoothed)
              ┌──────────┴──────────┐
       ┌──────▼──────┐       ┌──────▼──────────┐
       │  Renderer   │       │ JSON report     │
       └──────┬──────┘       └─────────────────┘
       ┌──────▼──────┐
       │ VideoWriter │  H.264 via ffmpeg + audio remux
       └─────────────┘
```

Every arrow is a typed boundary. The pipeline does not know MediaPipe exists;
the tracker does not know what a video is; the renderer does not know what a
model is. Adding RetinaFace is one file and one decorator.

## Layout

```
facevision/
  config.py        frozen dataclasses; the whole run is one printable object
  geometry.py      Detection, vectorised IoU, NMS, Kalman box parameterisation
  detectors/
    base.py        FaceDetector ABC + registry + resize/rescale/NMS done once
    blazeface.py   MediaPipe BlazeFace   (default; CPU real-time)
    yolo_face.py   YOLOv8-face           (accuracy; profile + small faces)
    opencv_backends.py   ResNet-SSD, Haar baseline, scripted stub
  tracking.py      SORT: constant-velocity Kalman + Hungarian association
  drawing.py       brackets, per-ID colour, dashed-while-coasting, HUD
  video_io.py      streaming reader, H.264 writer, audio remux
  pipeline.py      orchestration, stage timings, fail-soft-per-frame
  reporting.py     RunMetrics + JSON sidecar
  cli.py           argparse entrypoint
tests/             33 tests, no weights, no network, ~2s
```

## Outputs

**`annotated.mp4`** — the render, with audio preserved.

**`detections.json`** — the machine-readable artifact. Config, environment,
video metadata, per-stage timings, and every box on every frame:

```json
{
  "schema_version": "1.0",
  "config": { "detector": { "backend": "blazeface", "score_threshold": 0.4 } },
  "metrics": { "unique_faces_tracked": 3, "throughput_fps": 31.4 },
  "timings": { "detect": { "mean_ms": 18.2, "share_pct": 71.3 } },
  "frames": [
    { "frame_index": 0, "timestamp_ms": 0.0, "num_faces": 2,
      "tracks": [{ "track_id": 1, "xyxy": [412.3, 188.0, 502.9, 301.4],
                   "score": 0.97, "coasting": false }] }
  ]
}
```

The video is the demo; this is the product. A downstream consumer (blur service,
analytics, labelling review) should never have to re-run the model to recover
numbers from pixels.

## Tests

```bash
pytest tests/ -q     # 33 passed in ~2s
```

They run the real pipeline — real decode, real tracker, real render, real
encode — against a synthetic clip and the scripted `stub` backend. No weights,
no network, no GPU. Each tracker test encodes one claim made above: if
"coasts through a dropout" stops being true, `test_track_coasts_through_a_detector_dropout`
goes red.

## Backends

| Backend | Model | Speed (CPU 720p) | Best at | Cost |
|---|---|---|---|---|
| `blazeface` | MediaPipe BlazeFace | ~30-60 fps | frontal, in-focus | 1.5 MB |
| `yolo` | YOLOv8n-face (WIDER FACE) | ~8-15 fps | profile, small, crowded | 6 MB + torch |
| `opencv_ssd` | ResNet-10 SSD 300×300 | ~15-25 fps | zero extra deps | 10 MB |
| `haar` | Viola-Jones (2001) | ~20-40 fps | nothing; it's the baseline | bundled |
| `stub` | scripted | — | tests | — |

## Notes

- BlazeFace is the default because it clears real-time on a CPU Colab runtime.
  A reviewer who gets a CPU allocation still sees the pipeline work.
- `frame_stride=2` roughly halves detector cost with no visible loss on 25 fps
  footage — a face does not move meaningfully in 40 ms. This only works
  *because* there is a tracker to interpolate.
- SORT is reimplemented (~150 lines) rather than pip-installed: vendoring a
  tracker into an interview submission is worse than writing one, and the
  DeepSORT appearance head buys nothing on a short clip.

## References

- Bazarevsky et al., *BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs*, CVPRW 2019. [arXiv:1907.05047](https://arxiv.org/abs/1907.05047)
- Bewley et al., *Simple Online and Realtime Tracking*, ICIP 2016. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Yang et al., *WIDER FACE: A Face Detection Benchmark*, CVPR 2016.
- YOLOv8-face weights: [akanametov/yolo-face](https://github.com/akanametov/yolo-face) (AGPL-3.0, referenced not vendored)

All algorithm implementations here are written from the papers. No code copied
from tutorials or repos; where an idea is borrowed, the source is cited above
and in the relevant module docstring.

## License

MIT — Anant Sharma
