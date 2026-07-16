"""Video reading and writing.

Two non-obvious things this module exists to get right:

**Streaming, not slurping.** The naive Colab notebook does
``frames = [f for f in video]`` and then runs out of RAM on anything longer than
a minute at 1080p (a 3-minute clip is ~11 GB uncompressed). This reader yields
batches and never holds more than ``batch_size`` frames, so memory is O(batch)
instead of O(video length). That single decision is the difference between a
demo that works on the test clip and a service that works on a 2-hour file.

**The mp4v problem.** ``cv2.VideoWriter`` with the ``mp4v`` fourcc writes an
MPEG-4 Part 2 stream that Chrome will not play. The notebook renders, the cell
shows a black box, and everyone blames the model. We write H.264 through ffmpeg
when it is available and fall back to ``mp4v`` + a warning when it is not.
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)

__all__ = ["VideoMeta", "VideoReader", "VideoWriter", "has_ffmpeg", "remux_audio"]


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


@dataclass(frozen=True, slots=True)
class VideoMeta:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    fourcc: str

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    def summary(self) -> str:
        return (
            f"{Path(self.path).name}: {self.resolution} @ {self.fps:.2f} fps, "
            f"{self.frame_count} frames ({self.duration_s:.1f}s), codec={self.fourcc}"
        )


class VideoReader:
    """Batched, streaming frame reader.

    ``frame_count`` from OpenCV is the container's *claim*, not ground truth --
    it is derived from metadata and is routinely wrong for VFR or truncated
    files. It is used for the progress bar only; the read loop terminates on the
    decoder returning False, never on the count.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if not Path(self.path).exists():
            raise FileNotFoundError(f"video not found: {self.path}")
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"OpenCV could not open {self.path}. The file may be corrupt, or "
                "your opencv build may lack the codec (try opencv-python, not "
                "opencv-python-headless-minimal)."
            )
        self.meta = self._read_meta()

    def _read_meta(self) -> VideoMeta:
        cap = self.cap
        raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip()
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            log.warning("invalid fps reported (%s); defaulting to 25.0", fps)
            fps = 25.0
        return VideoMeta(
            path=self.path,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fourcc=fourcc or "unknown",
        )

    def frames(self, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break

    def batches(
        self, batch_size: int = 8, max_frames: int | None = None
    ) -> Iterator[list[tuple[int, np.ndarray]]]:
        """Yield lists of ``(index, frame)``, the last one possibly short."""
        buf: list[tuple[int, np.ndarray]] = []
        for item in self.frames(max_frames):
            buf.append(item)
            if len(buf) == batch_size:
                yield buf
                buf = []
        if buf:
            yield buf

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class VideoWriter:
    """H.264 writer with an mp4v fallback.

    When ffmpeg is present we pipe raw BGR into it, which gives browser-playable
    H.264 and lets us set ``-pix_fmt yuv420p`` (without it, odd dimensions or
    yuv444 produce files QuickTime and Chrome silently refuse).
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        crf: int = 20,
        prefer_ffmpeg: bool = True,
    ) -> None:
        self.path = str(path)
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None

        if prefer_ffmpeg and has_ffmpeg():
            self._open_ffmpeg(crf)
        else:
            log.warning(
                "ffmpeg not found; falling back to the mp4v fourcc. The file will "
                "be valid but may not play inline in a browser."
            )
            self._open_cv2()

    def _open_ffmpeg(self, crf: int) -> None:
        # yuv420p + even dimensions are the compatibility contract for H.264 in
        # browsers. The scale filter rounds odd dimensions up rather than failing.
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}", "-r", f"{self.fps}",
            "-i", "-",
            "-vf", "scale=ceil(iw/2)*2:ceil(ih/2)*2",
            "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            self.path,
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def _open_cv2(self) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, (self.width, self.height))
        if not self._writer.isOpened():
            raise RuntimeError(f"could not open VideoWriter for {self.path}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = cv2.resize(frame, (self.width, self.height))
        if self._proc is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError as exc:  # pragma: no cover
                err = self._proc.stderr.read().decode(errors="replace")
                raise RuntimeError(f"ffmpeg died mid-write:\n{err}") from exc
        else:
            self._writer.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()
            self._proc.wait(timeout=120)
            if self._proc.returncode not in (0, None):  # pragma: no cover
                err = self._proc.stderr.read().decode(errors="replace")
                log.error("ffmpeg exited %s:\n%s", self._proc.returncode, err)
            self._proc = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def remux_audio(video_path: str, source_path: str) -> bool:
    """Copy the audio stream from ``source_path`` onto ``video_path`` in place.

    Stream-copies both tracks (``-c copy``), so this is a container operation --
    no re-encode, no quality loss, ~1 second even on a long file. Returns False
    (rather than raising) when the source has no audio, because a silent video is
    a normal input and not an error worth failing a 10-minute render over.
    """
    if not has_ffmpeg():
        log.warning("ffmpeg unavailable; output will have no audio")
        return False

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", source_path],
        capture_output=True, text=True,
    )
    if "audio" not in probe.stdout:
        log.info("source has no audio track; skipping remux")
        return False

    tmp = Path(tempfile.mkdtemp()) / "muxed.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_path, "-i", source_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-shortest",
        str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:  # pragma: no cover
        log.warning("audio remux failed: %s", res.stderr.strip()[:300])
        return False
    shutil.move(str(tmp), video_path)
    return True
