"""Pemrosesan video CCTV frame-by-frame dan ekspor MP4 yang ramah browser."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable

import cv2

from pipeline import enhance_lowlight_cctv


@dataclass
class VideoResult:
    video_bytes: bytes
    mimetype: str
    extension: str
    browser_playable: bool
    total_frames: int
    source_fps: float
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    average_ms: float
    processing_fps: float
    output_megabytes: float


def _ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def process_video(
    raw_bytes: bytes,
    *,
    source_extension: str = ".mp4",
    max_frames: int | None = 300,
    max_output_size: tuple[int, int] | None = None,
    target_mean: float = 0.50,
    clahe_clip: float = 2.0,
    sigma_color: float = 35.0,
    sigma_space: float = 35.0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> VideoResult:
    """Proses video dengan pipeline yang sama. max_frames=None untuk semua.

    Waktu/frame dan FPS mengukur pemrosesan pipeline saja (tidak termasuk
    decoding, encoding dan transcode). Suara asli tidak disalin.
    """
    if not raw_bytes:
        raise ValueError("File video kosong.")
    if source_extension.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
        raise ValueError("Format video tidak didukung.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames harus positif atau None.")

    with tempfile.TemporaryDirectory(prefix="noxcitra_video_") as workdir:
        workdir_path = Path(workdir)
        inp = workdir_path / ("input" + source_extension.lower())
        inp.write_bytes(raw_bytes)
        capture = cv2.VideoCapture(str(inp))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Video tidak dapat dibuka OpenCV. Periksa format/codec file.")

        writer = None
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps < 1 or fps > 240:
                fps = 25.0
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width < 2 or height < 2:
                raise ValueError("Dimensi video tidak terbaca atau terlalu kecil.")
            source_width, source_height = width, height
            if max_output_size is not None:
                max_width, max_height = max_output_size
                if max_width < 2 or max_height < 2:
                    raise ValueError("Batas resolusi output tidak valid.")
                scaling = min(1.0, max_width / width, max_height / height)
                if scaling < 1.0:
                    width = max(2, (int(width * scaling) // 2) * 2)
                    height = max(2, (int(height * scaling) // 2) * 2)
            target_frames = min(frame_count, max_frames) if frame_count > 0 and max_frames else (max_frames or max(frame_count, 0))

            raw_output = workdir_path / "hasil_sementara.mp4"
            writer = cv2.VideoWriter(str(raw_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            fallback_avi = False
            if not writer.isOpened():
                writer.release()
                raw_output = workdir_path / "hasil_sementara.avi"
                writer = cv2.VideoWriter(str(raw_output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
                fallback_avi = True
                if not writer.isOpened():
                    raise RuntimeError("OpenCV VideoWriter gagal dibuat; periksa codec video pada sistem.")

            processed = 0
            pipeline_seconds = 0.0
            while True:
                if max_frames is not None and processed >= max_frames:
                    break
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                if frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
                    frame_bgr = cv2.resize(frame_bgr, (width, height))
                t0 = time.perf_counter()
                result = enhance_lowlight_cctv(
                    frame_bgr,
                    target_mean=target_mean,
                    clahe_clip=clahe_clip,
                    sigma_color=sigma_color,
                    sigma_space=sigma_space,
                )
                pipeline_seconds += time.perf_counter() - t0
                writer.write(result["final_bgr"])
                processed += 1
                if progress_callback and (processed == 1 or processed % 10 == 0 or processed == target_frames):
                    progress_callback(processed, target_frames)
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if processed == 0:
            raise ValueError("Video tidak memiliki frame yang dapat dibaca.")
        if progress_callback:
            progress_callback(processed, processed)

        # Browser biasanya tidak mendukung MPEG-4 Part 2 (mp4v).
        # Transcode ke H.264 untuk st.video; fallback tetap dapat diunduh.
        ffmpeg = _ffmpeg_executable()
        final = raw_output
        playable = False
        if ffmpeg:
            h264 = workdir_path / "cctv_enhanced_h264.mp4"
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_output),
                "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(h264),
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
                if h264.is_file() and h264.stat().st_size:
                    final = h264
                    playable = True
            except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass

        payload = final.read_bytes()
        ext = final.suffix
        return VideoResult(
            video_bytes=payload,
            mimetype="video/mp4" if ext == ".mp4" else "video/x-msvideo",
            extension=ext,
            browser_playable=playable,
            total_frames=processed,
            source_fps=fps,
            input_size=(source_width, source_height),
            output_size=(width, height),
            average_ms=round(pipeline_seconds * 1000.0 / processed, 2),
            processing_fps=round(processed / max(pipeline_seconds, 1e-9), 2),
            output_megabytes=round(len(payload) / (1024 * 1024), 2),
        )
