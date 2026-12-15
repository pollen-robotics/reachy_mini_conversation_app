"""Ask Google's Gemini Decision 2 model narrow questions about text, images, audio, or video.

One request carries every question about the same multimodal input; answers come back typed with zero output tokens:
a Noul is a probability of yes, a Choice the most likely option with every option's probability, and a Score a
rubric rating. Each request is added to the usage ledger under its feature.
"""

import io
import os
import wave
import base64
import logging
import tempfile
import subprocess
from typing import Any, Final
from pathlib import Path
from collections.abc import Sequence

import httpx
import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.usage_costs import get_ledger


logger = logging.getLogger(__name__)

GEMINI_DECISIONS_URL: Final[str] = "https://generativelanguage.googleapis.com/v1beta/decisions"
# GEMINI_DECISION_MODEL=gemini-decision-1 in .env rolls back to the first model.
DEFAULT_MODEL: Final[str] = (os.getenv("GEMINI_DECISION_MODEL") or "").strip() or "gemini-decision-2"
_FFMPEG_TIMEOUT_S: Final[float] = 10.0


class DecisionError(RuntimeError):
    """Gemini Decision 2 could not be reached or answered something unreadable."""


def text_part(text: str) -> dict[str, Any]:
    """Return one text input part."""
    return {"type": "text", "text": text}


def image_part(data: bytes, *, mime_type: str = "image/jpeg", resolution: str = "low") -> dict[str, Any]:
    """Return one inline image input part."""
    return {
        "type": "image",
        "data": base64.b64encode(data).decode(),
        "mime_type": mime_type,
        "resolution": resolution,
    }


def audio_part(data: bytes, *, mime_type: str = "audio/wav") -> dict[str, Any]:
    """Return one inline audio input part."""
    return {
        "type": "audio",
        "data": base64.b64encode(data).decode(),
        "mime_type": mime_type,
    }


def video_part(data: bytes, *, mime_type: str = "video/mp4", resolution: str = "low") -> dict[str, Any]:
    """Return one inline video input part."""
    return {
        "type": "video",
        "data": base64.b64encode(data).decode(),
        "mime_type": mime_type,
        "resolution": resolution,
    }


def encode_wav(pcm: NDArray[np.int16], sample_rate: int = 16000) -> bytes:
    """Encode mono 16-bit PCM samples as WAV bytes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    return buffer.getvalue()


def encode_mp4(frames: Sequence[bytes], *, fps: float = 4.0, width: int = 320) -> bytes:
    """Encode a sequence of JPEG frames into a small H.264 MP4 clip using ffmpeg.

    Raises DecisionError when ``frames`` is empty or ffmpeg is unavailable or fails.
    """
    if not frames:
        raise DecisionError("no_frames")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        output_path = Path(tmp.name)
    try:
        process = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-framerate",
                f"{fps:.2f}",
                "-i",
                "pipe:0",
                "-vf",
                f"scale={width}:-2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            input=b"".join(frames),
            capture_output=True,
            timeout=_FFMPEG_TIMEOUT_S,
            check=False,
        )
        if process.returncode != 0:
            raise DecisionError(f"ffmpeg_exit_{process.returncode}")
        data = output_path.read_bytes()
        if not data:
            raise DecisionError("ffmpeg_empty")
        return data
    except (OSError, subprocess.SubprocessError) as error:
        raise DecisionError(type(error).__name__) from error
    finally:
        output_path.unlink(missing_ok=True)


async def ask(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    parts: Sequence[dict[str, Any]],
    questions: dict[str, dict[str, Any]],
    feature: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, dict[str, Any]]:
    """Ask ``questions`` about multimodal ``parts`` and return the answers by question id.

    Raises DecisionError when the request fails or the answer cannot be read.
    """
    try:
        response = await client.post(
            GEMINI_DECISIONS_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={"model": model, "input": list(parts), "questions": questions},
        )
        response.raise_for_status()
        body = response.json()
        answers = body["answers"]
        if not isinstance(answers, dict):
            raise TypeError("answers")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise DecisionError(type(error).__name__) from error

    usage = body.get("usage") or {}
    tokens: dict[str, int] = {}
    for entry in usage.get("input_tokens_by_modality") or []:
        if isinstance(entry, dict) and "modality" in entry and "tokens" in entry:
            modality = str(entry["modality"]).lower()
            count = int(entry["tokens"] or 0)
            if count > 0:
                tokens[f"input_{modality}"] = tokens.get(f"input_{modality}", 0) + count
    if not tokens:
        total = int(usage.get("total_input_tokens") or 0)
        if total > 0:
            tokens["input_text"] = total
    _record_usage(feature, model, tokens)
    return answers


def _record_usage(feature: str, model: str, tokens: dict[str, int]) -> None:
    """Add one request to the usage ledger; never raises."""
    try:
        get_ledger().record(feature, model, {kind: count for kind, count in tokens.items() if count})
    except Exception as error:  # usage tracking must never break a feature
        logger.debug("Usage tracking failed: %s", type(error).__name__)
