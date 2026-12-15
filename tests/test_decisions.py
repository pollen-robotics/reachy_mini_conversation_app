"""Tests for Gemini Decision 2 helper, clip encoders, usage pricing, recent audio capture, and Big Brain audio judge."""

import io
import json
import wave
from typing import Any
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from reachy_mini_conversation_app import decisions
from reachy_mini_conversation_app.decisions import (
    DecisionError,
    text_part,
    audio_part,
    encode_mp4,
    encode_wav,
    image_part,
    video_part,
)
from reachy_mini_conversation_app.usage_costs import UsageLedger, estimate_cost
from reachy_mini_conversation_app.voice_identity import SAMPLE_RATE, VoiceIdentity
from reachy_mini_conversation_app.games.big_brain_judge import Judge, Ruling


def _sample_jpeg(rgb: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), rgb).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_part_builders_and_wav_encoder() -> None:
    """Part builders produce the v1beta Decisions schema and encode_wav writes valid 16 kHz mono WAV."""
    assert text_part("hi") == {"type": "text", "text": "hi"}
    img = image_part(b"jpg", resolution="medium")
    assert img["type"] == "image" and img["mime_type"] == "image/jpeg" and img["resolution"] == "medium"
    aud = audio_part(b"wav")
    assert aud["type"] == "audio" and aud["mime_type"] == "audio/wav"
    vid = video_part(b"mp4", resolution="low")
    assert vid["type"] == "video" and vid["mime_type"] == "video/mp4" and vid["resolution"] == "low"

    pcm = np.zeros(1600, dtype=np.int16)
    raw = encode_wav(pcm, sample_rate=16000)
    with wave.open(io.BytesIO(raw), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.getnframes() == 1600


def test_encode_mp4_encodes_jpeg_frames() -> None:
    """encode_mp4 builds an MP4 clip from JPEG frames and rejects empty input."""
    with pytest.raises(DecisionError):
        encode_mp4([])
    mp4 = encode_mp4([_sample_jpeg((200, 30, 30)), _sample_jpeg((30, 30, 200))], fps=4.0)
    assert len(mp4) > 100
    assert b"ftyp" in mp4[:32]


@pytest.mark.asyncio
async def test_ask_sends_v1beta_payload_and_records_modality_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """decisions.ask posts to v1beta/decisions, returns answers, and records modality token counts."""
    seen: list[dict[str, Any]] = []
    ledger = UsageLedger(tmp_path / "usage.json")
    monkeypatch.setattr(decisions, "get_ledger", lambda: ledger)

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == decisions.GEMINI_DECISIONS_URL
        assert request.headers["x-goog-api-key"] == "test-key"
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "answers": {"moved": {"type": "noul", "noul": 0.88, "confidence": 0.88}},
                "usage": {
                    "total_input_tokens": 300,
                    "input_tokens_by_modality": [
                        {"modality": "text", "tokens": 100},
                        {"modality": "video", "tokens": 200},
                    ],
                    "total_output_tokens": 0,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        answers = await decisions.ask(
            client,
            api_key="test-key",
            parts=[video_part(b"mp4")],
            questions={"moved": {"type": "noul", "instructions": "Did they move?"}},
            feature="game_decision",
        )

    assert answers["moved"]["noul"] == pytest.approx(0.88)
    assert seen[0]["model"] == "gemini-decision-2"
    cost = estimate_cost("gemini-decision-2", {"input_text": 100, "input_video": 200})
    assert cost == pytest.approx(300 / 1_000_000 * 0.10)


@pytest.mark.asyncio
async def test_ask_raises_decision_error_on_http_failure() -> None:
    """HTTP errors raise DecisionError rather than leaking httpx exceptions."""
    transport = httpx.MockTransport(lambda _: httpx.Response(503, text="busy"))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(DecisionError):
            await decisions.ask(
                client,
                api_key="k",
                parts=[text_part("hi")],
                questions={"ok": {"type": "noul", "instructions": "ok?"}},
                feature="test",
            )


def test_voice_identity_recent_audio_wav_excludes_own_speech(tmp_path: Path) -> None:
    """recent_audio_wav returns room audio as 16 kHz WAV while skipping Reachy's own playback."""
    now = 100.0
    voice = VoiceIdentity(tmp_path / "voices.json", clock=lambda: now)
    own_until = 100.5
    voice.own_voice_until = lambda: own_until

    # 0.5 s during Reachy's own speech (excluded), then 0.5 s of room audio (included).
    voice.feed((SAMPLE_RATE, np.full(8000, 1000, dtype=np.int16)))
    now = 101.2
    voice.feed((SAMPLE_RATE, np.full(8000, 500, dtype=np.int16)))

    wav = voice.recent_audio_wav(2.0)
    assert wav is not None
    with wave.open(io.BytesIO(wav), "rb") as handle:
        assert handle.getframerate() == SAMPLE_RATE
        assert handle.getnframes() == 8000


@pytest.mark.asyncio
async def test_big_brain_judge_uses_raw_audio_and_falls_back_to_jev(tmp_path: Path) -> None:
    """Spoken answers with audio go to Gemini Decision 2 even when ASR is empty; errors fall back to Jev."""
    calls: list[str] = []

    async def fake_decisions(parts: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
        calls.append("decisions")
        assert any(p.get("type") == "audio" for p in parts)
        return {"right": {"type": "noul", "noul": 0.92}, "too_broad": {"type": "noul", "noul": 0.05}}

    async def fake_jev(
        state: dict[str, Any], questions: dict[str, Any], images: dict[str, bytes]
    ) -> dict[str, dict[str, Any]]:
        calls.append("jev")
        return {
            "right": {"type": "noul", "noul": 0.85},
            "too_broad": {"type": "noul", "noul": 0.05},
            "sounds_like": {"type": "noul", "noul": 0.1},
        }

    judge = Judge(tmp_path / "rulings.json", fake_jev, fake_decisions)
    # Empty ASR transcript with audio still gets judged via audio.
    ruling = await judge.rule("c1", "A famous jeweler", ["Tiffany's"], "", spoken=True, audio=b"wavbytes")
    assert ruling is Ruling.RIGHT
    assert calls == ["decisions"]

    # Typed answers never use audio.
    calls.clear()
    ruling_typed = await judge.rule(
        "c2", "A famous jeweler", ["Tiffany's"], "Tephanis", spoken=False, audio=b"wavbytes"
    )
    assert ruling_typed is Ruling.RIGHT
    assert calls == ["jev"]

    # DecisionError falls back to Jev seamlessly.
    calls.clear()

    async def failing_decisions(parts: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
        calls.append("decisions_err")
        raise DecisionError("timeout")

    fallback_judge = Judge(tmp_path / "rulings2.json", fake_jev, failing_decisions)
    ruling_fb = await fallback_judge.rule(
        "c3", "A famous jeweler", ["Tiffany's"], "Tephanis", spoken=True, audio=b"wav"
    )
    assert ruling_fb is Ruling.RIGHT
    assert calls == ["decisions_err", "jev"]

    # Direct-audio mode (prefer_audio=True) goes straight to Gemini Decision 2 without waiting on transcript matching.
    calls.clear()
    ruling_direct = await judge.rule(
        "c4", "A famous jeweler", ["Tiffany's"], "Tiffany's", spoken=True, audio=b"wav", prefer_audio=True
    )
    assert ruling_direct is Ruling.RIGHT
    assert calls == ["decisions"]
