"""Hosted voice discovery, caching and offline behavior."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

import reachy_mini_conversation_app.voice_catalog as catalog
from reachy_mini_conversation_app.config import (
    HF_AVAILABLE_VOICES,
    config,
    get_default_voice,
    refresh_available_voices,
)


@pytest.mark.asyncio
async def test_voice_refresh_retries_and_replaces_a_snapshot(
    monkeypatch: pytest.MonkeyPatch, voice_request: MagicMock
) -> None:
    """Concurrent pickers share one request and honor the server's retry delay."""
    now = 100.0
    monkeypatch.setattr(catalog, "monotonic", lambda: now)
    first = voice_request.return_value
    unavailable = httpx.Response(503, headers={"Retry-After": "90"}, request=first.request)
    changed = httpx.Response(200, json={"default": "Ryan", "voices": ["Ryan", "Nova"]}, request=first.request)
    voice_request.side_effect = [first, unavailable, changed]
    voices = first.json()["voices"]
    assert await asyncio.gather(refresh_available_voices(), refresh_available_voices()) == [voices, voices]
    now += 899
    assert await refresh_available_voices() == voices
    voice_request.assert_called_once()
    now += 1
    assert await refresh_available_voices() == voices
    now += 89
    assert await refresh_available_voices() == voices
    assert get_default_voice() == "NewVoice"
    now += 1
    assert await refresh_available_voices() == ["Ryan", "Nova"]
    assert get_default_voice() == "Ryan"


@pytest.mark.asyncio
async def test_voice_cache_survives_invalid_response_and_offline_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, voice_request: MagicMock
) -> None:
    """A fresh app can still use the previous valid catalog after a bad refresh."""
    now = 100.0
    monkeypatch.setattr(catalog, "monotonic", lambda: now)
    voices = await refresh_available_voices()
    now += 900
    voice_request.return_value = httpx.Response(
        200, json={"default": "absent", "voices": ["Ryan"]}, request=voice_request.return_value.request
    )
    assert await refresh_available_voices() == voices
    assert voice_request.call_count == 2
    voice_request.side_effect = httpx.ReadTimeout("offline")
    restarted = catalog.VoiceCatalogCache(tmp_path / "voice_catalog.json")
    restarted.refresh("https://example.test/session")
    assert restarted.current == catalog.VoiceCatalog("NewVoice", tuple(voices))


@pytest.mark.asyncio
async def test_local_mode_and_unusable_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, voice_request: MagicMock
) -> None:
    """Local sessions never contact the Space, and a cold outage leaves the presets usable."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    assert await refresh_available_voices() == HF_AVAILABLE_VOICES
    voice_request.assert_not_called()
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    (tmp_path / "voice_catalog.json").write_text("broken", encoding="utf-8")
    voice_request.side_effect = httpx.ConnectError("offline")
    assert await refresh_available_voices() == HF_AVAILABLE_VOICES
    assert get_default_voice() == "Aiden"
    voice_request.assert_called_once()
