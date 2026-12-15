"""Tests for Freeze Dance (Estatuas Musicales): dance, freeze, and check video clip for wiggles."""

import asyncio
from typing import Any
from collections.abc import Callable, AsyncIterator

import pytest
import pytest_asyncio

from .fakes import FakeReachy, frame
from reachy_mini_conversation_app.games import hunt, freeze_dance
from reachy_mini_conversation_app.decisions import DecisionError
from reachy_mini_conversation_app.games.host import GameHost
from reachy_mini_conversation_app.games.catalog import parse_game_request
from reachy_mini_conversation_app.games.freeze_dance import FreezeDance


@pytest.fixture(autouse=True)
def fast_freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short dance and freeze windows so tests finish quickly."""
    monkeypatch.setattr(freeze_dance, "ROUNDS", 1)
    monkeypatch.setattr(freeze_dance, "DANCE_MIN_S", 0.05)
    monkeypatch.setattr(freeze_dance, "DANCE_MAX_S", 0.06)
    monkeypatch.setattr(freeze_dance, "SETTLE_S", 0.02)
    monkeypatch.setattr(freeze_dance, "FREEZE_CLIP_S", 0.08)
    monkeypatch.setattr(freeze_dance, "FREEZE_FPS", 25.0)
    monkeypatch.setattr(freeze_dance, "_BEAT_S", 0.03)
    monkeypatch.setattr(hunt, "OTHER_ROUND_ANSWER_S", 0.2)
    monkeypatch.setattr(freeze_dance, "encode_mp4", lambda frames, fps=4.0: b"fake-mp4")


@pytest_asyncio.fixture
async def game() -> AsyncIterator[tuple[FakeReachy, GameHost]]:
    """Run Freeze Dance over a pretend Reachy with camera frames."""
    reachy = FakeReachy(real_clock=True)
    for seed in range(200):
        reachy.frames.append(frame(seed))
    host = GameHost(reachy.services, {"freeze": FreezeDance})
    yield reachy, host
    host.end("test over", say=False)
    await asyncio.sleep(0.05)


async def _until(predicate: Callable[[], bool], timeout_s: float = 4.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition did not become true"
        await asyncio.sleep(0.01)


def test_catalog_recognizes_freeze_dance_in_both_languages() -> None:
    """Spanish and English names start Freeze Dance."""
    req_es = parse_game_request("juguemos a las estatuas")
    req_en = parse_game_request("let's play freeze dance")
    assert req_es is not None and req_es.game is not None and req_es.game.key == "freeze"
    assert req_en is not None and req_en.game is not None and req_en.game.key == "freeze"


@pytest.mark.asyncio
async def test_staying_frozen_wins_a_star(game: tuple[FakeReachy, GameHost]) -> None:
    """When Gemini Decision 2 sees no wiggle, the round wins a star and plays a happy move."""
    reachy, host = game
    seen_parts: list[Any] = []

    async def fake_decisions(parts: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
        seen_parts.extend(parts)
        return {
            "present": {"type": "noul", "noul": 0.95},
            "moved": {"type": "noul", "noul": 0.12},
        }

    reachy.services.decisions = fake_decisions
    host.start("freeze", "es")
    await _until(lambda: "¡Una estrella!" in reachy.said)
    assert any(p.get("type") == "video" for p in seen_parts)
    assert reachy.emotions == ["dance", "happy"]
    assert ("glow", "blue") in reachy.lights


@pytest.mark.asyncio
async def test_wiggling_gets_playful_laugh_and_no_star(game: tuple[FakeReachy, GameHost]) -> None:
    """When someone wiggles, Reachy laughs playfully and gives no star without eliminating anyone."""
    reachy, host = game

    async def fake_decisions(parts: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            "present": {"type": "noul", "noul": 0.95},
            "moved": {"type": "noul", "noul": 0.89},
        }

    reachy.services.decisions = fake_decisions
    host.start("freeze", "en")
    await _until(lambda: "No stars this time." in reachy.said)
    assert reachy.emotions == ["dance"]


@pytest.mark.asyncio
async def test_decision_error_degrades_generously(game: tuple[FakeReachy, GameHost]) -> None:
    """If Gemini Decision 2 fails, Freeze Dance never crashes and gives the kids the benefit of the doubt."""
    reachy, host = game

    async def failing_decisions(parts: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
        raise DecisionError("network")

    reachy.services.decisions = failing_decisions
    host.start("freeze", "en")
    await _until(lambda: "One star!" in reachy.said)
