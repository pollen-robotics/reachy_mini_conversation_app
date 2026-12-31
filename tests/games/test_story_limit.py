"""Tests for the kids' story limit: 3 before noon and 3 after, with Eduardo, Adriana and the app above it."""

import asyncio
from typing import Any
from pathlib import Path
from datetime import datetime, timedelta

import pytest

from .fakes import FakeReachy, ticks
from .test_story import COMMON, _game, _info, _until, _folder, quick_story, _answer_clips  # noqa: F401
from reachy_mini_conversation_app.games import host as host_module
from reachy_mini_conversation_app.games.host import GameHost, GameState
from reachy_mini_conversation_app.games.catalog import GAMES, GameRequest
from reachy_mini_conversation_app.tools.play_game import PlayGame
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.games.story_limit import PER_HALF, StoryLimit


MORNING = datetime(2026, 12, 2, 9, 0).astimezone()
LIMIT_LINES = """
last_morning: {es: "¡El último de esta mañana!", it: "L'ultima di stamattina!"}
last_afternoon: {es: "¡El último de hoy!", it: "L'ultima di oggi!"}
enough_morning: {es: "¡En la tarde más!", it: "Nel pomeriggio!"}
enough_afternoon: {es: "¡Mañana más!", it: "Domani!"}
"""


class _Clock:
    def __init__(self, at: datetime = MORNING) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def _limit(tmp_path: Path, clock: _Clock, told: int = 0) -> StoryLimit:
    limit = StoryLimit(tmp_path / "stories-told.json", now=clock)
    for _ in range(told):
        limit.count("tres_cerditos")
    return limit


def _parents(reachy: FakeReachy, *, voice: bool = False, face: bool = False) -> list[bool]:
    """Make Eduardo's voice (or face) pass the parent check; return each check's ``look``."""
    looks: list[bool] = []

    async def parent_spoke(look: bool) -> bool:
        looks.append(look)
        return voice or (look and face)

    reachy.services.parent_spoke = parent_spoke
    return looks


# Counting --------------------------------------------------------------------------------------------


def test_three_before_noon_and_three_after_kept_across_restarts(tmp_path: Path) -> None:
    """Morning and afternoon each allow three; the count survives a restart, and a new day starts fresh."""
    clock = _Clock()
    limit = _limit(tmp_path, clock, told=PER_HALF)
    assert limit.left() == 0 and limit.status() == {"told": 3, "max": 3, "morning": True}
    assert StoryLimit(tmp_path / "stories-told.json", now=clock).left() == 0
    clock.at = MORNING.replace(hour=12)
    assert limit.left() == 3 and not limit.morning()
    stamp = limit.count("cenicienta")
    assert limit.left() == 2
    limit.uncount(stamp)
    assert limit.left() == 3
    clock.at = MORNING + timedelta(days=1)
    assert limit.left() == 3


def test_an_unreadable_file_starts_from_nothing(tmp_path: Path) -> None:
    """A broken file is not a reason to refuse stories."""
    (tmp_path / "stories-told.json").write_text("{nope", encoding="utf-8")
    assert StoryLimit(tmp_path / "stories-told.json", now=_Clock()).left() == PER_HALF


# The host --------------------------------------------------------------------------------------------


def _story_host(reachy: FakeReachy, limit: StoryLimit, tmp_path: Path) -> GameHost:
    factory = _game(_folder(tmp_path), tmp_path / "data", record=False)
    return GameHost(reachy.services, {"tres_cerditos": factory, "cenicienta": factory}, limit)


@pytest.mark.asyncio
async def test_the_kids_fourth_story_is_refused_but_a_parents_and_the_apps_are_not(tmp_path: Path) -> None:
    """Past three, the kids' start is refused; a parent's start goes ahead and is not counted."""
    reachy, clock = FakeReachy(), _Clock()
    limit = _limit(tmp_path, clock, told=PER_HALF)
    host = _story_host(reachy, limit, tmp_path)
    problem = host.start("tres_cerditos", "es")
    assert problem is not None and "Eduardo or Adriana" in problem and host.state is GameState.IDLE
    assert host.start("tres_cerditos", "es", by_parent=True) is None
    await ticks(0.05)
    assert host.state is GameState.PLAYING and limit.told() == PER_HALF
    assert host.status()["stories"] == {"told": 3, "max": 3, "morning": True}
    host.end("test", say=False)
    await ticks(0.05)


@pytest.mark.asyncio
async def test_a_story_stopped_in_its_first_minutes_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped early it is given back; played past COUNTS_AFTER_S it stays counted."""
    reachy, clock = FakeReachy(), _Clock()
    limit = _limit(tmp_path, clock)
    host = _story_host(reachy, limit, tmp_path)
    assert host.start("tres_cerditos", "es") is None
    assert limit.told() == 1
    host.end("admin app", say=False)
    assert limit.told() == 0
    monkeypatch.setattr(host_module, "COUNTS_AFTER_S", 0.0)
    assert host.start("tres_cerditos", "es") is None
    host.end("admin app", say=False)
    await ticks(0.05)
    assert limit.told() == 1


@pytest.mark.asyncio
async def test_a_kid_asking_past_the_limit_hears_no_more_and_nothing_is_offered(tmp_path: Path) -> None:
    """Asking "cuéntanos un cuento" past three: the camera looks too, then "en la tarde les cuento más"."""
    reachy, clock = FakeReachy(), _Clock()
    looks = _parents(reachy)
    host = _story_host(reachy, _limit(tmp_path, clock, told=PER_HALF), tmp_path)
    reply = await host.request(GameRequest(GAMES["tres_cerditos"], "es"))
    assert reply.text == "Ya les conté tres cuentos esta mañana. ¡En la tarde les cuento más!"
    assert looks == [True] and host.state is GameState.IDLE
    clock.at = MORNING.replace(hour=18)
    host = _story_host(reachy, _limit(tmp_path / "pm", clock, told=PER_HALF), tmp_path / "pm")
    reply = await host.request(GameRequest(None, "it", story=True))
    assert reply.text == "Vi ho già raccontato tre storie oggi pomeriggio. Domani ve ne racconto altre!"


@pytest.mark.asyncio
async def test_a_parent_asking_past_the_limit_is_asked_and_their_yes_starts_it_uncounted(tmp_path: Path) -> None:
    """Eduardo's voice passes: the usual question, a yes starts it, and the kids' count stays at three."""
    reachy, clock = FakeReachy(), _Clock()
    _parents(reachy, face=True)
    limit = _limit(tmp_path, clock, told=PER_HALF)
    host = _story_host(reachy, limit, tmp_path)
    reply = await host.request(GameRequest(GAMES["tres_cerditos"], "es"))
    assert reply.text is not None and reply.text.startswith("¿Quieren que les cuente")
    await host._start_answer("sí")
    await ticks(0.05)
    assert host.state is GameState.PLAYING and limit.told() == PER_HALF
    host.end("test", say=False)
    await ticks(0.05)


@pytest.mark.asyncio
async def test_with_stories_left_only_the_voice_is_checked_and_a_parents_story_is_free(tmp_path: Path) -> None:
    """Under the limit nobody waits for the camera; Mom's request does not use up one of the kids' three."""
    reachy, clock = FakeReachy(), _Clock()
    looks = _parents(reachy, voice=True)
    limit = _limit(tmp_path, clock)
    host = _story_host(reachy, limit, tmp_path)
    await host.request(GameRequest(GAMES["tres_cerditos"], "es"))
    await host._start_answer("sí")
    assert looks == [False] and limit.told() == 0
    host.end("test", say=False)
    _parents(reachy)
    await host.request(GameRequest(GAMES["tres_cerditos"], "es"))
    await host._start_answer("sí")
    assert limit.told() == 1
    host.end("test", say=False)
    await ticks(0.05)


@pytest.mark.asyncio
async def test_a_pat_past_the_limit_is_refused_out_loud(tmp_path: Path) -> None:
    """The question was asked for a game, then a kid named a story: refused, with the line."""
    reachy, clock = FakeReachy(), _Clock()
    host = _story_host(reachy, _limit(tmp_path, clock, told=PER_HALF), tmp_path)
    host.offer(GameRequest(GAMES["tres_cerditos"], "es"))
    await host._start_answer("sí")
    await ticks(0.05)
    assert host.state is GameState.IDLE
    assert reachy.said[-1] == "Ya les conté tres cuentos esta mañana. ¡En la tarde les cuento más!"


@pytest.mark.asyncio
async def test_a_card_past_the_limit_is_refused_out_loud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody knows whose hand holds the card, so its story is the kids'."""
    reachy = FakeReachy()
    limit = _limit(tmp_path, _Clock(), told=PER_HALF)
    host = GameHost(reachy.services, {"test_story": _limited_story(tmp_path, monkeypatch)}, limit)
    host.card_in("test_story", "es")
    await ticks(0.05)
    assert host.state is GameState.IDLE
    assert reachy.said == ["Ya les conté tres cuentos esta mañana. ¡En la tarde les cuento más!"]


# Telling ---------------------------------------------------------------------------------------------


def _limited_story(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setitem(GAMES, "test_story", _info())  # counted as a story by the host
    folder = _folder(tmp_path)
    (folder / "common.yaml").write_text(COMMON + LIMIT_LINES, encoding="utf-8")
    return _game(folder, tmp_path / "data", record=True)


@pytest.mark.asyncio
async def test_the_kids_third_story_says_it_is_the_last_and_asks_for_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Up front, "¡el último de esta mañana!"; at the end no "¿Otro cuento?", just goodbye."""
    reachy, clock = FakeReachy(real_clock=True, recorded=True), _Clock()
    limit = _limit(tmp_path, clock, told=PER_HALF - 1)
    host = GameHost(reachy.services, {"test_story": _limited_story(tmp_path, monkeypatch)}, limit)
    answering = asyncio.create_task(_answer_clips(reachy, {}))
    assert host.start("test_story", "es") is None
    await _until(lambda: host.state is GameState.IDLE, 8.0)
    answering.cancel()
    played = [text for text, _ in reachy.clips]
    assert played[0] == "¡El último de esta mañana!" and played.index("Había una vez.") > 0
    assert "¿Otro cuento?" not in played and played[-1] == "¡Chao!"


@pytest.mark.asyncio
async def test_after_a_parents_story_past_the_limit_a_kids_yes_is_not_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reachy asks "¿otro cuento?"; the kids say yes, no parent is heard or seen: "¡En la tarde más!"."""
    reachy, clock = FakeReachy(real_clock=True, recorded=True), _Clock()
    looks = _parents(reachy)
    limit = _limit(tmp_path, clock, told=PER_HALF)
    host = GameHost(reachy.services, {"test_story": _limited_story(tmp_path, monkeypatch)}, limit)
    answering = asyncio.create_task(_answer_clips(reachy, {"¿Otro cuento?": "¡sí, otra vez!"}))
    assert host.start("test_story", "es", by_parent=True) is None
    await _until(lambda: host.state is GameState.IDLE, 8.0)
    answering.cancel()
    played = [text for text, _ in reachy.clips]
    assert "¡El último de esta mañana!" not in played and "¿Otro cuento?" in played
    assert played[-1] == "¡En la tarde más!" and played.count("Había una vez.") == 1 and looks == [True]


@pytest.mark.asyncio
async def test_a_parents_yes_to_another_story_past_the_limit_tells_it_uncounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dad answers "otra vez": the story is told again, and the kids' count does not move."""
    reachy, clock = FakeReachy(real_clock=True, recorded=True), _Clock()
    _parents(reachy, voice=True)
    limit = _limit(tmp_path, clock, told=PER_HALF)
    host = GameHost(reachy.services, {"test_story": _limited_story(tmp_path, monkeypatch)}, limit)
    answering = asyncio.create_task(_answer_clips(reachy, {"¿Otro cuento?": "¡sí, otra vez!"}))
    assert host.start("test_story", "es", by_parent=True) is None
    await _until(lambda: [text for text, _ in reachy.clips].count("Había una vez.") == 2, 8.0)
    host.end("test", say=False)
    answering.cancel()
    assert limit.told() == PER_HALF


# Gemini ----------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_gets_no_rules_for_a_story_past_the_limit(tmp_path: Path) -> None:
    """A kid's request past three: Gemini is told to say the line; a parent's gets the rules and starts uncounted."""
    reachy, clock = FakeReachy(), _Clock()
    looks = _parents(reachy)
    limit = _limit(tmp_path, clock, told=PER_HALF)
    host = _story_host(reachy, limit, tmp_path)
    deps = ToolDependencies(reachy_mini=None, movement_manager=None)
    deps.games = host
    deps.end_conversation = lambda goodbye=True: {"status": "ending"}
    tool = PlayGame()
    refused = await tool(deps, game="tres_cerditos", action="rules", language="es")
    assert "En la tarde les cuento más" in refused["instruction"] and looks == [True]
    assert "error" in await tool(deps, game="tres_cerditos", action="start", language="es")
    _parents(reachy, voice=True)
    assert "ask" in await tool(deps, game="tres_cerditos", action="rules", language="es")
    started = await tool(deps, game="tres_cerditos", action="start", language="es")
    assert started["status"] == "started" and limit.told() == PER_HALF
    host.end("test", say=False)
    await ticks(0.05)
