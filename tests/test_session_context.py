import asyncio
from pathlib import Path
from datetime import UTC, datetime
from zoneinfo import ZoneInfo
from unittest.mock import AsyncMock, MagicMock

import pytest

import reachy_mini_conversation_app.session_context as session_context_mod
import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.memory import clear_memory_facts
from reachy_mini_conversation_app.session_context import (
    SessionContext,
    read_context,
    record_opening,
    update_context,
    refresh_identity,
    record_session_start,
    build_greeting_context,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.note_topic import NoteTopic
from reachy_mini_conversation_app.tools.save_scene import SaveScene
from reachy_mini_conversation_app.tools.save_topics import SaveTopics
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler


NOW = datetime(2026, 12, 17, 14, 49, tzinfo=UTC)
THREE_DAYS_AGO_MS = int(NOW.timestamp() * 1000) - 3 * 24 * 3600 * 1000


@pytest.fixture(autouse=True)
def _no_process_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TZ", raising=False)


def test_first_conversation_without_a_known_timezone() -> None:
    """With nothing stored, the briefing says so and keeps the time of day out."""
    briefing = build_greeting_context(SessionContext(), now=NOW, network=None, has_image=False)

    assert "very first conversation" in briefing
    assert "do not mention the time of day" in briefing


def test_same_network_gives_local_time_gap_and_openings() -> None:
    """A returning robot on the same network gets its local time, the gap and the openings to avoid."""
    previous = SessionContext(
        session_count=4,
        last_started_at=THREE_DAYS_AGO_MS,
        recent_openings=["Hello again!"],
        timezone="Europe/Paris",
        network="Home",
        place="office desk",
        scene="A desk by a window.",
    )

    briefing = build_greeting_context(previous, now=NOW, network="Home", has_image=True)

    assert "Thursday 17 December, 15:49 (afternoon)" in briefing
    assert "3 days ago (4 so far)" in briefing
    assert '"Hello again!"' in briefing
    assert '"office desk"' in briefing
    assert "compared with last time: same" in briefing


def test_new_network_drops_the_cached_local_time() -> None:
    """After a network change the cached timezone may be wrong, so the time of day is left out."""
    previous = SessionContext(timezone="Europe/Paris", network="Home", place="office desk")

    briefing = build_greeting_context(previous, now=NOW, network="Hotel", has_image=True)

    assert "do not mention the time of day" in briefing
    assert "compared with last time: different" in briefing


def test_store_keeps_the_three_latest_openings(tmp_path: Path) -> None:
    """Openings are stored newest first and capped, alongside the other fields."""
    update_context(tmp_path, session_count=2)
    for opening in ("one", "two", "three", "four"):
        record_opening(tmp_path, opening)

    stored = read_context(tmp_path)
    assert stored.recent_openings == ["four", "three", "two"]
    assert stored.session_count == 2


@pytest.mark.asyncio
async def test_save_scene_keeps_the_previous_place_for_an_unusable_picture(tmp_path: Path) -> None:
    """An empty place label means the picture was unusable, so the stored scene stays."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path)

    await SaveScene()(deps, place="kitchen", description="White cupboards.")
    await SaveScene()(deps, place="", description="Too dark.")

    stored = read_context(tmp_path)
    assert (stored.place, stored.scene) == ("kitchen", "White cupboards.")


@pytest.mark.asyncio
async def test_startup_greeting_sends_the_frame_and_then_a_silent_scene_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The greeting carries the briefing and the frame; once spoken, a save_scene-only call is required."""
    robot = MagicMock()
    robot.media.get_frame_jpeg.return_value = b"jpeg"
    deps = ToolDependencies(
        reachy_mini=robot, movement_manager=MagicMock(), instance_path=tmp_path, camera_enabled=True
    )
    handler = HuggingFaceRealtimeHandler(deps, instance_path=str(tmp_path))
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "Greet the user.")
    monkeypatch.setattr(hf_mod, "read_network", lambda _deps: "Home")
    monkeypatch.setattr(hf_mod, "refresh_identity", AsyncMock())
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"save_scene": SaveScene()})

    await handler._send_startup_greeting_prompt()

    picture = [{"type": "input_image", "image_url": "data:image/jpeg;base64,anBlZw=="}]
    sent = [call.kwargs["item"]["content"] for call in handler.connection.conversation.item.create.await_args_list]
    assert sent[0] == picture
    assert sent[1][0]["text"].endswith("Greet the user.")
    assert "very first conversation" in sent[1][0]["text"]
    assert handler._pending_responses.get_nowait() == {}
    stored = read_context(tmp_path)
    assert (stored.session_count, stored.network) == (1, "Home")

    assert handler._scene_frame == b"jpeg"
    await handler._request_scene_save(b"jpeg")

    sent = [call.kwargs["item"]["content"] for call in handler.connection.conversation.item.create.await_args_list]
    assert sent[2] == picture
    response = handler._pending_responses.get_nowait()["response"]
    assert response["tool_choice"] == "required"
    assert [tool["name"] for tool in response["tools"]] == ["save_scene"]


@pytest.mark.asyncio
async def test_startup_greeting_survives_a_broken_briefing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A context file that cannot be read still leaves the robot greeting, without the briefing or the frame."""
    robot = MagicMock()
    robot.media.get_frame_jpeg.return_value = b"jpeg"
    deps = ToolDependencies(
        reachy_mini=robot, movement_manager=MagicMock(), instance_path=tmp_path, camera_enabled=True
    )
    handler = HuggingFaceRealtimeHandler(deps, instance_path=str(tmp_path))
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "Greet the user.")
    monkeypatch.setattr(hf_mod, "read_network", lambda _deps: "Home")
    monkeypatch.setattr(hf_mod, "record_session_start", MagicMock(side_effect=OSError("read-only file system")))
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"save_scene": SaveScene()})

    await handler._send_startup_greeting_prompt()

    content = handler.connection.conversation.item.create.await_args.kwargs["item"]["content"]
    assert content == [{"type": "input_text", "text": "Greet the user."}]
    assert handler._pending_responses.qsize() == 1


@pytest.mark.asyncio
async def test_a_personality_switch_greeting_continues_the_same_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A re-greeting in the same app run neither counts a new conversation nor mentions the gap."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path)
    handler = HuggingFaceRealtimeHandler(deps, instance_path=str(tmp_path))
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "Greet the user.")
    monkeypatch.setattr(hf_mod, "read_network", lambda _deps: "Home")
    monkeypatch.setattr(hf_mod, "refresh_identity", AsyncMock())

    await handler._send_startup_greeting_prompt()
    update_context(tmp_path, current_topic="2026-12-17: castle")
    handler._startup_greeting_sent = False  # what apply_personality does
    await handler._send_startup_greeting_prompt()

    assert read_context(tmp_path).session_count == 1
    briefing = handler.connection.conversation.item.create.await_args.kwargs["item"]["content"][0]["text"]
    assert "still going on, about: 2026-12-17: castle" in briefing
    assert "last conversation" not in briefing


@pytest.mark.asyncio
async def test_identity_refresh_never_replaces_a_zone_with_utc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After a network change the zone is looked up again, but a UTC fallback keeps the stored one."""
    update_context(tmp_path, timezone="Europe/Paris", network="Home")
    lookup = AsyncMock(return_value=ZoneInfo("UTC"))
    monkeypatch.setattr(session_context_mod, "lookup_ip_timezone", lookup)
    monkeypatch.setattr(session_context_mod, "get_token", lambda: None)
    monkeypatch.setattr(session_context_mod.config, "HF_TOKEN", None)

    await refresh_identity(tmp_path, read_context(tmp_path), "Hotel")

    lookup.assert_awaited_once()
    assert read_context(tmp_path).timezone == "Europe/Paris"


@pytest.mark.asyncio
async def test_identity_refresh_skips_the_geo_ip_lookup_on_a_known_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a zone stored and the same Wi-Fi, the robot's IP is not sent to the geo-IP service."""
    update_context(tmp_path, timezone="Europe/Paris", network="Home")
    lookup = AsyncMock()
    monkeypatch.setattr(session_context_mod, "lookup_ip_timezone", lookup)
    monkeypatch.setattr(session_context_mod, "get_token", lambda: None)
    monkeypatch.setattr(session_context_mod.config, "HF_TOKEN", None)

    await refresh_identity(tmp_path, read_context(tmp_path), "Home")

    lookup.assert_not_awaited()


def test_clearing_memory_also_forgets_the_place_and_openings(tmp_path: Path) -> None:
    """Clear memory wipes the session context file along with the facts."""
    update_context(tmp_path, place="kitchen", owner="Ada Lovelace", recent_openings=["Hi!"])

    clear_memory_facts(tmp_path)

    assert read_context(tmp_path) == SessionContext()


@pytest.mark.asyncio
async def test_topic_notes_file_finished_topics_and_survive_a_session_that_died(tmp_path: Path) -> None:
    """A topic change files the old one; a new conversation files a current topic never consolidated."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path)
    today = datetime.now().date().isoformat()

    await NoteTopic()(deps, topic="Lego castle", finished="The conversation started with no specific subject.")
    assert read_context(tmp_path).topics == []  # nothing was noted, so nothing can be finished
    await NoteTopic()(deps, topic="dinner plans", finished="Helped plan the towers of a Lego castle.")

    stored = read_context(tmp_path)
    assert stored.current_topic == f"{today}: dinner plans"
    assert stored.topics == [f"{today}: Helped plan the towers of a Lego castle."]

    record_session_start(tmp_path, stored, now=NOW, network="Home")
    started = read_context(tmp_path)
    assert started.current_topic is None
    assert started.topics[0] == f"{today}: dinner plans"


@pytest.mark.asyncio
async def test_save_topics_replaces_the_list_but_never_wipes_it(tmp_path: Path) -> None:
    """The consolidated list replaces the stored one; an empty answer keeps what was there."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path)
    update_context(tmp_path, topics=["2026-12-16: old"], current_topic="2026-12-17: castle")

    assert (await SaveTopics()(deps, topics=[]))["status"] == "kept the previous topics"
    assert read_context(tmp_path).topics == ["2026-12-16: old"]

    await SaveTopics()(deps, topics=["2026-12-17: Built a castle.", " ", "2026-12-16: old"])
    stored = read_context(tmp_path)
    assert (stored.topics, stored.current_topic) == (["2026-12-17: Built a castle.", "2026-12-16: old"], None)


def test_briefing_brings_back_the_last_topics() -> None:
    """A new conversation gets the past topics, even a minute after the last one; a re-greeting gets the topic in progress."""
    topics = ["2026-12-14: Helped plan the towers of a Lego castle."]
    a_minute_ago_ms = int(NOW.timestamp() * 1000) - 60_000

    later = build_greeting_context(
        SessionContext(last_started_at=THREE_DAYS_AGO_MS, current_topic="2026-12-14: dinner", topics=topics),
        now=NOW,
        network=None,
        has_image=False,
    )
    assert "newest first:\n2026-12-14: dinner\n2026-12-14: Helped plan the towers" in later

    continuing = build_greeting_context(
        SessionContext(last_started_at=a_minute_ago_ms, current_topic="2026-12-17: castle"),
        now=NOW,
        network=None,
        has_image=False,
        continuing=True,
    )
    assert "still going on, about: 2026-12-17: castle" in continuing
    assert "past conversations" not in continuing

    # Went to sleep, so save_topics filed the current topic, then woken up again right away.
    woken = build_greeting_context(
        SessionContext(session_count=2, last_started_at=a_minute_ago_ms, topics=topics),
        now=NOW,
        network=None,
        has_image=False,
    )
    assert "Your last conversation started a minute ago (2 so far)." in woken
    assert "newest first:\n2026-12-14: Helped plan the towers" in woken


@pytest.mark.asyncio
async def test_wrap_up_forces_a_silent_save_topics_and_waits_for_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Before sleeping, a conversation that happened gets a save_topics-only call, awaited until it ran."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path)
    handler = HuggingFaceRealtimeHandler(deps, instance_path=str(tmp_path))
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"save_topics": SaveTopics()})

    await handler.wrap_up(timeout=1.0)
    assert handler._pending_responses.empty()  # nothing was said: nothing to save

    handler._user_turns = 2
    wrap_up = asyncio.create_task(handler.wrap_up(timeout=1.0))
    response = (await asyncio.wait_for(handler._pending_responses.get(), timeout=1.0))["response"]
    assert (response["tool_choice"], [tool["name"] for tool in response["tools"]]) == ("required", ["save_topics"])
    assert not wrap_up.done()

    handler._topics_saved.set()
    await asyncio.wait_for(wrap_up, timeout=1.0)
