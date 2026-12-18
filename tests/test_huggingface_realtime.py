import json
import time
import base64
import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call

import numpy as np
import pytest

import reachy_mini_conversation_app.gestures as gestures_mod
import reachy_mini_conversation_app.conversation_handler as conv_mod
import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.config import config, get_default_voice, refresh_runtime_config_from_env
from reachy_mini_conversation_app.memory import MemorySession, clear_memory_facts
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.profile_voices import write_profile_voice_override
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.note_topic import NoteTopic
from reachy_mini_conversation_app.tools.save_topics import SaveTopics
from reachy_mini_conversation_app.conversation_handler import VADStatus
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.background_tool_manager import ToolState, ToolNotification


@pytest.fixture(autouse=True)
def _restore_selected_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the profile selected by apply_personality from leaking into other tests."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", config.REACHY_MINI_CUSTOM_PROFILE)
    monkeypatch.delenv("REACHY_MINI_CUSTOM_PROFILE", raising=False)


@pytest.fixture(autouse=True)
def _isolate_session_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the startup briefing off the network and out of the real data directory."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(hf_mod, "read_network", lambda _deps: None)
    monkeypatch.setattr(hf_mod, "refresh_timezone", AsyncMock())


HF_DEFAULT_VOICE = get_default_voice()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_stops_first", [False, True])
@pytest.mark.parametrize(
    "stop_type",
    ["input_audio_buffer.speech_stopped", "conversation.item.input_audio_transcription.completed", "error"],
)
async def test_local_and_server_vad_keep_listening_until_both_stop(
    monkeypatch: pytest.MonkeyPatch, local_stops_first: bool, stop_type: str
) -> None:
    """Neither detector's stop event can release the other's active listening state."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.side_effect = [True, False]
    handler._local_vad = detector
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.session.update = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    microphone = np.full((512, 2), [16384, 0], dtype=np.int16)

    async def event_stream():
        await handler.receive((16000, microphone))
        movement_manager.set_listening.assert_called_once_with(True)
        handler._clear_queue.assert_not_called()
        yield _FakeEvent("input_audio_buffer.speech_started")
        if local_stops_first:
            await handler.receive((16000, microphone))
            movement_manager.set_listening.assert_called_once_with(True)
        yield _FakeEvent(stop_type, transcript="", error=_FakeEvent("error", code="input_audio_buffer_commit_empty"))
        if not local_stops_first:
            movement_manager.set_listening.assert_called_once_with(True)
            await handler.receive((16000, microphone))
        assert movement_manager.set_listening.call_args_list == [call(True), call(False)]

    connection.__aiter__.side_effect = event_stream
    handler.client = MagicMock()
    handler.client.realtime.connect.return_value.__aenter__.return_value = connection
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(handler, "_send_startup_greeting_prompt", AsyncMock())
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert movement_manager.set_listening.call_args_list == [call(True), call(False)]
    handler._clear_queue.assert_called_once()
    connection.input_audio_buffer.append.assert_has_awaits(
        [call(audio=base64.b64encode(microphone[:, 0].tobytes()).decode("utf-8"))] * 2
    )
    detector.reset.assert_called_once()
    assert handler.connection is None


@pytest.mark.asyncio
@pytest.mark.parametrize("server_speech", [False, True])
async def test_local_vad_timeout_preserves_server_vote(monkeypatch: pytest.MonkeyPatch, server_speech: bool) -> None:
    """Missing microphone frames expire only the local listening vote."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.return_value = True
    handler._local_vad = detector
    handler._set_listening(server=server_speech)
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler._local_speech_timeout is not None
    await asyncio.sleep(0.55)
    assert movement_manager.set_listening.call_args == call(server_speech)
    detector.process.return_value = False
    handler._local_audio_at = time.monotonic() - 1.0
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    detector.reset.assert_called_once()
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler.shutdown()
    assert movement_manager.set_listening.call_args == call(False)


@pytest.mark.asyncio
async def test_local_vad_failure_keeps_sending_audio_and_server_listening(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Inference failure removes the local vote without breaking server audio or listening."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    handler.connection = AsyncMock()
    detector = MagicMock()
    detector.process.side_effect = [True, RuntimeError("model failure")]
    handler._local_vad = detector
    microphone = np.zeros(512, dtype=np.int16)
    await handler.receive((16000, microphone))
    handler._set_listening(server=True)
    await handler.receive((16000, microphone))
    await handler.receive((16000, microphone))
    movement_manager.set_listening.assert_called_once_with(True)
    assert handler.connection.input_audio_buffer.append.await_count == 3
    assert "Local VAD failed" in caplog.text
    assert handler._local_vad is None
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler.shutdown()
    assert movement_manager.set_listening.call_args == call(False)


@pytest.mark.asyncio
async def test_receive_sends_audio_before_local_vad() -> None:
    """Server audio never waits for local inference."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = AsyncMock()
    handler._local_vad = MagicMock()
    handler._local_vad.process.side_effect = lambda *_args, **_kwargs: (
        handler.connection.input_audio_buffer.append.await_count == 1
    )
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler._local_speech
    handler._local_speech_timeout.cancel()


@pytest.mark.asyncio
async def test_stuck_audio_send_drops_the_dead_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A send that cannot drain aborts the socket instead of hanging the mic loop."""
    monkeypatch.setattr(hf_mod, "AUDIO_SEND_TIMEOUT_S", 0.01)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    async def never_drains(**_kwargs: Any) -> None:
        await asyncio.Event().wait()

    connection = MagicMock()
    connection.input_audio_buffer.append = never_drains
    handler.connection = connection

    # Bounded here too, so a regression fails instead of hanging the suite.
    await asyncio.wait_for(handler.receive((16000, np.zeros(512, dtype=np.int16))), timeout=2.0)

    connection._connection.transport.abort.assert_called_once()


@pytest.mark.asyncio
async def test_unavailable_local_vad_does_not_prevent_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A model load failure leaves the server conversation available."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", True)
    monkeypatch.setattr(hf_mod, "SileroVAD", MagicMock(side_effect=OSError("missing model")))
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())
    session = AsyncMock()
    monkeypatch.setattr(handler, "_run_realtime_session", session)
    await handler.start_up()
    session.assert_awaited_once()
    assert "Local VAD unavailable" in caplog.text


@pytest.mark.asyncio
async def test_server_session_exit_clears_active_listening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disconnect releases both votes and cancels any microphone timeout."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.return_value = True
    handler._local_vad = detector
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    timeout = handler._local_speech_timeout
    handler.client = _make_fake_realtime_client(events=(_FakeEvent("input_audio_buffer.speech_started"),))
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(handler, "_send_startup_greeting_prompt", AsyncMock())
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler._run_realtime_session()
    assert movement_manager.set_listening.call_args_list == [call(True), call(False)]
    detector.reset.assert_called_once()
    assert timeout is not None and timeout.cancelled()


@pytest.mark.asyncio
async def test_gesture_session_is_created_before_the_conversation_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating it freezes Python for a moment, so it must be done before the conversation can listen or speak."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "GESTURES_ENABLED", True)
    events: list[str] = []
    monkeypatch.setattr(hf_mod, "prepare_gesture_session", lambda: events.append("gesture session created"))
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())

    async def run_session() -> None:
        events.append("conversation opened")

    monkeypatch.setattr(handler, "_run_realtime_session", run_session)

    await handler.start_up()

    assert events == ["gesture session created", "conversation opened"]


@pytest.mark.asyncio
async def test_local_vad_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-only configuration does not load a local model."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", False)
    load_model = MagicMock()
    monkeypatch.setattr(hf_mod, "SileroVAD", load_model)
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())
    monkeypatch.setattr(handler, "_run_realtime_session", AsyncMock())
    await handler.start_up()
    load_model.assert_not_called()


class _FakeEvent:
    """A minimal realtime event: a `type` plus arbitrary attributes."""

    def __init__(self, event_type: str, **fields: Any) -> None:
        """Store the event type and any extra attributes."""
        self.type = event_type
        if event_type in ("response.created", "response.done"):
            fields.setdefault("response", SimpleNamespace(id="response-1", metadata=None))
        if event_type.startswith("response.output_audio"):
            fields.setdefault("response_id", "response-1")
        self.__dict__.update(fields)


def _make_fake_realtime_client(
    *,
    events: tuple[_FakeEvent, ...] = (),
    captured_update: dict[str, Any] | None = None,
    captured_connect: dict[str, Any] | None = None,
) -> Any:
    """Build a fake AsyncOpenAI-shaped client whose realtime session yields `events`.

    When given, `captured_update`/`captured_connect` record the kwargs passed to
    `session.update(...)` / `realtime.connect(...)`.
    """

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            if captured_update is not None:
                captured_update.update(kwargs)

    class FakeNoop:
        async def append(self, **_kw: Any) -> None:
            pass

        async def create(self, **_kw: Any) -> None:
            pass

        async def cancel(self, **_kw: Any) -> None:
            pass

    class FakeConversation:
        item = FakeNoop()

    class FakeConn:
        session = FakeSession()
        input_audio_buffer = FakeNoop()
        conversation = FakeConversation()
        response = FakeNoop()

        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def close(self) -> None:
            pass

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> _FakeEvent:
            try:
                return next(self._events)
            except StopIteration:
                raise StopAsyncIteration

    class FakeRealtime:
        def connect(self, **kwargs: Any) -> FakeConn:
            if captured_connect is not None:
                captured_connect.update(kwargs)
            return FakeConn()

    class FakeClient:
        realtime = FakeRealtime()

    return FakeClient()


def _fake_openai_client(captured_kwargs: dict[str, Any]) -> type:
    """Return a fake AsyncOpenAI class that records its constructor kwargs."""

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    return FakeClient


def _fake_allocator(
    connect_url: str,
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]],
) -> type:
    """Return a fake httpx.AsyncClient that records allocator requests."""

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"session_id": "session-123", "connect_url": connect_url}

    class FakeAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, str] | None = None,
        ) -> FakeResponse:
            posts.append((url, headers, json))
            return FakeResponse()

    return FakeAsyncClient


def _plain_handler() -> HuggingFaceRealtimeHandler:
    return HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))


def _session_handler(monkeypatch: Any, events: tuple[_FakeEvent, ...]) -> HuggingFaceRealtimeHandler:
    """Build a handler wired to a fake realtime client yielding `events`, ready to run a session."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "")
    handler = _plain_handler()
    handler.client = _make_fake_realtime_client(events=events)
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    return handler


def _drain(handler: HuggingFaceRealtimeHandler) -> list[Any]:
    items: list[Any] = []
    while not handler.output_queue.empty():
        items.append(handler.output_queue.get_nowait())
    return items


def _messages(items: list[Any]) -> list[dict[str, Any]]:
    return [item.args[0] for item in items if isinstance(item, AdditionalOutputs)]


@pytest.mark.asyncio
async def test_partial_transcription_appends_incremental_deltas(monkeypatch: Any) -> None:
    """Partial transcription deltas for one item should accumulate in arrival order."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(
        events=(
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="Hey how are"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta=" you"),
        )
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert handler.input_transcript_chunks_by_item.item_id == "item-1"
    assert handler.input_transcript_chunks_by_item.deltas == ["Hey how are", " you"]
    assert "".join(handler.input_transcript_chunks_by_item.deltas) == "Hey how are you"


@pytest.mark.asyncio
async def test_partial_transcription_resets_on_new_item_id(monkeypatch: Any) -> None:
    """A new item_id should drop fragments from the previous item."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(
        events=(
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="old"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-2", delta="new"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-2", delta=" fragment"),
        )
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert handler.input_transcript_chunks_by_item.item_id == "item-2"
    assert handler.input_transcript_chunks_by_item.deltas == ["new", " fragment"]


@pytest.mark.asyncio
async def test_emit_skips_idle_signal_while_response_active(monkeypatch: Any) -> None:
    """Idle tools should not trigger while a response is still active."""
    movement_manager = MagicMock()
    movement_manager.is_idle.return_value = True
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager)
    handler = HuggingFaceRealtimeHandler(deps)
    handler.last_activity_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 10.0)
    handler._response_done_event.clear()

    send_idle_signal = AsyncMock()
    monkeypatch.setattr(handler, "send_idle_signal", send_idle_signal)
    monkeypatch.setattr(conv_mod, "wait_for_item", AsyncMock(return_value=None))

    result = await handler.emit()

    assert result is None
    send_idle_signal.assert_not_awaited()


@pytest.mark.asyncio
async def test_parallel_tool_calls_trigger_single_response(monkeypatch: Any) -> None:
    """Parallel tool calls in one turn should yield one response, not one per completed tool."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = AsyncMock()
    handler.output_queue = asyncio.Queue()
    monkeypatch.setattr(handler, "_wait_for_response_done_before_tool_result", AsyncMock(return_value=True))
    create = AsyncMock()
    monkeypatch.setattr(handler, "_safe_response_create", create)

    handler._in_flight_tool_calls = {"call_a", "call_b"}

    def _completed(call_id: str) -> ToolNotification:
        return ToolNotification(
            id=call_id,
            tool_name="test__parallel_probe",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            result={"ok": True},
        )

    await handler._handle_tool_result(_completed("call_a"))
    assert create.await_count == 0

    await handler._handle_tool_result(_completed("call_b"))
    assert create.await_count == 1


def test_handler_ignores_unsupported_hf_profile_voice(monkeypatch: Any) -> None:
    """Unsupported profile voices should not be sent to the Hugging Face backend."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "cedar")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    assert handler.get_current_voice() == HF_DEFAULT_VOICE
    session = handler._get_session_config([])
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


def test_handler_normalizes_hf_voice_case(monkeypatch: Any) -> None:
    """Lowercase Hugging Face speaker names should resolve to the curated UI value."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "serena")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    assert handler.get_current_voice() == "Serena"


@pytest.mark.parametrize("raw_language", [None, "", " \t "])
@pytest.mark.asyncio
async def test_run_realtime_session_uses_default_voice_for_lb_allocated_sessions(
    monkeypatch: pytest.MonkeyPatch, raw_language: str | None
) -> None:
    """Use the backend default speaker when no profile voice is selected for the hf LB."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    if raw_language is None:
        monkeypatch.delenv("REALTIME_TRANSCRIPTION_LANGUAGE", raising=False)
    else:
        monkeypatch.setenv("REALTIME_TRANSCRIPTION_LANGUAGE", raw_language)
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "stale")
    refresh_runtime_config_from_env()
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")

    captured_update: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(captured_update=captured_update)

    await handler._run_realtime_session()

    session = captured_update["session"]
    # HF at 16 kHz passes None so the backend uses its optimal default (16 kHz).
    assert session["audio"]["input"]["format"]["rate"] is None
    assert session["audio"]["output"]["format"]["rate"] is None
    assert session["audio"]["input"]["transcription"]["language"] == "auto"
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


@pytest.mark.parametrize("language", ["auto", "en", "zh"])
def test_huggingface_session_uses_configured_transcription_language(
    monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    """Hugging Face realtime sessions should forward the configured transcription language."""
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", language)
    monkeypatch.setattr(config, "PROFILE_LANGUAGES", {})
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    session = handler._get_session_config([])

    assert session["audio"]["input"]["transcription"]["language"] == language


@pytest.mark.parametrize(
    "profile, expected_language, expected_rule",
    [
        ("mad_scientist_assistant", "fr", "Speak only French, starting with your first greeting"),
        ("sorry_bro", "en", "Speak only English, starting with your first greeting"),
        ("chess_coach", "auto", None),
    ],
)
def test_huggingface_session_speaks_the_language_saved_for_its_profile(
    monkeypatch: pytest.MonkeyPatch, profile: str, expected_language: str, expected_rule: str | None
) -> None:
    """The backend only forces speech in and out, so the instructions carry the language to the greeting."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", profile)
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "en")
    monkeypatch.setattr(config, "PROFILE_LANGUAGES", {"mad_scientist_assistant": "fr", "chess_coach": "auto"})
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    session = handler._get_session_config([])

    assert session["audio"]["input"]["transcription"]["language"] == expected_language
    if expected_rule is None:
        assert "Speak only" not in session["instructions"]
    else:
        assert expected_rule in session["instructions"]


@pytest.mark.asyncio
async def test_run_realtime_session_passes_allocated_session_query(monkeypatch: Any) -> None:
    """Hugging Face sessions must forward the allocated session token to the websocket connect call."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    captured_connect: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(captured_connect=captured_connect)
    handler._realtime_connect_query = {"session_token": "abc123"}

    await handler._run_realtime_session()

    assert "model" not in captured_connect
    assert captured_connect["extra_query"] == {"session_token": "abc123"}


@pytest.mark.parametrize(("hf_token", "expected_api_key"), [(None, "DUMMY"), ("hf-secret", "hf-secret")])
@pytest.mark.asyncio
async def test_build_realtime_client_local_uses_explicit_hf_token_only(
    monkeypatch: Any,
    hf_token: str | None,
    expected_api_key: str,
) -> None:
    """Local websocket mode must never forward cached Hugging Face credentials."""
    client_kwargs: dict[str, Any] = {}

    def _no_allocator(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("session allocator should not be called in direct websocket mode")

    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _no_allocator)
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: "hf-cached")
    monkeypatch.setattr(
        config,
        "HF_REALTIME_WS_URL",
        "ws://127.0.0.1:8765/v1/realtime?session_token=abc123&model=ignored-by-sdk",
    )

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    client = await handler._build_realtime_client()

    assert client is not None
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "http://127.0.0.1:8765/v1"
    assert client_kwargs["websocket_base_url"] == "ws://127.0.0.1:8765/v1"
    assert handler._realtime_connect_query == {"session_token": "abc123"}


@pytest.mark.parametrize(
    (
        "hf_token",
        "cached_token",
        "hardware_id",
        "status_error",
        "expected_header",
        "expected_api_key",
        "expected_payload",
    ),
    [
        (
            "hf-secret",
            "hf-cached",
            "0123456789abcdef",
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-secret",
            },
            "hf-secret",
            {"hardware_id": "0123456789abcdef"},
        ),
        (
            None,
            "hf-cached",
            None,
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-cached",
            },
            "hf-cached",
            {},
        ),
        (None, None, None, None, {"User-Agent": "reachy-mini-conversation-app"}, "DUMMY", {}),
        (
            None,
            None,
            None,
            TimeoutError("status unavailable"),
            {"User-Agent": "reachy-mini-conversation-app"},
            "DUMMY",
            {},
        ),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_deployed_resolves_hf_token(
    monkeypatch: Any,
    caplog: pytest.LogCaptureFixture,
    hf_token: str | None,
    cached_token: str | None,
    hardware_id: str | None,
    status_error: Exception | None,
    expected_header: dict[str, str],
    expected_api_key: str,
    expected_payload: dict[str, str],
) -> None:
    """Deployed allocation reports available credentials and robot identity."""
    client_kwargs: dict[str, Any] = {}
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]] = []
    connect_url = "wss://hf.example.test/v1/realtime?session_token=allocated"
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _fake_allocator(connect_url, posts))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    # A stale local URL must be ignored in deployed mode.
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: cached_token)

    reachy_mini = MagicMock()
    reachy_mini.client.get_status.return_value.hardware_id = hardware_id
    if status_error:
        reachy_mini.client.get_status.side_effect = status_error
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=reachy_mini, movement_manager=MagicMock()))

    client = await handler._build_realtime_client()

    assert client is not None
    assert posts == [("https://lb.example.test/session", expected_header, expected_payload)]
    reachy_mini.client.get_status.assert_called_once_with(wait=False)
    if status_error:
        assert "Daemon status unavailable for realtime session allocation" in caplog.text
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "https://hf.example.test/v1"
    assert client_kwargs["websocket_base_url"] == "wss://hf.example.test/v1"
    assert handler._realtime_connect_query == {"session_token": "allocated"}


@pytest.mark.asyncio
async def test_apply_personality_uses_selected_voice_for_lb_allocated_sessions(monkeypatch: Any) -> None:
    """Live personality updates should honor the selected Qwen CustomVoice speaker."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")

    captured_update: dict[str, Any] = {}

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            captured_update.update(kwargs)

    class FakeConnection:
        session = FakeSession()

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = FakeConnection()
    monkeypatch.setattr(handler, "_restart_session", AsyncMock(return_value=None))

    result = await handler.apply_personality("mars_rover")

    assert "restarted realtime session" in result.lower()
    session = captured_update["session"]
    assert session["instructions"] == "new instructions"
    assert session["audio"]["output"]["voice"] == "Serena"


@pytest.mark.asyncio
async def test_apply_personality_rearms_the_greeting_for_the_new_personality(monkeypatch: Any) -> None:
    """An accessory swaps personality on a live handler, and the new one introduces itself."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(handler, "_restart_session", AsyncMock(return_value=None))
    handler._startup_greeting_sent = True

    await handler.apply_personality("mars_rover")

    assert handler._startup_greeting_sent is False


@pytest.mark.asyncio
async def test_apply_personality_leaves_the_greeting_alone_when_it_fails(monkeypatch: Any) -> None:
    """A personality that could not be resolved must not make the current one greet again."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")

    def fail_tool_reload(*, force: bool = False) -> None:
        raise RuntimeError("tool reload failed")

    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", fail_tool_reload)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler._startup_greeting_sent = True

    await handler.apply_personality("broken")

    assert handler._startup_greeting_sent is True


@pytest.mark.asyncio
async def test_apply_personality_restores_profile_when_tools_fail(monkeypatch: Any) -> None:
    """A failed tool reload should leave the previous profile selected."""
    selected_profiles: list[str | None] = []

    def select_profile(profile: str | None) -> None:
        selected_profiles.append(profile)
        config.REACHY_MINI_CUSTOM_PROFILE = profile

    def fail_tool_reload(*, force: bool = False) -> None:
        raise RuntimeError("tool reload failed")

    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "default")
    monkeypatch.setattr(hf_mod, "set_custom_profile", select_profile)
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", fail_tool_reload)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    result = await handler.apply_personality("broken")

    assert result == "Failed to apply personality: tool reload failed"
    assert config.REACHY_MINI_CUSTOM_PROFILE == "default"
    assert selected_profiles == ["broken", "default"]


@pytest.mark.asyncio
async def test_change_voice_updates_live_hf_session_without_restart(monkeypatch: Any) -> None:
    """Changing Hugging Face voice should update the active session in place."""
    captured_update: dict[str, Any] = {}

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            captured_update.update(kwargs)

    class FakeConnection:
        session = FakeSession()

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = FakeConnection()
    restart = AsyncMock(return_value=None)
    monkeypatch.setattr(handler, "_restart_session", restart)

    result = await handler.change_voice("Serena")

    assert result == "Voice changed to Serena."
    assert handler.get_current_voice() == "Serena"
    restart.assert_not_awaited()
    session = captured_update["session"]
    assert session["audio"]["output"]["voice"] == "Serena"


@pytest.mark.asyncio
async def test_run_session_decodes_audio_delta(monkeypatch: Any) -> None:
    """An audio delta is base64-decoded and enqueued as an (rate, int16) frame."""
    pcm = np.array([1, 2, 3, 4], dtype=np.int16)
    delta = base64.b64encode(pcm.tobytes()).decode("utf-8")
    handler = _session_handler(monkeypatch, (_FakeEvent("response.output_audio.delta", delta=delta),))

    await handler._run_realtime_session()

    frames = [item for item in _drain(handler) if isinstance(item, tuple)]
    assert len(frames) == 1
    rate, array = frames[0]
    assert rate == handler.SAMPLE_RATE
    np.testing.assert_array_equal(array.reshape(-1), pcm)


@pytest.mark.asyncio
async def test_run_session_emits_completed_transcript(monkeypatch: Any) -> None:
    """A non-empty completed transcript is enqueued as a user message and stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="Hello there"),
        ),
    )

    await handler._run_realtime_session()

    assert {"role": "user", "content": "Hello there"} in _messages(_drain(handler))
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_observes_user_partial_transcript(monkeypatch: Any) -> None:
    """The debounced user partial reaches the transcript observer as a non-final transcript."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="Hey how"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta=" are you"),
        ),
    )
    handler.partial_debounce_delay = 0
    transcripts: list[tuple[str, str, bool]] = []
    handler.set_transcript_observer(lambda role, text, final: transcripts.append((role, text, final)))

    await handler._run_realtime_session()
    assert handler.partial_transcript_task is not None
    await handler.partial_transcript_task

    assert transcripts == [("user", "Hey how are you", False)]


@pytest.mark.asyncio
async def test_run_session_observes_server_turn_latency(monkeypatch: Any) -> None:
    """response.done turn-latency metadata reaches the latency observer in ms; absent or malformed metadata is skipped."""
    turn_latency = json.dumps(
        {
            "version": 2,
            "vad_decision_s": 0.0302,
            "smart_status": "complete",
            "stt_s": 0.2104,
            "llm_s": 0.48,
            "tts_ttfa_s": 0.1,
            "e2e_s": None,
            "hold_s": None,
            "status": "cancelled",
        }
    )

    def response_done(metadata: dict[str, str] | None) -> _FakeEvent:
        return _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=metadata))

    handler = _session_handler(
        monkeypatch,
        (
            response_done({"speech_to_speech.turn_latency": turn_latency}),
            response_done(None),
            response_done({"speech_to_speech.turn_latency": "not json"}),
            response_done({"speech_to_speech.turn_latency": '{"stt_s": NaN, "status": "completed"}'}),
        ),
    )
    latencies: list[dict[str, int | str | None]] = []
    handler.set_latency_observer(latencies.append)

    await handler._run_realtime_session()

    missing_stages = dict.fromkeys(["vad_decision_ms", "stt_ms", "llm_ms", "tts_ttfa_ms", "e2e_ms", "hold_ms"])
    assert latencies == [
        {
            "vad_decision_ms": 30,
            "stt_ms": 210,
            "llm_ms": 480,
            "tts_ttfa_ms": 100,
            "e2e_ms": None,
            "hold_ms": None,
            "smart_status": "complete",
            "status": "cancelled",
        },
        {**missing_stages, "smart_status": None, "status": "completed"},
    ]


@pytest.mark.asyncio
async def test_run_session_skips_empty_completed_transcript(monkeypatch: Any) -> None:
    """An empty completed transcript is ignored but still stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="   "),
        ),
    )

    await handler._run_realtime_session()

    assert [msg for msg in _messages(_drain(handler)) if msg.get("role") == "user"] == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_generic_error_is_surfaced(monkeypatch: Any) -> None:
    """A generic realtime error is forwarded to the UI as an assistant message."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("error", error=SimpleNamespace(message="bad", code="server_error")),),
    )

    await handler._run_realtime_session()

    assert {"role": "assistant", "content": "[error] bad"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_run_session_commit_empty_error_is_internal(monkeypatch: Any) -> None:
    """A commit-empty error stops listening and is not surfaced to the UI."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("error", error=SimpleNamespace(message="empty", code="input_audio_buffer_commit_empty")),
        ),
    )

    await handler._run_realtime_session()

    assert _messages(_drain(handler)) == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_active_response_error_flags_rejection(monkeypatch: Any) -> None:
    """A duplicate-response error is recorded for the sender worker, not surfaced."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("error", error=SimpleNamespace(message="x", code="conversation_already_has_active_response")),),
    )

    await handler._run_realtime_session()

    assert handler._last_response_rejected is True
    assert _messages(_drain(handler)) == []


@pytest.mark.asyncio
async def test_run_session_dispatches_valid_tool_call(monkeypatch: Any) -> None:
    """A valid function call starts a background tool and announces it."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("response.function_call_arguments.done", name="dance", arguments="{}", call_id="c1"),),
    )
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="dance-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_awaited_once()
    assert any("Used tool dance" in msg["content"] for msg in _messages(_drain(handler)))


@pytest.mark.asyncio
async def test_run_session_ignores_invalid_tool_call(monkeypatch: Any) -> None:
    """A function call with a non-string name is ignored."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("response.function_call_arguments.done", name=None, arguments="{}", call_id="c1"),),
    )
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_not_awaited()
    assert not any("Used tool" in msg["content"] for msg in _messages(_drain(handler)))


def test_sanitize_tool_result_strips_camera_image() -> None:
    """Camera results drop the raw image bytes and flag that an image was attached."""
    sanitized = HuggingFaceRealtimeHandler._sanitize_tool_result_for_model("camera", {"b64_im": "x", "seen": "cat"})
    assert sanitized == {"seen": "cat", "image_attached": True}


def test_sanitize_tool_result_passthrough_for_non_camera() -> None:
    """Non-camera results are returned unchanged."""
    result = {"status": "ok"}
    assert HuggingFaceRealtimeHandler._sanitize_tool_result_for_model("dance", result) == result


class _FakeConnection:
    def __init__(self) -> None:
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=AsyncMock()))


@pytest.mark.asyncio
async def test_handle_tool_result_error_is_reported_and_prompts_response() -> None:
    """A failed tool reports its error to the UI and requests a spoken follow-up."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.FAILED, error="boom")

    await handler._handle_tool_result(note)

    assert {"role": "assistant", "content": json.dumps({"error": "boom"})} in _messages(_drain(handler))
    assert not handler._pending_responses.empty()
    handler.connection.conversation.item.create.assert_awaited()


@pytest.mark.asyncio
async def test_handle_tool_result_no_connection_is_dropped() -> None:
    """With no connection the tool result is dropped without enqueuing anything."""
    handler = _plain_handler()
    handler.connection = None
    note = ToolNotification(
        id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED, result={"ok": 1}
    )

    await handler._handle_tool_result(note)

    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_handle_tool_result_missing_result_reports_error() -> None:
    """A tool that returns neither result nor error is reported as a failure."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED)

    await handler._handle_tool_result(note)

    expected = json.dumps({"error": "No result returned from tool execution"})
    assert {"role": "assistant", "content": expected} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_wait_for_response_done_returns_true_when_set() -> None:
    """The tool-result gate passes immediately when no response is active."""
    handler = _plain_handler()
    handler._response_done_event.set()
    assert await handler._wait_for_response_done_before_tool_result() is True


@pytest.mark.asyncio
async def test_wait_for_response_done_times_out(monkeypatch: Any) -> None:
    """The tool-result gate fails when the active response never finishes."""
    monkeypatch.setattr(hf_mod, "_RESPONSE_DONE_TIMEOUT", 0.01)
    handler = _plain_handler()
    handler._response_done_event.clear()
    assert await handler._wait_for_response_done_before_tool_result() is False


@pytest.mark.asyncio
async def test_emit_debounced_partial_emits_current_snapshot() -> None:
    """A partial transcript is emitted when it is still the latest fragment sequence."""
    handler = _plain_handler()
    handler.partial_debounce_delay = 0
    handler.input_transcript_chunks_by_item.item_id = "item-1"
    handler.input_transcript_chunks_by_item.deltas = ["hi"]

    await handler._emit_debounced_partial("hi", "item-1", 0)

    assert {"role": "user_partial", "content": "hi"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_emit_debounced_partial_skips_stale_snapshot() -> None:
    """A partial transcript is dropped once a newer delta has arrived."""
    handler = _plain_handler()
    handler.partial_debounce_delay = 0
    handler.input_transcript_chunks_by_item.item_id = "item-1"
    handler.input_transcript_chunks_by_item.deltas = ["hi", "hi there"]

    await handler._emit_debounced_partial("hi", "item-1", 0)

    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_emit_runs_idle_behavior_when_due(monkeypatch: Any) -> None:
    """Emit runs the idle behavior once the idle thresholds are exceeded and the robot is idle."""
    handler = _plain_handler()
    handler.last_activity_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 10.0)
    handler.last_idle_behavior_time = handler.last_activity_time
    handler.deps.movement_manager.is_idle.return_value = True
    handler._response_done_event.set()
    send_idle_signal = AsyncMock()
    monkeypatch.setattr(handler, "send_idle_signal", send_idle_signal)
    monkeypatch.setattr(conv_mod, "wait_for_item", AsyncMock(return_value=None))

    before = time.monotonic()
    await handler.emit()

    send_idle_signal.assert_awaited_once()
    assert handler.last_idle_behavior_time >= before


@pytest.mark.asyncio
async def test_emit_keeps_idle_timer_when_idle_behavior_fails(monkeypatch: Any) -> None:
    """A failing idle behavior returns None and does not advance the idle-behavior timer."""
    handler = _plain_handler()
    handler.last_activity_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 10.0)
    handler.last_idle_behavior_time = handler.last_activity_time
    handler.deps.movement_manager.is_idle.return_value = True
    handler._response_done_event.set()
    monkeypatch.setattr(handler, "send_idle_signal", AsyncMock(side_effect=RuntimeError("closed")))

    previous = handler.last_idle_behavior_time
    result = await handler.emit()

    assert result is None
    assert handler.last_idle_behavior_time == previous


def test_mark_activity_swallows_observer_errors() -> None:
    """The activity observer is notified, and a raising observer is ignored."""
    handler = _plain_handler()
    seen: list[str] = []
    handler.set_activity_observer(seen.append)
    handler._mark_activity("user_speech_started")
    assert seen == ["user_speech_started"]

    def _raise(_reason: str) -> None:
        raise RuntimeError("observer boom")

    handler.set_activity_observer(_raise)
    handler._mark_activity("later")  # must not raise


@pytest.mark.asyncio
async def test_send_idle_signal_noop_without_connection(monkeypatch: Any) -> None:
    """No idle tool runs when there is no active connection."""
    handler = _plain_handler()
    handler.connection = None
    start_idle = AsyncMock()
    monkeypatch.setattr(conv_mod, "start_idle_tool_call", start_idle)

    await handler.send_idle_signal(200.0)

    start_idle.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_idle_signal_dispatches_idle_tool(monkeypatch: Any) -> None:
    """With an active connection the locally selected idle tool is dispatched."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    monkeypatch.setattr(conv_mod, "get_tool_specs", lambda: [{"name": "dance"}])
    start_idle = AsyncMock()
    monkeypatch.setattr(conv_mod, "start_idle_tool_call", start_idle)

    await handler.send_idle_signal(200.0)

    start_idle.assert_awaited_once()


@pytest.mark.asyncio
async def test_receive_without_connection_is_dropped() -> None:
    """A frame received before the connection opens is dropped."""
    handler = _plain_handler()
    handler.connection = None
    await handler.receive((16000, np.zeros(4, dtype=np.int16)))  # must not raise


@pytest.mark.asyncio
async def test_receive_ignores_empty_frame() -> None:
    """An empty audio frame is not forwarded to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    await handler.receive((16000, np.array([], dtype=np.int16)))
    append.assert_not_awaited()


@pytest.mark.asyncio
async def test_receive_downmixes_stereo_and_forwards() -> None:
    """A stereo frame is reduced to mono and appended to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    stereo = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16)
    await handler.receive((16000, stereo))
    append.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_session_speech_started_clears_queue_and_listens(monkeypatch: Any) -> None:
    """User speech start clears the playback queue and enters listening mode."""
    handler = _session_handler(monkeypatch, (_FakeEvent("input_audio_buffer.speech_started"),))
    clear_queue = AsyncMock()
    handler._clear_queue = clear_queue

    await handler._run_realtime_session()

    clear_queue.assert_called_once()
    handler.deps.movement_manager.set_listening.assert_any_call(True)


@pytest.mark.asyncio
async def test_run_session_response_lifecycle_toggles_done_event(monkeypatch: Any) -> None:
    """response.created clears the done gate and response.done sets it again."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
        ),
    )

    await handler._run_realtime_session()

    assert handler._response_done_event.is_set()
    handler.deps.movement_manager.set_speaking.assert_any_call(True)
    handler.deps.movement_manager.set_speaking.assert_any_call(False)


@pytest.mark.asyncio
async def test_applying_a_personality_drops_the_manual_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A voice picked from Settings must not follow you into the next personality."""
    handler = _plain_handler()
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", lambda **_kwargs: None)
    handler._voice_override = "Dylan"

    await handler.apply_personality("sorry_bro")

    assert handler._voice_override is None
    assert handler.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_swapping_personality_and_back_restores_the_picked_voice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking an accessory off must bring back the voice its personality was given."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "hype_bot")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", lambda **_kwargs: None)
    write_profile_voice_override("hype_bot", "Serena", tmp_path)
    handler = _plain_handler()

    await handler.apply_personality("captain_circuit")
    assert handler.get_current_voice() == "Eric"

    await handler.apply_personality("hype_bot")
    assert handler.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_a_failed_personality_apply_keeps_the_manual_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing changed, so the voice the user picked is still in effect."""
    handler = _plain_handler()

    def _boom(_instance_path: Any = None) -> str:
        raise RuntimeError("profile unreadable")

    monkeypatch.setattr(hf_mod, "get_session_instructions", _boom)
    handler._voice_override = "Dylan"

    status = await handler.apply_personality("sorry_bro")

    assert "Failed to apply personality" in status
    assert handler._voice_override == "Dylan"


@pytest.mark.asyncio
async def test_local_barge_in_only_ducks_until_server_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustained local speech ducks playback reversibly, never cancels on its own, and only ducks while playing."""
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", True)
    handler = _plain_handler()
    detector = MagicMock()
    detector.process.return_value = True
    detector.barge_in_candidate = True
    handler._local_vad = detector
    handler._audio_response_id = handler._active_response_id = "response"
    handler.playback_until = time.monotonic() + 10
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.response.cancel = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    handler.connection = connection
    microphone = np.zeros(512, dtype=np.int16)
    for _ in range(30):
        await handler.receive((16000, microphone))
    assert handler.playback_gain == 0.25
    detector.barge_in_candidate = False
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    connection.response.cancel.assert_not_awaited()
    handler._clear_queue.assert_not_awaited()
    assert connection.input_audio_buffer.append.await_count == 31

    detector.barge_in_candidate = True
    handler.paced_playback = False  # barge-in disabled
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    handler.paced_playback = True
    handler.playback_until = 0.0  # nothing left to play
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    await handler.shutdown()


@pytest.mark.asyncio
async def test_server_interrupt_discards_late_audio_but_allows_next_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio arriving after interruption cannot restart the old response."""
    delta = base64.b64encode(np.ones(512, dtype=np.int16).tobytes()).decode()
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio.delta", delta=delta),
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("response.output_audio.delta", delta=delta),
            _FakeEvent("response.done"),
            _FakeEvent("response.created", response=SimpleNamespace(id="response-2", metadata=None)),
            _FakeEvent("response.output_audio.delta", response_id="response-2", delta=delta),
            _FakeEvent("response.output_audio.delta", response_id="response-1", delta=delta),
            _FakeEvent("response.output_audio.done", response_id="response-1"),
            _FakeEvent("response.output_audio_transcript.done", response_id="response-1", transcript="stale"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1")),
        ),
    )
    handler._clear_queue = AsyncMock()
    await handler._run_realtime_session()
    outputs = _drain(handler)
    frames = [item for item in outputs if isinstance(item, tuple)]
    assert len(frames) == 2
    assert not _messages(outputs)
    handler._clear_queue.assert_awaited_once()
    assert not handler._response_done_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_fails", [False, True])
async def test_interrupt_cancels_response_and_always_flushes(
    caplog: pytest.LogCaptureFixture, cancel_fails: bool
) -> None:
    """The stop RPC cancels generation and discards its audio; a lost cancel still stops playback."""
    handler = _plain_handler()
    handler._audio_response_id = handler._active_response_id = "response-1"
    handler._clear_queue = AsyncMock()
    handler.connection = MagicMock()
    handler.connection.response.cancel = AsyncMock(side_effect=OSError("disconnected") if cancel_fails else None)
    await handler.interrupt()
    handler.connection.response.cancel.assert_awaited_once_with(response_id="response-1")
    handler._clear_queue.assert_awaited_once()
    assert "response-1" in handler._discarded_response_ids
    assert ("Failed to cancel" in caplog.text) is cancel_fails


@pytest.mark.asyncio
async def test_debug_vad_reports_probability_and_barge_in_without_extra_inference(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Debug reports are throttled without delaying state transitions or adding inference."""
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", True)
    handler = _plain_handler()
    detector = MagicMock()
    detector.process.return_value = True
    detector.speech_probability = 0.8
    detector.barge_in_candidate = False
    handler._local_vad = detector
    handler._audio_response_id = "response"
    handler.playback_until = 1000.0
    handler._clear_queue = AsyncMock()
    statuses: list[VADStatus] = []
    handler.set_vad_observer(statuses.append)
    clock = [100.0]
    monkeypatch.setattr(hf_mod, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 123.0))
    caplog.set_level(logging.DEBUG, logger=hf_mod.__name__)
    previous_activity = handler.last_activity_time
    frame = (16000, np.zeros(512, dtype=np.int16))

    await handler.receive(frame)
    assert statuses[-1]["probability"] == 0.8
    assert statuses[-1]["local_speech"] and statuses[-1]["listening"]
    assert not statuses[-1]["server_speech"]
    assert statuses[-1]["timestamp"] == 123.0
    assert len(statuses) == 1
    await handler.receive(frame)
    assert len(statuses) == 1
    clock[0] += 0.2
    await handler.receive(frame)
    assert len(statuses) == 2
    handler._set_listening(server=True)
    assert statuses[-1]["server_speech"]
    assert handler.last_activity_time == previous_activity

    detector.barge_in_candidate = True
    await handler.receive(frame)
    assert statuses[-1]["barge_in_candidate"]
    assert statuses[-1]["playback_gain"] == 0.25
    detector.barge_in_candidate = False
    await handler.receive(frame)
    assert not statuses[-1]["barge_in_candidate"]
    assert statuses[-1]["playback_gain"] == 1.0
    assert detector.process.call_count == 5

    caplog.set_level(logging.WARNING, logger=hf_mod.__name__)
    previous_reports = len(statuses)
    handler._set_listening(server=False)
    assert len(statuses) == previous_reports
    handler._reset_listening()


@pytest.mark.asyncio
async def test_finish_speaking_waits_for_the_response_and_its_audio_and_ignores_interruptions() -> None:
    """A pending sleep lets the goodbye be generated and played, whatever the microphone hears."""
    handler = _plain_handler()
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.response.cancel = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    handler.connection = connection
    handler._audio_response_id = handler._active_response_id = "response"
    handler._response_done_event.clear()  # the response calling go_to_sleep is still streaming
    handler.playback_pending_frames = 1

    waiting = asyncio.create_task(handler.finish_speaking(timeout=2))
    await asyncio.sleep(0.02)
    assert not waiting.done()

    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    connection.input_audio_buffer.append.assert_not_awaited()
    await handler.interrupt()
    connection.response.cancel.assert_not_awaited()
    handler._clear_queue.assert_not_awaited()

    handler._response_done_event.set()
    await asyncio.sleep(0.1)
    assert not waiting.done()  # generated, but the last frame is still queued

    handler.playback_pending_frames = 0
    handler.playback_until = time.monotonic() + 0.15
    await asyncio.sleep(0.07)
    assert not waiting.done()  # submitted, but still coming out of the speaker
    await asyncio.wait_for(waiting, timeout=1)
    assert time.monotonic() >= handler.playback_until
    await handler.shutdown()


@pytest.mark.asyncio
async def test_finish_speaking_gives_up_after_the_timeout() -> None:
    """A response that never completes must not keep the robot awake forever."""
    handler = _plain_handler()
    handler._response_done_event.clear()
    await asyncio.wait_for(handler.finish_speaking(timeout=0.05), timeout=1)
    handler._response_done_event.set()
    handler.playback_pending_frames = 1
    await asyncio.wait_for(handler.finish_speaking(timeout=0.1), timeout=1)
    await handler.shutdown()


async def _settle_gestures(handler: HuggingFaceRealtimeHandler) -> None:
    """Let gesture matches finish and their due timers fire; a fixed short sleep is flaky on Windows' coarse clock."""
    if handler._gesture_task is not None:
        await asyncio.wait([handler._gesture_task], timeout=1.0)
    await asyncio.sleep(0.05)


def _gesture_handler(monkeypatch: Any, events: Any) -> tuple[HuggingFaceRealtimeHandler, SimpleNamespace]:
    """Build a session handler whose gesture library matches every sentence to one two-second move."""
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "when_sure")
    handler = _session_handler(monkeypatch, events)
    handler._clear_queue = AsyncMock()
    move = SimpleNamespace(duration=2.0, emotion_name="success1")
    handler._gestures = MagicMock()
    handler._gestures.match.return_value = move
    return handler, move


@pytest.mark.asyncio
async def test_reply_sentence_plays_one_gesture_at_a_time(monkeypatch: Any) -> None:
    """A reply sentence starts its gesture at once; the next sentence does not stack another on top."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
            _FakeEvent("response.output_audio_transcript.delta", delta="That's amazing."),
        ),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_once_with("We did it!", "say")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_gestures_switched_off_in_the_settings_stop_at_once(monkeypatch: Any) -> None:
    """The settings switch is read for every sentence, so a loaded model plays nothing once it is turned off."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", False)

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_not_called()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_reply_gesture_waits_for_queued_audio_and_is_dropped_on_interrupt(monkeypatch: Any) -> None:
    """A sentence's gesture is held until the audio ahead of it has played, and never plays once interrupted."""
    one_second_of_audio = base64.b64encode(np.zeros(HuggingFaceRealtimeHandler.SAMPLE_RATE, dtype=np.int16).tobytes())
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio.delta", delta=one_second_of_audio.decode()),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)
    delay = handler._pending_gesture.when() - asyncio.get_running_loop().time()
    assert delay == pytest.approx(1.0, abs=0.2)

    await handler.interrupt()
    await asyncio.sleep(0.01)

    assert handler._pending_gesture.cancelled()
    handler.deps.movement_manager.cancel_gesture.assert_called_once()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_reply_that_calls_a_tool_gets_no_gesture(monkeypatch: Any) -> None:
    """A tool call stops the reply's gesture and keeps its later sentences from starting another."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="Sure, watch this!"),
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="call-1",
                response_id="response-1",
            ),
            _FakeEvent("response.output_audio_transcript.delta", delta="Here we go!"),
        ),
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock())

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_not_called()
    handler.deps.movement_manager.cancel_gesture.assert_called_once()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_user_transcript_plays_a_reaction(monkeypatch: Any) -> None:
    """The finished user transcript is matched against reactions and its move is queued."""
    handler, move = _gesture_handler(
        monkeypatch,
        (_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="My dog died yesterday."),),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_once_with("My dog died yesterday.", "react")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_reply_sentence_waits_for_the_users_sentence_to_be_matched(monkeypatch: Any) -> None:
    """The reply's text arrives while the user's sentence is still being matched; it is matched next, not dropped."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="I'm playing chess."),
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="Good luck, I hope you win!"),
        ),
    )
    handler._gestures.match.side_effect = lambda _text, kind: None if kind == "react" else move

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    assert handler._gestures.match.call_args_list == [
        call("I'm playing chess.", "react"),
        call("Good luck, I hope you win!", "say"),
    ]
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_topic_note_follows_every_third_user_turn_but_never_the_greeting(monkeypatch: Any) -> None:
    """The greeting reply is not a turn; the reply after the third user turn asks for a silent topic note."""

    def turn(text: str) -> tuple[_FakeEvent, _FakeEvent]:
        return (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript=text),
            _FakeEvent("response.output_audio_transcript.done", transcript=f"Reply to {text}"),
        )

    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.output_audio_transcript.done", transcript="Hello!"),
            *turn("one"),
            *turn("two"),
            *turn("three"),
            *turn("four"),
        ),
    )
    handler._greeting_opening_pending = True
    handler._force_silent_tool_call = AsyncMock(return_value=True)  # type: ignore[method-assign]

    await handler._run_realtime_session()

    handler._force_silent_tool_call.assert_awaited_once()
    assert handler._force_silent_tool_call.await_args.args[0] == "note_topic"
    assert handler._user_turns_at_topic_note == 3


def _user_turn_then_reply() -> tuple[_FakeEvent, ...]:
    return (
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="I won my chess game!"),
        _FakeEvent("response.created"),
        _FakeEvent("response.output_audio_transcript.delta", delta="Congratulations, that's wonderful!"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("level, reply_follows", [("when_sure", False), ("every_sentence", True)])
async def test_confident_reply_gesture_follows_the_reaction_only_at_every_sentence(
    monkeypatch: Any, level: str, reply_follows: bool
) -> None:
    """When both the user's turn and the reply call for a gesture, "every_sentence" plays both, one after the other."""
    handler, reaction = _gesture_handler(monkeypatch, _user_turn_then_reply())
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", level)
    reply_move = SimpleNamespace(duration=2.0, emotion_name="success2")
    handler._gestures.match.side_effect = lambda _text, kind: reaction if kind == "react" else reply_move

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler.deps.movement_manager.play_gesture.assert_called_once_with(reaction)
    assert handler._gestures.match.call_count == (2 if reply_follows else 1)
    pending_in = handler._pending_gesture.when() - asyncio.get_running_loop().time()
    if reply_follows:
        assert pending_in == pytest.approx(reaction.duration + hf_mod._GESTURE_GAP_S, abs=0.2)
    else:
        assert pending_in <= 0
    handler._gestures.calm_move.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_got_a_reaction", [False, True])
async def test_every_sentence_fills_plain_sentences_with_a_calm_move_unless_the_user_got_one(
    monkeypatch: Any, user_got_a_reaction: bool
) -> None:
    """A reply sentence the model gives no gesture gets a calm move, but not when the user's turn already got one."""
    handler, reaction = _gesture_handler(monkeypatch, _user_turn_then_reply())
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "every_sentence")
    calm = SimpleNamespace(duration=2.0, emotion_name="understanding2")
    handler._gestures.calm_move.return_value = calm
    handler._gestures.match.side_effect = lambda _text, kind: (
        reaction if kind == "react" and user_got_a_reaction else None
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    played = [args.args[0] for args in handler.deps.movement_manager.play_gesture.call_args_list]
    assert played == ([reaction] if user_got_a_reaction else [calm])


@pytest.mark.asyncio
async def test_user_turns_never_get_a_calm_move(monkeypatch: Any) -> None:
    """Calm moves are for the robot's own sentences; a plain user turn still gets nothing."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="What time is it?"),),
    )
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "every_sentence")
    handler._gestures.match.return_value = None

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.calm_move.assert_not_called()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_gestures_resume_after_a_tool_call_cancels_one(monkeypatch: Any) -> None:
    """A tool call drops the gesture being matched, and the next user sentence still gets its reaction."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="Show me a dance."),
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="call-1",
                response_id="response-1",
            ),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="My dog died yesterday."),
        ),
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock())

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_with("My dog died yesterday.", "react")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_gesture_model_loads_after_the_first_reply_has_played(monkeypatch: Any) -> None:
    """Loading waits until the greeting's audio has played, so its pause in Python threads cannot cut that audio."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
        ),
    )
    handler._clear_queue = AsyncMock()
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_POLL_S", 0.01)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    loaded = MagicMock()
    monkeypatch.setattr(hf_mod, "GestureLibrary", loaded)
    fetched = MagicMock()
    monkeypatch.setattr(hf_mod, "fetch_optimized_model_in_background", fetched)
    handler.playback_pending_frames = 1  # the greeting is still queued for the speaker

    await handler._run_realtime_session()
    await asyncio.sleep(0.05)
    loaded.assert_not_called()

    handler.playback_pending_frames = 0
    await asyncio.wait_for(handler._gestures_loading, 1.0)

    loaded.assert_called_once_with()
    assert handler._gestures is loaded.return_value
    # An app updated from a version with only the original model fetches the optimized one for the next start.
    fetched.assert_called_once_with()


@pytest.mark.asyncio
async def test_unavailable_gesture_model_leaves_the_conversation_without_gestures(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A model that cannot be downloaded or loaded is reported once; the conversation carries on with no gestures."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )
    handler._clear_queue = AsyncMock()
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    monkeypatch.setattr(hf_mod, "GestureLibrary", MagicMock(side_effect=OSError("offline and not cached")))
    fetched = MagicMock()
    monkeypatch.setattr(hf_mod, "fetch_optimized_model_in_background", fetched)
    caplog.set_level(logging.WARNING, logger=hf_mod.__name__)

    await handler._run_realtime_session()
    await asyncio.wait_for(handler._gestures_loading, 1.0)
    await _settle_gestures(handler)

    assert "Gestures unavailable: offline and not cached" in caplog.text
    fetched.assert_not_called()
    assert handler._gestures is None
    handler.deps.movement_manager.play_gesture.assert_not_called()


def test_stopping_the_app_does_not_wait_for_the_optimized_model_download(monkeypatch: Any) -> None:
    """The download for the next start is optional and can stall: the app stops, cleans up and exits without it."""
    handler = _session_handler(monkeypatch, ())
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    monkeypatch.setattr(hf_mod, "GestureLibrary", MagicMock())
    downloading, release = threading.Event(), threading.Event()

    def stalled_download(*_args: object, **_kwargs: object) -> str:
        downloading.set()
        release.wait(10)
        raise OSError("released by the test")

    monkeypatch.setattr(gestures_mod, "hf_hub_download", stalled_download)

    async def conversation() -> None:
        await handler._load_gestures()
        while not downloading.is_set():
            await asyncio.sleep(0.01)

    try:
        asyncio.run(asyncio.wait_for(conversation(), 5))  # the console's event loop, closed mid-download
        fetch = gestures_mod._fetch_thread
        assert fetch is not None and fetch.is_alive()
        assert fetch.daemon  # the process exits without waiting for it either
    finally:
        release.set()
        if gestures_mod._fetch_thread is not None:
            gestures_mod._fetch_thread.join(5)


@pytest.mark.asyncio
async def test_a_restarted_session_is_reopened_by_start_up_alone(monkeypatch: Any) -> None:
    """A personality switch closes the session; start_up reopens it, so only one ever runs."""
    handler = _plain_handler()
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock(return_value=MagicMock()))
    runs: list[int] = []

    async def run_session() -> None:
        runs.append(len(runs))
        if len(runs) == 1:
            handler._session_restart_requested = True

    monkeypatch.setattr(handler, "_run_realtime_session", run_session)

    await handler.start_up()

    assert runs == [0, 1]
    assert handler._session_restart_requested is False


@pytest.mark.asyncio
async def test_restart_session_opens_no_session_of_its_own(monkeypatch: Any) -> None:
    """Opening one here as well is what ran two sessions side by side."""
    handler = _plain_handler()
    connection = MagicMock()
    connection.close = AsyncMock()
    connection.response.cancel = AsyncMock()
    handler.connection = connection
    handler._clear_queue = AsyncMock()
    run = AsyncMock()
    monkeypatch.setattr(handler, "_run_realtime_session", run)
    handler._connected_event = MagicMock(wait=AsyncMock())

    await handler._restart_session()

    connection.close.assert_awaited_once()
    run.assert_not_called()
    assert handler._session_restart_requested is True


@pytest.mark.asyncio
async def test_a_second_tag_write_restarts_the_transition_watchdog(monkeypatch: Any) -> None:
    """The first write's watchdog would otherwise cut the second pause short."""
    handler = _plain_handler()
    handler.connection = MagicMock()
    monkeypatch.setattr(handler, "_cancel_responses", AsyncMock())
    monkeypatch.setattr(handler, "_inject_system_event", AsyncMock())

    await handler.inject_nfc_write_result(True)
    first = handler._nfc_watchdog_task
    await handler.inject_nfc_write_result(True)
    await asyncio.sleep(0)

    assert first is not None and first.cancelled()
    assert handler._nfc_watchdog_task is not first
    handler._nfc_watchdog_task.cancel()


@pytest.mark.asyncio
async def test_refresh_tools_pushes_the_current_tool_list_to_the_live_session(monkeypatch: Any) -> None:
    """A reader plugged in after the session opened must reach the model as a new tool."""
    spec = {"type": "function", "name": "create_accessory_personality", "description": "d", "parameters": {}}
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [spec])
    handler = _plain_handler()
    assert await handler.refresh_tools() is False

    handler.connection = MagicMock()
    handler.connection.session.update = AsyncMock()
    assert await handler.refresh_tools() is True

    session = handler.connection.session.update.await_args.kwargs["session"]
    assert [tool["name"] for tool in session["tools"]] == ["create_accessory_personality"]
    assert "instructions" not in session


@pytest.mark.asyncio
async def test_coalescing_empty_response_requests_keeps_an_explicit_one() -> None:
    """Duplicate empty requests merge into one, but an explicit request queued behind them is still sent."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    sent: list[dict[str, Any]] = []

    async def create(**kwargs: Any) -> None:
        sent.append(kwargs)
        handler._response_started_or_rejected_event.set()
        handler._response_done_event.set()

    handler.connection = MagicMock()
    handler.connection.response.create = create
    explicit = {"response": {"tool_choice": "required"}}
    for request in ({}, {}, explicit, {}):
        handler._pending_responses.put_nowait(request)

    sender = asyncio.create_task(handler._response_sender_loop())
    for _ in range(100):
        if len(sent) >= 2:
            break
        await asyncio.sleep(0.01)
    sender.cancel()

    assert sent == [{}, explicit]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_only_the_requested_response_can_write_a_note_once(monkeypatch: Any, interrupted: bool) -> None:
    """An unrelated, interrupted or replayed model call cannot write memory."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"note_topic": NoteTopic()})
    handler = _session_handler(monkeypatch, ())
    handler.connection = MagicMock()
    assert await handler._force_silent_tool_call("note_topic", "Note the topic")
    response = handler._pending_responses.get_nowait()["response"]
    created = _FakeEvent("response.created", response=SimpleNamespace(id="note", metadata=response["metadata"]))

    def call_event(response_id: str, tool: str = "note_topic") -> _FakeEvent:
        return _FakeEvent(
            "response.function_call_arguments.done",
            response_id=response_id,
            name=tool,
            arguments='{"topic":"castle"}',
            call_id="call",
        )

    events = [
        _FakeEvent("response.created"),
        call_event("response-1"),
        _FakeEvent("response.done"),
        created,
        call_event("other"),
        call_event("note", "save_topics"),
    ]
    if interrupted:
        events.append(_FakeEvent("input_audio_buffer.speech_started"))
    events.extend([call_event("note"), call_event("note")])
    handler.client = _make_fake_realtime_client(events=tuple(events))
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    if interrupted:
        start_tool.assert_not_awaited()
    else:
        start_tool.assert_awaited_once()
        routine = start_tool.await_args.kwargs["tool_call_routine"]
        assert await routine(handler.tool_manager) == {"status": "noted"}
        assert hf_mod.read_context(handler._memory).current_topic.endswith(": castle")


@pytest.mark.asyncio
@pytest.mark.parametrize("request_dropped", [False, True])
async def test_a_silent_context_response_never_plays_or_shows_what_it_says(
    monkeypatch: Any, request_dropped: bool
) -> None:
    """A note request answered with speech stays silent, even when a clear dropped the request before it started."""
    created = SimpleNamespace(id="note-response", metadata={"context_request": "token"})
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created", response=created),
            _FakeEvent("response.output_audio_transcript.delta", response_id="note-response", delta="Noted!"),
            _FakeEvent(
                "response.output_audio.delta",
                response_id="note-response",
                delta=base64.b64encode(np.zeros(320, dtype=np.int16).tobytes()).decode(),
            ),
            _FakeEvent("response.output_audio_transcript.done", response_id="note-response", transcript="Noted!"),
        ),
    )
    if not request_dropped:
        handler._context_requests["note_topic"] = "token"

    await handler._run_realtime_session()

    items = _drain(handler)
    assert not [item for item in items if isinstance(item, tuple)]
    assert not [message for message in _messages(items) if message["role"] == "assistant"]
    assert "note-response" in handler._discarded_response_ids


class _ClearMemoryNow:
    """A fake event that clears memory in the middle of the event stream, as the memory panel would."""

    def __init__(self, handler: HuggingFaceRealtimeHandler, instance_path: Path) -> None:
        self._handler = handler
        self._instance_path = instance_path

    @property
    def type(self) -> str:
        clear_memory_facts(self._instance_path)
        self._handler._resume_memory()
        return "test.memory_cleared"


@pytest.mark.asyncio
async def test_notes_after_a_clear_only_see_turns_spoken_after_it(monkeypatch: Any, tmp_path: Path) -> None:
    """Earlier turns, including one whose transcript lands after the clear, never reach the notes model."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"save_topics": SaveTopics()})
    handler = _session_handler(monkeypatch, ())
    handler.instance_path = str(tmp_path)
    handler._memory = MemorySession(tmp_path)

    def said(item_id: str, text: str) -> _FakeEvent:
        return _FakeEvent("conversation.item.input_audio_transcription.completed", item_id=item_id, transcript=text)

    handler.client = _make_fake_realtime_client(
        events=(
            said("a", "We are planning a surprise trip to Kyoto."),
            _FakeEvent("input_audio_buffer.speech_started", item_id="b"),
            _ClearMemoryNow(handler, tmp_path),  # type: ignore[arg-type]
            said("b", "The Kyoto hotel is booked."),
            said("c", "How do I grow tomatoes on a balcony?"),
        )
    )

    await handler._run_realtime_session()
    handler.connection = MagicMock()
    await handler.wrap_up(timeout=0)

    response = handler._pending_responses.get_nowait()["response"]
    assert response["conversation"] == "none"  # a fresh context: the rest of the conversation is not sent
    sent = json.dumps(response["input"])
    assert "tomatoes on a balcony" in sent
    assert "Kyoto" not in sent
    assert handler._user_turns == 2


@pytest.mark.asyncio
async def test_an_isolated_note_call_sends_no_output_to_the_conversation(monkeypatch: Any) -> None:
    """Out-of-band calls are not in the conversation, so their result is not sent back to it."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    monkeypatch.setattr(hf_mod.core_tools, "get_tools", lambda: {"note_topic": NoteTopic()})
    handler = _session_handler(monkeypatch, ())
    handler.connection = MagicMock()
    handler._turns_since_resume = ["Tomatoes"]
    assert await handler._force_silent_tool_call("note_topic", "Note the topic")
    metadata = handler._pending_responses.get_nowait()["response"]["metadata"]
    handler.client = _make_fake_realtime_client(
        events=(
            _FakeEvent("response.created", response=SimpleNamespace(id="note", metadata=metadata)),
            _FakeEvent(
                "response.function_call_arguments.done",
                response_id="note",
                name="note_topic",
                arguments='{"topic":"tomatoes"}',
                call_id="call",
            ),
            _FakeEvent("response.done", response=SimpleNamespace(id="note", metadata=metadata)),
        )
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock())
    await handler._run_realtime_session()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()

    await handler._handle_tool_result(
        ToolNotification(
            id="call", tool_name="note_topic", is_idle_tool_call=False, status=ToolState.COMPLETED, result={}
        )
    )

    handler.connection.conversation.item.create.assert_not_awaited()
