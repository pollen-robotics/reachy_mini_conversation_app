"""Tests for the local/cloud hybrid runtime lifecycle."""

import json
import time
import wave
import asyncio
import logging
import threading
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from collections.abc import Callable, Awaitable

import httpx
import numpy as np
import pytest

from reachy_mini_conversation_app import config
from reachy_mini_conversation_app.ambient import AmbientAudioBuffer
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_mono_int16
from reachy_mini_conversation_app.wake_word import TranscriptWakeWordDetector
from reachy_mini_conversation_app.games.base import UNCLEAR_ANSWER
from reachy_mini_conversation_app.wake_clips import WakeClipRecorder
from reachy_mini_conversation_app.local_actions import LocalActionExecutor
from reachy_mini_conversation_app.hybrid_runtime import (
    RuntimeMode,
    HybridRuntime,
    LocalCommandOutcome,
    _RoomRequest,
    _merge_local_items,
    frame_activation_context,
)
from reachy_mini_conversation_app.quick_commands import CALL_ANSWER_REQUEST
from reachy_mini_conversation_app.ambient_context import (
    TranscriptSegment,
    AmbientContextConfig,
    AmbientContextStrategy,
    AmbientContextProcessor,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.activation_router import ActivationRouter, ActivationDecision
from reachy_mini_conversation_app.acoustic_wake_word import OpenWakeWordDetector
from reachy_mini_conversation_app.conversation_recap import RESUMED_HEADER
from reachy_mini_conversation_app.local_intent_router import LocalIntentRouter, IntentDecisionReason
from reachy_mini_conversation_app.wake_learning.store import WakeLearningStore
from reachy_mini_conversation_app.conversation_handler import AudioFrame, HandlerOutput, ConversationHandler


def framed(transcript: str) -> str:
    """Return ambient transcript as the runtime frames it for an activation."""
    return frame_activation_context(transcript, config.config.LOCAL_CONTEXT_MAX_CHARS)


class FakeClock:
    """Controllable monotonic clock for deterministic lifecycle tests."""

    def __init__(self) -> None:
        """Start the clock at zero."""
        self.value = 0.0

    def __call__(self) -> float:
        """Return the current fake timestamp."""
        return self.value

    def advance(self, seconds: float) -> None:
        """Advance time by seconds."""
        self.value += seconds


class FakeLocalProcessor:
    """Record local frames while retaining no reference to caller arrays."""

    def __init__(self, *, fail: bool = False) -> None:
        """Initialize the recorder."""
        self.frames: list[AudioFrame] = []
        self.fail = fail

    def observe_frame(self, frame: AudioFrame) -> None:
        """Record a copied local frame or raise a controlled failure."""
        if self.fail:
            raise RuntimeError("local processor sentinel")
        self.frames.append((frame[0], frame[1].copy()))


class TranscriptOnFrameProcessor(FakeLocalProcessor):
    """Emit one deterministic final transcript whenever a frame is observed."""

    def __init__(self) -> None:
        """Initialize the processor without an attached runtime callback."""
        super().__init__()
        self.transcript_callback: Callable[[AudioFrame], None] | None = None

    def observe_frame(self, frame: AudioFrame) -> None:
        """Retain the frame and optionally emit a local final transcript."""
        super().observe_frame(frame)
        if self.transcript_callback is not None:
            self.transcript_callback(frame)


class FakeHandler(ConversationHandler):
    """Long-lived provider fake with observable lifecycle counters."""

    tools_running = False  # set by a test to stand for a tool Gemini called that has not reported back

    def __init__(
        self,
        *,
        fail_start: bool = False,
        fail_receive: bool = False,
        drop_unready_frames: bool = False,
        block_shutdown: bool = False,
        fail_shutdown: bool = False,
    ) -> None:
        """Initialize a provider fake."""
        super().__init__()
        self.deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
        self.output_queue: asyncio.Queue[AudioFrame | AdditionalOutputs] = asyncio.Queue()
        self.started = asyncio.Event()
        self.shutdown_started = asyncio.Event()
        self.release_shutdown = asyncio.Event()
        self.stop_requested = asyncio.Event()
        self.fail_start = fail_start
        self.fail_receive = fail_receive
        self.drop_unready_frames = drop_unready_frames
        self.block_shutdown = block_shutdown
        self.fail_shutdown = fail_shutdown
        self.connected = False
        self.receive_frames: list[AudioFrame] = []
        self.shutdown_calls = 0
        self.events: list[str] = []
        self.emit_calls = 0
        self.emit_called = asyncio.Event()
        self.say_texts: list[str] = []
        self.say_called = asyncio.Event()

    def set_connected(self, connected: bool) -> None:
        """Set the fake connection state and notify the runtime."""
        self.connected = connected
        self._emit_connection_state(connected)

    def _is_connected(self) -> bool:
        """Return the fake connection state."""
        return self.connected

    async def start_up(self) -> None:
        """Stay alive until the runtime shuts down the fake."""
        self.events.append("start")
        self.started.set()
        if self.fail_start:
            raise RuntimeError("provider setup sentinel")
        await self.stop_requested.wait()

    async def shutdown(self) -> None:
        """Record one provider shutdown and wake startup."""
        self.shutdown_calls += 1
        self.events.append("shutdown")
        self.shutdown_started.set()
        if self.block_shutdown:
            await self.release_shutdown.wait()
        if self.fail_shutdown:
            raise RuntimeError("provider shutdown sentinel")
        self.stop_requested.set()
        self.set_connected(False)

    async def receive(self, frame: AudioFrame) -> None:
        """Record a provider-bound frame or raise a controlled failure."""
        if self.fail_receive:
            raise RuntimeError("provider receive sentinel")
        if self.drop_unready_frames and not self.connected:
            return
        self.receive_frames.append((frame[0], frame[1].copy()))

    async def apply_personality(self, profile: str | None) -> str:
        """Satisfy the provider contract for lifecycle tests."""
        return profile or ""

    async def get_available_voices(self) -> list[str]:
        """Return one fake voice."""
        return ["fake"]

    def get_current_voice(self) -> str:
        """Return the fake voice."""
        return "fake"

    async def change_voice(self, voice: str) -> str:
        """Return the requested fake voice."""
        return voice

    async def say(self, text: str) -> None:
        """Accept an injected fake utterance."""
        self.say_texts.append(text)
        self.say_called.set()

    async def emit(self) -> HandlerOutput:
        """Emit one queued fake output."""
        self.emit_calls += 1
        self.emit_called.set()
        try:
            return self.output_queue.get_nowait()
        except asyncio.QueueEmpty:
            return None


async def wait_until(predicate: Callable[[], bool], *, attempts: int = 100) -> None:
    """Yield until a lifecycle predicate is true."""
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("lifecycle predicate did not become true")


def frame(value: int, *, sample_rate: int = 16_000) -> AudioFrame:
    """Return one deterministic mono frame."""
    return sample_rate, np.array([value], dtype=np.int16)


@pytest.mark.asyncio
async def test_transcript_preview_becomes_unavailable_after_processor_close() -> None:
    """Independent processor shutdown clears preview text before runtime shutdown."""
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(
            strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT,
            transcript_window_seconds=10.0,
            max_transcript_chars=14,
        ),
    )
    processor.transcript.add(TranscriptSegment("old context", 0.0, 1.0, 1))
    processor.transcript.add(TranscriptSegment("newest context", 2.0, 3.0, 2))
    runtime = HybridRuntime(lambda: FakeHandler(), context_processor=processor, clock=lambda: 3.0)

    assert await runtime.get_transcript_preview() == "newest context"

    await processor.close()
    assert processor.transcript.segments == ()
    assert processor.transcript.text(now=3.0) == ""
    assert processor.get_transcript_preview(now=3.0) is None
    assert await runtime.get_transcript_preview() is None

    await runtime.close()
    assert await runtime.get_transcript_preview() is None


@pytest.mark.asyncio
async def test_transcript_preview_returns_empty_for_empty_continuous_context() -> None:
    """An enabled continuous processor with no final segments has empty text."""
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
    )
    runtime = HybridRuntime(lambda: FakeHandler(), context_processor=processor)

    assert await runtime.get_transcript_preview() == ""

    await runtime.close()
    await processor.close()


@pytest.mark.asyncio
async def test_transcript_preview_is_unavailable_for_activation_buffer_strategy() -> None:
    """Strategy B does not retain a rolling transcript for diagnostic preview."""
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.ACTIVATION_BUFFER),
    )
    runtime = HybridRuntime(lambda: FakeHandler(), context_processor=processor)

    assert await runtime.get_transcript_preview() is None

    await runtime.close()
    await processor.close()


class SilentVAD:
    """Mark every integration-test frame as silence."""

    def is_speech(self, frame: AudioFrame) -> bool:
        """Return false without retaining the local frame."""
        del frame
        return False


class RecordingSTT:
    """Return deterministic text while retaining a defensive test copy."""

    def __init__(self, text: str, events: list[str] | None = None) -> None:
        """Configure one activation-time transcript."""
        self.text = text
        self.events = events
        self.frames: list[AudioFrame] = []

    def transcribe(self, audio: AudioFrame) -> str:
        """Record only the fake boundary input and return text."""
        self.frames.append((audio[0], audio[1].copy()))
        if self.events is not None:
            self.events.append("stt")
        return self.text


class ScriptedVAD:
    """Return a fixed speech/silence sequence for processor-backed wake tests."""

    def __init__(self, labels: list[bool]) -> None:
        """Initialize the local speech boundary script."""
        self.labels = labels

    def is_speech(self, frame: AudioFrame) -> bool:
        """Return the next scripted local VAD result."""
        del frame
        return self.labels.pop(0)


class DeferredFinalSTT:
    """Complete the wake immediately and defer the next local final until released."""

    def __init__(self) -> None:
        """Initialize per-segment start events and the deferred-final release."""
        self.started: list[asyncio.Event] = []
        self.release_followup = asyncio.Event()

    async def transcribe(self, audio: AudioFrame) -> str:
        """Return a wake, then hold the follow-up final at the local STT boundary."""
        del audio
        started = asyncio.Event()
        self.started.append(started)
        started.set()
        if len(self.started) == 1:
            return "Reachy"
        await self.release_followup.wait()
        return "stop"


@pytest.mark.asyncio
async def test_ambient_soak_stays_local_without_factory_or_cloud_traffic() -> None:
    """A deterministic five-minute-equivalent soak never constructs a handler."""
    factory_calls = 0
    processor = FakeLocalProcessor()

    def factory() -> FakeHandler:
        nonlocal factory_calls
        factory_calls += 1
        return FakeHandler()

    runtime = HybridRuntime(
        factory,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=1_000),
        local_processor=processor,
    )
    for index in range(300):
        await runtime.handle_frame((1_000, np.full(1_000, index, dtype=np.int16)))

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert factory_calls == 0
    assert len(processor.frames) == 300
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    assert runtime.metrics.cloud_audio_bytes_sent == 0
    assert runtime.metrics.cloud_video_frames_sent == 0
    assert runtime.metrics.ambient_audio_seconds_buffered == pytest.approx(20)
    await runtime.close()


@pytest.mark.asyncio
async def test_openai_live_provider_stays_closed_until_activation_and_rebuilds_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAI Live remains local until activation and each cloud generation is fresh."""
    monkeypatch.setattr(config.config, "REALTIME_PROVIDER", config.REALTIME_PROVIDER_OPENAI_LIVE)
    handlers = [FakeHandler(), FakeHandler()]
    factory_calls = 0

    def factory() -> FakeHandler:
        nonlocal factory_calls
        factory_calls += 1
        return handlers.pop(0)

    runtime = HybridRuntime(factory, ambient_buffer=AmbientAudioBuffer(max_seconds=1, sample_rate=1_000))
    await runtime.handle_frame(frame(1_000, sample_rate=1_000))

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert factory_calls == 0
    assert runtime.metrics.cloud_audio_bytes_sent == 0
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0

    assert await runtime.activate("keyboard")
    first = runtime.active_handler
    assert first is not None
    await first.started.wait()
    assert factory_calls == 1

    await runtime.deactivate_cloud("reconnect")
    assert first.shutdown_calls == 1
    assert runtime.active_handler is None

    assert await runtime.activate("keyboard")
    second = runtime.active_handler
    assert second is not None and second is not first
    await second.started.wait()
    assert factory_calls == 2

    await runtime.close()
    await runtime.close()
    assert second.shutdown_calls == 1


@pytest.mark.asyncio
async def test_ambient_accepts_sdk_stereo_float_frame_without_rejection_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real SDK-shaped microphone input stays local without repeated warnings."""
    processor = FakeLocalProcessor()
    runtime = HybridRuntime(
        lambda: FakeHandler(),
        local_processor=processor,
        ambient_buffer=AmbientAudioBuffer(max_seconds=1, sample_rate=16_000),
    )
    sdk_frame = np.array([[0.25, 0.5], [-0.25, -0.5]], dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger="reachy_mini_conversation_app.hybrid_runtime"):
        await runtime.handle_frame((16_000, sdk_frame))  # type: ignore[arg-type]

    assert "Ambient frame rejected" not in caplog.text
    np.testing.assert_array_equal(runtime.ambient_buffer.snapshot()[1], [12287, -12287])
    assert len(processor.frames) == 1
    np.testing.assert_array_equal(processor.frames[0][1], sdk_frame)
    await runtime.close()


@pytest.mark.asyncio
async def test_activation_acknowledges_before_factory_and_provider_start() -> None:
    """Local acknowledgment precedes provider construction and startup."""
    events: list[str] = []
    handler = FakeHandler()

    def acknowledge(reason: str) -> None:
        events.append(f"ack:{reason}")

    def factory() -> FakeHandler:
        events.append("factory")
        return handler

    handler.events = events
    runtime = HybridRuntime(factory, acknowledgement_callback=acknowledge)

    assert await runtime.activate("keyboard")
    await handler.started.wait()
    assert events[:3] == ["ack:keyboard", "factory", "start"]
    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    await runtime.close()
    assert handler.shutdown_calls == 1


@pytest.mark.asyncio
async def test_strategy_a_injects_completed_dinner_context_without_replaying_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini receives dinner context and the addressed turn while pre-wake PCM stays local."""
    clock = FakeClock()
    clock.value = 4.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    assert processor.transcript.add(TranscriptSegment("We should do something indoors tomorrow.", 1, 2, 1))
    assert processor.transcript.add(TranscriptSegment("Maybe the aquarium.", 3, 4, 2))
    assert processor.transcript.add(TranscriptSegment("Reachy, what do you think?", 4, 5, 3))
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=16_000),
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        clock=clock,
    )
    snapshot = MagicMock(wraps=runtime.ambient_buffer.snapshot)
    monkeypatch.setattr(runtime.ambient_buffer, "snapshot", snapshot)
    prewake_audio = np.full(1_600, 4321, dtype=np.int16)
    await runtime.handle_frame((16_000, prewake_audio), capture_sequence=1)

    assert await runtime.activate("wake_word", addressed_text="what do you think?")
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert handler.get_initial_context() == framed(
        "We should do something indoors tomorrow. Maybe the aquarium. Reachy, what do you think?"
    )
    snapshot.assert_not_called()
    assert handler.say_texts == ["what do you think?"]
    assert handler.receive_frames == []
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    # The counter measures the raw ambient transcript, not the activation framing around it.
    assert runtime.status.local_context_chars == len(
        "We should do something indoors tomorrow. Maybe the aquarium. Reachy, what do you think?"
    )
    assert runtime.status.local_context_strategy == "continuous_transcript"
    assert runtime.status.local_audio_seconds_observed == pytest.approx(0.1)
    await runtime.close()


@pytest.mark.asyncio
async def test_a_context_note_opens_the_conversation_context() -> None:
    """What is going on (the word being written) reaches the conversation after the room transcript."""
    clock = FakeClock()
    clock.value = 4.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    assert processor.transcript.add(TranscriptSegment("Earlier dinner context.", 1, 2, 1))
    assert processor.transcript.add(TranscriptSegment("Reachy, it has an H.", 3, 4, 2))
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        clock=clock,
    )
    runtime.set_context_note(lambda: "Writing practice is on: 'MATÍAS'.")

    runtime.observe_local_transcript(TranscriptSegment("Reachy, it has an H.", 3, 4, 2))
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    context = handler.get_initial_context()
    assert context.startswith(framed("Earlier dinner context."))
    assert context.endswith("Writing practice is on: 'MATÍAS'.")
    await runtime.close()


@pytest.mark.parametrize(("gap_s", "continues"), [(30.0, True), (600.0, False)])
@pytest.mark.asyncio
async def test_called_again_soon_after_a_conversation_closed_continues_it(gap_s: float, continues: bool) -> None:
    """Closed (people seemed to talk among themselves) and called 10 s later, he forgot it all (2026-11-25)."""
    clock = FakeClock()
    clock.value = 4.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    handlers = [FakeHandler(), FakeHandler()]
    made = iter(handlers)
    runtime = HybridRuntime(
        lambda: next(made),
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        clock=clock,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy, let's plan the trip.", 3, 4, 2))
    first = handlers[0]
    await first.started.wait()
    first.set_connected(True)
    first._emit_transcript("user", "We fly to Rome on Friday.")
    first._emit_transcript("assistant", "Rome on Friday, got it.")
    assert await runtime.deactivate_cloud("not_addressed")

    clock.value += gap_s
    runtime.observe_local_transcript(TranscriptSegment("Reachy, which day was it?", 5, 6, 3))
    second = handlers[1]
    await second.started.wait()

    context = second.get_initial_context()
    if continues:
        assert context.startswith(RESUMED_HEADER)
        assert "User: We fly to Rome on Friday.\nYou: Rome on Friday, got it." in context
    else:
        assert RESUMED_HEADER not in context
        assert "Rome" not in context
    assert len(context) <= config.config.LOCAL_CONTEXT_MAX_CHARS
    await runtime.close()


@pytest.mark.asyncio
async def test_strategy_a_excludes_current_wake_question_from_seeded_context() -> None:
    """A live wake question is sent once as the addressed turn, not as background history."""
    clock = FakeClock()
    clock.value = 4.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    assert processor.transcript.add(TranscriptSegment("Earlier dinner context.", 1, 2, 1))
    assert processor.transcript.add(TranscriptSegment("Reachy, what do you think?", 3, 4, 2))
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        clock=clock,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what do you think?", 3, 4, 2))
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert handler.get_initial_context() == framed("Earlier dinner context.")
    assert handler.say_texts == ["what do you think?"]
    await runtime.close()


@pytest.mark.asyncio
async def test_transcript_wake_mid_sentence_sends_the_whole_sentence_alongside_acoustic_wake() -> None:
    """With acoustic wake also configured, a mid-sentence wake in the transcript sends the full sentence."""
    clock = FakeClock()
    clock.value = 4.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    sentence = "I think Real Madrid might play this weekend, Richie, can you check?"
    assert processor.transcript.add(TranscriptSegment("We were talking about football.", 1, 2, 1))
    assert processor.transcript.add(TranscriptSegment(sentence, 3, 4, 2))
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(aliases=("richie",), cooldown_seconds=0),
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        clock=clock,
    )

    runtime.observe_local_transcript(TranscriptSegment(sentence, 3, 4, 2))
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert handler.say_texts == [sentence]
    assert handler.get_initial_context() == framed("We were talking about football.")
    await runtime.close()


def test_transcript_wake_aliases_match_whole_words_only() -> None:
    """Aliases are extra accepted spellings; substrings and unrelated words do not wake."""
    detector = TranscriptWakeWordDetector(aliases=("richie", "ritchie"), cooldown_seconds=0)

    detection = detector.process_transcript("Ritchie, what time is it?", is_final=True)
    assert detection is not None and detection.remaining_text == "what time is it?"
    detector.consume_detection()
    assert detector.process_transcript("that was rich", is_final=True) is None
    assert detector.process_transcript("Richieland is far", is_final=True) is None


@pytest.mark.asyncio
async def test_strategy_a_excludes_split_wake_and_followup_from_seeded_context() -> None:
    """Split-final handoff keeps prior context while omitting both current segments."""
    clock = FakeClock()
    clock.value = 6.0
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=clock,
    )
    assert processor.transcript.add(TranscriptSegment("Earlier dinner context.", 1, 2, 1))
    assert processor.transcript.add(TranscriptSegment("Reachy", 3, 4, 2))
    assert processor.transcript.add(TranscriptSegment("What do you think?", 5, 6, 3))
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        wake_followup_timeout_s=0.2,
        clock=clock,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 3, 4, 2))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    runtime.observe_local_transcript(TranscriptSegment("What do you think?", 5, 6, 3))
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert handler.get_initial_context() == framed("Earlier dinner context.")
    assert handler.say_texts == ["What do you think?"]
    await runtime.close()


@pytest.mark.asyncio
async def test_split_followup_ignores_stale_final_segment() -> None:
    """A final segment from before the wake cannot become its follow-up command."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.01,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 2, 3, 2))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    runtime.observe_local_transcript(TranscriptSegment("stop", 1, 2, 1))
    await asyncio.wait_for(handler.started.wait(), timeout=1.0)

    assert runtime.status.local_commands_executed == 0
    assert handler.say_texts == []
    await runtime.close()


@pytest.mark.asyncio
async def test_split_followup_allows_local_stt_finalization_delay_without_cloud_audio() -> None:
    """A delayed next final still reaches the exact local route without uploading ambient PCM."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=16_000),
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.05,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    await runtime.handle_frame((16_000, np.array([123], dtype=np.int16)), capture_sequence=1)
    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 2))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)

    await asyncio.sleep(0.01)
    runtime.observe_local_transcript(TranscriptSegment("stop", 3, 4, 3))
    await wait_until(lambda: runtime.status.local_commands_executed > 0 or handler.started.is_set(), attempts=500)

    assert runtime.status.local_commands_executed == 1
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    assert handler.shutdown_calls == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_processor_backed_split_followup_waits_for_deferred_local_final() -> None:
    """A deferred local STT final can arrive within the five-second waiter without cloud."""
    handler_factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    stt = DeferredFinalSTT()
    processor = AmbientContextProcessor(
        vad=ScriptedVAD([True, False, True, False]),
        stt=stt,
        config=AmbientContextConfig(
            strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT,
            min_speech_seconds=0.0,
            min_silence_seconds=0.0,
            vad_timeout_seconds=0.2,
            stt_timeout_seconds=1.0,
        ),
    )
    runtime = HybridRuntime(
        handler_factory,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=16_000),
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
    )
    processor.set_transcript_observer(runtime.observe_local_transcript)

    try:
        await runtime.handle_frame(frame(1))
        await runtime.handle_frame(frame(2))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)

        await runtime.handle_frame(frame(3))
        await runtime.handle_frame(frame(4))
        await wait_until(lambda: len(stt.started) >= 2)
        await stt.started[1].wait()
        assert runtime.status.local_commands_executed == 0
        assert handler_factory.call_count == 0

        stt.release_followup.set()
        await wait_until(lambda: runtime.status.local_commands_executed == 1)

        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
        handler_factory.assert_not_called()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_processor_backed_split_followup_after_deadline_is_not_local_command() -> None:
    """A local final completing after the waiter deadline cannot execute a command."""
    handler = FakeHandler()
    stt = DeferredFinalSTT()
    processor = AmbientContextProcessor(
        vad=ScriptedVAD([True, False, True, False]),
        stt=stt,
        config=AmbientContextConfig(
            strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT,
            min_speech_seconds=0.0,
            min_silence_seconds=0.0,
            vad_timeout_seconds=0.2,
            stt_timeout_seconds=1.0,
        ),
    )
    runtime = HybridRuntime(
        lambda: handler,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=16_000),
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.01,
    )
    processor.set_transcript_observer(runtime.observe_local_transcript)

    try:
        await runtime.handle_frame(frame(1))
        await runtime.handle_frame(frame(2))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)

        await runtime.handle_frame(frame(3))
        await runtime.handle_frame(frame(4))
        await wait_until(lambda: len(stt.started) >= 2)
        await stt.started[1].wait()
        await handler.started.wait()

        stt.release_followup.set()
        await processor.drain()
        await asyncio.sleep(0)

        assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
        assert runtime.status.local_commands_executed == 0
        assert handler.say_texts == []
        assert runtime.status.local_command_followup_timeouts == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_strategy_b_acknowledges_then_transcribes_ram_before_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Activation-time STT stays local and runs only after physical acknowledgment."""
    events: list[str] = []
    stt = RecordingSTT("indoors tomorrow, maybe the aquarium", events)
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=stt,
        config=AmbientContextConfig(strategy=AmbientContextStrategy.ACTIVATION_BUFFER),
    )
    handler = FakeHandler()

    def factory() -> FakeHandler:
        events.append("factory")
        return handler

    runtime = HybridRuntime(
        factory,
        ambient_buffer=AmbientAudioBuffer(max_seconds=20, sample_rate=100),
        local_processor=processor,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=lambda _reason: events.append("ack"),
    )
    snapshot = MagicMock(wraps=runtime.ambient_buffer.snapshot)
    monkeypatch.setattr(runtime.ambient_buffer, "snapshot", snapshot)
    await runtime.handle_frame((100, np.arange(100, dtype=np.int16)), capture_sequence=1)

    assert await runtime.activate("keyboard")
    await handler.started.wait()

    snapshot.assert_called_once()
    assert events[:3] == ["ack", "stt", "factory"]
    assert handler.get_initial_context() == framed("indoors tomorrow, maybe the aquarium")
    assert len(stt.frames) == 1
    np.testing.assert_array_equal(stt.frames[0][1], np.arange(100, dtype=np.int16))
    assert handler.receive_frames == []
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    assert processor.metrics.activation_stt_completed == 1
    status = runtime.status()
    assert status["local_context_strategy"] == "activation_buffer"
    assert status["local_stt_requests"] == 1
    assert status["local_stt_completed"] == 1
    assert status["local_stt_failures"] == 0
    assert status["local_stt_timeouts"] == 0
    assert status["local_stt_inflight_peak"] == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_wake_local_stop_executes_without_constructing_cloud_handler() -> None:
    """An exact addressed stop command acknowledges and remains fully local."""
    factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    movement_manager = MagicMock()
    executor = LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    acknowledgements: list[str] = []
    runtime = HybridRuntime(
        factory,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=executor,
        acknowledgement_callback=acknowledgements.append,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy, stop", 1, 2, 1))
    await wait_until(lambda: runtime.status.local_commands_executed == 1)

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert acknowledgements == ["wake_word"]
    movement_manager.clear_move_queue.assert_called_once_with()
    factory.assert_not_called()
    assert runtime.metrics.cloud_audio_bytes_sent == 0
    assert runtime.status.wake_detections == 1
    assert runtime.status.wake_final_update_count == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_partial_wake_defers_to_final_local_command_and_next_wake() -> None:
    """Partial wake text cannot open cloud before its final local command arrives."""
    factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = (
        [0.73, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
        [0.11, -0.22],
    )
    movement_manager = MagicMock()
    executor = LocalActionExecutor(ToolDependencies(reachy_mini=robot, movement_manager=movement_manager))
    detector = TranscriptWakeWordDetector(cooldown_seconds=0)
    runtime = HybridRuntime(
        factory,
        wake_detector=detector,
        intent_router=LocalIntentRouter(),
        action_executor=executor,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1, final=False))
    factory.assert_not_called()
    assert runtime.status.wake_detections == 0

    runtime.observe_local_transcript(TranscriptSegment("Reachy, look left", 1, 2, 1, final=True))
    await wait_until(lambda: runtime.status.local_commands_executed == 1)
    runtime.observe_local_transcript(TranscriptSegment("Reachy, look right", 3, 4, 2, final=True))
    await wait_until(lambda: runtime.status.local_commands_executed == 2)

    factory.assert_not_called()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert detector.metrics_snapshot().detection_count == 2
    assert movement_manager.queue_move.call_count == 2
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_executes_exact_command_without_cloud() -> None:
    """A wake-only final and immediate exact follow-up stay entirely local."""
    factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    movement_manager = MagicMock()
    executor = LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    acknowledgements: list[str] = []
    runtime = HybridRuntime(
        factory,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=executor,
        acknowledgement_callback=acknowledgements.append,
        wake_followup_timeout_s=0.2,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    runtime.observe_local_transcript(TranscriptSegment("stop", 2, 3, 2))
    await wait_until(lambda: runtime.status.local_commands_executed == 1)

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert acknowledgements == ["wake_word"]
    assert movement_manager.clear_move_queue.call_count == 1
    assert runtime.status.local_command_escalations == 0
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    factory.assert_not_called()
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_uncertain_text_escalates_with_text_without_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An uncertain split follow-up opens cloud with that text, without logging it."""
    sentinel = "private household follow-up"
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.2,
    )

    with caplog.at_level(logging.INFO):
        runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        runtime.observe_local_transcript(TranscriptSegment(sentinel, 2, 3, 2))
        await handler.started.wait()
        handler.set_connected(True)
        await handler.say_called.wait()

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert handler.say_texts == [sentinel]
    assert runtime.status.local_command_escalations == 1
    assert sentinel not in caplog.text
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_timeout_uses_normal_cloud_activation() -> None:
    """A missing split command times out and opens cloud without an injected turn."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.01,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await handler.started.wait()

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert handler.say_texts == []
    assert runtime.status.local_command_escalations == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_timeout_preserves_observed_fifo_for_cloud() -> None:
    """A timeout keeps the locally observed post-barrier frame for the provider."""
    processor = FakeLocalProcessor()
    handler = FakeHandler(drop_unready_frames=True)
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.05,
    )
    runtime.set_capture_barrier_provider(lambda: 0)

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    await runtime.handle_frame(frame(9), capture_sequence=1)
    await handler.started.wait()
    handler.set_connected(True)
    await wait_until(lambda: len(handler.receive_frames) == 1)

    assert len(processor.frames) == 1
    assert int(processor.frames[0][1][0]) == 9
    assert int(handler.receive_frames[0][1][0]) == 9
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_cancellation_releases_waiter() -> None:
    """Deactivation cancels a pending split-follow-up waiter and returns ambient."""
    runtime = HybridRuntime(
        lambda: FakeHandler(),
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=15,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    waiter = runtime._wake_followup_future
    local_event_tasks = tuple(runtime._local_event_tasks)
    assert waiter is not None and not waiter.done()

    assert await runtime.deactivate_cloud("test_cancel")
    await asyncio.gather(*local_event_tasks, return_exceptions=True)

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime._wake_followup_future is None
    assert waiter.cancelled()
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_close_before_activation_starts_releases_waiter() -> None:
    """Shutdown releases a waiter even when it cancels its not-yet-started task."""
    runtime = HybridRuntime(
        lambda: FakeHandler(),
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=15,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    waiter = runtime._wake_followup_future
    assert waiter is not None and not waiter.done()

    await runtime.close()

    assert runtime._wake_followup_future is None
    assert waiter.cancelled()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT


@pytest.mark.asyncio
async def test_split_wake_followup_dual_frame_path_observes_and_preserves_fifo_on_local_success() -> None:
    """A post-barrier follow-up frame feeds local STT and is cleared after local success."""
    processor = TranscriptOnFrameProcessor()
    factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = (
        [0.73, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
        [0.11, -0.22],
    )
    movement_manager = MagicMock()
    runtime = HybridRuntime(
        factory,
        local_processor=processor,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=robot, movement_manager=movement_manager)),
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 0)
    processor.transcript_callback = lambda _frame: runtime.observe_local_transcript(
        TranscriptSegment("look left", 2, 3, 2)
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    await runtime.handle_frame(frame(7), capture_sequence=1)
    await wait_until(lambda: runtime.status.local_commands_executed == 1)

    assert len(processor.frames) == 1
    assert int(processor.frames[0][1][0]) == 7
    assert len(runtime._postactivation_frames) == 0
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    factory.assert_not_called()
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_dual_frame_path_preserves_fifo_for_cloud_escalation() -> None:
    """An uncertain post-barrier follow-up keeps queued audio for provider readiness."""
    sentinel = "private cloud follow-up"
    processor = TranscriptOnFrameProcessor()
    handler = FakeHandler(drop_unready_frames=True)
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 0)
    processor.transcript_callback = lambda _frame: runtime.observe_local_transcript(
        TranscriptSegment(sentinel, 2, 3, 2)
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    await runtime.handle_frame(frame(8), capture_sequence=1)
    await handler.started.wait()
    handler.set_connected(True)
    await wait_until(lambda: len(handler.receive_frames) == 1)
    await handler.say_called.wait()

    assert int(handler.receive_frames[0][1][0]) == 8
    assert handler.say_texts == [sentinel]
    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    await runtime.close()


@pytest.mark.asyncio
async def test_split_wake_followup_late_segment_after_timeout_is_not_reused() -> None:
    """A final arriving after timeout cannot become a second local command."""
    handler = FakeHandler()
    movement_manager = MagicMock()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(
            ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager)
        ),
        wake_followup_timeout_s=0.01,
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
    await handler.started.wait()
    runtime.observe_local_transcript(TranscriptSegment("stop", 2, 3, 2))
    await asyncio.sleep(0)

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert movement_manager.clear_move_queue.call_count == 0
    assert handler.say_texts == []
    await runtime.close()


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf"), 15.1])
def test_wake_followup_timeout_must_be_finite_positive_and_bounded(timeout: float) -> None:
    """Wake follow-up waits cannot be disabled or made unbounded accidentally."""
    with pytest.raises(ValueError, match="Wake follow-up timeout"):
        HybridRuntime(lambda: FakeHandler(), wake_followup_timeout_s=timeout)


@pytest.mark.asyncio
async def test_uncertain_wake_utterance_escalates_to_cloud() -> None:
    """Anything outside the exact local allowlist opens the ordinary provider path."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
    )

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what do you think?", 1, 2, 1))
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert runtime.status.local_command_escalations == 1
    assert runtime.status.local_commands_executed == 0
    assert handler.say_texts == ["what do you think?"]
    await runtime.close()


@pytest.mark.asyncio
async def test_same_final_router_rejection_reports_metadata_reason() -> None:
    """A same-final non-allowlisted suffix records its router reason without text."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
    )

    try:
        runtime.observe_local_transcript(TranscriptSegment("Reachy, look left please", 1, 2, 1))
        await handler.started.wait()
        handler.set_connected(True)
        await handler.say_called.wait()

        status = runtime.status
        assert status.local_command_last_outcome is LocalCommandOutcome.ROUTER_REJECTED
        assert status.local_command_last_router_reason is IntentDecisionReason.UNSUPPORTED_COMMAND
        assert status.local_command_router_rejections == 1
        assert status.local_command_followup_timeouts == 0
        assert status.local_command_failures == 0
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_wake_followup_timeout_reports_metadata_reason() -> None:
    """A wake-only final records timeout separately from router rejection."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
        wake_followup_timeout_s=0.01,
    )

    try:
        runtime.observe_local_transcript(TranscriptSegment("Reachy", 1, 2, 1))
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: runtime.status.local_command_followup_timeouts == 1)

        status = runtime.status
        assert status.local_command_last_outcome is LocalCommandOutcome.FOLLOWUP_TIMEOUT
        assert status.local_command_last_router_reason is None
        assert status.local_command_router_rejections == 0
        assert status.local_command_failures == 0
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_local_execution_failure_reports_metadata_reason() -> None:
    """An exact route whose local executor fails records execution failure metadata."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
    )

    try:
        runtime.observe_local_transcript(TranscriptSegment("Reachy, be quiet", 1, 2, 1))
        await handler.started.wait()

        status = runtime.status
        assert status.local_command_last_outcome is LocalCommandOutcome.LOCAL_EXECUTION_FAILED
        assert status.local_command_last_router_reason is None
        assert status.local_command_router_rejections == 0
        assert status.local_command_followup_timeouts == 0
        assert status.local_command_failures == 1
        assert status.local_command_escalations == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_activation_text_failure_is_private_and_keeps_session_usable(caplog) -> None:
    """A failed addressed-turn send logs only error metadata and leaves cloud active."""
    sentinel = "private addressed household question"
    handler = FakeHandler()
    handler.say = AsyncMock(side_effect=RuntimeError(sentinel))
    runtime = HybridRuntime(lambda: handler)

    assert await runtime.activate("wake_word", addressed_text=sentinel)
    await handler.started.wait()
    with caplog.at_level(logging.WARNING):
        handler.set_connected(True)
        await wait_until(lambda: handler.say.await_count == 1)

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert sentinel not in caplog.text
    assert "RuntimeError" in caplog.text
    await runtime.close()


@pytest.mark.asyncio
async def test_addressed_text_completes_before_queued_postactivation_audio() -> None:
    """A post-connected frame queues promptly until the addressed turn completes."""
    handler = FakeHandler(drop_unready_frames=True)
    say_started = asyncio.Event()
    release_say = asyncio.Event()
    events: list[str] = []

    async def blocked_say(text: str) -> None:
        events.append(f"say_start:{text}")
        say_started.set()
        await release_say.wait()
        events.append("say_done")

    handler.say = blocked_say
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 0)

    assert await runtime.activate("wake_word", addressed_text="what do you think?")
    await handler.started.wait()
    handler.set_connected(True)
    await say_started.wait()

    await asyncio.wait_for(runtime.handle_frame(frame(7), capture_sequence=1), timeout=0.1)
    assert handler.receive_frames == []

    release_say.set()
    await wait_until(lambda: len(handler.receive_frames) == 1)
    assert events == ["say_start:what do you think?", "say_done"]
    assert int(handler.receive_frames[0][1][0]) == 7
    await runtime.close()


@pytest.mark.asyncio
async def test_deactivation_cancels_blocked_activation_text_send() -> None:
    """Session teardown cannot leave a locally derived text-send task behind."""
    handler = FakeHandler()
    send_started = asyncio.Event()
    send_cancelled = asyncio.Event()

    async def blocked_say(_text: str) -> None:
        send_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            send_cancelled.set()
            raise

    handler.say = blocked_say
    runtime = HybridRuntime(lambda: handler)

    assert await runtime.activate("wake_word", addressed_text="what do you think?")
    await handler.started.wait()
    handler.set_connected(True)
    await send_started.wait()

    assert await runtime.deactivate_cloud("test")
    assert send_cancelled.is_set()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_failed_local_action_escalates_instead_of_silently_guessing() -> None:
    """An unavailable local callback hands the addressed request to Gemini."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())),
    )

    assert await runtime.activate("wake_word", addressed_text="be quiet")
    await handler.started.wait()

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert runtime.status.local_command_failures == 1
    assert runtime.status.local_command_escalations == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_concurrent_activation_creates_exactly_one_generation() -> None:
    """Concurrent keyboard requests share one acknowledgment and handler."""
    acknowledgement_started = asyncio.Event()
    release_acknowledgement = asyncio.Event()
    acknowledgement_calls = 0
    factory_calls = 0
    handler = FakeHandler()

    async def acknowledge(reason: str) -> None:
        nonlocal acknowledgement_calls
        acknowledgement_calls += 1
        acknowledgement_started.set()
        await release_acknowledgement.wait()

    def factory() -> FakeHandler:
        nonlocal factory_calls
        factory_calls += 1
        return handler

    runtime = HybridRuntime(factory, acknowledgement_callback=acknowledge)
    first = asyncio.create_task(runtime.activate())
    await acknowledgement_started.wait()
    second = asyncio.create_task(runtime.activate())
    release_acknowledgement.set()

    assert await first
    assert await second
    assert acknowledgement_calls == 1
    assert factory_calls == 1
    assert runtime.generation == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_capture_barrier_excludes_queued_preactivation_frames() -> None:
    """Frames at or before the activation capture barrier never reach a provider."""
    processor = FakeLocalProcessor()
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
    )
    runtime.set_capture_barrier_provider(lambda: 10)
    await runtime.handle_frame(frame(1), capture_sequence=1)
    assert await runtime.activate()
    handler.set_connected(True)
    await runtime.handle_frame(frame(10), capture_sequence=10)
    await runtime.handle_frame(frame(11), capture_sequence=11)

    assert [int(audio[0]) for _, audio in handler.receive_frames] == [11]
    assert len(processor.frames) == 2
    await runtime.close()


@pytest.mark.asyncio
async def test_cloud_forwards_only_postactivation_frames_and_not_ring_snapshot() -> None:
    """Activation does not replay ambient ring contents into the provider."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    await runtime.handle_frame(frame(7))
    assert await runtime.activate()
    handler.set_connected(True)
    await runtime.handle_frame(frame(8))

    assert [int(audio[0]) for _, audio in handler.receive_frames] == [8]
    assert int(runtime.ambient_buffer.snapshot()[1][0]) == 7
    await runtime.close()


@pytest.mark.asyncio
async def test_local_command_buffers_only_postactivation_audio_during_acknowledgement() -> None:
    """The activation seam keeps the capture barrier while retaining the first new utterance."""
    acknowledgement_started = asyncio.Event()
    release_acknowledgement = asyncio.Event()
    processor = FakeLocalProcessor()
    handler = FakeHandler(drop_unready_frames=True)

    async def acknowledge(_reason: str) -> None:
        acknowledgement_started.set()
        await release_acknowledgement.wait()

    runtime = HybridRuntime(
        lambda: handler,
        local_processor=processor,
        acknowledgement_callback=acknowledge,
    )
    runtime.set_capture_barrier_provider(lambda: 10)
    await runtime.handle_frame(frame(1), capture_sequence=10)

    activation = asyncio.create_task(runtime.activate("keyboard"))
    await acknowledgement_started.wait()
    await runtime.handle_frame(frame(2), capture_sequence=10)
    await runtime.handle_frame(frame(3), capture_sequence=11)
    release_acknowledgement.set()

    assert await activation
    handler.set_connected(True)
    await runtime.handle_frame(frame(4), capture_sequence=12)

    assert [int(audio[0]) for _, audio in handler.receive_frames] == [3, 4]
    assert [int(audio[0]) for _, audio in processor.frames] == [1, 2]
    await runtime.close()


@pytest.mark.asyncio
async def test_provider_traffic_hook_counts_only_explicit_successes() -> None:
    """Frame observation alone never increments cloud traffic counters."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    assert await runtime.activate()
    await runtime.handle_frame(frame(1))
    assert runtime.metrics.cloud_audio_bytes_sent == 0

    runtime.record_provider_traffic("audio", 12)
    runtime.record_provider_traffic("video", 999)
    snapshot = runtime.metrics_snapshot()
    assert snapshot.cloud_audio_bytes_sent == 12
    assert snapshot.cloud_video_frames_sent == 1
    with pytest.raises(Exception):
        snapshot.cloud_audio_bytes_sent = 4  # type: ignore[misc]
    await runtime.close()


@pytest.mark.asyncio
async def test_provider_setup_failure_returns_to_ambient_and_shutdowns_once(caplog: pytest.LogCaptureFixture) -> None:
    """A long-lived provider setup failure does not kill local ambient mode and logs why it failed."""
    handler = FakeHandler(fail_start=True)
    runtime = HybridRuntime(lambda: handler)

    with caplog.at_level(logging.WARNING, logger="reachy_mini_conversation_app.hybrid_runtime"):
        assert await runtime.activate()
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)
    assert runtime.active_handler is None
    assert handler.shutdown_calls == 1
    assert "Hybrid provider task failed: RuntimeError provider setup sentinel" in caplog.text
    await runtime.close()


@pytest.mark.asyncio
async def test_failed_activation_cleanup_keeps_runtime_stopping() -> None:
    """A constructed provider that cannot close remains fenced from ambient mode."""

    class FailingConfigurationHandler(FakeHandler):
        def set_initial_context(self, _context: str) -> None:
            raise RuntimeError("provider configuration sentinel")

    handler = FailingConfigurationHandler(fail_shutdown=True)
    runtime = HybridRuntime(lambda: handler)

    assert not await runtime.activate("failed_configuration")
    assert runtime.mode is RuntimeMode.STOPPING
    assert runtime.status.shutdown_error == "provider_cleanup_failed"
    assert handler.shutdown_calls == 1
    assert not await runtime.activate("blocked_failed_configuration")
    await runtime.close()


@pytest.mark.asyncio
async def test_provider_receive_failure_returns_to_ambient() -> None:
    """A provider receive error closes the generation and resumes local capture."""
    handler = FakeHandler(fail_receive=True)
    runtime = HybridRuntime(lambda: handler)
    assert await runtime.activate()
    handler.set_connected(True)

    await runtime.handle_frame(frame(3))
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_cloud_frames_do_not_refresh_inactivity_without_provider_activity() -> None:
    """Continuous microphone frames cannot keep an otherwise idle session alive."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)
    assert await runtime.activate()
    handler.set_connected(True)

    for value in range(5):
        clock.advance(1)
        await runtime.handle_frame(frame(value))

    assert await runtime.check_inactivity()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_inactivity_waits_for_connection_and_resets_after_reconnect() -> None:
    """Setup/disconnected time is excluded and each reconnect starts a new baseline."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)
    assert await runtime.activate()

    clock.advance(100)
    assert not await runtime.check_inactivity()

    handler.set_connected(True)
    clock.advance(4)
    assert not await runtime.check_inactivity()
    handler.set_connected(False)
    clock.advance(100)
    assert not await runtime.check_inactivity()

    handler.set_connected(True)
    clock.advance(4)
    assert not await runtime.check_inactivity()
    clock.advance(1)
    assert await runtime.check_inactivity()
    assert runtime.metrics.gemini_session_duration == pytest.approx(9)
    await runtime.close()


def _music_session(clock: FakeClock) -> tuple[HybridRuntime, "FakeHandler"]:
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=60, clock=clock)
    return runtime, handler


@pytest.mark.asyncio
async def test_music_wind_down_closes_despite_music_heard_as_speech() -> None:
    """With music playing, the session closes 3 s after Reachy's reply even though the model thinks someone speaks."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime._on_handler_activity(handler, generation, "user_speech_started")  # music heard as speech

    runtime.request_music_wind_down()
    clock.advance(2)
    runtime.note_playback_queued(1.0)  # the reply plays from t=2 to t=3
    clock.advance(3)  # t=5: 2 s after the reply
    assert not await runtime.check_inactivity()
    clock.advance(1.5)  # t=6.5: 3.5 s after the reply
    assert await runtime.check_inactivity()
    assert runtime.mode in (RuntimeMode.STOPPING, RuntimeMode.LOCAL_AMBIENT)
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_waits_for_the_reply_to_a_new_user_turn() -> None:
    """A user turn restarts the wait: the countdown begins only after Reachy answers it."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime.note_playback_queued(1.0)

    clock.advance(3)
    runtime._on_handler_transcript(handler, generation, "user", "and what about tomorrow?", True)
    clock.advance(8)  # Reachy still thinking: no close
    assert not await runtime.check_inactivity()
    runtime.note_playback_queued(2.0)
    clock.advance(4)  # 2 s after the reply ended
    assert not await runtime.check_inactivity()
    clock.advance(1.5)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_gives_ten_seconds_after_a_question() -> None:
    """When Reachy's reply ends in a question, the user has 10 s to answer."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime.note_playback_queued(1.0)
    runtime._on_handler_transcript(handler, generation, "assistant", "Which song, the original or the remix?", True)

    clock.advance(8)  # 7 s after the question
    assert not await runtime.check_inactivity()
    clock.advance(3.5)  # 10.5 s after the question
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_closes_after_twenty_seconds_without_a_reply() -> None:
    """If Reachy never answers while music plays, the conversation still closes."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.request_music_wind_down()

    clock.advance(19)
    assert not await runtime.check_inactivity()
    clock.advance(1.5)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_keeps_a_follow_up_open_from_its_partial_transcript() -> None:
    """A follow-up still being spoken (only partial transcripts so far) is not cut off by the countdown."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime.note_playback_queued(1.0)  # Reachy answers the wake request, t=0..1

    clock.advance(4)  # t=4: the user starts a follow-up
    runtime._on_handler_activity(handler, generation, "user_speech_started")
    runtime._on_handler_transcript(handler, generation, "user", "and what about", False)
    clock.advance(3)  # t=7: 6 s after the reply, still talking
    runtime._on_handler_transcript(handler, generation, "user", "tomorrow in Rome", False)
    assert not await runtime.check_inactivity()
    clock.advance(5)  # t=12: Reachy thinking about the follow-up
    assert not await runtime.check_inactivity()
    runtime.note_playback_queued(1.0)  # answer plays t=12..13
    clock.advance(3.5)  # t=15.5: 2.5 s after the answer
    assert not await runtime.check_inactivity()
    clock.advance(1)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_holds_briefly_when_speech_starts_after_the_reply() -> None:
    """Speech starting near the end of the window holds the close until its transcript can arrive."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    clock.advance(5.5)  # t=5.5: speech starts just before the 5 s window ends
    runtime._on_handler_activity(handler, generation, "user_speech_started")
    clock.advance(1)  # t=6.5: past the window, but held
    assert not await runtime.check_inactivity()
    clock.advance(2.1)  # t=8.6: no transcript followed (likely music), so close
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_started_mid_conversation_waits_for_reachys_short_reply() -> None:
    """When Reachy starts music, its "Enjoy!" comes first and the countdown follows it."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.note_playback_queued(1.0)  # an earlier reply, t=0..1

    clock.advance(10)  # t=10: the play tool succeeds
    runtime.request_music_wind_down()
    clock.advance(0.5)
    assert not await runtime.check_inactivity()
    runtime.note_playback_queued(1.0)  # "Enjoy!" plays t=10.5..11.5
    clock.advance(3)  # t=13.5: 2 s after "Enjoy!"
    assert not await runtime.check_inactivity()
    clock.advance(1.5)  # 3.5 s after "Enjoy!"
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_waits_for_the_answer_after_let_me_check() -> None:
    """A "let me check" while Gemini is still busy (a tool running) does not start the countdown."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime._on_handler_interaction_busy(handler, generation, True)
    runtime.note_playback_queued(1.0)  # "let me check", t=0..1

    clock.advance(8)  # t=8: the weather tool is still running
    assert not await runtime.check_inactivity()
    runtime.note_playback_queued(2.0)  # the answer, t=8..10
    clock.advance(2)
    runtime._on_handler_interaction_busy(handler, generation, False)
    clock.advance(2)  # t=12: 2 s after the answer
    assert not await runtime.check_inactivity()
    clock.advance(1.5)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_busy_flag_stuck_on_music_only_holds_up_to_the_cap() -> None:
    """If the busy flag never clears (music heard as speech), the close comes 20 s after the reply."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime._on_handler_interaction_busy(handler, generation, True)
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    clock.advance(20)  # t=20: 19 s after the reply
    assert not await runtime.check_inactivity()
    clock.advance(1.5)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_new_song_over_music_already_playing_waits_for_reachys_short_reply() -> None:
    """A song Reachy starts while music was already playing at the wake still gets its "Enjoy!"."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.request_music_wind_down()  # music playing at the wake
    runtime.note_playback_queued(1.0)  # "Sure, putting it on", t=0..1

    clock.advance(4)  # t=4: the new song starts
    runtime.request_music_wind_down()
    clock.advance(3)  # t=7: past 3 s after the first reply, but waiting for "Enjoy!"
    assert not await runtime.check_inactivity()
    runtime.note_playback_queued(1.0)  # "Enjoy!", t=7..8
    clock.advance(3.5)  # t=10.5: 2.5 s after "Enjoy!"
    assert not await runtime.check_inactivity()
    clock.advance(1)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_pausing_the_music_returns_the_conversation_to_the_normal_timeout() -> None:
    """After "pause the music" the user can keep chatting: the 60 s rule applies again."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.request_music_wind_down()
    clock.advance(2)
    runtime.cancel_music_wind_down()
    runtime.note_playback_queued(1.0)  # "Paused." t=2..3

    clock.advance(30)
    assert not await runtime.check_inactivity()
    clock.advance(31)
    assert await runtime.check_inactivity()
    assert runtime.mode in (RuntimeMode.STOPPING, RuntimeMode.LOCAL_AMBIENT)
    await runtime.close()


@pytest.mark.asyncio
async def test_music_wind_down_closes_when_lyrics_keep_arriving_as_user_text() -> None:
    """Endless partial transcripts (lyrics heard as speech) cannot hold the session past the turn cap."""
    clock = FakeClock()
    runtime, handler = _music_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.request_music_wind_down()
    runtime.note_playback_queued(1.0)

    clock.advance(2)
    closed = False
    for _ in range(40):
        runtime._on_handler_transcript(handler, generation, "user", "la la la", False)
        clock.advance(2)
        if await runtime.check_inactivity():
            closed = True
            break
    assert closed
    assert 60 <= clock() <= 64
    await runtime.close()


@pytest.mark.asyncio
async def test_inactivity_pauses_during_long_user_utterance_then_counts_from_stop() -> None:
    """Semantic speech boundaries prevent timeout during speech and reset its clock."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation

    runtime._on_handler_activity(handler, generation, "user_speech_started")
    clock.advance(100)
    assert not await runtime.check_inactivity()

    runtime._on_handler_activity(handler, generation, "user_speech_stopped")
    clock.advance(4)
    assert not await runtime.check_inactivity()
    runtime._on_handler_activity(handler, generation, "user_transcription_completed")
    clock.advance(4)
    assert not await runtime.check_inactivity()
    clock.advance(1)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_disconnect_mid_utterance_does_not_block_inactivity_after_reconnect() -> None:
    """A speech start without its stop cannot outlive the provider connection."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime._on_handler_activity(handler, runtime.generation, "user_speech_started")

    handler.set_connected(False)
    handler.set_connected(True)
    clock.advance(5)
    assert await runtime.check_inactivity()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_postactivation_queue_survives_handshake_and_flushes_before_new_frames() -> None:
    """Frames after the activation barrier wait for readiness and preserve order."""
    handler = FakeHandler(drop_unready_frames=True)
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 10)
    assert await runtime.activate()

    for value in (11, 12):
        await runtime.handle_frame(
            (16_000, np.full(12_000, value, dtype=np.int16)),
            capture_sequence=value,
        )
    assert handler.receive_frames == []

    handler.set_connected(True)
    await runtime.handle_frame(
        (16_000, np.full(12_000, 13, dtype=np.int16)),
        capture_sequence=13,
    )

    assert [int(audio[0]) for _, audio in handler.receive_frames] == [11, 12, 13]
    await runtime.close()


@pytest.mark.asyncio
async def test_a_full_postactivation_queue_warns_once_and_reports_the_total_when_cleared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A long local command overflows the queue frame after frame: one warning, then a total, not one per frame."""
    runtime = HybridRuntime(lambda: FakeHandler())
    caplog.set_level(logging.INFO)
    frame = (16_000, np.zeros(16_000, dtype=np.int16))
    for _ in range(25):
        runtime._enqueue_postactivation(frame, None)

    assert runtime.postactivation_frames_dropped == 5
    assert caplog.text.count("Postactivation audio queue full") == 1
    runtime._clear_postactivation_queue()
    assert "dropped 5 frames while full" in caplog.text
    for _ in range(21):
        runtime._enqueue_postactivation(frame, None)
    assert caplog.text.count("Postactivation audio queue full") == 2  # filled again after the clear
    await runtime.close()


@pytest.mark.asyncio
async def test_postactivation_queue_drops_oldest_at_bounded_handshake_capacity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """SDK stereo frames use sample-axis duration at the 20-second FIFO boundary."""
    handler = FakeHandler(drop_unready_frames=True)
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 0)
    assert await runtime.activate()
    caplog.set_level(logging.WARNING)

    values = tuple(range(1000, 1021))
    for value in values:
        await runtime.handle_frame(
            (16_000, np.full((16_000, 2), value, dtype=np.float32)),
            capture_sequence=value + 1,
        )

    assert runtime.postactivation_frames_dropped == 1
    assert "Postactivation audio queue full" in caplog.text
    assert all(str(value) not in caplog.text for value in values)
    handler.set_connected(True)
    await wait_until(lambda: len(handler.receive_frames) == 20)
    assert [int(audio[0, 0]) for _, audio in handler.receive_frames] == list(values[1:])
    assert runtime.status().get("postactivation_frames_dropped") == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_deactivation_clears_handshake_queue_before_fresh_generation() -> None:
    """Queued frames from one generation cannot cross a reconnect boundary."""
    first = FakeHandler(drop_unready_frames=True)
    second = FakeHandler(drop_unready_frames=True)
    handlers = [first, second]
    runtime = HybridRuntime(lambda: handlers.pop(0))
    runtime.set_capture_barrier_provider(lambda: 0)

    assert await runtime.activate()
    await runtime.handle_frame(frame(101), capture_sequence=1)
    assert await runtime.deactivate_cloud("reconnect")
    assert first.receive_frames == []

    assert await runtime.activate()
    second.set_connected(True)
    await runtime.handle_frame(frame(202), capture_sequence=2)
    assert [int(audio[0]) for _, audio in second.receive_frames] == [202]
    await runtime.close()


@pytest.mark.asyncio
async def test_provider_cancellation_clears_unflushed_postactivation_audio() -> None:
    """A cancelled provider generation drops its handshake queue before shutdown."""
    handler = FakeHandler(drop_unready_frames=True)
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 0)
    assert await runtime.activate()
    await handler.started.wait()
    await runtime.handle_frame(frame(404), capture_sequence=1)

    provider_task = runtime._provider_task
    assert provider_task is not None
    provider_task.cancel()
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)

    assert runtime.active_handler is None
    assert handler.receive_frames == []
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_inactivity_uses_conversation_activity_and_counts_connected_duration() -> None:
    """Ambient frames do not refresh the cloud timer; connected time is cumulative."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)
    await runtime.handle_frame(frame(0))
    assert await runtime.activate()
    handler.set_connected(True)
    clock.advance(3)
    clock.advance(2)

    assert await runtime.check_inactivity()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime.metrics.gemini_session_duration == pytest.approx(5)
    await runtime.close()


@pytest.mark.asyncio
async def test_never_connected_setup_does_not_report_session_duration() -> None:
    """Provider setup time before a connection is ready is not Gemini session time."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, clock=clock)
    assert await runtime.activate()
    clock.advance(10)
    await runtime.deactivate_cloud("test")

    assert runtime.metrics.gemini_session_duration == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_cancellation_during_activation_closes_without_factory_leak() -> None:
    """Cancelling an activation waiting for acknowledgment returns to ambient."""
    acknowledgement_started = asyncio.Event()
    factory_calls = 0

    async def acknowledge(reason: str) -> None:
        acknowledgement_started.set()
        await asyncio.Event().wait()

    def factory() -> FakeHandler:
        nonlocal factory_calls
        factory_calls += 1
        return FakeHandler()

    runtime = HybridRuntime(factory, acknowledgement_callback=acknowledge)
    activation = asyncio.create_task(runtime.activate())
    await acknowledgement_started.wait()
    activation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await activation

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert factory_calls == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_stale_generation_callbacks_cannot_reset_new_cloud_generation() -> None:
    """Late activity or traffic from an old generation is ignored."""
    handlers = [FakeHandler(), FakeHandler()]
    runtime = HybridRuntime(lambda: handlers.pop(0))
    assert await runtime.activate()
    old_handler = runtime.active_handler
    assert old_handler is not None
    old_generation = runtime.generation
    await runtime.deactivate_cloud("reconnect")
    assert await runtime.activate()
    new_handler = runtime.active_handler
    assert new_handler is not None and new_handler is not old_handler
    runtime._on_handler_activity(old_handler, old_generation, "stale")
    runtime._on_handler_traffic(old_handler, old_generation, "audio", 99)

    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert runtime.active_handler is new_handler
    assert runtime.metrics.cloud_audio_bytes_sent == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_fresh_activation_uses_fresh_handler_and_idempotent_close() -> None:
    """Reconnects create a fresh handler and shutdown remains exactly once."""
    handlers = [FakeHandler(), FakeHandler()]
    first, second = handlers
    runtime = HybridRuntime(lambda: handlers.pop(0))
    assert await runtime.activate()
    await runtime.deactivate_cloud("reconnect")
    assert first.shutdown_calls == 1
    assert await runtime.activate()
    assert runtime.active_handler is second

    await runtime.close()
    await runtime.close()
    assert first.shutdown_calls == 1
    assert second.shutdown_calls == 1


@pytest.mark.asyncio
async def test_shutdown_tracking_does_not_skip_fresh_objects_after_id_reuse() -> None:
    """Every fresh handler is shut down even when prior objects become unreachable."""
    shutdown_count = 0

    def factory() -> FakeHandler:
        handler = FakeHandler()

        async def shutdown() -> None:
            nonlocal shutdown_count
            shutdown_count += 1
            await FakeHandler.shutdown(handler)

        handler.shutdown = shutdown  # type: ignore[method-assign]
        return handler

    runtime = HybridRuntime(factory)
    for _ in range(100):
        assert await runtime.activate()
        await runtime.deactivate_cloud("next")

    assert shutdown_count == 100
    await runtime.close()


@pytest.mark.asyncio
async def test_status_is_metadata_only_and_async_calls_reject_foreign_loop() -> None:
    """UI snapshots omit handler objects and runtime mutations stay owner-loop-bound."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    assert await runtime.activate()

    snapshot = runtime.status
    status_payload = snapshot()
    assert "active_handler" not in status_payload
    assert status_payload["active"] is True
    with pytest.raises(RuntimeError, match="foreign event loop"):
        await asyncio.to_thread(lambda: asyncio.run(runtime.emit()))
    await runtime.close()


@pytest.mark.asyncio
async def test_cancellation_during_close_finishes_cleanup_before_propagating() -> None:
    """Close shields provider teardown so cancellation cannot leak a live handler."""
    handler = FakeHandler(block_shutdown=True)
    runtime = HybridRuntime(lambda: handler)
    assert await runtime.activate()

    closing = asyncio.create_task(runtime.close())
    await handler.shutdown_started.wait()
    closing.cancel()
    handler.release_shutdown.set()

    with pytest.raises(asyncio.CancelledError):
        await closing
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime.active_handler is None
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_busy_and_estimated_playback_gate_inactivity() -> None:
    """Provider busy state and queued playback suppress ordinary inactivity."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=5, clock=clock)

    assert await runtime.activate()
    handler.set_connected(True)
    handler._emit_interaction_busy(True)
    clock.advance(10)
    assert runtime.status.interaction_busy is True
    assert not await runtime.check_inactivity()

    handler._emit_interaction_busy(False)
    runtime.note_playback_queued(4)
    clock.advance(3)
    assert runtime.status.playback_active is True
    assert not await runtime.check_inactivity()
    clock.advance(1)
    assert runtime.status.playback_active is False
    assert await runtime.check_inactivity()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_shutdown_timeout_fences_media_and_denies_reactivation_until_late_cleanup() -> None:
    """A resistant provider keeps the runtime fenced until it confirms closure."""
    processor = FakeLocalProcessor()
    handler = FakeHandler(block_shutdown=True)
    handler.output_queue.put_nowait(frame(99))
    runtime = HybridRuntime(lambda: handler, local_processor=processor)
    runtime._SHUTDOWN_TIMEOUT_S = 0.01

    assert await runtime.activate()
    handler.set_connected(True)
    previous_generation = runtime.generation

    assert not await runtime.deactivate_cloud("timeout_test")
    assert runtime.mode is RuntimeMode.STOPPING
    assert runtime.active_handler is None
    assert runtime.generation == previous_generation + 1
    assert runtime.status.shutdown_error == "provider_cleanup_timeout"
    assert handler.output_queue.empty()
    assert handler.deps.movement_manager.clear_move_queue.called
    assert handler.deps.movement_manager.set_listening.called
    assert handler.deps.movement_manager.set_speaking.called

    await runtime.handle_frame(frame(1))
    assert processor.frames == []
    assert not await runtime.activate("blocked_while_stopping")

    handler.release_shutdown.set()
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)
    assert runtime.status.shutdown_error is None
    assert await runtime.activate("after_confirmed_cleanup")
    await runtime.close()


@pytest.mark.asyncio
async def test_shutdown_error_keeps_runtime_stopping_and_does_not_retry() -> None:
    """A failed provider close is visible as a permanent reactivation fence."""
    handler = FakeHandler(fail_shutdown=True)
    runtime = HybridRuntime(lambda: handler)

    assert await runtime.activate()
    assert not await runtime.deactivate_cloud("shutdown_error_test")
    assert runtime.mode is RuntimeMode.STOPPING
    assert runtime.status.shutdown_error == "provider_cleanup_failed"
    assert not await runtime.activate("retry_after_shutdown_error")
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_resistant_activation_factory_stays_stopping_until_orphan_handler_closes() -> None:
    """A factory that ignores cancellation cannot reopen ambient mode early."""
    release_factory = asyncio.Event()
    handler = FakeHandler()

    async def factory() -> FakeHandler:
        try:
            await release_factory.wait()
        except asyncio.CancelledError:
            await release_factory.wait()
        return handler

    runtime = HybridRuntime(factory)
    runtime._SHUTDOWN_TIMEOUT_S = 0.01
    activation = asyncio.create_task(runtime.activate("factory_race"))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)

    assert not await runtime.deactivate_cloud("factory_race_stop")
    assert runtime.mode is RuntimeMode.STOPPING
    assert not await runtime.activate("blocked_factory_race")

    release_factory.set()
    with pytest.raises(asyncio.CancelledError):
        await activation
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)
    assert handler.shutdown_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_orphan_handler_shutdown_failure_keeps_activation_fence() -> None:
    """An orphan provider that fails shutdown leaves STOPPING visible."""
    release_factory = asyncio.Event()
    handler = FakeHandler(fail_shutdown=True)

    async def factory() -> FakeHandler:
        try:
            await release_factory.wait()
        except asyncio.CancelledError:
            await release_factory.wait()
        return handler

    runtime = HybridRuntime(factory)
    activation = asyncio.create_task(runtime.activate("orphan_failure"))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)

    stop_task = asyncio.create_task(runtime.deactivate_cloud("orphan_failure_stop"))
    await asyncio.sleep(0)
    release_factory.set()
    with pytest.raises(RuntimeError, match="provider shutdown sentinel"):
        await activation
    assert not await stop_task
    assert runtime.mode is RuntimeMode.STOPPING
    assert runtime.status.shutdown_error == "provider_cleanup_failed"
    assert not await runtime.activate("blocked_orphan_failure")
    await runtime.close()


@pytest.mark.asyncio
async def test_local_processor_errors_are_nonfatal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An open runtime keeps processor errors local and logs only error metadata."""
    sentinel = 31415
    processor = FakeLocalProcessor(fail=True)
    runtime = HybridRuntime(lambda: FakeHandler(), local_processor=processor)
    caplog.set_level(logging.WARNING)
    await runtime.handle_frame(frame(sentinel))

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert "RuntimeError" in caplog.text
    assert str(sentinel) not in caplog.text
    await runtime.close()


@pytest.mark.asyncio
async def test_after_close_frames_are_dropped_without_local_observation() -> None:
    """A frame racing after close cannot reach the local processor."""
    processor = FakeLocalProcessor()
    runtime = HybridRuntime(lambda: FakeHandler(), local_processor=processor)

    await runtime.close()
    await runtime.handle_frame(frame(2718))

    assert processor.frames == []


@pytest.mark.asyncio
async def test_local_processing_backpressure_is_bounded_and_private() -> None:
    """A blocked local processor drops only bounded local work, never cloud audio."""

    class BlockingLocalProcessor:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.frames: list[int] = []

        async def observe_frame(self, observed_frame: AudioFrame) -> None:
            self.frames.extend(int(sample) for sample in observed_frame[1])
            self.started.set()
            await self.release.wait()

    processor = BlockingLocalProcessor()
    factory = MagicMock(side_effect=AssertionError("cloud must remain closed"))
    runtime = HybridRuntime(factory, local_processor=processor)
    runtime._LOCAL_PROCESSING_QUEUE_SIZE = 8  # small bound keeps the overflow case short

    try:
        await runtime.handle_frame(frame(0), wait_for_local_processing=False)
        await processor.started.wait()
        for value in range(1, 12):
            await runtime.handle_frame(frame(value), wait_for_local_processing=False)

        status = runtime.status
        assert status.local_processing_frames_dropped >= 1
        assert status.local_processing_frames_dropped <= 3
        assert status.local_command_last_outcome is None
        assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
        factory.assert_not_called()

        processor.release.set()
        await wait_until(lambda: len(processor.frames) == 9)
        assert processor.frames == list(range(9))
    finally:
        processor.release.set()
        await runtime.close()


@pytest.mark.asyncio
async def test_local_processing_backlog_is_merged_into_one_pass() -> None:
    """Frames queued behind a slow pass are observed together, in order, and each caller completes."""

    class SlowLocalProcessor:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.passes: list[list[int]] = []

        async def observe_frame(self, observed_frame: AudioFrame) -> None:
            self.passes.append([int(sample) for sample in observed_frame[1]])
            self.started.set()
            await self.release.wait()

    processor = SlowLocalProcessor()
    runtime = HybridRuntime(
        MagicMock(side_effect=AssertionError("cloud must remain closed")), local_processor=processor
    )
    try:
        await runtime.handle_frame(frame(0), wait_for_local_processing=False)
        await processor.started.wait()
        waiters = [asyncio.create_task(runtime.handle_frame(frame(value))) for value in range(1, 6)]
        await asyncio.sleep(0)
        processor.release.set()
        await asyncio.wait_for(asyncio.gather(*waiters), timeout=1.0)

        assert processor.passes == [[0], [1, 2, 3, 4, 5]]
        assert runtime.status.local_processing_frames_dropped == 0
    finally:
        processor.release.set()
        await runtime.close()


def test_merge_local_items_keeps_lone_frames_and_splits_on_rate_or_epoch() -> None:
    """Only consecutive frames sharing a sample rate and wake epoch are joined, as mono int16."""
    loop = asyncio.new_event_loop()
    try:
        lone = frame(7)
        stereo = (16_000, np.array([[1, 9], [2, 9]], dtype=np.int16))
        items = [
            (lone, loop.create_future(), 1),
            (frame(8, sample_rate=24_000), loop.create_future(), 1),
            (stereo, loop.create_future(), 2),
            (frame(3), loop.create_future(), 2),
        ]
        merged = _merge_local_items(items)
    finally:
        loop.close()

    assert merged[0][0] is lone
    assert [(f[0], f[1].tolist(), epoch, len(done)) for f, epoch, done in merged[1:]] == [
        (24_000, [8], 1, 1),
        (16_000, [*audio_to_mono_int16(stereo[1]).tolist(), 3], 2, 2),
    ]


@pytest.mark.asyncio
async def test_handle_frame_waits_for_successful_async_local_processing() -> None:
    """The default direct runtime call completes after async local observation."""

    class CompletingLocalProcessor:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.completed = asyncio.Event()

        async def observe_frame(self, _frame: AudioFrame) -> None:
            self.started.set()
            await asyncio.sleep(0)
            self.completed.set()

    processor = CompletingLocalProcessor()
    runtime = HybridRuntime(lambda: FakeHandler(), local_processor=processor)

    try:
        await runtime.handle_frame(frame(0))
        assert processor.started.is_set()
        assert processor.completed.is_set()
        assert runtime.status.local_processing_frames_dropped == 0
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_close_cancels_blocked_local_processing_and_queued_waiter() -> None:
    """Runtime close cancels both the active local observation and queued caller."""

    class CancellationLocalProcessor:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled = asyncio.Event()
            self.never = asyncio.Event()

        async def observe_frame(self, _frame: AudioFrame) -> None:
            self.started.set()
            try:
                await self.never.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise

    processor = CancellationLocalProcessor()
    runtime = HybridRuntime(lambda: FakeHandler(), local_processor=processor)

    await runtime.handle_frame(frame(0), wait_for_local_processing=False)
    await processor.started.wait()
    queued = asyncio.create_task(runtime.handle_frame(frame(1)))
    await asyncio.sleep(0)

    await runtime.close()

    with pytest.raises(asyncio.CancelledError):
        await queued
    assert processor.cancelled.is_set()
    assert runtime.status.closed
    assert runtime.status.local_processing_frames_dropped == 0


@pytest.mark.asyncio
async def test_emit_consumes_one_active_handler_queue_without_duplicate_queue() -> None:
    """Runtime delegates output to the selected handler's existing queue."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    assert await runtime.activate()
    output = AdditionalOutputs({"role": "assistant", "content": "hello"})
    await handler.output_queue.put(output)

    assert await runtime.emit() is output
    assert await runtime.emit() is None
    await runtime.close()


@pytest.mark.asyncio
async def test_ambient_emit_waits_without_spinning_and_wakes_on_activation() -> None:
    """Ambient playback waits once, then wakes as soon as a provider is selected."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    emit_task = asyncio.create_task(runtime.emit())

    await asyncio.sleep(0.02)
    assert not emit_task.done()
    assert handler.emit_calls == 0

    assert await runtime.activate("keyboard")
    await asyncio.wait_for(handler.emit_called.wait(), timeout=0.1)
    assert handler.emit_calls == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_ambient_emit_wakes_for_shutdown() -> None:
    """Closing an ambient runtime releases the playback wait promptly."""
    runtime = HybridRuntime(lambda: FakeHandler())
    emit_task = asyncio.create_task(runtime.emit())

    await asyncio.sleep(0.02)
    assert not emit_task.done()
    await runtime.close()

    assert await asyncio.wait_for(emit_task, timeout=0.1) is None


@pytest.mark.asyncio
async def test_runtime_startup_waits_locally_and_does_not_open_provider() -> None:
    """The LocalStream startup seam keeps ambient mode alive until shutdown."""
    factory_calls = 0

    def factory() -> FakeHandler:
        nonlocal factory_calls
        factory_calls += 1
        return FakeHandler()

    runtime = HybridRuntime(factory)
    startup = asyncio.create_task(runtime.start_up())
    await asyncio.sleep(0)
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert factory_calls == 0
    await runtime.close()
    await startup


def test_invalid_transition_is_rejected_and_logs_metadata_only(caplog: pytest.LogCaptureFixture) -> None:
    """The state machine rejects direct ambient-to-cloud transitions."""
    runtime = HybridRuntime(lambda: FakeHandler())
    caplog.set_level(logging.INFO)

    with pytest.raises(ValueError, match="Invalid runtime transition"):
        runtime._transition(RuntimeMode.CLOUD_CONVERSATION, "invalid")
    runtime._transition(RuntimeMode.LOCAL_COMMAND, "keyboard")
    runtime._transition(RuntimeMode.LOCAL_AMBIENT, "cancelled")
    assert "LOCAL_AMBIENT" in caplog.text
    assert "LOCAL_COMMAND" in caplog.text
    assert "CLOUD_CONVERSATION" not in caplog.text


def wave_frames(path) -> bytes:
    """Return a WAV file's PCM bytes."""
    with wave.open(str(path), "rb") as clip:
        return clip.readframes(clip.getnframes())


class AcousticScoreModel:
    """Recognize one synthetic marker without accessing a model or microphone."""

    def __init__(self) -> None:
        """Initialize observed inference counts."""
        self.resets = 0
        self.frames = 0

    def reset(self) -> None:
        """Count each new listening stream."""
        self.resets += 1

    def predict(self, audio):
        """Score the test marker."""
        self.frames += 1
        return {"reachy": float(np.max(audio) == 222)}


@pytest.mark.asyncio
async def test_acoustic_wake_uses_existing_barrier_and_returns_to_listening() -> None:
    """Acoustic activation keeps captured wake audio local and rearms after timeout."""
    model = AcousticScoreModel()
    detector = OpenWakeWordDetector(model)
    handlers = []

    def factory():
        handler = FakeHandler()
        handlers.append(handler)
        return handler

    clock = FakeClock()
    acknowledgements = []
    runtime = HybridRuntime(
        factory,
        acoustic_wake_detector=detector,
        clock=clock,
        inactivity_timeout_s=5,
        acknowledgement_callback=acknowledgements.append,
    )
    runtime.set_capture_barrier_provider(lambda: 2)
    await runtime.handle_frame((16000, np.zeros(1280, dtype=np.int16)), capture_sequence=1)
    assert not handlers
    await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
    await handlers[0].started.wait()
    handlers[0].set_connected(True)
    assert acknowledgements == ["acoustic_wake"]
    await handlers[0].say_called.wait()
    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert not handlers[0].receive_frames
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    await runtime.handle_frame(frame(333), capture_sequence=3)
    assert handlers[0].receive_frames[0][1].tolist() == [333]
    assert model.frames == 2
    clock.advance(5)
    assert await runtime.check_inactivity()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=4)
    assert len(handlers) == 2 and model.resets == 2
    assert runtime.status_snapshot().acoustic_wake_enabled
    assert runtime.status_snapshot().wake_detections == 2
    await runtime.close()
    await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)))
    assert len(handlers) == 2


@pytest.mark.asyncio
async def test_wake_clips_hold_only_audio_heard_while_listening_locally(tmp_path) -> None:
    """The wake is saved from local audio; what is said in the conversation never reaches a clip."""
    clips = WakeClipRecorder(tmp_path, keep_days=14)
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel(), event_observer=clips.save_score_event),
        wake_clips=clips,
    )
    runtime.set_capture_barrier_provider(lambda: 3)
    await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)
    await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()
    await runtime.handle_frame((16000, np.full(1280, 333, dtype=np.int16)), capture_sequence=3)
    clips.save_name_heard(1.0)

    saved = sorted(tmp_path.glob("*/*.wav"))
    assert sorted(path.name.split("-", 1)[1] for path in saved) == ["name_heard.wav", "wake.wav"]
    for path in saved:
        samples = set(np.frombuffer(wave_frames(path), dtype="<i2").tolist())
        assert samples == {111, 222}
    await runtime.close()


@pytest.mark.asyncio
async def test_a_name_heard_only_by_local_stt_is_saved_as_a_clip(tmp_path) -> None:
    """When the transcript wakes Reachy while the wake model stayed quiet, that utterance is kept for retraining."""
    clips = WakeClipRecorder(tmp_path, keep_days=14)
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        wake_clips=clips,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what time is it?", 3, 4, 2))
    await handler.started.wait()

    [clip] = tmp_path.glob("*/*.wav")
    assert clip.name.endswith("-name_heard.wav")
    await runtime.close()


def _runtime_for_a_transcript_check(
    tmp_path: Path, request_model: Callable[[AudioFrame], Awaitable[str]], **kwargs: Any
) -> tuple[HybridRuntime, list[FakeHandler]]:
    """Build a runtime whose room-transcript wakes the accurate model checks; return it and the handlers it opens."""
    handlers: list[FakeHandler] = []

    def factory() -> FakeHandler:
        handlers.append(FakeHandler())
        return handlers[-1]

    runtime = HybridRuntime(
        factory,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
        request_transcriber=request_model,
        **kwargs,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    return runtime, handlers


async def _room_audio(runtime: HybridRuntime) -> None:
    for sequence in range(1, 101):  # 8 s of room audio
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=sequence)


def _name_heard_outcomes(tmp_path: Path) -> list[str]:
    events = [json.loads(line) for line in next(tmp_path.glob("*/events.jsonl")).read_text().splitlines()]
    return [event["outcome"] for event in events if "outcome" in event and "name_heard" in event["id"]]


@pytest.mark.parametrize(("accurate", "verdict"), [("Reachy, what time is it?", True), ("what time is it", False)])
@pytest.mark.asyncio
async def test_a_transcript_wake_has_the_accurate_model_check_its_audio(
    tmp_path: Path, accurate: str, verdict: bool
) -> None:
    """The accurate model listens to the uncut audio and its verdict is recorded.

    The fast model hears the room with its pauses cut out, which made most room-transcript wakes of 2026-11-01 to
    11-08 (2026-11-09 replay).
    """
    heard: list[int] = []

    async def request_model(audio: AudioFrame) -> str:
        heard.append(audio[1].size)
        return accurate

    runtime, handlers = _runtime_for_a_transcript_check(tmp_path, request_model)
    await _room_audio(runtime)

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what time is it?", 3, 4, 2))
    await wait_until(
        lambda: not any(task.get_name() == "hybrid-transcript-check" for task in runtime._local_event_tasks),
        attempts=500,
    )
    await wait_until(lambda: bool(handlers) is verdict, attempts=500)

    # The sentence and a second before it, then the clip (the sentence and 3 s before it) if that missed.
    assert heard[:2] == ([32_000] if verdict else [32_000, 64_000])
    events = [json.loads(line) for line in next(tmp_path.glob("*/events.jsonl")).read_text().splitlines()]
    assert [event["transcript_check"] for event in events if "transcript_check" in event] == [verdict]
    await runtime.close()


@pytest.mark.asyncio
async def test_a_doubted_transcript_wake_is_dropped_before_the_request_goes_anywhere(tmp_path: Path) -> None:
    """No name in the uncut audio: no command runs and no conversation opens.

    On 2026-11-09 to 11-11 the check doubted 89 of 98 room-transcript wakes; 34 of the 35 a person answered were false.
    """

    async def request_model(audio: AudioFrame) -> str:
        return "what time is it"

    runtime, handlers = _runtime_for_a_transcript_check(tmp_path, request_model)
    await _room_audio(runtime)

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what time is it?", 3, 4, 2))
    await wait_until(lambda: not runtime._local_event_tasks, attempts=500)

    assert handlers == []
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert _name_heard_outcomes(tmp_path) == ["woke", "rejected"]
    await runtime.close()


@pytest.mark.asyncio
async def test_a_doubted_transcript_wake_is_dropped_without_waiting_for_the_follow_up(tmp_path: Path) -> None:
    """After "Reachy" alone he waits for the request; a doubted wake is dropped once the verdict is back."""

    async def request_model(audio: AudioFrame) -> str:
        return "ready"

    runtime, handlers = _runtime_for_a_transcript_check(tmp_path, request_model, wake_followup_timeout_s=10.0)
    await _room_audio(runtime)

    runtime.observe_local_transcript(TranscriptSegment("Reachy.", 3, 4, 2))
    await wait_until(lambda: not runtime._local_event_tasks, attempts=500)  # long before the 10 s follow-up

    assert handlers == []
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime._wake_followup_future is None
    assert _name_heard_outcomes(tmp_path) == ["woke", "rejected"]
    await runtime.close()


@pytest.mark.asyncio
async def test_a_transcript_wake_the_check_could_not_hear_stands(tmp_path: Path) -> None:
    """The accurate model failing is no verdict: he wakes as before."""

    async def request_model(audio: AudioFrame) -> str:
        raise httpx.ConnectError("speech server down")

    runtime, handlers = _runtime_for_a_transcript_check(tmp_path, request_model)
    await _room_audio(runtime)

    runtime.observe_local_transcript(TranscriptSegment("Reachy, what time is it?", 3, 4, 2))
    await wait_until(lambda: bool(handlers), attempts=500)
    await handlers[0].started.wait()

    assert _name_heard_outcomes(tmp_path) == ["woke"]
    await runtime.close()


@pytest.mark.asyncio
async def test_bare_acoustic_wake_acknowledges_once_after_provider_readiness() -> None:
    """A bare acoustic activation speaks only after its provider is ready."""
    handler = FakeHandler()
    acknowledgements: list[str] = []
    runtime = HybridRuntime(
        lambda: handler,
        acknowledgement_callback=acknowledgements.append,
    )
    runtime.set_capture_barrier_provider(lambda: 0)

    assert await runtime.activate("acoustic_wake")
    await handler.started.wait()
    assert handler.say_texts == []
    await runtime.handle_frame(frame(0), capture_sequence=1)

    handler.set_connected(True)
    handler.set_connected(True)
    await handler.say_called.wait()
    await wait_until(lambda: len(handler.receive_frames) == 1)

    assert acknowledgements == ["acoustic_wake"]
    assert handler.say_texts == ["Acknowledge the wake word briefly, then listen."]
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    await runtime.close()


def test_activation_context_framing_marks_background_and_keeps_newest_lines() -> None:
    """Ambient text is labelled as background for the addressed request and trimmed from the oldest end."""
    from reachy_mini_conversation_app.hybrid_runtime import (
        ACTIVATION_CUE,
        ACTIVATION_CONTEXT_FOOTER,
        ACTIVATION_CONTEXT_HEADER,
    )

    framed_text = frame_activation_context("I think Real Madrid might play this weekend", 2_000)

    assert framed_text.startswith(ACTIVATION_CONTEXT_HEADER)
    assert "I think Real Madrid might play this weekend" in framed_text
    assert framed_text.endswith(ACTIVATION_CONTEXT_FOOTER)
    assert frame_activation_context("   ", 2_000) == ACTIVATION_CUE

    limit = len(ACTIVATION_CONTEXT_HEADER) + len(ACTIVATION_CONTEXT_FOOTER) + 4 + 10
    trimmed = frame_activation_context("oldest line\nnewest one", limit)
    assert len(trimmed) <= limit
    assert "newest one" in trimmed
    assert "oldest" not in trimmed


def _processor_with_open_wake_segment(wake_segment_text: str) -> AmbientContextProcessor:
    """Return a processor holding earlier context and an open segment that closes with the given text."""
    processor = AmbientContextProcessor(
        vad=SilentVAD(),
        stt=RecordingSTT("unused"),
        config=AmbientContextConfig(strategy=AmbientContextStrategy.CONTINUOUS_TRANSCRIPT),
        clock=lambda: 3.0,
    )
    processor.transcript.add(TranscriptSegment("We were talking about football.", 0.5, 1, 1))
    processor._next_sequence = 3  # segment 2 is open while the wake fires
    processor._speech = object()  # type: ignore[assignment]

    def close_wake_segment() -> None:
        processor._speech = None
        processor.transcript.add(TranscriptSegment(wake_segment_text, 1, 2, 2))

    processor.close_open_segment = close_wake_segment  # type: ignore[method-assign]
    return processor


async def _activate_and_collect(
    runtime: HybridRuntime, handler: "FakeHandler", followup: TranscriptSegment | None = None
) -> None:
    activation = asyncio.create_task(runtime.activate("acoustic_wake"))
    if followup is not None:
        await wait_until(lambda: runtime._wake_followup_future is not None)
        await asyncio.sleep(0.05)
        runtime.observe_local_transcript(followup)
    assert await asyncio.wait_for(activation, timeout=3.0)
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()


@pytest.mark.asyncio
async def test_acoustic_activation_does_not_stall_local_processing() -> None:
    """While an acoustic activation is still setting up, later frames keep reaching the local processor."""
    release_factory = asyncio.Event()

    class CountingProcessor:
        """Count observed frames."""

        def __init__(self) -> None:
            self.frames = 0

        async def observe_frame(self, _frame: AudioFrame) -> None:
            """Record one observed frame."""
            self.frames += 1

    processor = CountingProcessor()

    async def slow_factory() -> FakeHandler:
        await release_factory.wait()
        return FakeHandler()

    runtime = HybridRuntime(
        slow_factory, local_processor=processor, acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel())
    )
    try:
        await runtime.handle_frame((16_000, np.full(1280, 222, dtype=np.int16)), wait_for_local_processing=False)
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        frames_at_wake = processor.frames
        for _ in range(5):
            await runtime.handle_frame((16_000, np.zeros(160, dtype=np.int16)), wait_for_local_processing=False)
        await wait_until(lambda: processor.frames >= frames_at_wake + 1)
        assert runtime.mode is RuntimeMode.LOCAL_COMMAND
    finally:
        release_factory.set()
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_sends_the_utterance_with_the_request_at_once() -> None:
    """The utterance containing the wake and its request is sent as text; earlier talk stays context."""
    processor = _processor_with_open_wake_segment(
        "I think Real Madrid might play this weekend. Reachy, can you check?"
    )
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=15.0,
    )
    try:
        await _activate_and_collect(runtime, handler)
        assert handler.say_texts == ["I think Real Madrid might play this weekend. Reachy, can you check?"]
        context = handler.get_initial_context()
        assert "We were talking about football." in context
        assert "Real Madrid" not in context
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_appends_the_followup_when_nothing_followed_the_wake() -> None:
    """A wake at the end of the utterance waits for the next local segment and sends both."""
    processor = _processor_with_open_wake_segment("I think Real Madrid might play this weekend. Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=2.0,
    )
    try:
        await _activate_and_collect(runtime, handler, TranscriptSegment("can you check?", 2, 3, 3))
        assert handler.say_texts == ["I think Real Madrid might play this weekend. Reachy can you check?"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_treats_a_short_segment_as_the_wake_word_and_waits_for_the_request() -> None:
    """A one- or two-word segment at the wake is not sent alone; the next segment carries the request."""
    processor = _processor_with_open_wake_segment("Re")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=2.0,
    )
    try:
        await _activate_and_collect(runtime, handler, TranscriptSegment("can you check?", 2, 3, 3))
        assert handler.say_texts == ["Re can you check?"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_with_only_a_fragment_and_no_request_falls_back_to_audio() -> None:
    """Without a follow-up, a wake-word fragment is never sent as the request."""
    processor = _processor_with_open_wake_segment("Re")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=0.05,
    )
    try:
        assert await runtime.activate("acoustic_wake")
        await handler.started.wait()
        handler.set_connected(True)
        await handler.say_called.wait()
        assert handler.say_texts == [HybridRuntime._ACOUSTIC_WAKE_ACK_TEXT]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_sends_the_utterance_even_if_stt_misspelled_the_wake() -> None:
    """An unrecognized wake spelling still sends the utterance as the request, without waiting."""
    processor = _processor_with_open_wake_segment("I think Real Madrid might play this weekend. Ritzy, can you check?")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=15.0,
    )
    try:
        await _activate_and_collect(runtime, handler)
        assert handler.say_texts == ["I think Real Madrid might play this weekend. Ritzy, can you check?"]
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I think Real Madrid might play this weekend. Reachy, can you check?", "can you check?"),
        ("talking about Reachy", ""),
        ("we were saying Ricci, can you check?", "can you check?"),
        ("Richy what time is it", "what time is it"),
        ("no wake here", ""),
    ],
)
def test_request_after_wake_returns_the_suffix(text: str, expected: str) -> None:
    """Only text after the last wake word counts as the request."""
    from reachy_mini_conversation_app.hybrid_runtime import request_after_wake

    assert request_after_wake(text) == expected


@pytest.mark.asyncio
async def test_acoustic_wake_without_context_still_marks_the_request_as_addressed() -> None:
    """With no ambient transcript, the provider still learns the following request is addressed to it."""
    from reachy_mini_conversation_app.hybrid_runtime import ACTIVATION_CUE

    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    try:
        assert await runtime.activate("acoustic_wake")
        await handler.started.wait()
        assert handler.get_initial_context() == ACTIVATION_CUE
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_cloud_session_observer_is_told_start_and_end_once() -> None:
    """The observer hears True when a cloud conversation opens and False after it has ended."""
    events: list[bool] = []

    async def observe(active: bool) -> None:
        events.append(active)

    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, cloud_session_observer=observe)
    try:
        assert await runtime.activate("keyboard")
        await handler.started.wait()
        await wait_until(lambda: events == [True])
        assert await runtime.deactivate_cloud("test_end")
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)
        await wait_until(lambda: events == [True, False])
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_cloud_session_summary_logs_ack_and_forwarding(caplog: pytest.LogCaptureFixture) -> None:
    """Ending a cloud session logs whether the wake ack was sent and how many frames were queued."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 0)

    assert await runtime.activate("acoustic_wake")
    await handler.started.wait()
    await runtime.handle_frame(frame(0), capture_sequence=1)
    handler.set_connected(True)
    await handler.say_called.wait()
    await wait_until(lambda: len(handler.receive_frames) == 1)

    with caplog.at_level(logging.INFO, logger="reachy_mini_conversation_app.hybrid_runtime"):
        await runtime.deactivate_cloud("test_end")

    summary = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Cloud session summary")]
    assert len(summary) == 1
    assert "reason=test_end" in summary[0]
    assert "queued_frames=1" in summary[0]
    assert "ack=sent" in summary[0]
    assert "ack_task_running=False" in summary[0]
    await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_activation_with_addressed_text_does_not_add_ack() -> None:
    """An addressed acoustic activation submits its text once without a second ack."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)

    assert await runtime.activate("acoustic_wake", addressed_text="what do you think?")
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()

    assert handler.say_texts == ["what do you think?"]
    await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_ack_skips_when_postactivation_local_vad_hears_speech() -> None:
    """Speech during the local activation seam suppresses the bare acknowledgment."""
    acknowledgement_started = asyncio.Event()
    release_acknowledgement = asyncio.Event()
    handler = FakeHandler()

    async def acknowledge(_reason: str) -> None:
        acknowledgement_started.set()
        await release_acknowledgement.wait()

    runtime = HybridRuntime(
        lambda: handler,
        acknowledgement_callback=acknowledge,
    )
    runtime.set_capture_barrier_provider(lambda: 10)

    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await acknowledgement_started.wait()
        await runtime.handle_frame(frame(2_000), capture_sequence=11)
        release_acknowledgement.set()

        assert await activation
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: bool(handler.receive_frames))

        assert handler.say_texts == []
        assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_canceled_acoustic_activation_cannot_ack_after_standby() -> None:
    """A canceled acoustic activation cannot speak after returning to ambient mode."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)

    assert await runtime.activate("acoustic_wake")
    await handler.started.wait()
    assert await runtime.deactivate_cloud("test_cancel")

    handler.set_connected(True)
    await asyncio.sleep(0)

    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert handler.say_texts == []
    assert runtime.metrics.ambient_audio_bytes_sent_to_cloud == 0
    await runtime.close()


@pytest.mark.asyncio
async def test_deactivation_cancels_blocked_acoustic_ack() -> None:
    """Deactivation cancels an acoustic acknowledgment waiting in the provider."""
    handler = FakeHandler()
    ack_started = asyncio.Event()
    ack_cancelled = asyncio.Event()

    async def blocked_say(_text: str) -> None:
        ack_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ack_cancelled.set()
            raise

    handler.say = blocked_say
    runtime = HybridRuntime(lambda: handler)
    runtime.set_capture_barrier_provider(lambda: 0)

    assert await runtime.activate("acoustic_wake")
    await handler.started.wait()
    handler.set_connected(True)
    await ack_started.wait()
    await asyncio.wait_for(runtime.handle_frame(frame(2_000), capture_sequence=1), timeout=0.1)
    assert handler.receive_frames == []

    assert await runtime.deactivate_cloud("test_cancel")
    assert ack_cancelled.is_set()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_failure_keeps_manual_activation_available(caplog) -> None:
    """Inference failure disables acoustic wake without disabling manual activation."""
    detector = OpenWakeWordDetector(AcousticScoreModel())
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, acoustic_wake_detector=detector)
    with caplog.at_level(logging.WARNING):
        await runtime.handle_frame((0, np.zeros(1280, dtype=np.int16)))
    assert not runtime.status_snapshot().acoustic_wake_enabled
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert "manual activation remains available" in caplog.text
    assert await runtime.activate()
    await runtime.close()


@pytest.mark.asyncio
async def test_dropped_local_frame_does_not_reset_the_acoustic_detector(caplog: pytest.LogCaptureFixture) -> None:
    """A local-queue overflow mid-stream keeps the wake detector's state and logs once per drop burst."""
    gate = asyncio.Event()
    gate.set()

    class GatedLocalProcessor:
        """Let the test stall the local worker so its queue overflows."""

        def __init__(self) -> None:
            self.frames = 0

        async def observe_frame(self, _frame: AudioFrame) -> None:
            """Wait at the gate, then count the frame."""
            await gate.wait()
            self.frames += 1

    processor = GatedLocalProcessor()
    model = AcousticScoreModel()
    runtime = HybridRuntime(
        MagicMock(side_effect=AssertionError("cloud must remain closed")),
        local_processor=processor,
        acoustic_wake_detector=OpenWakeWordDetector(model),
    )
    runtime._LOCAL_PROCESSING_QUEUE_SIZE = 2
    silence = (16000, np.zeros(160, dtype=np.int16))
    try:
        for _ in range(3):
            await runtime.handle_frame(silence, wait_for_local_processing=False)
            await asyncio.sleep(0.02)
        await wait_until(lambda: processor.frames == 3)
        resets_while_listening = model.resets

        gate.clear()
        with caplog.at_level(logging.WARNING, logger="reachy_mini_conversation_app.hybrid_runtime"):
            for _ in range(8):
                await runtime.handle_frame(silence, wait_for_local_processing=False)
        assert runtime.status.local_processing_frames_dropped >= 2
        assert sum("Local processing queue full" in r.getMessage() for r in caplog.records) == 1

        gate.set()
        await asyncio.sleep(0.1)
        frames_after_drain = processor.frames
        for _ in range(3):
            await runtime.handle_frame(silence, wait_for_local_processing=False)
            await asyncio.sleep(0.02)
        await wait_until(lambda: processor.frames == frames_after_drain + 3)

        assert model.resets == resets_while_listening
    finally:
        gate.set()
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_result_after_manual_activation_cannot_start_another_session() -> None:
    """A result from an old ambient epoch cannot duplicate manual activation."""
    entered = threading.Event()
    release = threading.Event()

    class SlowModel(AcousticScoreModel):
        def predict(self, audio):
            entered.set()
            assert release.wait(2)
            return {"reachy": 1.0}

    factory = MagicMock(side_effect=lambda: FakeHandler())
    runtime = HybridRuntime(factory, acoustic_wake_detector=OpenWakeWordDetector(SlowModel()))
    pending = asyncio.create_task(runtime.handle_frame((16000, np.zeros(1280, dtype=np.int16))))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert await runtime.activate()
        assert await runtime.deactivate_cloud()
        release.set()
        await pending
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert factory.call_count == 1
    finally:
        release.set()
        await runtime.close()


@pytest.mark.asyncio
async def test_close_discards_late_acoustic_detection() -> None:
    """Closing never waits indefinitely for inference or acts on its late result."""
    entered = threading.Event()
    release = threading.Event()

    class SlowModel(AcousticScoreModel):
        def predict(self, audio):
            entered.set()
            assert release.wait(2)
            return {"reachy": 1.0}

    factory = MagicMock()
    runtime = HybridRuntime(factory, acoustic_wake_detector=OpenWakeWordDetector(SlowModel()))
    pending = asyncio.create_task(runtime.handle_frame((16000, np.zeros(1280, dtype=np.int16))))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        await asyncio.wait_for(runtime.close(), 1)
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        assert runtime.status_snapshot().closed
        factory.assert_not_called()
    finally:
        release.set()
        await runtime.close()


def _follow_up_session(clock: FakeClock, addressee_check: object = None) -> tuple[HybridRuntime, "FakeHandler"]:
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        inactivity_timeout_s=60,
        follow_up_window_s=15,
        addressee_check=addressee_check,  # type: ignore[arg-type]
        clock=clock,
    )
    return runtime, handler


@pytest.mark.asyncio
async def test_follow_up_window_closes_15_s_after_reachys_reply() -> None:
    """Without a follow-up, the conversation closes 15 s after the reply instead of after 60 s of silence."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    clock.advance(15.5)  # t=15.5
    assert not await runtime.check_inactivity()
    clock.advance(1)  # t=16.5: 15.5 s after the reply
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_side_conversation_closes_the_follow_up_window_at_a_pause() -> None:
    """People talking on without Reachy answering close it after the window, once they pause."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    for _ in range(16):  # t=3..18: people keep talking, one transcript piece a second
        clock.advance(1)
        runtime._on_handler_transcript(handler, generation, "user", "and then she said", False)
    assert not await runtime.check_inactivity()  # mid-sentence
    clock.advance(4)  # a pause to think
    assert not await runtime.check_inactivity()
    clock.advance(1.5)  # they are done
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_a_long_story_with_pauses_is_not_cut_off_until_the_cap() -> None:
    """Until 2026-12-19 anyone he let talk for 30 s lost the conversation mid-sentence."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    for _ in range(38):  # t=4..115: a piece, then a 3 s pause
        clock.advance(3)
        runtime._on_handler_activity(handler, generation, "user_transcription")
        runtime._on_handler_transcript(handler, generation, "user", "and then the boat", True)
        assert not await runtime.check_inactivity()
    for _ in range(3):  # a TV that never stops still ends
        clock.advance(3)
        runtime._on_handler_activity(handler, generation, "user_transcription")
        runtime._on_handler_transcript(handler, generation, "user", "and then the boat", True)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_follow_up_window_waits_for_a_long_sentence_whose_transcript_has_not_arrived() -> None:
    """Someone mid-sentence is never cut off: Gemini hears speech, though no transcript has come yet."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    clock.advance(10)  # t=10
    runtime._on_handler_activity(handler, generation, "user_speech_started")
    clock.advance(8)  # t=18: 17 s after the reply, still talking, nothing transcribed yet
    assert not await runtime.check_inactivity()
    clock.advance(2)  # t=20
    runtime._on_handler_activity(handler, generation, "user_speech_stopped")
    runtime._on_handler_transcript(handler, generation, "user", "and can you also show me the bridge", True)
    clock.advance(5)  # t=25: her turn waits for Reachy's answer like any other
    assert not await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_speech_holds_the_follow_up_close_at_most_twice_the_window() -> None:
    """A speech flag that never clears (a TV, a stuck provider) still closes 30 s after the reply."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)
    clock.advance(5)
    runtime._on_handler_activity(handler, generation, "user_speech_started")

    clock.advance(25)  # t=30: 29 s after the reply
    assert not await runtime.check_inactivity()
    clock.advance(1.5)  # t=31.5
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_an_unanswered_turn_does_not_close_while_someone_is_still_speaking() -> None:
    """After the window, the close waits for a pause in speech, not only a pause in transcripts."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)
    clock.advance(2)  # t=2
    runtime._on_handler_transcript(handler, generation, "user", "so what I was thinking is", False)
    runtime._on_handler_activity(handler, generation, "user_speech_started")

    clock.advance(17)  # t=19: unanswered for 17 s, transcripts quiet, still speaking
    assert not await runtime.check_inactivity()
    runtime._on_handler_activity(handler, generation, "user_speech_stopped")
    clock.advance(2.5)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_follow_up_window_waits_while_reachy_is_working_and_restarts_after_his_answer() -> None:
    """A busy provider (thinking, a tool) holds the close, and each answer starts a new window."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime.note_playback_queued(1.0)
    clock.advance(2)
    runtime._on_handler_transcript(handler, generation, "user", "what's the weather tomorrow?", True)
    runtime._on_handler_interaction_busy(handler, generation, True)

    clock.advance(16)  # t=18: still searching
    assert not await runtime.check_inactivity()
    runtime._on_handler_interaction_busy(handler, generation, False)
    runtime.note_playback_queued(2.0)  # the answer, t=18..20
    clock.advance(14)  # t=32: 12 s after the answer
    assert not await runtime.check_inactivity()
    clock.advance(4)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_a_running_tool_holds_the_follow_up_window_without_a_busy_status() -> None:
    """Gemini 4 Live sends no busy status: a tool still running (an 8 s face check) must not be cut off."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()  # t=0: the wake request is the first turn
    handler.set_connected(True)

    clock.advance(7.5)  # t=7.5: Gemini calls claude_code, which looks for Eduardo for up to 8 s
    handler.tools_running = True
    clock.advance(8)  # t=15.5: unanswered past the window, but the tool has not reported back
    assert not await runtime.check_inactivity()
    handler.tools_running = False
    runtime.note_playback_queued(2.0)  # "Claude is on it", t=15.5..17.5
    clock.advance(14)  # t=29.5: 12 s after the answer
    assert not await runtime.check_inactivity()
    clock.advance(4)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_a_requested_close_waits_for_the_goodbye_to_play() -> None:
    """end_conversation and go_to_sleep close only after Reachy's reply has finished playing."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)

    assert runtime.request_close("go_to_sleep")
    assert not await runtime.check_inactivity()  # within the grace period
    runtime.note_playback_queued(2.0)  # "Good night!" t=0..2
    clock.advance(1.5)
    assert not await runtime.check_inactivity()
    clock.advance(1)  # t=2.5: played
    assert await runtime.check_inactivity()
    assert not runtime.request_close("go_to_sleep")  # nothing left to close
    await runtime.close()


@pytest.mark.asyncio
async def test_after_his_goodbye_gemini_hears_silence() -> None:
    """Once Reachy ends the conversation, the room saying "bye!" back cannot start another goodbye."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    await runtime.handle_frame(frame(7))
    await wait_until(lambda: len(handler.receive_frames) == 1)

    assert runtime.request_close("assistant_ended")
    await runtime.handle_frame(frame(9))
    await wait_until(lambda: len(handler.receive_frames) == 2)

    assert handler.receive_frames[0][1].tolist() == [7]
    assert handler.receive_frames[1][1].tolist() == [0]
    await runtime.close()


@pytest.mark.asyncio
async def test_addressee_check_closes_early_when_people_talk_among_themselves() -> None:
    """Unanswered speech judged not for Reachy closes the conversation before the window ends."""
    clock = FakeClock()
    calls: list[tuple[str, str]] = []

    async def judge(reachy_said: str, people_said: str) -> bool | None:
        calls.append((reachy_said, people_said))
        return False

    runtime, handler = _follow_up_session(clock, judge)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime._on_handler_transcript(handler, generation, "assistant", "It will be sunny tomorrow.", False)
    runtime.note_playback_queued(1.0)
    clock.advance(2)
    runtime._on_handler_transcript(handler, generation, "user", "ok so what should we", False)
    runtime._on_handler_transcript(handler, generation, "user", "have for dinner tonight", False)
    clock.advance(2)  # a pause

    assert not await runtime.check_inactivity()  # starts the check
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert calls == [("It will be sunny tomorrow.", "ok so what should we have for dinner tonight")]
    assert not await runtime.check_inactivity()  # they may only be thinking
    clock.advance(3)
    assert await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("while_judging", [True, False])
async def test_a_not_for_him_verdict_is_dropped_when_they_keep_talking(while_judging: bool) -> None:
    """On 2026-12-19 a pause mid-argument closed the conversation although the speaker had already gone on."""
    clock = FakeClock()
    release = asyncio.Event()
    calls: list[tuple[str, str]] = []

    async def judge(reachy_said: str, people_said: str) -> bool | None:
        calls.append((reachy_said, people_said))
        if len(calls) > 1:
            return True
        await release.wait()
        return False

    runtime, handler = _follow_up_session(clock, judge)
    handler.transcript_pieces_spaced = True  # type: ignore[attr-defined]
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation

    def says(role: str, *pieces: str) -> None:
        for piece in pieces:
            runtime._on_handler_transcript(handler, generation, role, piece, True)

    says("assistant", " School", " is", " compul", "sory.")
    runtime.note_playback_queued(1.0)
    clock.advance(2)
    says("user", " I", " disagree")
    says("assistant", " Aha", ".")  # a backchannel in the middle of the argument
    runtime.note_playback_queued(0.5)
    clock.advance(1)
    says("user", " because", " I", " can", " teach", " them", " my", "self")
    clock.advance(2)
    assert not await runtime.check_inactivity()  # the check starts
    await asyncio.sleep(0)
    # What he was saying before the "aha" still tells the judge what this is about.
    assert calls == [("School is compulsory. Aha.", "because I can teach them myself")]
    if not while_judging:
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    says("user", " at", " home")
    release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    clock.advance(6)
    assert not await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.asyncio
async def test_addressee_verdicts_that_keep_him_or_come_too_late_do_not_close() -> None:
    """A "for Reachy" verdict leaves the window alone, and a stale "not for him" is dropped once he answers."""
    clock = FakeClock()
    verdicts = [True, False]
    release = asyncio.Event()

    async def judge(_reachy_said: str, _people_said: str) -> bool | None:
        verdict = verdicts.pop(0)
        if verdict is False:
            await release.wait()
        return verdict

    runtime, handler = _follow_up_session(clock, judge)
    assert await runtime.activate()
    handler.set_connected(True)
    generation = runtime.generation
    runtime._on_handler_transcript(handler, generation, "assistant", "Want another song?", False)
    runtime.note_playback_queued(1.0)
    clock.advance(2)
    runtime._on_handler_transcript(handler, generation, "user", "yes please play something", False)
    clock.advance(2)
    assert not await runtime.check_inactivity()  # judged: for Reachy
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not await runtime.check_inactivity()

    runtime._on_handler_transcript(handler, generation, "user", "maybe some jazz or blues", False)
    clock.advance(2)
    assert not await runtime.check_inactivity()  # second check starts and waits
    runtime._on_handler_transcript(handler, generation, "assistant", "Jazz it is!", False)
    runtime.note_playback_queued(1.0)  # he answered meanwhile
    release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not await runtime.check_inactivity()
    await runtime.close()


@pytest.mark.parametrize(
    ("text", "leads"),
    [
        ("Reachy, wake up", True),
        ("hey Reachy what's up", True),
        ("ok vale. Reachy, despierta", True),
        ("¿Reachy, estás?", True),
        ("I told Reachy that he was asleep", False),
        ("this weekend, Reachy, can you check?", False),
        ("", False),
    ],
)
def test_name_leads_only_when_the_name_opens_a_sentence(text: str, leads: bool) -> None:
    """While asleep, a name that opens the utterance or a sentence wakes him; one mid-sentence does not."""
    from reachy_mini_conversation_app.hybrid_runtime import _name_leads

    assert _name_leads(text) is leads


@pytest.mark.asyncio
async def test_asleep_an_acoustic_wake_mid_sentence_stays_asleep_without_moving() -> None:
    """After "go to sleep", an acoustic hit on talk about Reachy neither acknowledges nor opens the cloud."""
    processor = _processor_with_open_wake_segment("I told Reachy that")
    handler = FakeHandler()
    acknowledged: list[str] = []
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        wake_followup_timeout_s=0.1,
    )
    runtime._asleep = True
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert acknowledged == [] and not handler.started.is_set()
        assert runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_started_asleep_an_acoustic_wake_without_the_name_stays_asleep() -> None:
    """Restarted in the sleep pose: an acoustic hit on ordinary talk does not open a conversation."""
    processor = _processor_with_open_wake_segment("people are over there")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_followup_timeout_s=0.1,
        start_asleep=True,
    )
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert not handler.started.is_set()
        assert runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_asleep_the_name_first_wakes_him_and_he_stays_awake() -> None:
    """A wake that starts with his name acknowledges (raising the head) and ends sleep mode."""
    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    acknowledged: list[str] = []
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        wake_followup_timeout_s=2.0,
    )
    runtime._asleep = True
    try:
        await _activate_and_collect(runtime, handler, TranscriptSegment("are you awake?", 2, 3, 3))
        assert acknowledged == ["acoustic_wake"]
        assert not runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_go_to_sleep_close_puts_the_runtime_to_sleep() -> None:
    """Only the go_to_sleep close turns on the stricter wake; ending a chat does not."""
    clock = FakeClock()
    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.request_close("assistant_ended")
    assert not runtime._asleep
    await runtime.close()

    runtime, handler = _follow_up_session(clock)
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.request_close("go_to_sleep")
    assert runtime._asleep
    await runtime.close()


@pytest.mark.asyncio
async def test_asleep_a_transcript_mention_mid_sentence_does_not_wake_him() -> None:
    """Talking about Reachy while he sleeps leaves him asleep; starting with his name wakes him."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector("Reachy", cooldown_seconds=0),
        wake_followup_timeout_s=0.1,
    )
    runtime._asleep = True
    try:
        runtime.observe_local_transcript(TranscriptSegment("look, I think Reachy is sleeping", 1, 2, 1))
        await asyncio.sleep(0.05)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT

        runtime.observe_local_transcript(TranscriptSegment("Reachy, wake up", 3, 4, 2))
        await wait_until(lambda: runtime.mode is not RuntimeMode.LOCAL_AMBIENT)
        assert not runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_with_the_tv_on_a_name_in_the_room_transcript_does_not_wake_him() -> None:
    """While the TV is on only the wake model wakes him; once it is off the transcript does again."""
    handler = FakeHandler()
    detector = OpenWakeWordDetector(AcousticScoreModel())
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector("Reachy", cooldown_seconds=0),
        acoustic_wake_detector=detector,
        wake_followup_timeout_s=0.1,
    )
    tv_on = True
    runtime.set_strict_wake(lambda: tv_on)
    try:
        assert detector._extra_heads_muted is not None and detector._extra_heads_muted()
        runtime.observe_local_transcript(TranscriptSegment("Reachy, wake up", 1, 2, 1))
        await asyncio.sleep(0.05)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT

        tv_on = False
        runtime.observe_local_transcript(TranscriptSegment("Reachy, wake up", 3, 4, 2))
        await wait_until(lambda: runtime.mode is not RuntimeMode.LOCAL_AMBIENT)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_with_music_on_a_name_in_the_room_transcript_does_not_wake_him() -> None:
    """While music plays the transcript's name is ignored, but the wake model's heads stay as they are."""
    handler = FakeHandler()
    detector = OpenWakeWordDetector(AcousticScoreModel())
    runtime = HybridRuntime(
        lambda: handler,
        wake_detector=TranscriptWakeWordDetector("Reachy", cooldown_seconds=0),
        acoustic_wake_detector=detector,
        wake_followup_timeout_s=0.1,
    )
    music_on = True
    runtime.set_music_playing(lambda: music_on)
    try:
        assert detector._extra_heads_muted is None
        runtime.observe_local_transcript(TranscriptSegment("Reachy, wake up", 1, 2, 1))
        await asyncio.sleep(0.05)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT

        music_on = False
        runtime.observe_local_transcript(TranscriptSegment("Reachy, wake up", 3, 4, 2))
        await wait_until(lambda: runtime.mode is not RuntimeMode.LOCAL_AMBIENT)
    finally:
        await runtime.close()


class _QuickReply:
    def __init__(
        self,
        text: str | None,
        *,
        sleep: bool = False,
        after: Callable[[], Any] | None = None,
        whole_request: bool = False,
        beats: tuple[str, ...] = (),
        beat_s: float = 1.0,
        beat_pause_s: float | None = None,
        on_beat: Callable[[int], None] | None = None,
        before: Callable[[], None] | None = None,
    ) -> None:
        self.text = text
        self.language = "en"
        self.kind = "lights"
        self.sleep = sleep
        self.after = after
        self.whole_request = whole_request
        self.beats = beats
        self.beat_s = beat_s
        self.beat_pause_s = beat_pause_s
        self.on_beat = on_beat
        self.before = before


def _quick_runtime(
    reply: _QuickReply | None, handler: FakeHandler, spoken: list[str], seen: list[str]
) -> HybridRuntime:
    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return reply

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        yield 24_000, np.zeros(24, dtype=np.int16)

    return HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)


@pytest.mark.asyncio
async def test_a_plain_stop_goes_to_the_quick_command_that_pauses_music() -> None:
    """With quick commands, "stop" is theirs (it pauses music); the local stop only stops moving."""
    handler = FakeHandler()
    spoken: list[str] = []
    seen: list[str] = []
    movement = MagicMock()

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(
        lambda: handler,
        quick_commands=quick,
        reply_speaker=speak,
        intent_router=LocalIntentRouter(),
        action_executor=LocalActionExecutor(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement)),
    )

    assert await runtime.activate("wake_word", addressed_text="stop")  # the name heard in a sentence

    assert seen == ["stop"]
    movement.clear_move_queue.assert_not_called()
    assert not handler.started.is_set()
    await runtime.close()


@pytest.mark.asyncio
async def test_quick_command_answers_locally_without_opening_the_cloud() -> None:
    """A recognized command runs, its reply is queued for playback, and Gemini never starts."""
    handler = FakeHandler()
    spoken: list[str] = []
    seen: list[str] = []
    runtime = _quick_runtime(_QuickReply("Okay."), handler, spoken, seen)

    assert await runtime.activate("acoustic_wake", addressed_text="Reachy, turn off the lights")

    assert seen == ["turn off the lights"]  # the request after the wake word
    assert spoken == ["Okay."]
    assert not handler.started.is_set()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    assert runtime.status.local_commands_executed == 1
    outputs = [await runtime.emit() for _ in range(3)]
    assert isinstance(outputs[0], AdditionalOutputs) and outputs[0].args[0]["role"] == "user"
    assert isinstance(outputs[1], AdditionalOutputs) and outputs[1].args[0]["content"] == "Okay."
    assert isinstance(outputs[2], tuple) and outputs[2][0] == 24_000
    await runtime.close()


@pytest.mark.asyncio
async def test_unrecognized_request_still_opens_the_conversation() -> None:
    """When quick commands decline, the request goes to Gemini as before."""
    handler = FakeHandler()
    runtime = _quick_runtime(None, handler, [], [])

    assert await runtime.activate("acoustic_wake", addressed_text="tell me a story")
    await handler.started.wait()
    handler.set_connected(True)
    await handler.say_called.wait()
    assert handler.say_texts == ["tell me a story"]
    await runtime.close()


@pytest.mark.asyncio
async def test_quick_reply_follow_up_runs_after_speech_and_sleep_is_remembered() -> None:
    """The follow-up (start music, lower the head) runs after the reply; "go to sleep" leaves Reachy asleep."""
    handler = FakeHandler()
    spoken: list[str] = []
    events: list[str] = []

    async def after() -> str | None:
        events.append(f"after:{len(spoken)}")
        return "Sorry, that didn't work."

    runtime = _quick_runtime(_QuickReply("Good night!", sleep=True, after=after), handler, spoken, [])
    assert await runtime.activate("acoustic_wake", addressed_text="go to sleep")

    assert events == ["after:1"]
    assert spoken == ["Good night!", "Sorry, that didn't work."]
    assert runtime._asleep is True
    assert not handler.started.is_set()
    await runtime.close()


@pytest.mark.asyncio
async def test_a_countdown_speaks_each_beat_on_schedule_before_the_follow_up() -> None:
    """Three beats one beat_s apart, then the photo step; the conversation never opens."""
    handler = FakeHandler()
    spoken: list[tuple[str, float]] = []
    events: list[str] = []

    async def after() -> str | None:
        events.append(f"after:{len(spoken)}")
        return "Sent!"

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append((text, time.monotonic()))
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply(None, after=after, beats=("Three!", "Two!", "One!"), beat_s=0.6)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    started_at = time.monotonic()
    assert await runtime.activate("acoustic_wake", addressed_text="Reachy, take a picture")

    assert [text for text, _ in spoken] == ["Three!", "Two!", "One!", "Sent!"]
    assert events == ["after:3"]
    beat_times = [at - started_at for _, at in spoken[:3]]
    assert beat_times[1] - beat_times[0] == pytest.approx(0.6, abs=0.15)
    assert beat_times[2] - beat_times[1] == pytest.approx(0.6, abs=0.15)
    assert spoken[3][1] - spoken[2][1] >= 0.55  # the last beat is waited out before the photo
    assert not handler.started.is_set()
    await runtime.close()


@pytest.mark.asyncio
async def test_beats_with_a_pause_wait_after_each_is_heard_and_report_it() -> None:
    """With beat_pause_s, a slow beat delays the next by its own length; on_beat hears each index once it played."""
    handler = FakeHandler()
    spoken: list[tuple[str, float]] = []
    heard: list[tuple[int, float]] = []

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append((text, time.monotonic()))
        if text == "Press.":
            await asyncio.sleep(0.4)  # a long cue, still being synthesized
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply(
            None,
            beats=("Rest.", "Press.", "Stop."),
            beat_s=0.05,
            beat_pause_s=0.2,
            on_beat=lambda index: heard.append((index, time.monotonic())),
        )

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    assert await runtime.activate("acoustic_wake", addressed_text="Reachy, head test")

    assert [text for text, _ in spoken] == ["Rest.", "Press.", "Stop."]
    assert [index for index, _ in heard] == [0, 1, 2]
    assert spoken[1][1] - heard[0][1] == pytest.approx(0.2, abs=0.1)
    assert spoken[2][1] - heard[1][1] == pytest.approx(0.2, abs=0.1)  # counted from when "Press." was heard
    assert heard[1][1] - spoken[1][1] >= 0.35
    await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("cut_off", "prepared"), [(False, ["before", "say:Okay."]), (True, [])])
async def test_a_reply_is_prepared_before_it_is_spoken_but_only_once_taken(cut_off: bool, prepared: list[str]) -> None:
    """``before`` runs ahead of the reply's speech, and never for a cut-off request handed to the conversation."""
    events: list[str] = []
    handler = FakeHandler()

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply("Okay.", whole_request=True, before=lambda: events.append("before"))

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        events.append(f"say:{text}")
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    with runtime._lifecycle_lock:
        runtime._mode = RuntimeMode.LOCAL_COMMAND
        generation = runtime._generation
    runtime._owner_loop = asyncio.get_running_loop()
    try:
        await runtime._try_quick_command("take a picture", generation, cut_off=cut_off)
        assert events == prepared
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_superseded_countdown_stops_and_skips_the_follow_up() -> None:
    """When the activation is replaced mid-countdown, the remaining beats and the photo step do not run."""
    handler = FakeHandler()
    spoken: list[str] = []
    events: list[str] = []
    runtime: HybridRuntime

    async def after() -> str | None:
        events.append("after")
        return None

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        if text == "Two!":
            with runtime._lifecycle_lock:
                runtime._generation += 1
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply(None, after=after, beats=("Three!", "Two!", "One!"), beat_s=0.05)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    assert await runtime.activate("acoustic_wake", addressed_text="Reachy, take a picture")

    assert spoken == ["Three!", "Two!"]
    assert events == []
    await runtime.close()


@pytest.mark.asyncio
async def test_a_failing_quick_command_falls_back_to_the_conversation() -> None:
    """An exception in the quick path never loses the request."""
    handler = FakeHandler()

    async def quick(_text: str) -> None:
        raise RuntimeError("bug")

    runtime = HybridRuntime(lambda: handler, quick_commands=quick)
    assert await runtime.activate("acoustic_wake", addressed_text="turn off the lights")
    await handler.started.wait()
    await runtime.close()


@pytest.mark.asyncio
async def test_a_slow_quick_command_is_not_repeated_by_the_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command that times out may have half run, so the cloud does not get it again."""
    handler = FakeHandler()

    async def quick(_text: str) -> None:
        await asyncio.sleep(10)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick)
    monkeypatch.setattr(runtime, "_QUICK_COMMAND_TIMEOUT_S", 0.01)
    assert await runtime.activate("acoustic_wake", addressed_text="next song")
    assert not handler.started.is_set()
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_a_stalled_reply_stream_does_not_block_the_wake_word(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speech that stops arriving is abandoned and Reachy listens again."""
    handler = FakeHandler()

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply("Okay.")

    async def stalled(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)
        await asyncio.sleep(10)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=stalled)
    monkeypatch.setattr(runtime, "_QUICK_REPLY_BASE_S", 0.05)
    monkeypatch.setattr(runtime, "_QUICK_REPLY_PER_CHAR_S", 0.0)
    assert await asyncio.wait_for(runtime.activate("acoustic_wake", addressed_text="lights off"), 2)
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_quick_commands_only_get_words_after_the_name() -> None:
    """Overheard speech never runs a quick command: only what follows "Reachy" does."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply("Okay.")

    async def speak(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)

    for sentence, expected in (
        ("we were talking. Reachy, turn off the lights", ["turn off the lights"]),
        ("we should turn off the lights", []),  # acoustic wake, but no name in the transcript
    ):
        seen.clear()
        processor = _processor_with_open_wake_segment(sentence)
        handler = FakeHandler()
        runtime = HybridRuntime(
            lambda: handler,
            context_processor=processor,
            local_processing_close_callback=processor.close,
            quick_commands=quick,
            reply_speaker=speak,
            wake_followup_timeout_s=0.05,
        )
        try:
            await runtime.activate("acoustic_wake")
            await wait_until(lambda: runtime.mode is not RuntimeMode.LOCAL_COMMAND, attempts=2000)
            assert seen == expected
            assert handler.started.is_set() == (not expected)
        finally:
            await runtime.close()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reach, lights on.", "lights on."),
        ("Rich turn off the lights", "turn off the lights"),
        ("We should turn off the lights", ""),
        ("Mom said turn off the TV", ""),
        ("Turn off the lights", ""),
    ],
)
def test_request_after_misheard_wake_needs_a_name_like_first_word(text: str, expected: str) -> None:
    """Only a first word that sounds like "Reachy" counts as the name."""
    from reachy_mini_conversation_app.hybrid_runtime import request_after_misheard_wake

    assert request_after_misheard_wake(text) == expected


@pytest.mark.asyncio
async def test_a_misheard_name_cut_mid_request_waits_for_the_rest() -> None:
    """Whisper turned "Reachy, can..." into "which you can't"; the person kept talking, so the rest is the request."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply("It's 2:08 PM.")

    async def speak(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)

    processor = _processor_with_open_wake_segment("which you can't")
    close_wake = processor.close_open_segment

    def close_and_keep_talking() -> None:
        close_wake()
        # The person keeps talking: the next segment opens right after the wake.
        asyncio.get_running_loop().call_soon(setattr, processor, "_speech", object())
        asyncio.get_running_loop().call_soon(setattr, processor, "_next_sequence", 4)

    processor.close_open_segment = close_and_keep_talking  # type: ignore[method-assign]
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        reply_speaker=speak,
        wake_followup_timeout_s=2.0,
    )
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime._wake_followup_future is not None, attempts=2000)
        await asyncio.sleep(0.05)
        runtime.observe_local_transcript(TranscriptSegment("tell me the time", 2, 3, 3))
        assert await asyncio.wait_for(activation, timeout=3.0)
        assert seen == ["tell me the time"]
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_acoustic_wake_transcribes_the_whole_request_as_one_clip() -> None:
    """Everything said after the name, until a pause, is one accurately transcribed clip; music is lowered meanwhile."""
    seen: list[str] = []
    clips: list[float] = []
    listening: list[bool] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def transcribe_request(frame: AudioFrame) -> str:
        clips.append(frame[1].size / frame[0])
        return "what time is it"

    async def on_listening(active: bool) -> None:
        listening.append(active)

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        listening_observer=on_listening,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._REQUEST_CLIP_EARLY_TRIES = 0  # the whole clip is transcribed once
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 10 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await asyncio.sleep(0)
        assert seen == ["what time is it"]
        assert clips == [pytest.approx(2.0)]
        assert not handler.started.is_set()
        assert listening == [True, False]
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("whole_request", "to_gemini"), [(True, True), (False, False)])
async def test_a_request_cut_off_mid_sentence_goes_to_gemini_when_its_command_needs_every_word(
    whole_request: bool, to_gemini: bool
) -> None:
    """A clip still full of speech at its cap is a cut-off request: Maribel's needs it all, the lights do not."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None, whole_request=whole_request)

    async def transcribe_request(_frame: AudioFrame) -> str:
        return "ask Maribel what is on my calendar for the"

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        wake_followup_timeout_s=0.2,
    )
    runtime._REQUEST_CLIP_MAX_S = 0.5
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        sequence = 2
        while not activation.done() and not handler.started.is_set():
            await runtime.handle_frame((16_000, speech), capture_sequence=sequence)
            sequence += 1
            await asyncio.sleep(0.02)
        if to_gemini:
            await asyncio.wait_for(handler.started.wait(), timeout=5.0)
        else:
            assert await asyncio.wait_for(activation, timeout=5.0)
            assert not handler.started.is_set()
        assert seen == ["ask Maribel what is on my calendar for the"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_request_clip_ends_early_and_trims_when_speaker_direction_shifts() -> None:
    """Another speaker at a different room angle ends the wake clip early instead of waiting for silence."""
    import math

    recorded_samples: list[int] = []
    handled: list[str] = []
    yaw = {"value": 0.0}

    async def quick(text: str) -> _QuickReply | None:
        handled.append(text)
        return _QuickReply(None)

    async def transcribe_request(frame: AudioFrame) -> str:
        recorded_samples.append(frame[1].size)
        return "Enciende las luces."

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        speaker_direction=lambda _window_s: yaw["value"],
        wake_followup_timeout_s=0.2,
    )
    runtime._REQUEST_CLIP_MAX_S = 6.0
    runtime._REQUEST_CLIP_SHIFT_MIN_SPEECH_S = 0.15
    runtime._REQUEST_CLIP_SHIFT_HOLD_S = 0.12
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        sequence = 2
        started = asyncio.get_running_loop().time()
        while not activation.done():
            if asyncio.get_running_loop().time() - started >= 0.2:
                yaw["value"] = math.radians(60.0)
            await runtime.handle_frame((16_000, speech), capture_sequence=sequence)
            sequence += 1
            await asyncio.sleep(0.02)
        assert await asyncio.wait_for(activation, timeout=2.0)
        assert not handler.started.is_set()
        assert handled == ["Enciende las luces."]
        assert runtime._request_clip_cut_off is False
        # Trimmed before the shifted frames accumulated: well under the 6 s cap.
        assert recorded_samples and recorded_samples[0] < 16_000 * 1.5
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_request_for_the_conversation_reaches_gemini_as_audio_with_the_text_as_a_hint() -> None:
    """Gemini hears the request itself; a misheard local text ("Start" for "stop") is only a hint."""

    async def quick(_text: str) -> _QuickReply | None:
        return None  # not a quick command: it goes to the conversation

    async def transcribe_request(_frame: AudioFrame) -> str:
        return "Start the music."

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 3)  # frames 2-3 were captured before activation
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 10 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: len(handler.receive_frames) == 20)

        assert handler.say_texts == []
        assert 'heard the request as: "Start the music."' in handler.get_initial_context()
        assert sum(int(frame[1][0] != 0) for frame in handler.receive_frames) == 10  # all of the request
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_audio_request_falls_back_to_local_text_when_provider_hears_no_speech() -> None:
    """When post-wake audio has no speech (command straddled wake), fall back to post-name text without leaking lead-in audio."""

    async def quick(_text: str) -> _QuickReply | None:
        return None  # goes to the conversation

    async def transcribe_request(_frame: AudioFrame) -> str:
        return "Richie, lights."

    async def check_name(_frame: AudioFrame) -> str:
        return "Richie"

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        name_check_transcriber=check_name,
        wake_followup_timeout_s=0.2,
    )
    runtime._AUDIO_REQUEST_TEXT_FALLBACK_S = 0.05
    lead_in = np.full(4_800, 4_200, dtype=np.int16)
    runtime._wake_name_audio = (16_000, lead_in)
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        blip = np.full(1_600, 2_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([blip] * 2 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: len(handler.receive_frames) == 12)
        await asyncio.sleep(0.1)
        assert handler.say_texts == ["lights."]

        # Privacy boundary preserved: pre-wake lead-in audio (4200) is never sent to Gemini.
        sent = np.concatenate([frame[1].ravel() for frame in handler.receive_frames])
        assert 4_200 not in set(sent.tolist())
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_audio_request_text_fallback_cancels_when_provider_hears_speech() -> None:
    """When Gemini hears the post-wake audio and reports activity, the local text fallback is cancelled."""

    async def quick(_text: str) -> _QuickReply | None:
        return None

    async def transcribe_request(_frame: AudioFrame) -> str:
        return "Start the music."

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        wake_followup_timeout_s=0.2,
    )
    runtime._AUDIO_REQUEST_TEXT_FALLBACK_S = 0.08
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 4 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: len(handler.receive_frames) == 14)
        # Provider heard the audio and started a turn before the fallback window elapsed.
        handler._mark_activity("input_audio_buffer_speech_started")
        await asyncio.sleep(0.15)
        assert handler.say_texts == []
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_request_clip_keeps_audio_captured_before_activation_caught_up() -> None:
    """On a busy Mac the wake is detected late; audio up to the barrier still belongs to the request ("Prende ...")."""
    clips: list[float] = []

    async def quick(_text: str) -> _QuickReply | None:
        return _QuickReply(None)

    async def transcribe_request(frame: AudioFrame) -> str:
        clips.append(frame[1].size / frame[0])
        return "prende la luz"

    processor = _processor_with_open_wake_segment("Reachy")
    runtime = HybridRuntime(
        FakeHandler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 5)  # frames 2-5 were captured before activation
    runtime._REQUEST_CLIP_EARLY_TRIES = 0  # the whole clip is transcribed once
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 10 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert clips == [pytest.approx(2.0)]  # all ten speech frames, not only the six after the barrier
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_clip_that_lost_the_verb_falls_back_to_the_fast_transcript() -> None:
    """The clip heard only "la luz"; the fast transcript had "Reachy, prende la luz", which runs locally."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None) if text.startswith("prende") else None

    async def transcribe_request(_frame: AudioFrame) -> str:
        return "la luz"

    processor = _processor_with_open_wake_segment("Reachy, prende la luz")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert seen == ["la luz", "prende la luz"]
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_misheard_transcript_wake_request_is_heard_again_accurately() -> None:
    """whisper-small wrote "prendela los"; the accurate model hears the same audio as "prende las luces"."""
    seen: list[str] = []
    heard_again: list[int] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None) if text == "prende las luces." else None

    async def transcribe_request(frame: AudioFrame) -> str:
        heard_again.append(frame[1].size)
        return "Reachy, prende las luces."

    processor = _processor_with_open_wake_segment("unused")
    processor.segment_audio = lambda sequence: (16_000, np.ones(160, dtype=np.int16)) if sequence == 5 else None  # type: ignore[method-assign]
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        wake_detector=TranscriptWakeWordDetector(cooldown_seconds=0),
        quick_commands=quick,
        request_transcriber=transcribe_request,
    )
    try:
        runtime.observe_local_transcript(TranscriptSegment("Reachy, prendela los.", 1, 2, 5))
        await wait_until(lambda: len(seen) == 2 and runtime.mode is RuntimeMode.LOCAL_AMBIENT, attempts=2000)
        assert seen == ["prendela los.", "prende las luces."]
        assert heard_again == [160]
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_follow_up_window_is_longer_while_a_child_who_needs_time_is_talking() -> None:
    """With Enzo in the conversation, Reachy waits 45 s instead of 15 s before standby."""
    clock = FakeClock()
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        inactivity_timeout_s=60,
        follow_up_window_s=15,
        follow_up_window_for=lambda: 45.0,
        clock=clock,
    )
    assert await runtime.activate()
    handler.set_connected(True)
    runtime.note_playback_queued(1.0)  # reply ends at t=1

    clock.advance(30)  # t=31: past 15 s, Enzo is still thinking
    assert not await runtime.check_inactivity()
    clock.advance(16)  # t=47: 46 s after the reply
    assert await runtime.check_inactivity()
    await runtime.close()


def test_follow_up_by_person_parses_names_and_seconds() -> None:
    """Bad entries are skipped; names match without case."""
    from reachy_mini_conversation_app.config import _follow_up_by_person

    assert _follow_up_by_person("Enzo=45, mara=40, bad, x=0, y=999") == {"enzo": 45.0, "mara": 40.0}
    assert _follow_up_by_person(None) == {}


@pytest.mark.asyncio
async def test_a_conversation_that_cannot_connect_says_so_out_loud() -> None:
    """No credits or no internet: instead of silence, Reachy says it cannot connect, then keeps listening."""
    from reachy_mini_conversation_app.quick_commands import CANNOT_CONNECT

    spoken: list[tuple[str, str]] = []

    async def speak(text: str, language: str):  # type: ignore[no-untyped-def]
        spoken.append((text, language))
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(lambda: FakeHandler(fail_start=True), reply_speaker=speak)

    assert await runtime.activate()
    await wait_until(lambda: bool(spoken))
    assert spoken == [(CANNOT_CONNECT["es"], "es")]  # no request text: the household's language
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


@pytest.mark.asyncio
async def test_a_conversation_that_drops_after_connecting_does_not_apologise() -> None:
    """Only a conversation that never connected gets the apology; a dropped one closes as before."""

    class DropsAfterConnecting(FakeHandler):
        async def start_up(self) -> None:
            self.events.append("start")
            self.started.set()
            self.set_connected(True)
            await asyncio.sleep(0.05)
            raise RuntimeError("dropped sentinel")

    spoken: list[str] = []

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(lambda: DropsAfterConnecting(), reply_speaker=speak)

    assert await runtime.activate()
    for _ in range(200):
        if runtime.mode is RuntimeMode.LOCAL_AMBIENT:
            break
        await asyncio.sleep(0.01)
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await asyncio.sleep(0.1)
    assert spoken == []
    await runtime.close()


def _asleep_runtime_with_wake_audio(heard: str) -> tuple[HybridRuntime, FakeHandler, list[str], list[Any]]:
    """Return an asleep runtime whose fast transcript has no name; the accurate model hears ``heard``."""
    processor = _processor_with_open_wake_segment("people are over there")
    handler = FakeHandler()
    acknowledged: list[str] = []
    asked: list[Any] = []
    wake_audio = (16000, np.full(16000, 300, dtype=np.int16))

    async def accurate(audio: Any) -> str:
        asked.append(audio)
        return heard if audio is wake_audio else ""

    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        request_transcriber=accurate,
        wake_followup_timeout_s=0.1,
    )
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime._asleep = True
    runtime._wake_name_audio = wake_audio
    return runtime, handler, acknowledged, asked


@pytest.mark.asyncio
async def test_asleep_the_accurate_model_can_confirm_a_name_the_fast_transcript_missed() -> None:
    """The wake audio heard as "Richie!" by the accurate model wakes him, as his name first would."""
    runtime, handler, acknowledged, asked = _asleep_runtime_with_wake_audio("Richie!")
    try:
        await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert acknowledged == ["acoustic_wake"]
        assert not runtime._asleep
        assert any(audio[0] == 16000 and audio[1].size == 16000 for audio in asked)
        assert runtime._wake_name_audio is None  # used once, not kept
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_asleep_the_accurate_model_without_the_name_keeps_him_asleep() -> None:
    """Ordinary words in the wake audio ("Thank you.") still leave him asleep and the cloud closed."""
    runtime, handler, acknowledged, _asked = _asleep_runtime_with_wake_audio("Thank you.")
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert acknowledged == [] and not handler.started.is_set()
        assert runtime._asleep
    finally:
        await runtime.close()


def test_the_wake_window_keeps_only_the_last_seconds_at_the_current_rate() -> None:
    """The in-memory window holds at most 4 s (the second look's widest), and a new sample rate starts it over."""
    runtime = HybridRuntime(lambda: FakeHandler())
    second = np.ones(16000, dtype="<i2").tobytes()
    for _ in range(6):
        runtime._keep_wake_window(second, 16000)
    assert len(runtime._wake_window) == int(16000 * runtime._WAKE_LEAD_S) * 2

    runtime._keep_wake_window(np.ones(100, dtype="<i2").tobytes(), 24000)
    assert (len(runtime._wake_window), runtime._wake_window_rate) == (200, 24000)


def _runtime_with_wake_audio(
    fast: str | Exception, accurate: str | Exception, *, asleep: bool = False
) -> tuple[HybridRuntime, FakeHandler, list[str], list[bool], list[str]]:
    """Return a runtime holding wake audio; the fast and accurate models hear ``fast`` and ``accurate`` in it."""
    processor = _processor_with_open_wake_segment("people are over there")
    handler = FakeHandler()
    acknowledged: list[str] = []
    listening: list[bool] = []
    asked: list[str] = []
    wake_audio = (16000, np.full(16000, 300, dtype=np.int16))

    def hearing(label: str, heard: str | Exception) -> Callable[[Any], Awaitable[str]]:
        async def transcribe(audio: Any) -> str:
            if audio is not wake_audio:
                return ""
            asked.append(label)
            if isinstance(heard, Exception):
                raise heard
            return heard

        return transcribe

    async def on_listening(active: bool) -> None:
        listening.append(active)

    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        request_transcriber=hearing("accurate", accurate),
        name_check_transcriber=hearing("fast", fast),
        listening_observer=on_listening,
        wake_followup_timeout_s=0.1,
    )
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime._asleep = asleep
    runtime._wake_name_audio = wake_audio
    return runtime, handler, acknowledged, listening, asked


@pytest.mark.asyncio
async def test_the_fast_model_hearing_the_name_wakes_him_without_asking_the_accurate_one() -> None:
    """Awake, "Richie." from whisper-small is enough: he reacts and the conversation opens."""
    runtime, handler, acknowledged, listening, asked = _runtime_with_wake_audio("Richie.", "unused")
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert asked == ["fast"]
        assert acknowledged == ["acoustic_wake"] and listening[0] is True
        await handler.started.wait()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_the_accurate_model_gets_a_second_try_when_the_fast_one_misses_the_name() -> None:
    """Whisper-small heard "Pretty!" but turbo hears "Ritchie.": he wakes (2026-10-28, 09:53)."""
    runtime, handler, acknowledged, _listening, asked = _runtime_with_wake_audio("Pretty!", "Ritchie.")
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert asked == ["fast", "accurate"]
        assert acknowledged == ["acoustic_wake"]
    finally:
        await runtime.close()


@pytest.mark.parametrize(("accurate", "wakes"), [("so", False), ("Richie.", True)])
@pytest.mark.asyncio
async def test_a_fire_right_after_a_rejected_one_needs_the_accurate_model(accurate: str, wakes: bool) -> None:
    """Re-fires passed nameless 46 times in 61 (2026-11-17 to 11-30): the fast model's "Richie" is not enough."""
    runtime, _handler, acknowledged, _listening, asked = _runtime_with_wake_audio("Richie.", accurate)
    runtime._rejected_at = runtime._clock() - 1.0
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0) is wakes
        assert asked == ["accurate"]
        assert acknowledged == (["acoustic_wake"] if wakes else [])
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_fire_long_after_a_rejected_one_is_checked_as_any_other() -> None:
    """Past the re-fire window the fast model's verdict counts again."""
    runtime, _handler, acknowledged, _listening, asked = _runtime_with_wake_audio("Richie.", "unused")
    runtime._rejected_at = runtime._clock() - 30.0
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert asked == ["fast"] and acknowledged == ["acoustic_wake"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_wake_with_no_name_in_its_audio_goes_back_to_listening_without_reacting() -> None:
    """Breakfast clinks scored 0.98 but neither model hears a name: no cue, no conversation, still listening."""
    runtime, handler, acknowledged, listening, asked = _runtime_with_wake_audio("so", "I")
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert asked == ["fast", "accurate"]
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert acknowledged == [] and listening == []
        assert not handler.started.is_set()
        assert runtime._request_clip is None and runtime._wake_name_audio is None
        assert not runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_when_whisper_is_down_an_awake_reachy_still_wakes_on_the_wake_model() -> None:
    """Both checks failing is not a reason to ignore him: awake, he wakes as before the check."""
    runtime, handler, acknowledged, _listening, asked = _runtime_with_wake_audio(
        httpx.ConnectError("down"), httpx.ConnectError("down")
    )
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert asked == ["fast", "accurate"]
        assert acknowledged == ["acoustic_wake"]
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("fast", "accurate"),
    [
        ("Háblale a Richi, salúdalo.", "Háblale a Richi, salúdalo."),
        (httpx.ConnectError("down"), httpx.ConnectError("down")),
    ],
)
@pytest.mark.asyncio
async def test_asleep_only_the_name_leading_the_wake_audio_wakes_him(
    fast: str | Exception, accurate: str | Exception
) -> None:
    """Asleep, the name mid-sentence or a failed check keeps him asleep and still."""
    runtime, handler, acknowledged, listening, _asked = _runtime_with_wake_audio(fast, accurate, asleep=True)
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert acknowledged == [] and listening == []
        assert not handler.started.is_set()
        assert runtime._asleep
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_no_cue_until_the_name_check_passes() -> None:
    """The antennas, the head turn and music lowering wait for Whisper to hear the name."""
    release = asyncio.Event()
    runtime, handler, acknowledged, listening, _asked = _runtime_with_wake_audio("unused", "unused")
    wake_audio = runtime._wake_name_audio

    async def slow_fast(audio: Any) -> str:
        if audio is not wake_audio:
            return ""
        await release.wait()
        return "Reachy!"

    runtime._name_check_transcriber = slow_fast
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
        await asyncio.sleep(0.05)
        assert acknowledged == [] and listening == []
        release.set()
        assert await asyncio.wait_for(activation, timeout=3.0)
        assert acknowledged == ["acoustic_wake"]
    finally:
        await runtime.close()


@pytest.mark.parametrize(("after_fire", "wakes"), [(3_000, True), (20, False)])
@pytest.mark.asyncio
async def test_a_name_cut_off_by_the_fire_is_checked_again_with_what_followed(after_fire: int, wakes: bool) -> None:
    """The wake model can fire mid-name ("Richi, lights" on 2026-11-05).

    With a voice still going, the name check hears the next moments too; with quiet after the fire, the miss stands.
    """
    runtime, handler, acknowledged, _listening, _asked = _runtime_with_wake_audio("", "")
    wake_audio = runtime._wake_name_audio
    assert wake_audio is not None
    checked: list[int] = []

    async def fast(audio: AudioFrame) -> str:
        checked.append(audio[1].size)
        return "Richi, lights." if audio[1].size > wake_audio[1].size else "ри"

    runtime._name_check_transcriber = fast
    runtime._request_clip_queued = [(16000, np.full(8000, after_fire, dtype=np.int16))]
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        if wakes:
            for _ in range(300):
                if acknowledged:
                    break
                await asyncio.sleep(0.01)
            assert checked == [16000, 16000 + 6400]  # the first 0.4 s after the fire
            assert acknowledged == ["acoustic_wake"]
            activation.cancel()
        else:
            await asyncio.wait_for(activation, timeout=3.0)
            assert checked == [16000]
            assert acknowledged == [] and not handler.started.is_set()
            assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    finally:
        await runtime.close()


def _runtime_for_a_second_look(
    heard_in: Callable[[str, int], bool], *, asleep: bool = False, after_fire: int = 20, first_heard: bool = True
) -> tuple[HybridRuntime, FakeHandler, list[str], list[bool], list[tuple[str, int]]]:
    """Return a runtime holding 1 s of wake audio, 4 s of lead and 1 s after the fire (quiet by default).

    The first check hears "Richie." in the wake audio (nothing unless ``first_heard``); any other audio is checked by size and holds the name when
    ``heard_in(model, samples)``. Each check after the first is recorded as (model, samples).
    """
    runtime, handler, acknowledged, listening, _asked = _runtime_with_wake_audio("", "", asleep=asleep)
    wake_audio = runtime._wake_name_audio
    looked: list[tuple[str, int]] = []

    def model(label: str) -> Callable[..., Awaitable[str]]:
        async def transcribe(audio: Any, *, language: str = "") -> str:
            if audio is wake_audio:
                return "Richie." if label == "fast" and first_heard else ""
            heard_as = f"{label}_{language}" if language else label
            looked.append((heard_as, audio[1].size))
            return "Richie, hello." if heard_in(heard_as, audio[1].size) else "so"

        return transcribe

    runtime._name_check_transcriber = model("fast")
    runtime._request_transcriber = model("accurate")
    runtime._wake_lead_audio = (16000, np.full(64_000, 300, dtype=np.int16))
    runtime._request_clip_queued = [(16000, np.full(16_000, after_fire, dtype=np.int16))]
    return runtime, handler, acknowledged, listening, looked


# 2.5 s before the fire and 0.4 s after; 4 s before and 0.8 s after.
_NEAR, _WIDE = 40_000 + 6_400, 64_000 + 12_800


@pytest.mark.parametrize("asleep", [False, True])
@pytest.mark.asyncio
async def test_a_wake_whose_name_a_second_look_does_not_hear_again_is_dropped_after_the_cue(asleep: bool) -> None:
    """The check turned a word into the name (2026-11-05): he reacts, but nothing is sent and he goes back.

    Both models look in both wider windows first; asleep, he stays asleep.
    """
    runtime, handler, acknowledged, listening, looked = _runtime_for_a_second_look(lambda _m, _n: False, asleep=asleep)
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert looked == [
            ("fast", _NEAR),
            ("accurate", _NEAR),
            ("accurate_en", _NEAR),
            ("fast", _WIDE),
            ("accurate", _WIDE),
            ("accurate_en", _WIDE),
        ]
        assert acknowledged == ["acoustic_wake"]
        await wait_until(lambda: listening == [True, False])
        assert not handler.started.is_set()
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert runtime._asleep is asleep
    finally:
        await runtime.close()


@pytest.mark.parametrize("prewarmed", [False, True])
@pytest.mark.parametrize(
    ("said", "asleep", "kept"),
    [
        ("Reachy. ¿Cuál es la frase del día?", False, True),
        ("Reachy, cuál es esa frase", False, True),
        ("Reachy, para la música", False, False),
        ("Reachy Reachy Reachy Reachy Reachy", False, False),
        ("cuál es la frase del día", False, False),
        ("we were telling Reachy about the school trip today", True, False),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_second_look_keeps_a_wake_with_the_name_and_a_request_in_the_room_transcript(
    said: str, asleep: bool, kept: bool, prewarmed: bool
) -> None:
    """On 2026-12-20 the second look dropped a phrase-of-the-day request the room transcript held in full.

    The name and four words after it keep the wake; anything less, or the name mid-sentence asleep, is dropped.
    """
    runtime, handler, _acknowledged, _listening, _looked = _runtime_for_a_second_look(
        lambda _m, _n: False, asleep=asleep, after_fire=3_000
    )
    processor = _processor_with_open_wake_segment(said)
    runtime._context_processor = processor
    runtime._prewarm_connection = prewarmed
    if prewarmed:
        handler.hold_context = lambda: None  # type: ignore[attr-defined]
    notes: dict[str, object] = {}
    runtime._note_wake = lambda _event, **details: notes.update(details)  # type: ignore[method-assign]
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0) is kept
        assert notes["second_look"] is False
        assert notes["outcome"] == ("woke" if kept else "rejected")
        assert notes.get("second_look_overruled", False) is kept
        if kept:
            await asyncio.wait_for(handler.started.wait(), timeout=3.0)
            assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
            assert runtime._pending_activation_text is None or said in runtime._pending_activation_text[1]
        else:
            assert not handler.started.is_set()
            assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_failed_second_look_drops_the_wake_without_waiting_for_the_speaker_to_stop() -> None:
    """On 2026-11-06 a dropped wake kept the antennas up 5 s while room talk went on; now they go down at once."""
    runtime, handler, _acknowledged, listening, _looked = _runtime_for_a_second_look(
        lambda _m, _n: False, after_fire=3_000
    )
    try:
        # Someone still talking keeps the request clip going for up to 10.6 s; the look ends it.
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=2.0)
        await wait_until(lambda: listening == [True, False])
        assert not handler.started.is_set()
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_second_look_that_hears_the_name_in_the_widest_window_keeps_the_wake() -> None:
    """Any model in any window is enough; it stops looking at the first one that hears the name."""
    runtime, handler, acknowledged, _listening, looked = _runtime_for_a_second_look(
        lambda model, size: model == "fast" and size == _WIDE
    )
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert looked == [("fast", _NEAR), ("accurate", _NEAR), ("accurate_en", _NEAR), ("fast", _WIDE)]
        assert acknowledged == ["acoustic_wake"]
        await asyncio.wait_for(handler.started.wait(), timeout=3.0)
    finally:
        await runtime.close()


@pytest.mark.parametrize("asleep", [False, True])
@pytest.mark.asyncio
async def test_a_second_look_keeps_a_wake_the_accurate_model_hears_only_when_told_it_is_english(asleep: bool) -> None:
    """On 2026-12-20 "Richie" on its own came back as Chinese or nothing twice; told it is English, it was heard."""
    runtime, handler, _acknowledged, _listening, looked = _runtime_for_a_second_look(
        lambda model, _size: model == "accurate_en", asleep=asleep
    )
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert looked == [("fast", _NEAR), ("accurate", _NEAR), ("accurate_en", _NEAR)]
        await asyncio.wait_for(handler.started.wait(), timeout=3.0)
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("sure", "asleep", "hears", "wakes"),
    [
        (True, False, {"en", "es"}, True),
        (True, False, {"en"}, False),  # English alone makes "Richie" out of Spanish talk
        (False, False, {"en", "es"}, False),
        (True, True, {"en", "es"}, False),
    ],
)
@pytest.mark.asyncio
async def test_a_wake_both_heads_are_sure_of_is_checked_again_in_each_language(
    sure: bool, asleep: bool, hears: set[str], wakes: bool
) -> None:
    """On 2027-01-01 a plain "Richie" came back as Chinese and as nothing; told the language, it was heard."""
    runtime, handler, acknowledged, _listening, _asked = _runtime_with_wake_audio("", "", asleep=asleep)
    runtime._wake_agreement = "sure" if sure else ""

    async def accurate(_audio: Any, *, language: str = "") -> str:
        return "Richie." if language in hears else ""

    runtime._request_transcriber = accurate
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=4.0) is wakes
        assert acknowledged == (["acoustic_wake"] if wakes else [])
        assert handler.started.is_set() is wakes or wakes
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("fast", "accurate", "wakes"), [("Reachy.", "Richie.", True), ("Reachy.", "", False), ("", "Richie.", False)]
)
@pytest.mark.asyncio
async def test_a_wake_it_took_both_heads_to_make_needs_both_models_to_hear_the_name(
    fast: str, accurate: str, wakes: bool
) -> None:
    """One model alone heard the name in room talk about four times a day."""
    runtime, _handler, acknowledged, _listening, _asked = _runtime_with_wake_audio(fast, accurate)
    runtime._wake_agreement = "weak"
    try:
        assert await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=4.0) is wakes
        assert acknowledged == (["acoustic_wake"] if wakes else [])
    finally:
        await runtime.close()


class MissedAnswerHandler(FakeHandler):
    """A full-duplex provider that takes answers it did not react to."""

    takes_missed_answers = True

    def __init__(self) -> None:
        """Keep the offers."""
        super().__init__()
        self.offered: list[str] = []

    async def offer_missed_answer(self, text: str) -> None:
        """Record one offer."""
        self.offered.append(text)


@pytest.mark.parametrize(
    ("question", "reacts", "offered"), [(True, False, ["apaga"]), (True, True, []), (False, False, [])]
)
@pytest.mark.asyncio
async def test_an_answer_the_live_model_ignored_is_offered_to_it(
    question: bool, reacts: bool, offered: list[str]
) -> None:
    """On 2027-01-01 he asked about the light, was told, and sat silent until the conversation closed."""
    now = [100.0]
    languages: list[str] = []

    async def transcribe(_audio: AudioFrame, *, language: str = "") -> str:
        languages.append(language)
        return "apaga" if language == "es" else ""

    handler = MissedAnswerHandler()
    runtime = HybridRuntime(lambda: handler, request_transcriber=transcribe, clock=lambda: now[0])
    try:
        assert await runtime.activate("keyboard", addressed_text="haga la luz")
        await handler.started.wait()
        handler.set_connected(True)
        await handler.say_called.wait()
        runtime._on_handler_transcript(
            handler, runtime._generation, "assistant", "¿Quieres que prenda la luz?" if question else "Listo.", True
        )
        runtime.note_playback_queued(1.0)
        now[0] += 1.0
        quiet, loud = np.full(1_600, 100, dtype=np.int16), np.full(1_600, 4_000, dtype=np.int16)
        for index, block in enumerate([quiet] * 5 + [loud] * 8 + [quiet] * 35):
            if reacts and index == 20:
                runtime._on_handler_activity(handler, runtime._generation, "user_transcription")
            await runtime.handle_frame((16_000, block))
            now[0] += 0.1
        task = runtime._answer_offer_task
        if task is not None:
            await task
        assert handler.offered == offered
        assert languages == (["", "es"] if offered else [])
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_the_cue_does_not_wait_for_the_second_look() -> None:
    """The antennas move once the first check hears the name; the second look runs while he listens."""
    release = asyncio.Event()
    runtime, handler, acknowledged, _listening, _looked = _runtime_for_a_second_look(lambda _m, _n: True)
    fast = runtime._name_check_transcriber
    assert fast is not None

    async def slow_fast(audio: Any) -> str:
        if audio is not runtime_wake_audio:
            await release.wait()
        return await fast(audio)

    runtime_wake_audio = runtime._wake_name_audio
    runtime._name_check_transcriber = slow_fast
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: acknowledged == ["acoustic_wake"], attempts=1_000)
        assert not handler.started.is_set()
        release.set()
        assert await asyncio.wait_for(activation, timeout=3.0)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_name_heard_with_the_rest_of_it_needs_no_second_look() -> None:
    """The re-check with 0.4 s more already listened past the fire; the wake goes on without looking again."""
    runtime, _handler, acknowledged, _listening, looked = _runtime_for_a_second_look(
        lambda _m, size: size == 16_000 + 6_400, after_fire=3_000, first_heard=False
    )
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: bool(acknowledged), attempts=1_000)
        await asyncio.sleep(0.2)
        assert looked == [("fast", 16_000 + 6_400)]
        activation.cancel()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_the_accurate_model_does_not_wait_for_a_slow_fast_one() -> None:
    """One after the other, a fast check stuck behind the room's clips held the antennas down (2026-11-15)."""
    release = asyncio.Event()
    runtime, _handler, acknowledged, _listening, _asked = _runtime_with_wake_audio("unused", "Ritchie.")

    async def stuck_fast(_audio: Any) -> str:
        await release.wait()
        return ""

    runtime._name_check_transcriber = stuck_fast
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        for _ in range(100):
            if acknowledged:
                break
            await asyncio.sleep(0.01)
        assert acknowledged == ["acoustic_wake"] and not release.is_set()
        release.set()
        assert await asyncio.wait_for(activation, timeout=3.0)
    finally:
        await runtime.close()


@pytest.mark.parametrize("first_heard", [False, True])
@pytest.mark.asyncio
async def test_a_name_heard_with_the_rest_of_it_does_not_wait_for_the_first_check(first_heard: bool) -> None:
    """Both checks run at once: hearing the name with 0.4 s more cues him while the wake audio's check goes on.

    A second look follows only if the wake audio itself held the name, as when the checks ran one after the other.
    """
    release = asyncio.Event()
    runtime, _handler, acknowledged, _listening, looked = _runtime_for_a_second_look(
        lambda _m, size: size == 16_000 + 6_400, after_fire=3_000, first_heard=first_heard
    )
    wake_audio = runtime._wake_name_audio

    def held_back(transcribe: Callable[[Any], Awaitable[str]] | None) -> Callable[[Any], Awaitable[str]]:
        assert transcribe is not None

        async def model(audio: Any) -> str:
            if audio is wake_audio:
                await release.wait()
            return await transcribe(audio)

        return model

    runtime._name_check_transcriber = held_back(runtime._name_check_transcriber)
    runtime._request_transcriber = held_back(runtime._request_transcriber)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        for _ in range(150):
            if acknowledged:
                break
            await asyncio.sleep(0.01)
        assert acknowledged == ["acoustic_wake"] and not release.is_set()
        release.set()
        await asyncio.sleep(0.3)
        assert looked[0] == ("fast", 16_000 + 6_400)
        assert (("fast", _NEAR) in looked) is first_heard
        activation.cancel()
    finally:
        await runtime.close()


@pytest.mark.parametrize(("heard", "opens"), [("Richie.", True), ("so", False)])
@pytest.mark.asyncio
async def test_an_acoustic_wake_sends_the_audio_it_fired_on_to_the_name_check(heard: str, opens: bool) -> None:
    """Awake, the wake model's own audio (in memory) is what Whisper checks; only a heard name opens the cloud."""
    checked: list[set[int]] = []

    async def fast(audio: AudioFrame) -> str:
        checked.append(set(audio[1].tolist()))
        return heard

    async def accurate(_audio: AudioFrame) -> str:
        return ""

    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        request_transcriber=accurate,
        name_check_transcriber=fast,
    )
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime.set_capture_barrier_provider(lambda: 2)
    try:
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)
        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
        await wait_until(lambda: bool(checked))
        assert checked[0] == {111, 222}
        if opens:
            await asyncio.wait_for(handler.started.wait(), timeout=3.0)
        else:
            # No audio follows the fire here, so the check with the rest of the name waits its 0.9 s for it.
            for _ in range(300):
                if runtime.mode is RuntimeMode.LOCAL_AMBIENT and not runtime._local_event_tasks:
                    break
                await asyncio.sleep(0.01)
            assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
            assert not handler.started.is_set()
        assert runtime._wake_name_audio is None
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("clip", "outcome"),
    [
        ("and the walls are going to be concrete.", "dropped"),  # the TV, 2026-10-29
        ("lights off.", "command"),  # a real call whose name Whisper misheard
        ("Richie, what is a comet?", "conversation"),
    ],
)
@pytest.mark.asyncio
async def test_a_sure_wake_without_the_name_counts_only_for_a_command_or_a_named_request(
    clip: str, outcome: str
) -> None:
    """A sure wake model and a voice stand in for a missed name only if what follows is a command or names him.

    Until then Reachy does not react, so a TV programme that sets off the wake model gets no cue either.
    """
    voice = np.concatenate([np.full(8_000, 20, dtype=np.int16), np.full(8_000, 3_000, dtype=np.int16)])
    wake_audio = (16_000, voice)
    seen: list[str] = []
    acknowledged: list[str] = []
    listening: list[bool] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None) if "lights" in text else None

    async def fast(audio: AudioFrame) -> str:
        return "so" if audio is wake_audio else ""

    async def accurate(audio: AudioFrame) -> str:
        return "I" if audio is wake_audio else clip

    async def on_listening(active: bool) -> None:
        listening.append(active)

    processor = _processor_with_open_wake_segment("people are over there")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        acknowledgement_callback=acknowledged.append,
        listening_observer=on_listening,
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._wake_name_audio = wake_audio
    runtime._wake_score = 0.96
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        opened = await asyncio.wait_for(activation, timeout=5.0)
        if outcome == "dropped":
            assert not opened and runtime.mode is RuntimeMode.LOCAL_AMBIENT
            assert acknowledged == [] and listening == []
            assert not handler.started.is_set()
        elif outcome == "command":
            assert opened and seen == ["lights off."]
            assert not handler.started.is_set()
        else:
            assert opened and acknowledged == ["acoustic_wake"] and listening[0] is True
            await asyncio.wait_for(handler.started.wait(), timeout=3.0)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_the_request_clip_starts_with_the_wake_audio_so_a_first_word_said_early_is_kept() -> None:
    """2026-10-28: "Richie, lights out" fired after "lights"; the clip alone heard "off". The wake audio leads it now."""
    seen: list[str] = []
    clips: list[tuple[float, int]] = []
    wake_audio = (16_000, np.full(16_000, 300, dtype=np.int16))

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def fast(audio: AudioFrame) -> str:
        return "Richie, lights" if audio is wake_audio else ""

    async def accurate(audio: AudioFrame) -> str:
        if audio is wake_audio:
            return "Richie, lights"
        clips.append((audio[1].size / audio[0], int(audio[1][0])))
        return "Richie, lights out."

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._REQUEST_CLIP_EARLY_TRIES = 0  # the whole clip is transcribed once
    runtime._wake_name_audio = wake_audio
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert clips == [(pytest.approx(2.5), 300)]  # 1 s of wake audio, then 1.5 s recorded after the wake
        assert seen[0] == "lights out."
        assert not handler.started.is_set()
    finally:
        await runtime.close()


_WAKE_AUDIO: AudioFrame = (16_000, np.full(16_000, 300, dtype=np.int16))


def _runtime_for_a_request(
    *,
    clip: Callable[[], Awaitable[str]],
    in_wake_audio: str = "Richie",
    commands: tuple[str, ...] = (),
    command_guesser: Callable[[str], Awaitable[str | None]] | None = None,
) -> tuple[HybridRuntime, FakeHandler, list[str]]:
    """Return a runtime woken by name that runs ``commands``, and the requests its quick commands were asked."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None) if text in commands else None

    async def fast(audio: AudioFrame) -> str:
        return "Richie" if audio is _WAKE_AUDIO else ""

    async def accurate(audio: AudioFrame) -> str:
        return in_wake_audio if audio is _WAKE_AUDIO else await clip()

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        command_guesser=command_guesser,
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_followup_timeout_s=0.1,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._wake_name_audio = _WAKE_AUDIO
    return runtime, handler, seen


async def _say(runtime: HybridRuntime, levels: list[int], *, first_sequence: int = 2, pace_s: float = 0.0) -> None:
    """Feed 100 ms frames at ``levels`` once the request clip is recording."""
    await _eventually(lambda: runtime._request_clip is not None)
    for sequence, level in enumerate(levels, start=first_sequence):
        await runtime.handle_frame((16_000, np.full(1_600, level, dtype=np.int16)), capture_sequence=sequence)
        await asyncio.sleep(pace_s)


@pytest.mark.parametrize("clip_has_it", [True, False])
@pytest.mark.asyncio
async def test_a_command_in_the_clip_does_not_wait_for_the_room_transcript(clip_has_it: bool) -> None:
    """The room transcript took up to 3 s longer than the clip; it is only asked when the clip's text is no command."""

    async def clip() -> str:
        return "Richie, lights out." if clip_has_it else "Richie, likes out."

    runtime, handler, seen = _runtime_for_a_request(clip=clip, commands=("lights out.", "lights out"))
    room_may_answer = asyncio.Event()

    async def room(_sequence: int | None) -> _RoomRequest:
        await room_may_answer.wait()
        return _RoomRequest("Reachy, lights out", wake_word_found=True, wake_text_is_request=True)

    runtime._hear_room_request = room  # type: ignore[method-assign]
    runtime._ROOM_TRANSCRIPT_GRACE_S = 5.0
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await _say(runtime, [3_000] * 5 + [0] * 10)
        if not clip_has_it:
            await _eventually(lambda: seen == ["likes out."])
            room_may_answer.set()
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert seen == (["lights out."] if clip_has_it else ["likes out.", "lights out"])
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_room_transcript_that_never_comes_does_not_hold_up_the_conversation() -> None:
    """With the clip's text in, the room transcript only gets a moment more."""

    async def clip() -> str:
        return "Richie, why is the sky blue?"

    runtime, handler, seen = _runtime_for_a_request(clip=clip)

    async def room(_sequence: int | None) -> _RoomRequest:
        await asyncio.Event().wait()
        raise AssertionError("never set")

    runtime._hear_room_request = room  # type: ignore[method-assign]
    runtime._ROOM_TRANSCRIPT_GRACE_S = 0.05
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await _say(runtime, [3_000] * 5 + [0] * 10)
        await asyncio.wait_for(handler.started.wait(), timeout=5.0)
        assert seen == ["why is the sky blue?"]
        assert await asyncio.wait_for(activation, timeout=5.0)
    finally:
        await runtime.close()


@pytest.mark.parametrize("goes_on", [False, True])
@pytest.mark.asyncio
async def test_transcription_starts_before_the_silence_is_over_and_counts_only_if_it_lasts(goes_on: bool) -> None:
    """The text is ready sooner, and a pause mid-sentence still gives the whole request."""
    asked: list[int] = []

    async def clip() -> str:
        asked.append(len(asked))
        return "Richie, lights out." if len(asked) == (2 if goes_on else 1) else "Richie, lights"

    runtime, _handler, seen = _runtime_for_a_request(clip=clip, commands=("lights out.",))
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await _say(runtime, [3_000] * 5 + [0] * 5, pace_s=0.01)
        await _eventually(lambda: len(asked) == 1)  # 0.5 s of silence: not over yet
        assert runtime._request_clip is not None and not activation.done()
        await _say(runtime, ([3_000] * 5 if goes_on else []) + [0] * 10, first_sequence=12)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert seen == ["lights out."]
        assert len(asked) == (2 if goes_on else 1)
    finally:
        await runtime.close()


@pytest.mark.parametrize(("in_wake_audio", "expected"), [("Richie, lights out.", ["lights out."]), ("Richie.", [])])
@pytest.mark.asyncio
async def test_a_request_already_over_when_the_wake_fires_is_found_in_the_wake_audio(
    in_wake_audio: str, expected: list[str]
) -> None:
    """Nothing follows a wake that fired late, so he used to wait 3 s for a request he already had."""

    async def clip() -> str:
        raise AssertionError("nothing was said after the wake")

    runtime, handler, seen = _runtime_for_a_request(clip=clip, in_wake_audio=in_wake_audio, commands=("lights out.",))
    runtime._REQUEST_CLIP_BEFORE_WAKE_S = 0.1
    runtime._REQUEST_CLIP_START_S = 0.5
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await _say(runtime, [0] * 5)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert seen == expected
        assert handler.started.is_set() is not bool(expected)
    finally:
        await runtime.close()


@pytest.mark.parametrize("guess", ["lights out.", None])
@pytest.mark.asyncio
async def test_a_request_no_command_took_gets_a_second_opinion(guess: str | None) -> None:
    """A sure guess runs as a quick command; without one the conversation opens with what was heard."""
    asked: list[str] = []

    async def guesser(text: str) -> str | None:
        asked.append(text)
        return guess

    async def clip() -> str:
        return "Richie, likes out."

    runtime, handler, seen = _runtime_for_a_request(clip=clip, commands=("lights out.",), command_guesser=guesser)
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await _say(runtime, [3_000] * 5 + [0] * 10)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert asked == ["likes out."]
        assert seen == ["likes out.", *([guess] if guess else [])]
        if guess is None:
            await asyncio.wait_for(handler.started.wait(), timeout=3.0)
        assert handler.started.is_set() is (guess is None)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_gemini_never_gets_the_wake_audio_that_leads_the_local_clip() -> None:
    """The lead-in is for local transcription only: Gemini hears the request from the wake on, hint after the name."""
    wake_audio = (16_000, np.full(16_000, 300, dtype=np.int16))

    async def quick(_text: str) -> _QuickReply | None:
        return None  # not a quick command: it goes to the conversation

    async def fast(audio: AudioFrame) -> str:
        return "Richie" if audio is wake_audio else ""

    async def accurate(audio: AudioFrame) -> str:
        return "Richie" if audio is wake_audio else "we were saying Richie, what is a comet?"

    processor = _processor_with_open_wake_segment("Reachy")
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._wake_name_audio = wake_audio
    try:
        activation = asyncio.create_task(runtime.activate("acoustic_wake"))
        await wait_until(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await handler.started.wait()
        handler.set_connected(True)
        await wait_until(lambda: bool(handler.receive_frames))
        await asyncio.sleep(0.1)
        sent = np.concatenate([frame[1].ravel() for frame in handler.receive_frames])
        assert 300 not in set(sent.tolist())
        context = handler.get_initial_context()
        assert "what is a comet?" in context and "we were saying" not in context
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_an_antenna_touch_wakes_him_from_sleep_and_listens_for_the_request() -> None:
    """A touch needs no name: asleep or not, he reacts, records the request and the talk at the touch stays context."""
    seen: list[str] = []
    asked: list[float] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def accurate(audio: AudioFrame) -> str:
        asked.append(audio[1].size / audio[0])
        return "what time is it"

    processor = _processor_with_open_wake_segment("we were talking about dinner")
    handler = FakeHandler()
    acknowledged: list[str] = []
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        quick_commands=quick,
        request_transcriber=accurate,
        name_check_transcriber=accurate,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    runtime._REQUEST_CLIP_EARLY_TRIES = 0  # the whole clip is transcribed once
    runtime._asleep = True
    try:
        activation = asyncio.create_task(runtime.activate("antenna_touch"))
        await wait_until(lambda: runtime._request_clip is not None)
        assert acknowledged == ["antenna_touch"] and not runtime._asleep  # no name check before reacting
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert seen == ["what time is it"]
        assert asked == [pytest.approx(1.5)]  # only the request clip: no wake audio, no name check
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_touch_from_the_movement_thread_starts_listening_on_the_runtime_loop() -> None:
    """The movement worker reports touches from its own thread; ignored before start, after close."""
    handler = FakeHandler()
    acknowledged: list[str] = []
    runtime = HybridRuntime(lambda: handler, acknowledgement_callback=acknowledged.append)
    runtime.request_activation("antenna_touch")  # before the runtime ran on a loop: nothing happens
    await asyncio.sleep(0.05)
    assert acknowledged == []

    await runtime.handle_frame((16_000, np.zeros(160, dtype=np.int16)))  # binds the runtime to this loop
    thread = threading.Thread(target=runtime.request_activation, args=("antenna_touch",))
    thread.start()
    thread.join()
    await handler.started.wait()
    assert acknowledged == ["antenna_touch"]
    await runtime.close()
    runtime.request_activation("antenna_touch")  # closed: ignored without error


def _call_window(loud_s: float, clicks: int = 0) -> tuple[int, Any]:
    """2.5 s of room noise with a word-like loud run of ``loud_s`` and ``clicks`` 30 ms clinks."""
    rng = np.random.default_rng(1)
    samples = rng.normal(0, 60, 40_000)
    if loud_s:
        samples[20_000 : 20_000 + int(16_000 * loud_s)] += rng.normal(0, 3_000, int(16_000 * loud_s))
    for index in range(clicks):
        start = 2_000 + index * 4_000
        samples[start : start + 480] += rng.normal(0, 3_000, 480)
    return 16_000, np.clip(samples, -32768, 32767).astype(np.int16)


def test_a_word_length_sound_is_a_voice_and_clinks_are_not() -> None:
    """The voice test behind trusting a sure wake: a 0.4 s run counts, 30 ms clinks do not."""
    from reachy_mini_conversation_app.hybrid_runtime import _longest_loud_run_s

    assert _longest_loud_run_s(_call_window(0.4), 0.03, over_floor=4.0, min_rms=300.0) >= 0.36
    assert _longest_loud_run_s(_call_window(0.0, clicks=8), 0.03, over_floor=4.0, min_rms=300.0) <= 0.06


@pytest.mark.parametrize(
    ("window", "score", "asleep", "wakes"),
    [
        (_call_window(0.4), 0.87, False, True),  # "Reggie." for a real call
        (_call_window(0.0, clicks=8), 0.95, False, False),  # kitchen clinks
        (_call_window(0.4), 0.6, False, False),  # the wake model is not sure enough
        (_call_window(0.4), 0.95, True, False),  # asleep: the name must still lead
    ],
)
@pytest.mark.asyncio
async def test_a_sure_wake_with_a_voice_counts_when_whisper_mishears_the_name(
    window: tuple[int, Any], score: float, asleep: bool, wakes: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """2026-10-28: three "Richie, lights off" heard as "Reggie.", "Preciso." and "What did she do?" were dropped.

    A sure wake with a voice passes the name check; with nothing after it (no command, no name), it is then
    dropped without a cue (see test_a_sure_wake_without_the_name_counts_only_for_a_command_or_a_named_request).
    """
    caplog.set_level(logging.INFO)
    runtime, handler, acknowledged, _listening, asked = _runtime_with_wake_audio("Reggie.", "Reggie.", asleep=asleep)
    runtime._wake_name_audio = window
    runtime._wake_score = score
    seen_audio = window

    async def hears(audio: Any) -> str:
        return "Reggie." if audio is seen_audio else ""

    runtime._name_check_transcriber = hears
    runtime._request_transcriber = hears
    try:
        result = await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert ("Wake trusted without the name: True" in caplog.text) is wakes
        assert ("neither a name nor a command followed" in caplog.text) is wakes
        assert not result and acknowledged == []
    finally:
        await runtime.close()


async def _eventually(predicate: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Wait in real time (reply tails and the pending-turn poll sleep) until ``predicate`` holds."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition did not become true")
        await asyncio.sleep(0.01)


def _answering_runtime(
    handler: FakeHandler, spoken: list[str], acknowledged: list[str], quick: Callable[[str], Any], heard: str
) -> HybridRuntime:
    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def accurate(_audio: AudioFrame) -> str:
        return heard

    processor = _processor_with_open_wake_segment("")
    runtime = HybridRuntime(
        lambda: handler,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        acknowledgement_callback=acknowledged.append,
        quick_commands=quick,
        reply_speaker=speak,
        request_transcriber=accurate,
        name_check_transcriber=accurate,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    return runtime


@pytest.mark.asyncio
async def test_a_question_listens_once_for_the_answer_without_the_name() -> None:
    """After a reply that asks something, the next words go to the asker, with no name and no conversation."""
    handler = FakeHandler()
    spoken: list[str] = []
    acknowledged: list[str] = []
    answers: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply("Booked for four.")

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer)
        return _QuickReply("For how many people?")

    runtime = _answering_runtime(handler, spoken, acknowledged, quick, "four of us")
    try:
        assert await runtime.activate("keyboard", addressed_text="ask Maribel to book dinner")
        await _eventually(lambda: runtime._request_clip is not None)
        assert acknowledged == ["keyboard", "awaited_answer"]  # the antennas perk again: he is listening
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await _eventually(lambda: spoken == ["For how many people?", "Booked for four."])
        assert answers == ["four of us"]
        await _eventually(lambda: runtime.mode is RuntimeMode.LOCAL_AMBIENT)
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_an_answer_heard_in_another_script_is_transcribed_again_in_the_question_language() -> None:
    """A short answer the model wrote in Devanagari ("Familia Yi" on 2026-10-31) is heard again in Spanish."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []
    languages: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply("¡Enviada!")

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer, "es")
        return _QuickReply("¿A quién se lo mando?")

    async def accurate(_audio: AudioFrame, *, language: str = "") -> str:
        languages.append(language)
        return "Familia Yi" if language == "es" else "फैमिलिया जी"

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    runtime._request_transcriber = accurate
    try:
        assert await runtime.activate("keyboard", addressed_text="manda una foto")
        await _eventually(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await _eventually(lambda: spoken == ["¿A quién se lo mando?", "¡Enviada!"])
        assert answers == ["Familia Yi"] and languages == ["", "es"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_no_answer_after_a_question_goes_back_to_listening_for_the_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silence after the question ends the wait quietly; the conversation never opens."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply(None)

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer)
        return _QuickReply("For how many people?")

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    monkeypatch.setattr(runtime, "_ANSWER_START_S", 0.2)
    try:
        assert await runtime.activate("keyboard", addressed_text="ask Maribel to book dinner")
        await _eventually(lambda: runtime._request_clip is not None)
        await _eventually(lambda: runtime._request_clip is None and runtime.mode is RuntimeMode.LOCAL_AMBIENT)
        assert answers == [] and spoken == ["For how many people?"]
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_question_with_its_own_short_wait_hears_silence_as_an_empty_answer() -> None:
    """A quiz's question waits only its own ``listen_s``, and silence reaches the answer handler as ""."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply(None)

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer, listen_s=0.2)
        return _QuickReply("Red team!")

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    try:
        assert await runtime.activate("keyboard", addressed_text="buzz")
        await _eventually(lambda: answers == [""])
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_quiz_answer_spoken_but_not_transcribed_comes_back_as_unclear() -> None:
    """Speech the model writes nothing for ("Pacific" on 2026-11-01) is UNCLEAR_ANSWER, not silence."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply(None)

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer, listen_s=2.0)
        return _QuickReply("Red team!")

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    try:
        assert await runtime.activate("keyboard", addressed_text="buzz")
        await _eventually(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await _eventually(lambda: answers == [UNCLEAR_ANSWER])
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_game_answer_heard_as_no_words_listens_again_for_the_rest_of_its_time() -> None:
    """A sound heard as no words early on (an echo, a "mmm") is not the answer: the story choices were lost that way."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply(None)

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer, listen_s=4.0, game=True, listen_until=runtime._clock() + 4.0)
        return _QuickReply("¿Caramelos o galletas?")

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    try:
        assert await runtime.activate("keyboard", addressed_text="buzz")
        await _eventually(lambda: runtime._request_clip is not None)
        first = runtime._request_clip
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await _eventually(lambda: runtime._request_clip is not None and runtime._request_clip is not first)
        assert answers == []  # still listening, not answered with nothing
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_an_announcement_waits_for_the_conversation_to_end_then_awaits_the_answer() -> None:
    """A late reply from another thread is spoken only once Reachy is free; a question then listens."""
    handler = FakeHandler()
    spoken: list[str] = []
    acknowledged: list[str] = []

    async def answer(_text: str) -> _QuickReply:
        return _QuickReply(None)

    async def quick(_text: str) -> None:
        return None  # everything goes to the conversation

    runtime = _answering_runtime(handler, spoken, acknowledged, quick, "")
    try:
        assert await runtime.activate("keyboard", addressed_text="tell me a story")
        await handler.started.wait()
        thread = threading.Thread(
            target=runtime.request_announcement, args=("Which day?", "en"), kwargs={"answer": answer}
        )
        thread.start()
        thread.join()
        await asyncio.sleep(0.3)
        assert spoken == []  # not over the conversation
        await runtime.deactivate_cloud("test")
        await _eventually(lambda: spoken == ["Which day?"])
        await _eventually(lambda: "awaited_answer" in acknowledged)
        assert acknowledged[-2:] == ["announcement", "awaited_answer"]
    finally:
        await runtime.close()


# Voice messages (record_message) -----------------------------------------------------------------


@pytest.fixture
def short_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Message limits in tenths of a second instead of seconds."""
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_START_S", 0.5)
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_SILENCE_S", 0.3)
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_MAX_S", 1.0)
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_MARGIN_S", 0.0)
    monkeypatch.setattr(HybridRuntime, "_QUICK_REPLY_TAIL_S", 0.0)


async def _record_during_a_command(
    frames: list[np.ndarray],
    *,
    runtime_events: list[str] | None = None,
    touched_after: tuple[int, ...] = (),
) -> tuple[HybridRuntime, Any, FakeHandler]:
    """Run a quick command whose follow-up records a message while ``frames`` (0.1 s each) arrive.

    His head is touched once after each frame index in ``touched_after``.
    """
    events = runtime_events if runtime_events is not None else []
    handler = FakeHandler()
    recorded: list[Any] = []
    touches = {"count": 0}
    runtime: HybridRuntime

    async def after() -> str | None:
        recorded.append(await runtime.record_message(lambda: touches["count"]))
        return None

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply("Tell me your message after the beep.", after=after)

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        events.append(f"say:{text}")
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def feed() -> None:
        while not runtime._recording_message:  # the beep plays first, in real time
            await asyncio.sleep(0.01)
        events.append("recording")
        for sequence, audio in enumerate(frames, start=1):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
            if sequence - 1 in touched_after:
                touches["count"] += 1
            await asyncio.sleep(0.1)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    runtime.set_capture_barrier_provider(lambda: 0)
    feeder = asyncio.create_task(feed())
    assert await runtime.activate("acoustic_wake", addressed_text="Reachy, send a message to Sergio")
    feeder.cancel()
    return runtime, recorded[0], handler


_SPEECH = np.full(1_600, 3_000, dtype=np.int16)
_SILENCE = np.zeros(1_600, dtype=np.int16)


@pytest.mark.asyncio
async def test_a_message_is_recorded_after_the_beep_until_the_speaker_stops(short_messages: None) -> None:
    """The beep plays, then speech is kept until the silence ends it; the conversation never opens."""
    events: list[str] = []
    runtime, recorded, handler = await _record_during_a_command([_SPEECH] * 5 + [_SILENCE] * 6, runtime_events=events)
    try:
        assert recorded is not None
        sample_rate, audio = recorded
        assert sample_rate == 16_000
        assert np.count_nonzero(audio) == 5 * _SPEECH.size  # all the speech, the trailing silence trimmed
        assert audio.size / sample_rate < 0.9
        assert events[:2] == ["say:Tell me your message after the beep.", "recording"]
        outputs = [await runtime.emit() for _ in range(4)]
        beeps = [output for output in outputs if isinstance(output, tuple) and output[1].size > 1_000]
        assert beeps, "the beep was played"
        assert not runtime._postactivation_frames and not runtime._recording_message
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.fixture
def short_touches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Touch trimming in tenths of a second, as the other message limits."""
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_TOUCH_TRIM_S", 0.1)
    monkeypatch.setattr(HybridRuntime, "_MESSAGE_MIN_S", 0.25)


@pytest.mark.asyncio
async def test_a_touch_on_his_head_ends_the_message_without_the_touch(
    short_messages: None, short_touches: None
) -> None:
    """Touched mid-speech, the recording ends at once (no silence wait) and the last bit, the hand, is dropped."""
    runtime, recorded, _ = await _record_during_a_command([_SPEECH] * 30, touched_after=(5,))
    try:
        assert recorded is not None
        seconds = recorded[1].size / recorded[0]
        assert 0.3 <= seconds <= 0.7  # about 0.6 s heard, less the 0.1 s trim; nowhere near the 1 s cap
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_touch_before_anyone_speaks_does_not_end_the_message(
    short_messages: None, short_touches: None
) -> None:
    """A touch (or his beep shaking the head) before the speaker starts is ignored; silence ends it as usual."""
    frames = [_SILENCE] * 2 + [_SPEECH] * 4 + [_SILENCE] * 6
    runtime, recorded, _ = await _record_during_a_command(frames, touched_after=(0,))
    try:
        assert recorded is not None
        assert np.count_nonzero(recorded[1]) == 4 * _SPEECH.size
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_message_that_is_only_the_touch_sends_nothing(short_messages: None, short_touches: None) -> None:
    """The hand's noise starts the recording and the touch ends it: too short to be a message."""
    runtime, recorded, _ = await _record_during_a_command([_SPEECH] * 2 + [_SILENCE] * 8, touched_after=(1,))
    try:
        assert recorded is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_message_stops_at_its_length_cap(short_messages: None) -> None:
    """Someone (or a noisy room) talking on is cut at the cap."""
    runtime, recorded, _ = await _record_during_a_command([_SPEECH] * 30)
    try:
        assert recorded is not None
        assert recorded[1].size / recorded[0] <= 1.5
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_nothing_said_after_the_beep_records_nothing(short_messages: None) -> None:
    """Silence after the beep ends the recording with no message."""
    runtime, recorded, _ = await _record_during_a_command([_SILENCE] * 10)
    try:
        assert recorded is None
        assert not runtime._recording_message and runtime._request_clip is None
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_message_is_recorded_only_during_a_quick_command() -> None:
    """Outside a local command there is nothing to record into."""
    runtime = HybridRuntime(lambda: FakeHandler(), reply_speaker=None)
    try:
        assert await runtime.record_message() is None
    finally:
        await runtime.close()


class _FakeCallLink:
    """A call that hears the frames Reachy sends and plays ``chunks`` from the other side, then ends."""

    def __init__(self, chunks: list[np.ndarray]) -> None:
        self.sent: list[Any] = []
        self.chunks = chunks
        self.streaming = asyncio.Event()
        self.hang_up = asyncio.Event()

    def send_frame(self, frame: Any) -> None:
        self.sent.append(frame)

    async def received(self):  # type: ignore[no-untyped-def]
        self.streaming.set()
        for chunk in self.chunks:
            yield chunk
            await asyncio.sleep(0.01)
        await self.hang_up.wait()


@pytest.mark.asyncio
async def test_a_call_sends_the_room_to_the_other_side_and_plays_their_voice() -> None:
    """During a call the mic goes to the call, not the post-activation queue; their audio plays from Reachy."""
    handler = FakeHandler()
    link = _FakeCallLink([np.full(960, 1_000, dtype=np.int16)] * 3)
    streamed: list[bool] = []
    runtime: HybridRuntime

    async def after() -> str | None:
        streamed.append(await runtime.stream_call(link))
        return None

    async def quick(_text: str) -> _QuickReply:
        return _QuickReply("Calling Eduardo!", after=after)

    async def speak(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)

    async def feed() -> None:
        await link.streaming.wait()
        for sequence in range(1, 4):
            await runtime.handle_frame((16_000, _SPEECH), capture_sequence=sequence)
        link.hang_up.set()

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    runtime.set_capture_barrier_provider(lambda: 0)
    feeder = asyncio.create_task(feed())
    try:
        assert await runtime.activate("acoustic_wake", addressed_text="Reachy, call Eduardo")
        await feeder
        assert streamed == [True]
        assert len(link.sent) == 3 and link.sent[0][0] == 16_000
        assert not runtime._postactivation_frames and runtime._call_tap is None
        outputs = [await runtime.emit() for _ in range(6)]
        played = [output for output in outputs if isinstance(output, tuple) and output[0] == 16_000]
        assert len(played) == 3, "the other side's audio plays from Reachy"
        assert not handler.started.is_set()
    finally:
        feeder.cancel()
        await runtime.close()


@pytest.mark.parametrize("room_transcript", [False, True])
@pytest.mark.asyncio
async def test_a_call_handed_off_by_gemini_runs_once_the_conversation_closes(room_transcript: bool) -> None:
    """request_after_close ends the conversation after the reply, then the request goes to the quick commands.

    With the room transcript on (as on the Mac mini), handed over as a spoken wake the request was dropped and
    went back to Gemini (2026-11-06: "call Tío Sergio" twice, no call).
    """
    processor = _processor_with_open_wake_segment("people are over there") if room_transcript else None
    clock = FakeClock()
    handler = FakeHandler()
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def speak(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(
        lambda: handler,
        inactivity_timeout_s=60,
        clock=clock,
        quick_commands=quick,
        reply_speaker=speak,
        context_processor=processor,
        local_processing_close_callback=processor.close if processor is not None else None,
    )
    assert await runtime.activate()
    handler.set_connected(True)
    assert runtime.request_after_close("Reachy, llama a Eduardo")
    runtime.note_playback_queued(1.0)
    clock.advance(5)
    assert await runtime.check_inactivity()
    await wait_until(lambda: seen == ["llama a Eduardo"], attempts=500)
    assert not runtime.request_after_close("Reachy, llama a Eduardo")  # no conversation is open now
    await runtime.close()


@pytest.mark.asyncio
async def test_a_pat_answering_a_call_reaches_the_answer_command_with_the_room_transcript_on() -> None:
    """The ringer's "Reachy, answer" goes to the quick commands, not to Gemini.

    As a spoken wake it was read from the room transcript instead, which had nothing: two pats on 2026-11-06
    opened conversations and the calls rang on.
    """
    processor = _processor_with_open_wake_segment("people are over there")
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply | None:
        seen.append(text)
        return _QuickReply(None)

    async def speak(_text: str, _language: str):  # type: ignore[no-untyped-def]
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(
        lambda: FakeHandler(),
        quick_commands=quick,
        reply_speaker=speak,
        context_processor=processor,
        local_processing_close_callback=processor.close,
    )
    assert await runtime.activate("handoff", addressed_text=CALL_ANSWER_REQUEST)
    assert seen == ["answer"]
    assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    await runtime.close()


# Games (games/host.py) ---------------------------------------------------------------------------


def _game_runtime(spoken: list[str], quick: Callable[[str], Any] | None = None) -> tuple[HybridRuntime, FakeHandler]:
    handler = FakeHandler()

    async def speak(text: str, _language: str):  # type: ignore[no-untyped-def]
        spoken.append(text)
        yield 24_000, np.zeros(24, dtype=np.int16)

    runtime = HybridRuntime(lambda: handler, quick_commands=quick, reply_speaker=speak)
    runtime.set_capture_barrier_provider(lambda: 0)
    return runtime, handler


@pytest.mark.asyncio
async def test_a_game_tune_plays_only_while_reachy_waits_for_his_name() -> None:
    """Ambient audio is queued for playback while idle and refused once the runtime is closed."""
    runtime, _handler = _game_runtime([])
    runtime._assert_owner_loop()
    note = np.ones(240, dtype=np.int16)
    try:
        assert runtime.play_ambient_audio(24_000, note)
        output = await runtime.emit()
        assert isinstance(output, tuple) and output[1] is note
    finally:
        await runtime.close()
    assert not runtime.play_ambient_audio(24_000, note)


@pytest.mark.asyncio
async def test_other_announcements_wait_while_a_game_plays_and_its_own_lines_do_not() -> None:
    """With the hold on, Maribel's reply waits and the game's line is spoken (then reports it was heard)."""
    spoken: list[str] = []
    runtime, _handler = _game_runtime(spoken)
    runtime._assert_owner_loop()
    holding = [True]
    heard: list[str] = []
    runtime.set_announcement_hold(lambda: holding[0])
    try:
        runtime.request_announcement("Maribel says hi.", "en")
        runtime.request_announcement("¡Busca algo ROJO!", "es", game=True, on_spoken=lambda: heard.append("red"))
        await _eventually(lambda: spoken == ["¡Busca algo ROJO!"])
        await _eventually(lambda: heard == ["red"])
        await asyncio.sleep(0.3)
        assert spoken == ["¡Busca algo ROJO!"]
        holding[0] = False
        await _eventually(lambda: spoken == ["¡Busca algo ROJO!", "Maribel says hi."])
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_game_announcement_can_play_recorded_speech_instead_of_saying_its_text() -> None:
    """A host clip plays through the announcement path: the text is not synthesized, the clip's samples are queued."""
    spoken: list[str] = []
    runtime, _handler = _game_runtime(spoken)
    runtime._assert_owner_loop()
    clip = np.arange(24_000 // 4, dtype=np.int16)
    heard: list[str] = []
    played: list[np.ndarray] = []
    try:
        runtime.request_announcement(
            "[excited] ¡Correcto!", "es", game=True, audio=(24_000, clip), on_spoken=lambda: heard.append("ok")
        )

        async def drain() -> None:
            while True:
                output = await runtime.emit()
                if isinstance(output, tuple):
                    played.append(output[1])

        draining = asyncio.create_task(drain())
        await _eventually(lambda: heard == ["ok"])
        draining.cancel()
        assert spoken == []
        assert np.array_equal(np.concatenate(played), clip)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_the_cloud_gate_answers_a_wake_no_quick_command_took() -> None:
    """During a game, a request quick commands leave to the conversation reaches the game host instead."""
    spoken: list[str] = []
    gated: list[str] = []

    async def quick(_text: str) -> None:
        return None

    async def gate(text: str) -> _QuickReply:
        gated.append(text)
        return _QuickReply("Estamos jugando a los colores. ¿Lo terminamos?")

    runtime, handler = _game_runtime(spoken, quick)
    runtime.set_cloud_gate(gate)
    try:
        assert await runtime.activate("keyboard", addressed_text="tell me a story")
        assert gated == ["tell me a story"]
        assert spoken == ["Estamos jugando a los colores. ¿Lo terminamos?"]
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_handed_over_request_runs_once_reachy_is_free() -> None:
    """After a game ends for "enciende la luz", the request runs as a quick command when Reachy is free."""
    seen: list[str] = []

    async def quick(text: str) -> _QuickReply:
        seen.append(text)
        return _QuickReply(None)

    runtime, _handler = _game_runtime([], quick)
    runtime._assert_owner_loop()
    try:
        runtime.request_when_free("enciende la luz")
        await _eventually(lambda: seen == ["enciende la luz"])
    finally:
        await runtime.close()


def _wake_events(clips_dir: Path) -> list[dict[str, Any]]:
    store = WakeLearningStore(clips_dir / "learning", clips=clips_dir)
    return [event for day in store.days() for event in store.events(day)]


@pytest.mark.asyncio
async def test_a_rejected_wake_keeps_listening_without_a_reset_and_its_record_says_why(tmp_path: Path) -> None:
    """After the name check rejects a fire the wake model carries on: no 1.3 s refill, and a repeated call is heard."""

    async def fast(_audio: AudioFrame) -> str:
        return "so"

    async def accurate(_audio: AudioFrame) -> str:
        return ""

    model = AcousticScoreModel()
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(model),
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
    )
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime._ACOUSTIC_RESUME_S = 60.0  # a loaded test machine must not turn the short pause into a long one
    runtime.set_capture_barrier_provider(lambda: 2)

    async def settled() -> None:
        for _ in range(200):
            if runtime.mode is RuntimeMode.LOCAL_AMBIENT and not runtime._local_event_tasks:
                return
            await asyncio.sleep(0.01)

    try:
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)
        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
        await asyncio.sleep(0.01)
        await settled()
        resets = model.resets

        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=3)
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=4)
        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=5)
        for _ in range(200):
            if sum(event["kind"] == "wake" for event in _wake_events(tmp_path)) == 2:
                break
            await asyncio.sleep(0.01)
        await settled()

        assert model.resets == resets
        second = [event for event in _wake_events(tmp_path) if event["kind"] == "wake"][1]
        assert 0 <= second["after_rejected_s"] <= 10 and "heard_by" not in second
        first = _wake_events(tmp_path)[0]
        assert (first["heard"], first["trusted"], first["outcome"]) == (False, False, "rejected")
        assert first["score"] == 1.0 and first["head"] == "reachy" and first["asleep"] is False
        assert not handler.started.is_set()
        assert not runtime.mark_false_wake(by="voice")  # he never woke, so there is no false wake to mark
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_confirmed_wake_records_its_name_check(tmp_path: Path) -> None:
    """The fire's record joins its name check: heard, not merely trusted."""

    async def fast(_audio: AudioFrame) -> str:
        return "Richie."

    async def accurate(_audio: AudioFrame) -> str:
        return ""

    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
    )
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime.set_capture_barrier_provider(lambda: 2)
    try:
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)
        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
        await asyncio.wait_for(handler.started.wait(), timeout=3.0)

        [wake] = [event for event in _wake_events(tmp_path) if event["kind"] == "wake"]
        assert (wake["heard"], wake["trusted"]) == (True, False)
        assert wake["heard_by"] == "fast" and wake["window_s"] > 0 and "after_rejected_s" not in wake
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_wake_nobody_meant_is_marked_and_its_conversation_closes(tmp_path: Path) -> None:
    """From the phone the latest wake is marked false and its conversation ends; a sleep soon after is noted."""

    async def fast(_audio: AudioFrame) -> str:
        return "Richie."

    async def accurate(_audio: AudioFrame) -> str:
        return ""

    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        request_transcriber=accurate,
        name_check_transcriber=fast,
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
    )
    bare = HybridRuntime(lambda: FakeHandler())
    runtime._REQUEST_CLIP_START_S = 0.1
    runtime.set_capture_barrier_provider(lambda: 2)
    try:
        assert not runtime.mark_false_wake(by="app")  # no wake yet
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)
        await runtime.handle_frame((16000, np.full(1280, 222, dtype=np.int16)), capture_sequence=2)
        for _ in range(300):
            if runtime.mode is RuntimeMode.CLOUD_CONVERSATION:
                break
            await asyncio.sleep(0.01)

        assert runtime.mark_false_wake(by="app", close=True)
        assert runtime._close_requested is not None and runtime._close_requested[0] == "false_wake"
        runtime.request_close("go_to_sleep")
        assert not bare.mark_false_wake(by="app")

        [wake] = [event for event in _wake_events(tmp_path) if event["kind"] == "wake"]
        assert (wake["said"], wake["by"]) == ("not_called", "app")
        assert 0 <= wake["slept_after_s"] <= 60
    finally:
        await runtime.close()
        await bare.close()


@pytest.mark.asyncio
async def test_missed_calls_are_marked_from_now_and_need_wake_clips(tmp_path: Path) -> None:
    """From the phone, the minute before now is kept as a missed call; without wake clips nothing can be."""
    runtime = HybridRuntime(
        lambda: FakeHandler(),
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
    )
    bare = HybridRuntime(lambda: FakeHandler())
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        await runtime.handle_frame((16000, np.full(1280, 111, dtype=np.int16)), capture_sequence=1)

        assert runtime.mark_missed(by="app", who="eduardo@example.com")
        assert not bare.mark_missed(by="app")

        [missed] = _wake_events(tmp_path)
        assert (missed["kind"], missed["by"], missed["who"]) == ("missed", "app", "eduardo@example.com")
        assert missed["clip"] is not None
    finally:
        await runtime.close()
        await bare.close()


@pytest.mark.asyncio
async def test_a_recording_of_the_name_holds_wakes_and_returns_the_voice(tmp_path: Path) -> None:
    """While someone records their call, hearing the name wakes nobody; the take ends after a short pause."""
    handler = FakeHandler()
    runtime = HybridRuntime(
        lambda: handler,
        acoustic_wake_detector=OpenWakeWordDetector(AcousticScoreModel()),
        wake_clips=WakeClipRecorder(tmp_path, keep_days=14),
    )
    runtime._NAME_TAKE_POLL_S = 0.01
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        await runtime.handle_frame((16000, np.full(1280, 1, dtype=np.int16)), capture_sequence=1)
        take = asyncio.create_task(runtime.record_name(wait_s=2.0))
        await asyncio.sleep(0.02)
        for value, frames in ((1, 5), (222, 8), (1, 12)):
            for _ in range(frames):
                await runtime.handle_frame((16000, np.full(1280, value, dtype=np.int16)), capture_sequence=1)
        recorded = await asyncio.wait_for(take, timeout=3.0)

        assert recorded is not None and recorded[0] == 16000
        assert 222 in set(recorded[1].tolist())
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT and not handler.started.is_set()
        assert await runtime.record_name(wait_s=0.0) is not None  # held wakes are released afterwards
    finally:
        await runtime.close()


async def _answer_a_question(game: bool, cloud: Any, hints: list[str]) -> tuple[list[str], list[str]]:
    """Ask a question whose answer is awaited (a game's when ``game``) and say "Pluto"; return answers and local calls."""
    handler = FakeHandler()
    spoken: list[str] = []
    answers: list[str] = []
    local: list[str] = []

    async def answer(text: str) -> _QuickReply:
        answers.append(text)
        return _QuickReply("¡Correcto!")

    async def quick(_text: str) -> _QuickReply:
        runtime.expect_answer(answer, "es", game=game)
        return _QuickReply("¿Qué planeta?")

    async def accurate(_audio: AudioFrame, *, language: str = "") -> str:
        local.append(language)
        return "Pluton"

    runtime = _answering_runtime(handler, spoken, [], quick, "")
    runtime._request_transcriber = accurate
    runtime._game_transcriber = cloud
    runtime.set_answer_hints(hints)
    try:
        assert await runtime.activate("keyboard", addressed_text="juguemos")
        await _eventually(lambda: runtime._request_clip is not None)
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await _eventually(lambda: spoken == ["¿Qué planeta?", "¡Correcto!"])
    finally:
        await runtime.close()
    return answers, local


@pytest.mark.asyncio
async def test_a_game_answer_is_heard_by_the_cloud_game_model_with_the_game_words() -> None:
    """A game's awaited answer goes to the cloud game model with its hints; the local model is not asked."""
    seen: list[tuple[int, list[str]]] = []

    async def cloud(audio: AudioFrame, hints: Any) -> str:
        seen.append((audio[1].size, list(hints)))
        return "Pluto"

    answers, local = await _answer_a_question(True, cloud, ["Pluto", "Plutón"])
    assert answers == ["Pluto"] and local == []
    assert seen and seen[0][0] > 0 and seen[0][1] == ["Pluto", "Plutón"]


@pytest.mark.asyncio
async def test_a_game_answer_falls_back_to_the_local_model_when_the_cloud_fails() -> None:
    """An error (or a slow reply) from the cloud game model leaves the answer to the local model."""

    async def cloud(audio: AudioFrame, hints: Any) -> str:
        raise httpx.ConnectError("no network")

    answers, local = await _answer_a_question(True, cloud, [])
    assert answers == ["Pluton"] and local == [""]


@pytest.mark.asyncio
async def test_an_answer_outside_a_game_never_goes_to_the_cloud_game_model() -> None:
    """Everyday answers (a dinner booking, who to send a photo to) stay on the local model."""
    called: list[str] = []

    async def cloud(audio: AudioFrame, hints: Any) -> str:
        called.append("cloud")
        return "Pluto"

    answers, local = await _answer_a_question(False, cloud, ["Pluto"])
    assert answers == ["Pluton"] and local == [""] and called == []


@pytest.mark.asyncio
async def test_the_intercom_takes_the_room_and_holds_every_activation() -> None:
    """While the intercom is open the mic goes only to the phone, and nothing (keyboard, wake) activates him."""
    handler = FakeHandler()
    heard: list[Any] = []
    runtime = HybridRuntime(lambda: handler)
    try:
        assert await runtime.open_intercom(heard.append) == ""
        await runtime.handle_frame((16_000, _SPEECH), capture_sequence=1)
        assert len(heard) == 1 and heard[0][0] == 16_000
        assert runtime._ambient_buffer.snapshot()[1].size == 0, "nothing is kept for the wake word or the transcript"
        assert not await runtime.activate("keyboard")
        assert await runtime.open_intercom(lambda _frame: None) == "Someone else is already connected."
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT and not handler.started.is_set()

        runtime.close_intercom(heard.append)
        await runtime.handle_frame((16_000, _SPEECH), capture_sequence=2)
        assert len(heard) == 1
        assert await runtime.activate("keyboard")
        await handler.started.wait()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_voice_recognition_hears_the_room_but_not_the_intercom() -> None:
    """Every microphone frame reaches the voice tap, except while the intercom has the room."""
    handler = FakeHandler()
    voice: list[Any] = []
    runtime = HybridRuntime(lambda: handler)
    try:
        runtime.set_voice_tap(voice.append)
        await runtime.handle_frame((16_000, _SPEECH), capture_sequence=1)
        assert len(voice) == 1 and voice[0][0] == 16_000
        assert await runtime.open_intercom(lambda _frame: None) == ""
        await runtime.handle_frame((16_000, _SPEECH), capture_sequence=2)
        assert len(voice) == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_opening_the_intercom_ends_the_conversation() -> None:
    """A conversation under way closes so the phone can listen (his conversation pauses while connected)."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler)
    try:
        assert await runtime.activate("keyboard")
        await handler.started.wait()
        assert await runtime.open_intercom(lambda _frame: None) == ""
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert handler.shutdown_calls == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_talking_through_the_intercom_chimes_then_plays_the_voice() -> None:
    """Each talk starts with the chime, then the phone's voice plays from Reachy at 16 kHz."""
    from reachy_mini_conversation_app.intercom import chime

    runtime = HybridRuntime(lambda: FakeHandler())

    def tap(_frame: Any) -> None:
        return None

    async def voice():  # type: ignore[no-untyped-def]
        for _ in range(2):
            yield np.full(160, 1_000, dtype=np.int16)

    try:
        assert await runtime.open_intercom(tap) == ""
        await runtime.play_intercom(tap, voice())
        played = [await runtime.emit() for _ in range(3)]
        assert all(isinstance(output, tuple) and output[0] == 16_000 for output in played)
        assert np.array_equal(played[0][1], chime())  # type: ignore[index]
        assert [len(output[1]) for output in played[1:]] == [160, 160]  # type: ignore[index]

        runtime.close_intercom(tap)
        await runtime.play_intercom(tap, voice())
        assert not runtime._local_output, "a closed intercom plays nothing"
    finally:
        await runtime.close()


class GatedHandler(FakeHandler):
    """A provider that, like Gemini Live, can connect first and send its context once released."""

    def __init__(self) -> None:
        """Initialize a provider fake that records when its context is sent."""
        super().__init__()
        self.gate: asyncio.Event | None = None
        self.request_replay = False

    def hold_context(self) -> None:
        """Connect now, send the context later."""
        self.gate = asyncio.Event()

    def release_context(self) -> None:
        """Let the context go."""
        if self.gate is not None:
            self.gate.set()

    async def start_up(self) -> None:
        """Connect, wait for the context, send it, then stay alive."""
        self.events.append("start")
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        self.events.append(f"seeded:{self.get_initial_context()}")
        await self.stop_requested.wait()

    async def shutdown(self) -> None:
        """Wake a start_up still waiting for its context, as Gemini Live does."""
        self.release_context()
        await super().shutdown()


class RecordingRouter(ActivationRouter):
    """A pre-router that answers at once and records when it was asked."""

    def __init__(self, decision: ActivationDecision, log: list[str]) -> None:
        """Keep the canned decision and the shared log."""
        super().__init__(api_key="test", client=MagicMock())
        self._decision = decision
        self._log = log

    async def route(self, addressed_text: str) -> ActivationDecision:
        """Record the call and return the canned decision."""
        self._log.append("route")
        return self._decision


def _wake_request_runtime(
    handler: FakeHandler,
    *,
    quick: Callable[[str], Awaitable[_QuickReply | None]],
    log: list[str],
    thinking: list[bool],
    router: ActivationRouter | None = None,
) -> HybridRuntime:
    async def transcribe_request(_frame: AudioFrame) -> str:
        # The connection is opened (but its context held) while the request is still being transcribed.
        await asyncio.wait_for(handler.started.wait(), timeout=2.0)
        if router is not None:
            for _ in range(200):  # and the pre-router is asked meanwhile
                if "route" in log:
                    break
                await asyncio.sleep(0.01)
        log.append("transcribed")
        return "is Taiwan in the UN"

    processor = _processor_with_open_wake_segment("Reachy")
    factory_calls: list[int] = []

    def factory() -> FakeHandler:
        factory_calls.append(1)
        log.append("factory")
        return handler

    runtime = HybridRuntime(
        factory,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        activation_router=router,
        thinking_observer=thinking.append,
        prewarm_connection=True,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    return runtime


async def _say_request(runtime: HybridRuntime) -> asyncio.Task[bool]:
    activation = asyncio.create_task(runtime.activate("acoustic_wake"))
    await wait_until(lambda: runtime.mode is RuntimeMode.LOCAL_COMMAND)
    speech = np.full(1_600, 3_000, dtype=np.int16)
    silence = np.zeros(1_600, dtype=np.int16)
    for sequence, audio in enumerate([speech] * 10 + [silence] * 10, start=2):
        await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
    return activation


@pytest.mark.asyncio
async def test_the_conversation_connects_while_the_request_is_transcribed_and_sends_its_context_once_open() -> None:
    """2026-12-09: the handshake and the pre-router waited for the transcription; now they overlap it."""
    log: list[str] = []
    thinking: list[bool] = []

    async def quick(_text: str) -> _QuickReply | None:
        return None  # for the conversation

    handler = GatedHandler()
    router = RecordingRouter(ActivationDecision(young_child=True), log)
    runtime = _wake_request_runtime(handler, quick=quick, log=log, thinking=thinking, router=router)
    try:
        activation = await _say_request(runtime)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await wait_until(lambda: any(event.startswith("seeded:") for event in handler.events))

        assert log == ["factory", "route", "transcribed"], "connecting and routing both start before the text"
        assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
        seeded = next(event for event in handler.events if event.startswith("seeded:"))
        assert "Audience note" in seeded, "the pre-router's hint still reaches the context"
        assert 'heard the request as: "is Taiwan in the UN"' in seeded
        assert handler.events.count("start") == 1, "the early connection is the conversation's"
        assert handler.request_replay, "Gemini hearing the request again keeps the thinking tilt going"
        assert thinking == [True], "the tilt starts when the speaker stops"
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_provider_sent_the_request_as_text_is_not_promised_a_recording() -> None:
    """GPT-Live over WebRTC gets only the text, yet was told to go by a recording that never came."""

    async def quick(_text: str) -> _QuickReply | None:
        return None  # for the conversation

    class TextOnlyHandler(GatedHandler):
        supports_burst_audio_replay = False

    handler = TextOnlyHandler()
    runtime = _wake_request_runtime(
        handler, quick=quick, log=[], thinking=[], router=RecordingRouter(ActivationDecision(young_child=True), [])
    )
    try:
        activation = await _say_request(runtime)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await wait_until(lambda: any(event.startswith("seeded:") for event in handler.events))

        assert "recording of the request" not in handler.get_initial_context()
        assert not handler.request_replay
        handler.set_connected(True)
        await wait_until(lambda: handler.say_texts == ["is Taiwan in the UN"])
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_an_early_connection_is_closed_when_a_quick_command_handles_the_request() -> None:
    """A request that never reaches the conversation closes the connection opened for it, context unsent."""
    log: list[str] = []
    thinking: list[bool] = []

    async def quick(_text: str) -> _QuickReply | None:
        return _QuickReply(None)

    handler = GatedHandler()
    runtime = _wake_request_runtime(handler, quick=quick, log=log, thinking=thinking)
    try:
        activation = await _say_request(runtime)
        assert await asyncio.wait_for(activation, timeout=5.0)
        await wait_until(lambda: handler.shutdown_calls == 1)

        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
        assert not any(event.startswith("seeded:") for event in handler.events)
        assert handler._clear_queue is None, "an unused connection never flushes the quick command's reply"
        assert thinking == [True, False]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_failed_early_connection_opens_the_conversation_the_usual_way() -> None:
    """When the early connection fails before the conversation opens, a fresh provider takes its place."""
    handlers: list[GatedHandler] = []

    async def quick(_text: str) -> _QuickReply | None:
        return None

    async def transcribe_request(_frame: AudioFrame) -> str:
        await wait_until(lambda: bool(handlers) and handlers[0].started.is_set())
        await asyncio.sleep(0.01)
        return "is Taiwan in the UN"

    def factory() -> FakeHandler:
        handler = GatedHandler()
        handler.fail_start = not handlers  # only the early connection fails

        async def failing_start() -> None:
            handler.events.append("start")
            handler.started.set()
            raise RuntimeError("provider setup sentinel")

        if handler.fail_start:
            handler.start_up = failing_start  # type: ignore[method-assign]
        handlers.append(handler)
        return handler

    processor = _processor_with_open_wake_segment("Reachy")
    runtime = HybridRuntime(
        factory,
        context_processor=processor,
        local_processing_close_callback=processor.close,
        quick_commands=quick,
        request_transcriber=transcribe_request,
        prewarm_connection=True,
        wake_followup_timeout_s=0.2,
    )
    runtime.set_capture_barrier_provider(lambda: 1)
    try:
        activation = await _say_request(runtime)
        assert await asyncio.wait_for(activation, timeout=5.0)
        assert len(handlers) == 2
        await wait_until(lambda: any(event.startswith("seeded:") for event in handlers[1].events))
        assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
        assert runtime._active_handler is handlers[1]
        await wait_until(lambda: handlers[0].shutdown_calls == 1)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_note_reaches_the_open_conversation_only() -> None:
    """A timer going off is told to the open conversation; with none open, the caller announces it instead."""
    handler = FakeHandler()
    runtime = HybridRuntime(lambda: handler, inactivity_timeout_s=60, clock=FakeClock())
    assert not await runtime.tell_conversation("[timer went off]")

    assert await runtime.activate()
    handler.set_connected(True)
    assert await runtime.tell_conversation("[timer went off]")
    assert handler.say_texts[-1] == "[timer went off]"
    await runtime.close()


@pytest.mark.asyncio
async def test_announcement_open_on_reply_opens_conversation_with_announcement_context() -> None:
    """When an announcement sets open_on_reply, speaking opens a conversation seeded with what Reachy announced."""
    handler = FakeHandler()
    spoken: list[str] = []
    acknowledged: list[str] = []
    quick_calls: list[str] = []

    async def quick(text: str) -> _QuickReply:
        quick_calls.append(text)
        return _QuickReply("should not intercept awaited reply")

    runtime = _answering_runtime(handler, spoken, acknowledged, quick, "súbelo un poco más")
    runtime._assert_owner_loop()
    try:
        runtime.request_announcement(
            "Ya está instalado; dime si me oyes bajito.",
            "es",
            open_on_reply=True,
            listen_s=2.0,
        )
        await _eventually(lambda: spoken == ["Ya está instalado; dime si me oyes bajito."])
        await _eventually(lambda: runtime._request_clip is not None)
        assert acknowledged[-2:] == ["announcement", "awaited_answer"]
        speech = np.full(1_600, 3_000, dtype=np.int16)
        silence = np.zeros(1_600, dtype=np.int16)
        for sequence, audio in enumerate([speech] * 5 + [silence] * 10, start=2):
            await runtime.handle_frame((16_000, audio), capture_sequence=sequence)
        await asyncio.wait_for(handler.started.wait(), timeout=3.0)
        assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
        assert quick_calls == []
        context = handler.get_initial_context()
        assert "Ya está instalado; dime si me oyes bajito." in context
        assert "replying to that announcement" in context
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_announcement_open_on_reply_closes_quietly_on_silence() -> None:
    """An open_on_reply announcement that gets silence returns to ambient without starting a cloud session."""
    handler = FakeHandler()
    spoken: list[str] = []
    acknowledged: list[str] = []

    async def quick(_text: str) -> None:
        return None

    runtime = _answering_runtime(handler, spoken, acknowledged, quick, "")
    runtime._assert_owner_loop()
    try:
        runtime.request_announcement("Ya está instalado.", "es", open_on_reply=True, listen_s=0.2)
        await _eventually(lambda: spoken == ["Ya está instalado."])
        await _eventually(lambda: "awaited_answer" in acknowledged)
        await _eventually(lambda: runtime._request_clip is None and runtime.mode is RuntimeMode.LOCAL_AMBIENT)
        assert not handler.started.is_set()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_prewarm_waits_for_second_look_and_skips_unconfirmed_wake() -> None:
    """When second_look rejects a false wake, prewarm must never start the cloud provider."""
    runtime, _orig_handler, _acknowledged, _listening, _looked = _runtime_for_a_second_look(lambda _m, _n: False)
    gated = GatedHandler()
    runtime._handler_factory = lambda: gated
    runtime._prewarm_connection = True
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert not gated.started.is_set()
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_prewarm_skips_trusted_unnamed_wake_when_dropped() -> None:
    """An unconfirmed trusted_unnamed wake must not pre-connect a billed session before a real request appears."""
    runtime, _orig_handler, _acknowledged, _listening, _asked = _runtime_with_wake_audio("", "", asleep=False)
    gated = GatedHandler()
    runtime._handler_factory = lambda: gated
    runtime._prewarm_connection = True
    runtime._wake_score = 0.99
    runtime._wake_name_audio = (16_000, np.full(16_000, 3_000, dtype=np.int16))
    runtime._request_clip_queued = [(16_000, np.zeros(16_000, dtype=np.int16))]
    try:
        assert not await asyncio.wait_for(runtime.activate("acoustic_wake"), timeout=3.0)
        assert not gated.started.is_set()
        assert runtime.mode is RuntimeMode.LOCAL_AMBIENT
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_an_opening_note_has_reachy_speak_first_without_commands() -> None:
    """A hat put on him wakes him and opens with its note, even asleep; quick commands never see the note."""
    handler = FakeHandler()
    handler.say = AsyncMock()
    spoken: list[str] = []
    seen: list[str] = []
    runtime = _quick_runtime(_QuickReply("Hecho."), handler, spoken, seen)
    runtime.set_asleep(True)
    runtime._activation_router = router = MagicMock()

    assert await runtime.activate("hat", opening_note="[Greet them in character.]")
    await handler.started.wait()
    handler.set_connected(True)
    await wait_until(lambda: handler.say.await_count == 1)

    handler.say.assert_awaited_once_with("[Greet them in character.]")
    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert not runtime.asleep
    assert seen == [] and spoken == []
    router.route.assert_not_called()
    await runtime.close()


@pytest.mark.asyncio
async def test_an_opening_sound_plays_while_the_provider_connects() -> None:
    """A hat's sting covers the connection; what the microphone heard of it never reaches the provider."""
    handler = GatedHandler()
    handler.say = AsyncMock()
    runtime = _quick_runtime(None, handler, [], [])
    runtime._prewarm_connection = True
    runtime.set_capture_barrier_provider(lambda: 0)
    sting = (16_000, np.full(4_800, 1_000, dtype=np.int16))  # 0.3 s

    opening = asyncio.create_task(runtime.activate("hat", opening_note="[Greet them.]", opening_sound=sting))
    await asyncio.wait_for(handler.started.wait(), 0.2)
    played = await asyncio.wait_for(runtime.emit(), 0.2)
    assert isinstance(played, tuple) and played[1] is sting[1]
    assert runtime.mode is RuntimeMode.LOCAL_COMMAND
    await runtime.handle_frame((16_000, np.full(320, 1_000, dtype=np.int16)), capture_sequence=1)
    assert runtime._postactivation_frames

    assert await asyncio.wait_for(opening, 2.0)
    assert runtime.mode is RuntimeMode.CLOUD_CONVERSATION
    assert not runtime._postactivation_frames
    handler.set_connected(True)
    await wait_until(lambda: handler.say.await_count == 1)
    handler.say.assert_awaited_once_with("[Greet them.]")
    await runtime.close()
