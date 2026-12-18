"""Bidirectional local audio stream with optional web settings UI.

If the selected backend is missing its required API key, a settings page is
served via the Reachy Mini Apps settings server so users can configure it.
"""

import time
import asyncio
import logging
import itertools
import threading
from typing import TYPE_CHECKING, Any, List, TypeVar, Optional, cast
from pathlib import Path
from collections import deque
from collections.abc import Mapping, Callable, Coroutine

import numpy as np

from reachy_mini import ReachyMini
from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini.media.media_manager import MediaBackend
from reachy_mini_conversation_app.config import (
    HF_BACKEND,
    LOCKED_PROFILE,
    GESTURES_LEVELS,
    HF_REALTIME_WS_URL_ENV,
    HF_LOCAL_CONNECTION_MODE,
    HF_DEPLOYED_CONNECTION_MODE,
    config,
    get_default_voice,
    get_hf_session_url,
    set_custom_profile,
    get_hf_direct_ws_url,
    build_hf_direct_ws_url,
    has_hf_realtime_target,
    parse_hf_direct_target,
    normalize_gestures_level,
    refresh_available_voices,
    get_hf_connection_selection,
    refresh_runtime_config_from_env,
)
from reachy_mini_conversation_app.prompts import get_session_voice, get_session_language, get_session_instructions
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_float32
from reachy_mini_conversation_app.rfid_routes import RfidController, register_rfid_methods
from reachy_mini_conversation_app.memory_routes import register_memory_methods
from reachy_mini_conversation_app.profile_store import canonical_profile_name
from reachy_mini_conversation_app.vision_routes import register_vision_methods
from reachy_mini_conversation_app.voice_catalog import REACHY_VOICE
from reachy_mini_conversation_app.profile_voices import write_profile_voice_override
from reachy_mini_conversation_app.settings_store import (
    AppSettings,
    update_settings,
    apply_settings_to_runtime,
    load_settings_into_runtime,
)
from reachy_mini_conversation_app.language_routes import LanguageScope, register_language_methods
from reachy_mini_conversation_app.startup_settings import read_startup_settings, write_startup_settings
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, initialize_tools
from reachy_mini_conversation_app.nfc_daemon_client import NO_BOARD
from reachy_mini_conversation_app.tool_space_routes import register_tool_space_methods
from reachy_mini_conversation_app.personality_routes import (
    build_personality_ops,
    register_personality_methods,
)
from reachy_mini_conversation_app.profile_tool_routes import register_profile_tool_methods
from reachy_mini_conversation_app.audio.startup_config import apply_audio_startup_config
from reachy_mini_conversation_app.conversation_handler import (
    FINISH_SPEAKING_TIMEOUT_S,
    VADStatus,
    AudioFrame,
    ConversationHandler,
)


try:
    # FastAPI is provided by the Reachy Mini Apps runtime
    from fastapi import FastAPI, Response
    from pydantic import BaseModel
    from fastapi.responses import FileResponse
    from starlette.staticfiles import StaticFiles
except Exception:  # pragma: no cover - only loaded when settings_app is used
    FastAPI = object  # type: ignore
    FileResponse = object  # type: ignore
    StaticFiles = object  # type: ignore
    BaseModel = object  # type: ignore

if TYPE_CHECKING:
    from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler


logger = logging.getLogger(__name__)
ResultT = TypeVar("ResultT")


def _detach_framework_root_routes(app: "FastAPI") -> None:
    """Strip framework routes that would shadow the settings UI."""
    routes = getattr(app, "router", None)
    routes = getattr(routes, "routes", None) if routes else getattr(app, "routes", None)
    if routes is None:
        return
    survivors = []
    for route in routes:
        path = getattr(route, "path", None)
        is_catch_all = isinstance(path, str) and path.startswith("/{") and path.endswith(":path}")
        if path in ("/", "/static") or is_catch_all:
            logger.debug("detaching framework-provided route %r (%s)", path, type(route).__name__)
            continue
        survivors.append(route)
    routes[:] = survivors


LOCAL_PLAYER_BACKEND = (
    getattr(MediaBackend, "LOCAL", None)
    or getattr(MediaBackend, "GSTREAMER", None)
    or getattr(MediaBackend, "DEFAULT", None)
)

HandlerFactory = Callable[[], ConversationHandler]

LEGACY_STARTUP_ENV_NAMES = (
    "REACHY_MINI_CUSTOM_PROFILE",
    "REACHY_MINI_VOICE_OVERRIDE",
)
BACKEND_RETRY_DELAY_SECONDS = 5.0
CONVERSATION_HISTORY_LIMIT = 200  # events, about 100 exchanges
PLAYBACK_LEAD_SECONDS = 0.1  # paced chunks reach the SDK this far ahead of their slot


class LocalStream:
    """LocalStream using Reachy Mini's recorder/player."""

    def __init__(
        self,
        handler: ConversationHandler,
        robot: ReachyMini,
        *,
        settings_app: Optional[FastAPI] = None,
        instance_path: Optional[str] = None,
        handler_factory: HandlerFactory | None = None,
        startup_accessory_personality: Optional[str] = None,
        tool_deps: ToolDependencies | None = None,
        camera_forced_off: bool = False,
    ):
        """Initialize the stream with a realtime handler and pipelines.

        - ``settings_app``: the Reachy Mini Apps FastAPI to attach settings endpoints.
        - ``instance_path``: directory where per-instance ``.env`` should be stored.
        - ``handler_factory``: builds a fresh handler for the currently selected backend.
        - ``startup_accessory_personality``: the personality the app started as
          because an accessory was already on the reader.
        - ``tool_deps``: live tool dependencies, so vision.* can toggle the camera.
        """
        self._robot = robot
        self._stop_event = asyncio.Event()
        self._playback_flush_lock = asyncio.Lock()
        self._playback_clock = 0.0  # monotonic end of audio pushed to the SDK
        self._restart_requested = asyncio.Event()
        self._resume_robotic: tuple[str, str] | None = None
        self._tasks: List[asyncio.Task[None]] = []
        self._handler_factory = handler_factory
        self._settings_app: Optional[FastAPI] = settings_app
        self._instance_path: Optional[str] = instance_path
        self._tool_deps = tool_deps
        self._camera_forced_off = camera_forced_off
        self._settings_initialized = False
        self._asyncio_loop = None
        self._mic_muted = False  # mic starts live; the UI toggles it via the settings API
        self._audio_warming_up = False
        self._backend_connection_state = "not_started"
        self._backend_error: str | None = None
        self._backend_retry_delay = BACKEND_RETRY_DELAY_SECONDS
        # JSON-RPC control surface (mounted at /rpc in _init_settings_ui_if_needed).
        # Notifications (conversation.turn/phase/transcript/latency/activity) are pushed
        # here from activity, transcripts and latencies. Survives handler rebuilds (mounted once).
        self._rpc: Optional[JsonRpcServer] = None
        self._last_turn_state: Optional[str] = None
        # This run's final transcripts and latencies, replayed by conversation.history so a page
        # opened mid-conversation shows earlier turns. In memory only: gone when the app stops.
        self._conversation_history: deque[dict[str, object]] = deque(maxlen=CONVERSATION_HISTORY_LIMIT)
        # Seeded from the wall clock so a restarted app's events sort after those an open page has seen.
        self._conversation_seq = itertools.count(int(time.time() * 1000))
        # Per-role throttle timestamps for conversation.level (orb audio meter).
        self._last_level_emit: dict[str, float] = {}
        # NFC accessory reader, started with the JSON-RPC surface. Set before
        # _install_handler so the first install can inject it like any later one.
        self._rfid_controller: Optional[RfidController] = None
        self._startup_accessory_personality = startup_accessory_personality
        self._install_handler(handler)

    def _install_handler(self, handler: ConversationHandler) -> None:
        """Set the active handler and wire LocalStream-owned helpers into it."""
        self.handler = handler
        self.handler._clear_queue = self.clear_audio_queue
        self._inject_rfid_into_handler()
        self._attach_observers_to_handler()

    def _inject_rfid_into_handler(self) -> None:
        """Hand the NFC reader to the active handler's tool dependencies."""
        deps = getattr(self.handler, "deps", None)
        if self._rfid_controller is not None and deps is not None:
            deps.nfc_client = self._rfid_controller.client

    def _attach_observers_to_handler(self) -> None:
        """Wire the handler's activity, transcript and latency observers to JSON-RPC pushes."""
        setter = getattr(self.handler, "set_activity_observer", None)
        if callable(setter):
            setter(self._dispatch_activity)
        transcript_setter = getattr(self.handler, "set_transcript_observer", None)
        if callable(transcript_setter):
            transcript_setter(self._dispatch_transcript)
        latency_setter = getattr(self.handler, "set_latency_observer", None)
        if callable(latency_setter):
            latency_setter(self._dispatch_latency)

        self.handler.set_vad_observer(self._dispatch_vad)

    def _dispatch_vad(self, status: VADStatus) -> None:
        if self._rpc is not None:
            self._rpc.broadcast_threadsafe("conversation.vad", dict(status))

    def _dispatch_transcript(self, role: str, text: str, final: bool) -> None:
        """Push a conversation.transcript notification, recording final ones in the history."""
        params: dict[str, object] = {"role": role, "text": text, "final": final}
        if final:
            self._publish_conversation_event("conversation.transcript", params)
        elif self._rpc is not None:
            self._rpc.broadcast_threadsafe("conversation.transcript", params)

    def _dispatch_latency(self, latency: dict[str, int | str | None]) -> None:
        """Push a conversation.latency notification and record it in the history."""
        self._publish_conversation_event("conversation.latency", latency)

    def _publish_conversation_event(self, method: str, params: Mapping[str, object]) -> None:
        """Record one event in this run's history, then push it with its sequence number."""
        event_params = {**params, "seq": next(self._conversation_seq)}
        self._conversation_history.append({"method": method, "params": event_params})
        if self._rpc is not None:
            self._rpc.broadcast_threadsafe(method, event_params)

    # Audio level meter for the client orb. RMS is scaled into a visible 0..1
    # range and capped to ~15 Hz so it stays light on the DataChannel.
    _LEVEL_INTERVAL_S = 1.0 / 15.0
    _LEVEL_GAIN = 6.0

    def _emit_level(self, role: str, frame: Any) -> None:
        """Emit a throttled conversation.level (RMS) for ``role`` (user/assistant)."""
        if self._rpc is None:
            return
        now = time.monotonic()
        if now - self._last_level_emit.get(role, 0.0) < self._LEVEL_INTERVAL_S:
            return
        self._last_level_emit[role] = now
        try:
            samples = audio_to_float32(frame)
            rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
        except Exception:
            return
        level = max(0.0, min(1.0, rms * self._LEVEL_GAIN))
        self._rpc.broadcast_threadsafe("conversation.level", {"role": role, "rms": round(level, 3)})

    # Map backend activity reasons to the orb's turn states (mirrors the old
    # browser orb's mapActivityToState so the orb reliably reaches listening/
    # thinking/speaking across the reasons the HF handler actually emits).
    # Transcript text is delivered separately via the transcript observer.
    _REASON_TO_TURN = {
        "user_speech_started": "listening",
        "user_transcription_delta": "listening",
        "user_speech_stopped": "thinking",
        "user_transcription_completed": "thinking",
        "response_created": "thinking",
        "tool_call_received": "thinking",
        "tool_result_ready": "thinking",
        "assistant_audio_delta": "speaking",
        "assistant_transcript_done": "ready",
    }

    def _dispatch_activity(self, reason: str) -> None:
        """Fan one activity reason out to JSON-RPC clients."""
        if self._rpc is not None:
            # Raw reason (the browser orb maps it exactly like the old SSE feed)...
            self._rpc.broadcast_threadsafe("conversation.activity", {"reason": reason})
            # ...plus a semantic turn state for clients without that mapping (mobile).
            state = self._REASON_TO_TURN.get(reason)
            if state and state != self._last_turn_state:
                self._last_turn_state = state
                self._rpc.broadcast_threadsafe("conversation.turn", {"state": state})

    def notify_personality(self, profile: Optional[str]) -> None:
        """Push a conversation.personality notification to JSON-RPC clients."""
        if self._rpc is not None:
            self._rpc.broadcast_threadsafe(
                "conversation.personality",
                {"profile": canonical_profile_name(profile)},
            )

    def emit_phase(self, phase: str, reason: Optional[str] = None) -> None:
        """Push a conversation.phase notification to JSON-RPC clients."""
        if self._rpc is not None:
            self._rpc.broadcast_threadsafe("conversation.phase", {"phase": phase, "reason": reason})

    def seconds_since_activity(self) -> float:
        """Seconds since the live handler last saw conversation activity."""
        return time.monotonic() - self.handler.last_activity_time

    def _backend_connected(self) -> bool:
        """Return whether the active handler currently has a realtime connection."""
        try:
            handler_state = vars(self.handler)
        except TypeError:
            handler_state = {}
        return handler_state.get("connection") is not None

    def _can_rebuild_handler(self) -> bool:
        """Return whether LocalStream can construct handlers for backend changes."""
        return self._handler_factory is not None

    def _build_handler_for_current_backend(self) -> ConversationHandler:
        """Create and install a fresh handler for the current runtime backend config."""
        if self._handler_factory is None:
            return self.handler
        handler = self._handler_factory()
        self._install_handler(handler)
        return handler

    async def _shutdown_active_handler(self) -> None:
        """Best-effort shutdown for the currently active handler."""
        try:
            await self.handler.shutdown()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug("Active handler shutdown ignored during restart: %s", e)

    def _mark_restart_requested(self, reason: str) -> None:
        """Request a backend restart from a synchronous route handler."""
        logger.info("Backend restart requested: %s", reason)
        self._set_backend_connection_state("connecting")
        loop = self._asyncio_loop
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(self.request_backend_restart(reason), loop)
            return
        self._restart_requested.set()

    async def _run_on_stream_loop(self, coroutine: Coroutine[Any, Any, ResultT], timeout: float = 10.0) -> ResultT:
        """Run a handler coroutine on the stream loop, which owns the realtime socket.

        /rpc handlers run on the settings server's thread and loop. Awaiting the
        handler there writes to the websocket from a second thread while the
        stream loop sends microphone frames, which corrupts the connection.
        """
        loop = self._asyncio_loop
        if loop is None or not loop.is_running():
            coroutine.close()
            raise JsonRpcError("no active session", reason="not_running")
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)
        except TimeoutError as exc:
            raise JsonRpcError("the conversation did not answer in time", reason="timeout") from exc

    async def request_backend_restart(self, reason: str) -> None:
        """Ask the startup loop to rebuild the backend and stop the current handler."""
        self._set_backend_connection_state("connecting")
        # Apply voice is temporary. Carry Robotic through a language reconnect without saving it.
        self._resume_robotic = None
        if reason == "language_changed":
            voice = self.get_current_voice()
            if REACHY_VOICE.fullmatch(voice):
                self._resume_robotic = (canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE), voice)
        self._restart_requested.set()
        await self._shutdown_active_handler()

    async def _sleep_or_restart_requested(self, delay: float) -> None:
        """Sleep for a retry interval, waking early if a restart is requested."""
        if self._restart_requested.is_set():
            return
        try:
            await asyncio.wait_for(self._restart_requested.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass

    @staticmethod
    def _format_backend_error(error: BaseException | str) -> str:
        """Return a compact user-facing backend error string."""
        if isinstance(error, str):
            return error
        message = str(error).strip()
        if message:
            return f"{type(error).__name__}: {message}"
        return type(error).__name__

    def _set_backend_connection_state(self, state: str, error: BaseException | str | None = None) -> None:
        """Update backend connection status exposed through the settings UI."""
        self._backend_connection_state = state
        if error is not None:
            self._backend_error = self._format_backend_error(error)
        elif state != "disconnected":
            self._backend_error = None

    def _backend_connection_status(self) -> dict[str, object]:
        """Return the backend connection state exposed in the settings API."""
        connected = self._backend_connected()
        state = "connected" if connected else self._backend_connection_state
        return {
            "backend_connected": connected,
            "backend_connection_state": state,
            "backend_error": None if connected else self._backend_error,
        }

    def _remove_persisted_env_values(self, env_names: tuple[str, ...]) -> None:
        """Remove keys from the instance `.env` without mutating the current runtime."""
        normalized_names = tuple(sorted({name.strip() for name in env_names if name and name.strip()}))
        if not normalized_names or not self._instance_path:
            return

        env_path = Path(self._instance_path) / ".env"
        if not env_path.exists():
            return

        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
            filtered_lines = [
                line
                for line in lines
                if not any(line.strip().startswith(f"{env_name}=") for env_name in normalized_names)
            ]
            if filtered_lines == lines:
                return

            final_text = "\n".join(filtered_lines)
            if final_text:
                final_text += "\n"
            env_path.write_text(final_text, encoding="utf-8")
            logger.info("Removed %s from %s", ", ".join(normalized_names), env_path)
        except Exception as e:
            logger.warning("Failed to remove %s: %s", ", ".join(normalized_names), e)

    def _save_settings(self, changes: AppSettings) -> None:
        """Persist settings chosen through the UI and apply them right away."""
        update_settings(self._instance_path, changes)
        apply_settings_to_runtime(changes)

    def _persist_hf_direct_connection(self, host: str, port: int) -> None:
        """Persist a direct Hugging Face websocket target."""
        self._save_settings(
            AppSettings(
                hf_connection_mode=HF_LOCAL_CONNECTION_MODE,
                hf_ws_url=build_hf_direct_ws_url(host, port),
            )
        )

    def _persist_hf_allocator_connection(self) -> None:
        """Persist the deployed Hugging Face allocator mode."""
        self._save_settings(AppSettings(hf_connection_mode=HF_DEPLOYED_CONNECTION_MODE))
        # Older installs kept an allocator URL in the instance .env; drop it so
        # the stored mode is what decides.
        self._remove_persisted_env_values(("HF_REALTIME_SESSION_URL",))

    def _apply_setting_with_restart(self, changes: AppSettings, reason: str) -> str:
        """Persist one setting and reconnect the backend so it takes effect."""
        self._save_settings(changes)
        if not self._can_rebuild_handler():
            return "Saved. Restart Reachy Mini Conversation to apply it."
        self._mark_restart_requested(reason)
        return "Saved. Reconnecting the conversation to apply it."

    async def _refresh_instructions(self) -> bool:
        """Push rebuilt instructions to the live session (see memory.clear)."""
        return await self._run_on_stream_loop(self.handler.refresh_instructions())

    def _set_memory_enabled(self, enabled: bool) -> None:
        """Turn long-term memory on or off, for this run and the next ones.

        The prompt builder and the memory tools read the flag live, so the
        caller only has to refresh the session instructions, not reconnect.
        """
        self._save_settings(AppSettings(memory_enabled=enabled))

    def _set_gestures_enabled(self, enabled: bool) -> None:
        """Turn speech-driven gestures on or off, for this run and the next ones.

        The handler reads the flag for every sentence and loads the model after the next reply, so nothing reconnects.
        """
        self._save_settings(AppSettings(gestures_enabled=enabled))

    def _set_gestures_level(self, level: str) -> None:
        """Set how readily the robot gestures, for this run and the next ones; the next sentence uses it."""
        self._save_settings(AppSettings(gestures_level=level))

    def _set_language(self, language: str, scope: LanguageScope) -> str:
        """Save the conversation language for the active personality or all of them, then reconnect."""
        if scope == "profile":
            profile = canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE)
            changes = AppSettings(profile_languages={**config.PROFILE_LANGUAGES, profile: language})
        else:
            changes = AppSettings(language=language, profile_languages={})
        return self._apply_setting_with_restart(changes, "language_changed")

    def _persist_camera_enabled(self, enabled: bool) -> None:
        """Remember the camera switch across restarts."""
        self._save_settings(AppSettings(camera_enabled=enabled))

    def _persist_personality(self, profile: Optional[str]) -> None:
        """Persist the startup personality in instance-local UI settings."""
        if LOCKED_PROFILE is not None:
            return
        selection = (profile or "").strip() or None
        set_custom_profile(selection)
        self._write_startup_personality(selection)

    def _persist_default_personality(self, profile: Optional[str]) -> None:
        """Save the startup personality without making it the running one."""
        if LOCKED_PROFILE is not None:
            return
        self._write_startup_personality((profile or "").strip() or None)

    def _write_startup_personality(self, selection: Optional[str]) -> None:
        """Write the startup personality to instance-local UI settings."""
        if not self._instance_path:
            return
        try:
            write_startup_settings(self._instance_path, profile=selection)
            self._remove_persisted_env_values(LEGACY_STARTUP_ENV_NAMES)
            logger.info("Persisted startup personality settings to %s", Path(self._instance_path))
        except Exception as e:
            logger.warning("Failed to persist startup personality settings: %s", e)

    def _read_persisted_personality(self) -> Optional[str]:
        """Read the saved startup personality from instance-local UI settings."""
        return read_startup_settings(self._instance_path).profile

    async def apply_personality(self, profile: Optional[str]) -> str:
        """Apply a personality by updating config and restarting the active backend."""
        previous_profile = config.REACHY_MINI_CUSTOM_PROFILE
        set_custom_profile(profile)
        try:
            get_session_instructions()
            get_session_voice(default=get_default_voice())
            initialize_tools(force=True)
        except Exception:
            set_custom_profile(previous_profile)
            raise

        self.notify_personality(profile)
        await self.request_backend_restart("personality_changed")
        return "Applied personality and restarting backend."

    def _nfc_status(self) -> dict[str, object]:
        """Summarise the NFC accessory reader for the settings panel.

        Kept cheap: the polling thread already holds a fresh reading, so this
        never waits on the daemon.
        """
        controller = self._rfid_controller
        if controller is None:
            return {"nfc_supported": False, "nfc_connected": False, "nfc_enabled": True, "nfc_error": None}
        status = controller.last_status()
        enabled = status.get("enabled") is not False
        error = status.get("error")
        no_board = status.get("error_code") == NO_BOARD
        return {
            "nfc_supported": bool(status.get("driver_available")),
            "nfc_connected": bool(status.get("connected")),
            "nfc_enabled": enabled,
            # Switched off, the daemon's error only restates that: not a fault.
            "nfc_error": None if no_board or not enabled else error,
        }

    async def get_available_voices(self) -> list[str]:
        """Return the voices available for the Hugging Face backend."""
        return await refresh_available_voices()

    def get_current_voice(self) -> str:
        """Return the active personality's voice, read from the live handler."""
        return self.handler.get_current_voice()

    async def change_voice(self, voice: str) -> str:
        """Change the voice for this session only, without rebuilding the backend.

        The handler drops the pick on the next personality swap, so the
        personality speaks with its own voice again the next time it starts.
        """
        try:
            return await self.handler.change_voice(voice)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("Error changing voice to %r: %s", voice, e)
            return f"Failed to change voice: {e}"

    async def save_voice(self, voice: str) -> str:
        """Change the voice and make it the active personality's own voice."""
        try:
            status = await self.handler.change_voice(voice)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("Error changing voice to %r: %s", voice, e)
            return f"Failed to change voice: {e}"

        # The pick belongs to the personality it was made for, so it survives
        # a swap to an accessory and back, and the next launch.
        try:
            write_profile_voice_override(
                config.REACHY_MINI_CUSTOM_PROFILE,
                self.handler.get_current_voice(),
                config.INSTANCE_PATH,
            )
        except (OSError, RuntimeError, ValueError) as e:
            logger.warning("Failed to persist the voice of the active personality: %s", e)
            raise RuntimeError(f"Voice changed for this session, but could not be saved: {e}") from e
        return status

    def _init_rfid_controller(self, rpc: JsonRpcServer) -> None:
        """Start the NFC accessory reader and expose its rfid.* JSON-RPC methods.

        Placing an accessory on the reader applies the personality its token
        names; the state machine and the polling thread live in rfid_routes.
        """
        controller = RfidController(
            # The app runs one backend, so the live handler always carries the
            # NFC injection methods the controller drives.
            get_handler=lambda: cast("HuggingFaceRealtimeHandler", self.handler),
            get_loop=lambda: self._asyncio_loop,
            robot=self._robot,
            rpc=rpc,
            on_personality_applied=self.notify_personality,
            get_default_personality=self._read_persisted_personality,
            initial_personality=self._startup_accessory_personality,
        )
        register_rfid_methods(rpc, controller)
        self._rfid_controller = controller
        self._inject_rfid_into_handler()
        controller.start()
        logger.info("RFID controller initialized.")

    def _init_settings_ui_if_needed(self) -> None:
        """Attach minimal settings UI to the settings app.

        Always mounts the UI when a settings_app is provided so that users
        see a confirmation message even if the API key is already configured.
        """
        if self._settings_initialized:
            return
        if self._settings_app is None:
            return
        settings_app = self._settings_app

        static_dir = Path(__file__).parent / "static"
        index_file = static_dir / "index.html"
        logger.info("Serving settings UI from %s", static_dir)

        # Framework pre-registers GET / and /static; strip them so our routes aren't shadowed.
        _detach_framework_root_routes(settings_app)

        if hasattr(settings_app, "mount"):
            try:
                settings_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
            except Exception:
                logger.exception("Failed to mount settings UI static assets")
                raise

        def _status_payload() -> dict[str, object]:
            hf_session_url = get_hf_session_url()
            hf_ws_url = get_hf_direct_ws_url()
            hf_direct_host, hf_direct_port = parse_hf_direct_target(hf_ws_url)
            hf_connection_selection = get_hf_connection_selection()
            has_hf_connection = hf_connection_selection.has_target
            backend_connection = self._backend_connection_status()
            return {
                "backend": HF_BACKEND,
                "has_key": has_hf_connection,
                "has_hf_session_url": bool(hf_session_url),
                "has_hf_ws_url": bool(hf_ws_url),
                "has_hf_connection": has_hf_connection,
                "hf_connection_mode": hf_connection_selection.mode,
                "hf_direct_host": hf_direct_host,
                "hf_direct_port": hf_direct_port,
                "can_proceed": has_hf_connection,
                "can_proceed_with_hf": has_hf_connection,
                "requires_restart": not self._can_rebuild_handler(),
                # What the mobile client would otherwise need four more calls for.
                "personality": config.REACHY_MINI_CUSTOM_PROFILE,
                "voice": self.get_current_voice(),
                "language": get_session_language(),
                "memory_enabled": config.MEMORY_ENABLED,
                "local_vad_enabled": config.LOCAL_VAD_ENABLED,
                "local_barge_in_enabled": config.LOCAL_BARGE_IN_ENABLED,
                "gestures_enabled": config.GESTURES_ENABLED,
                "gestures_level": config.GESTURES_LEVEL,
                "vision_enabled": bool(self._tool_deps and self._tool_deps.camera_enabled),
                **backend_connection,
                **self._nfc_status(),
            }

        # GET / -> index.html
        @settings_app.get("/")
        def _root() -> FileResponse:
            return FileResponse(str(index_file))

        # GET /favicon.ico -> optional, avoid noisy 404s on some browsers
        @settings_app.get("/favicon.ico")
        def _favicon() -> Response:
            return Response(status_code=204)

        # ── JSON-RPC control surface (/rpc) ──────────────────────────────
        # The single wire format both the local browser UI and remote WebRTC
        # clients use (the daemon relays it over the DataChannel). Notifications
        # (conversation.turn/phase/transcript/latency/activity) are pushed from activity.
        rpc = JsonRpcServer()

        # SDK isn't marked py.typed, so mypy sees rpc.method as untyped; safe here.
        @rpc.method("conversation.status")  # type: ignore[untyped-decorator]
        def _rpc_status(_params: dict[str, object]) -> dict[str, object]:
            return _status_payload()

        @rpc.method("conversation.say")  # type: ignore[untyped-decorator]
        async def _rpc_say(params: dict[str, object]) -> dict[str, object]:
            text = str(params.get("text", "")).strip()
            if not text:
                raise JsonRpcError("say requires 'text'", reason="invalid_params", code=-32602)
            if not self.handler._is_connected():
                raise JsonRpcError("no active session", reason="not_running")

            async def _interrupt_then_say() -> None:
                await self.handler.interrupt()
                await self.handler.say(text)

            await self._run_on_stream_loop(_interrupt_then_say())
            return {"ok": True}

        @rpc.method("conversation.interrupt")  # type: ignore[untyped-decorator]
        async def _rpc_interrupt(_params: dict[str, object]) -> dict[str, object]:
            if not self.handler._is_connected():
                raise JsonRpcError("no active session", reason="not_running")
            await self._run_on_stream_loop(self.handler.interrupt())
            self._last_turn_state = "listening"
            rpc.broadcast_threadsafe("conversation.turn", {"state": "listening", "reason": "interrupted"})
            return {"ok": True}

        @rpc.method("conversation.history")  # type: ignore[untyped-decorator]
        def _rpc_history(_params: dict[str, object]) -> dict[str, object]:
            return {"events": list(self._conversation_history)}

        @rpc.method("conversation.mic")  # type: ignore[untyped-decorator]
        def _rpc_mic(params: dict[str, object]) -> dict[str, object]:
            if "muted" in params:
                self._mic_muted = bool(params["muted"])
                logger.info("Microphone %s via /rpc", "muted" if self._mic_muted else "unmuted")
            return {"muted": self._mic_muted}

        @rpc.method("backend.config")  # type: ignore[untyped-decorator]
        def _rpc_backend_config(params: dict[str, object]) -> dict[str, object]:
            hf_selection = get_hf_connection_selection()
            hf_mode = str(params.get("hf_mode") or hf_selection.mode).strip().lower()
            if hf_mode == HF_LOCAL_CONNECTION_MODE:
                existing_host, existing_port = parse_hf_direct_target(hf_selection.direct_ws_url)
                host = str(params.get("hf_host") or "").strip() or existing_host or ""
                if not host:
                    raise JsonRpcError("Hugging Face host required", reason="empty_hf_host", code=-32602)
                if "://" in host or "/" in host or "?" in host or "#" in host:
                    raise JsonRpcError("invalid Hugging Face host", reason="invalid_hf_host", code=-32602)
                raw_port = params.get("hf_port")
                port = int(raw_port) if isinstance(raw_port, (int, float, str)) else (existing_port or 8765)
                if port < 1 or port > 65535:
                    raise JsonRpcError("invalid Hugging Face port", reason="invalid_hf_port", code=-32602)
                self._persist_hf_direct_connection(host, port)
            elif hf_mode == HF_DEPLOYED_CONNECTION_MODE:
                if not bool(get_hf_session_url()):
                    raise JsonRpcError(
                        "missing Hugging Face session url", reason="missing_hf_session_url", code=-32602
                    )
                self._persist_hf_allocator_connection()
            else:
                raise JsonRpcError("invalid Hugging Face mode", reason="invalid_hf_mode", code=-32602)

            if self._can_rebuild_handler():
                self._mark_restart_requested("backend_config_changed")
                message = "Connection saved. Reconnecting backend."
            else:
                message = "Connection saved. Restart Reachy Mini Conversation from the desktop app to apply it."
            return {"ok": True, "message": message, **_status_payload()}

        def _rpc_speech_config(params: dict[str, object]) -> dict[str, object]:
            names = ("local_vad_enabled", "local_barge_in_enabled")
            for name in names:
                if name in params and not isinstance(params[name], bool):
                    raise JsonRpcError(f"{name} must be a boolean", reason="invalid_params", code=-32602)
            enabled = params.get("local_vad_enabled")
            barge_in = params.get("local_barge_in_enabled")
            message = ""
            if (isinstance(enabled, bool) and enabled != config.LOCAL_VAD_ENABLED) or (
                isinstance(barge_in, bool) and barge_in != config.LOCAL_BARGE_IN_ENABLED
            ):
                message = self._apply_setting_with_restart(
                    AppSettings(
                        local_vad_enabled=enabled if isinstance(enabled, bool) else None,
                        local_barge_in_enabled=barge_in if isinstance(barge_in, bool) else None,
                    ),
                    "speech_settings_changed",
                )
            return {
                "local_vad_enabled": config.LOCAL_VAD_ENABLED,
                "local_barge_in_enabled": config.LOCAL_BARGE_IN_ENABLED,
                "message": message,
                "requires_restart": not self._can_rebuild_handler(),
            }

        def _rpc_gestures_set_enabled(params: dict[str, object]) -> dict[str, object]:
            enabled = params.get("enabled")
            if not isinstance(enabled, bool):
                raise JsonRpcError("enabled must be a boolean", reason="invalid_params", code=-32602)
            self._set_gestures_enabled(enabled)
            return {"enabled": config.GESTURES_ENABLED}

        def _rpc_gestures_set_level(params: dict[str, object]) -> dict[str, object]:
            level = normalize_gestures_level(params.get("level"))
            if level is None:
                raise JsonRpcError(
                    f"level must be one of {', '.join(GESTURES_LEVELS)}", reason="invalid_params", code=-32602
                )
            self._set_gestures_level(level)
            return {"level": config.GESTURES_LEVEL}

        rpc.register("speech.config", _rpc_speech_config)
        rpc.register("gestures.set_enabled", _rpc_gestures_set_enabled)
        rpc.register("gestures.set_level", _rpc_gestures_set_level)
        rpc.mount(settings_app)
        self._rpc = rpc

        try:
            personality_ops = build_personality_ops(
                self.handler,
                lambda: self._asyncio_loop,
                persist_personality=self._persist_personality,
                persist_default_personality=self._persist_default_personality,
                get_persisted_personality=self._read_persisted_personality,
                apply_personality=self.apply_personality,
                get_voices=self.get_available_voices,
                get_current_voice=self.get_current_voice,
                change_voice=self.change_voice,
                save_voice=self.save_voice,
            )
            # personalities.* / voices.* over JSON-RPC — the local UI and remote
            # clients drive personalities the same way, one control surface.
            register_personality_methods(rpc, personality_ops)
        except Exception:
            logger.exception("Failed to register personality methods; the personality UI will be unavailable")

        try:
            register_tool_space_methods(
                rpc,
                lambda: self._asyncio_loop,
                self.request_backend_restart,
                instance_path=self._instance_path,
            )
        except Exception:
            logger.exception("Failed to register Tool Space methods; remote tool settings will be unavailable")

        try:
            register_profile_tool_methods(
                rpc,
                lambda: self._asyncio_loop,
                self.request_backend_restart,
                instance_path=self._instance_path,
            )
        except Exception:
            logger.exception("Failed to register profile tool methods; personality tool settings will be unavailable")

        try:
            # memory.* / language.* / vision.* — the settings a remote client
            # (the mobile app) shows next to the personality controls.
            register_memory_methods(
                rpc,
                instance_path=self._instance_path,
                set_enabled=self._set_memory_enabled,
                refresh_instructions=self._refresh_instructions,
            )
        except Exception:
            logger.exception("Failed to register memory methods; memory settings will be unavailable")

        try:
            register_language_methods(rpc, set_language=self._set_language)
        except Exception:
            logger.exception("Failed to register language methods; the language setting will be unavailable")

        if self._tool_deps is not None:
            try:
                register_vision_methods(
                    rpc,
                    self._tool_deps,
                    self._persist_camera_enabled,
                    forced_off=self._camera_forced_off,
                )
            except Exception:
                logger.exception("Failed to register vision methods; the camera switch will be unavailable")

        try:
            self._init_rfid_controller(rpc)
        except Exception:
            logger.exception("Failed to start the NFC reader; accessory personalities will be unavailable")

        self._settings_initialized = True

    async def _run_handler_startup_loop(self) -> None:
        """Start the realtime handler and keep settings UI alive after backend failures."""
        while not self._stop_event.is_set():
            if self._restart_requested.is_set():
                await self._shutdown_active_handler()
                if not self._can_rebuild_handler():
                    self._restart_requested.clear()
                    self._set_backend_connection_state("restart_required")
                    await self._sleep_or_restart_requested(0.5)
                    continue
                self._restart_requested.clear()
                try:
                    handler = self._build_handler_for_current_backend()
                    resume, self._resume_robotic = self._resume_robotic, None
                    if resume and resume[0] == canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE):
                        await handler.change_voice(resume[1])
                except Exception as e:
                    self._set_backend_connection_state("disconnected", e)
                    logger.warning(
                        "Backend handler failed to initialize: %s. Retrying in %.1f seconds.",
                        e,
                        self._backend_retry_delay,
                        exc_info=logger.isEnabledFor(logging.DEBUG),
                    )
                    await self._sleep_or_restart_requested(self._backend_retry_delay)
                    continue

            if not has_hf_realtime_target():
                self._set_backend_connection_state(
                    "waiting_for_config", f"{HF_REALTIME_WS_URL_ENV} is not configured."
                )
                await self._sleep_or_restart_requested(0.5)
                continue

            self._set_backend_connection_state("connecting")
            try:
                await self.handler.start_up()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._set_backend_connection_state("disconnected", e)
                logger.warning(
                    "Backend failed to start: %s. Settings UI remains available; retrying in %.1f seconds.",
                    e,
                    self._backend_retry_delay,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
            else:
                if self._stop_event.is_set():
                    return
                self._set_backend_connection_state("disconnected")
                if self._restart_requested.is_set():
                    logger.info("Backend stopped for requested restart.")
                    continue
                logger.info(
                    "Backend session ended. Settings UI remains available; retrying in %.1f seconds.",
                    self._backend_retry_delay,
                )

            await self._sleep_or_restart_requested(self._backend_retry_delay)

    def launch(self) -> None:
        """Start the recorder/player and run the async processing loops.

        If the selected backend is missing its required key, expose a tiny
        settings UI via the Reachy Mini settings server to collect it before
        starting streams.
        """
        self._stop_event.clear()

        # Try to load an existing instance .env first (covers subsequent runs)
        if self._instance_path:
            try:
                from dotenv import load_dotenv

                env_path = Path(self._instance_path) / ".env"
                if env_path.exists():
                    load_dotenv(dotenv_path=str(env_path), override=True)
                    refresh_runtime_config_from_env()
            except Exception:
                pass  # Instance .env loading is optional; continue with defaults
            load_settings_into_runtime(self._instance_path)

        # Always expose settings UI if a settings app is available
        # (do this AFTER loading the instance .env so status endpoint sees the right value)
        self._init_settings_ui_if_needed()

        # If the Hugging Face target is still missing -> wait until provided via the settings UI
        if not has_hf_realtime_target():
            self._set_backend_connection_state("waiting_for_config", f"{HF_REALTIME_WS_URL_ENV} is not configured.")
            if self._settings_app is None:
                logger.error(
                    "%s not found. Set it in the app .env before starting the Hugging Face backend.",
                    HF_REALTIME_WS_URL_ENV,
                )
                return
            logger.warning("%s not found. Open the app settings page to configure it.", HF_REALTIME_WS_URL_ENV)
            # Poll until a target becomes available (set via the settings UI)
            try:
                while not self._stop_event.is_set() and not has_hf_realtime_target():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                logger.info("Interrupted while waiting for Hugging Face configuration.")
                return
            if self._stop_event.is_set():
                return
            self._set_backend_connection_state("not_started")

        # Start media after key is set/available
        self._audio_warming_up = True
        self._robot.media.start_recording()
        self._robot.media.start_playing()

        async def runner() -> None:
            # Capture loop for cross-thread personality actions
            loop = asyncio.get_running_loop()
            self._asyncio_loop = loop  # type: ignore[assignment]
            # Connect the backend first so it overlaps the warmup and audio config below.
            handler_task = asyncio.create_task(self._run_handler_startup_loop(), name="realtime-handler")
            self._tasks = [
                handler_task,
                asyncio.create_task(self.record_loop(), name="stream-record-loop"),
            ]
            try:
                await asyncio.gather(
                    asyncio.sleep(1),  # give the pipelines time to start
                    asyncio.to_thread(apply_audio_startup_config, self._robot, logger=logger),
                )
                if self._stop_event.is_set():
                    return
                self._audio_warming_up = False
                self._tasks.append(asyncio.create_task(self.play_loop(), name="stream-play-loop"))
                await asyncio.gather(*self._tasks)
            except asyncio.CancelledError:
                logger.info("Tasks cancelled during shutdown")
            finally:
                # Ensure handler connection is closed
                await self.handler.shutdown()

        asyncio.run(runner())

    def close(self) -> None:
        """Stop the stream and underlying media pipelines.

        This method:
        - Stops audio recording and playback first
        - Sets the stop event to signal async loops to terminate
        - Cancels all pending async tasks (openai-handler, record-loop, play-loop)
        """
        logger.info("Stopping LocalStream...")

        # Stop media pipelines FIRST before cancelling async tasks
        # This ensures clean shutdown before PortAudio cleanup
        try:
            self._robot.media.stop_recording()
        except Exception as e:
            logger.debug(f"Error stopping recording (may already be stopped): {e}")

        try:
            self._robot.media.stop_playing()
        except Exception as e:
            logger.debug(f"Error stopping playback (may already be stopped): {e}")

        # close() runs on watcher threads, loop-owned state must change on the loop.
        loop = self._asyncio_loop
        if loop is None or not loop.is_running():
            self._stop_event.set()
            return
        loop.call_soon_threadsafe(self._stop_event.set)
        for task in self._tasks:
            if not task.done():
                loop.call_soon_threadsafe(task.cancel)

    def finish_speaking(self, timeout: float = FINISH_SPEAKING_TIMEOUT_S) -> None:
        """Block the calling thread until the robot has finished what it is saying.

        Called before going to sleep, from the tool's worker thread or a
        watcher thread, never from the stream loop itself.
        """
        loop = self._asyncio_loop
        if loop is None or not loop.is_running():
            return
        future = asyncio.run_coroutine_threadsafe(self.handler.finish_speaking(timeout), loop)
        try:
            future.result(timeout + 1.0)
        except Exception as e:
            future.cancel()
            logger.warning("Could not wait for speech to finish: %s: %s", type(e).__name__, e)

    async def clear_audio_queue(self) -> None:
        """Invalidate pending chunks and flush SDK playback without blocking microphone capture."""
        async with self._playback_flush_lock:
            logger.info("User intervention: flushing player queue")
            handler = self.handler
            handler.playback_epoch += 1
            handler.playback_until = 0.0
            self._playback_clock = 0.0
            handler.playback_pending_frames = 0
            handler.playback_ready.clear()
            self._drain_output_queue()
            audio = self._robot.media.audio
            try:
                if audio is not None:
                    flush_task = asyncio.create_task(asyncio.to_thread(audio.clear_player))
                    try:
                        await asyncio.shield(flush_task)
                    except asyncio.CancelledError:
                        await flush_task
                        raise
            except (OSError, RuntimeError) as exc:
                logger.warning("Failed to clear player queue: %s", exc)
            finally:
                handler.playback_ready.set()

    def _drain_output_queue(self) -> None:
        """Remove pending audio in place while retaining text and metadata."""
        queue = getattr(self.handler, "output_queue", None)
        if queue is None:
            return
        retained_outputs: list[AdditionalOutputs] = []
        while not queue.empty():
            try:
                output = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(output, AdditionalOutputs):
                retained_outputs.append(output)
            else:
                self.handler.playback_frame_epochs.pop(id(output[1]), None)
        for output in retained_outputs:
            queue.put_nowait(output)

    async def record_loop(self) -> None:
        """Read mic frames from the recorder and forward them to the handler."""
        input_sample_rate = self._robot.media.get_input_audio_samplerate()
        logger.debug(f"Audio recording started at {input_sample_rate} Hz")

        loop = asyncio.get_running_loop()
        frames: asyncio.Queue[AudioFrame] = asyncio.Queue()
        stop_reading = threading.Event()

        def read_microphone() -> None:
            # The SDK read blocks up to 20 ms: one reader thread costs less than a thread hop per frame.
            while not stop_reading.is_set() and not self._stop_event.is_set():
                warming_up = self._audio_warming_up  # a read spanning the end of warmup still holds warmup audio
                audio_frame = self._robot.media.get_audio_sample()
                if audio_frame is not None and not warming_up:
                    loop.call_soon_threadsafe(frames.put_nowait, (input_sample_rate, audio_frame))

        reader = threading.Thread(target=read_microphone, name="microphone-reader", daemon=True)
        reader.start()
        try:
            while not self._stop_event.is_set():
                try:
                    frame = await asyncio.wait_for(frames.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if not self._mic_muted:
                    await self.handler.receive(frame)
                    self._emit_level("user", frame[1])
        finally:
            stop_reading.set()
            await asyncio.to_thread(reader.join)

    async def _play_audio_frame(
        self,
        handler: ConversationHandler,
        sample_rate: int,
        audio_data: Any,
        playback_epoch: int,
    ) -> None:
        """Submit one assistant audio frame to the SDK player."""
        # Skip empty audio frames
        if audio_data.size == 0:
            return

        # Reshape if needed
        if audio_data.ndim == 2:
            # channels-last convention
            if audio_data.shape[1] > audio_data.shape[0]:
                audio_data = audio_data.T
            # Multiple channels -> Mono channel
            if audio_data.shape[1] > 1:
                audio_data = audio_data[:, 0]

        # Cast if needed
        audio_frame = audio_to_float32(audio_data)

        if handler.paced_playback is True:
            chunk_samples = max(1, sample_rate // 50)
            for offset in range(0, audio_frame.size, chunk_samples):
                # One schedule across frames: the SDK lays follow-up buffers back to back and
                # only re-anchors after a 200 ms gap, so restarting per frame accumulated lateness.
                now = time.monotonic()
                if now > self._playback_clock + 0.2:
                    self._playback_clock = now
                await asyncio.sleep(max(0.0, self._playback_clock - PLAYBACK_LEAD_SECONDS - now))
                await handler.playback_ready.wait()
                if (
                    self._stop_event.is_set()
                    or handler is not self.handler
                    or playback_epoch != handler.playback_epoch
                ):
                    break
                chunk = audio_frame[offset : offset + chunk_samples] * handler.playback_gain
                self._robot.media.push_audio_sample(chunk)
                self._emit_level("assistant", chunk)
                self._playback_clock += chunk.size / sample_rate
                handler.playback_until = self._playback_clock + 0.1
        else:
            # A flush in progress would drop or misplace this push.
            await handler.playback_ready.wait()
            if handler is not self.handler or playback_epoch != handler.playback_epoch:
                return
            self._robot.media.push_audio_sample(audio_frame)
            self._emit_level("assistant", audio_frame)
            # Frames arrive faster than they play and the SDK queues them back to back.
            self._playback_clock = max(self._playback_clock, time.monotonic()) + audio_frame.size / sample_rate
            handler.playback_until = self._playback_clock + 0.1

    async def play_loop(self) -> None:
        """Fetch outputs from the handler: log text and play audio frames."""
        while not self._stop_event.is_set():
            handler = self.handler
            playback_epoch = handler.playback_epoch
            try:
                handler_output = await asyncio.wait_for(handler.emit(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            if isinstance(handler_output, AdditionalOutputs):
                for msg in handler_output.args:
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        logger.info(
                            "role=%s content=%s",
                            msg.get("role"),
                            content if len(content) < 500 else content[:500] + "…",
                        )

            elif isinstance(handler_output, tuple):
                sample_rate, audio_data = handler_output
                playback_epoch = handler.playback_frame_epochs.pop(id(audio_data), playback_epoch)
                if handler is not self.handler or playback_epoch != handler.playback_epoch:
                    continue
                await self._play_audio_frame(handler, sample_rate, audio_data, playback_epoch)
                # Counted until submitted, so a frame in hand still reads as speech in progress.
                # A flush has already zeroed the count; the frames counted since are not this one.
                if playback_epoch == handler.playback_epoch:
                    handler.playback_pending_frames = max(0, handler.playback_pending_frames - 1)

            else:
                logger.debug("Ignoring output type=%s", type(handler_output).__name__)

            await asyncio.sleep(0)  # yield to event loop
