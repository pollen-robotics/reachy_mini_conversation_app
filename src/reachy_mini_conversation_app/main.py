"""Entrypoint for the Reachy Mini conversation app."""

from __future__ import annotations
import os
import sys
import time
import asyncio
import logging
import argparse
import importlib
import threading
from typing import TYPE_CHECKING, Any, Optional
from pathlib import Path
from collections.abc import Callable, Awaitable

from fastapi import FastAPI, Request, Response

from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini_conversation_app import app_lifecycle
from reachy_mini_conversation_app.utils import (
    parse_args,
    setup_logger,
    log_connection_troubleshooting,
    settings_behind_privacy_prompt,
)
from reachy_mini_conversation_app.privacy import PRIVACY, quiet_now, listening_allowed
from reachy_mini_conversation_app.nfc_hats import STING_RATE, HAT_ON_NOTE, Card, HatStings, HatWatcher, HatGreetings
from reachy_mini_conversation_app.wake_clips import WakeClipRecorder, wake_clips_directory
from reachy_mini_conversation_app.control_api import ControlApi, load_or_create_token, start_control_server
from reachy_mini_conversation_app.phone_story import PhoneStories
from reachy_mini_conversation_app.eink_display import render_text
from reachy_mini_conversation_app.loop_watchdog import watch_event_loop
from reachy_mini_conversation_app.acoustic_wake_word import OpenWakeWordDetector
from reachy_mini_conversation_app.tools.play_emotion import queue_intent_move
from reachy_mini_conversation_app.conversation_record import ConversationRecorder, conversation_record_directory
from reachy_mini_conversation_app.wake_learning.store import (
    WakeLearningStore,
    wake_features_directory,
    wake_learning_directory,
)
from reachy_mini_conversation_app.wake_learning.feature_log import WakeFeatureLog


if TYPE_CHECKING:
    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.hybrid_runtime import HybridRuntime, RequestTranscriber
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
    from reachy_mini_conversation_app.conversation_handler import ConversationHandler


def _build_home_devices() -> Any:
    """Merge the configured light systems (IKEA hub, Tuya), or return None when there are none."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.home_devices import HomeLayout, HomeDevices
    from reachy_mini_conversation_app.tuya_devices import TuyaHome

    log = logging.getLogger(__name__)
    providers: dict[str, Any] = {}
    if config.DIRIGERA_HOST and config.DIRIGERA_TOKEN:
        from reachy_mini_conversation_app.dirigera_hub import DirigeraHub

        providers["dirigera"] = DirigeraHub(config.DIRIGERA_HOST, config.DIRIGERA_TOKEN)
    tuya = TuyaHome(Path(config.TUYA_DEVICES_FILE))
    if tuya.configured:
        tuya.start_listening()
        providers["tuya"] = tuya
    if not providers:
        return None
    log.info("Home lights available from %s", ", ".join(providers))
    return HomeDevices(providers, HomeLayout.load(Path(config.HOME_LAYOUT_FILE)))


def _build_tv() -> Any:
    """Return the paired TV, or None when there is none."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.android_tv import AndroidTV, is_paired

    if not config.ANDROID_TV_HOST or not is_paired(Path(config.ANDROID_TV_CERT_DIR)):
        return None
    logging.getLogger(__name__).info("TV available at %s", config.ANDROID_TV_HOST)
    return AndroidTV(config.ANDROID_TV_HOST, Path(config.ANDROID_TV_CERT_DIR))


def _build_claude_code(instance_path: str | Path | None) -> Any:
    """Return the link to Claude in T3 Code, following its threads, or None when CLAUDE_CODE_PROJECT is unset."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.claude_code import ClaudeCode
    from reachy_mini_conversation_app.household_memory import memory_path_for_instance

    if not config.CLAUDE_CODE_PROJECT:
        return None
    jobs_file = memory_path_for_instance(instance_path).parent / "claude-code-jobs.json"
    link = ClaudeCode(config.CLAUDE_CODE_PROJECT, config.CLAUDE_CODE_MODEL, jobs_file, t3=config.T3_BIN)
    link.start()
    return link


def _build_maribel() -> Any:
    """Return the link to Maribel with its callback server running, or None when she is not configured."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.maribel import MaribelLink, serve_replies
    from reachy_mini_conversation_app.tools.core_tools import maribel_configured

    if not maribel_configured():
        return None
    link = MaribelLink(
        config.MARIBEL_WEBHOOK_URL or "",
        config.MARIBEL_WEBHOOK_KEY or "",
        config.MARIBEL_CALLBACK_URL or "",
        config.REACHY_CALLBACK_SECRET or "",
    )
    try:
        serve_replies(link, config.MARIBEL_CALLBACK_PORT)
    except OSError as error:
        logging.getLogger(__name__).error("Maribel callback server failed to start: %s", error)
    return link


# GOWA connects to WhatsApp a few seconds after its HTTP server is up.
WHATSAPP_STATUS_DELAY_S = 20.0


def _build_whatsapp() -> Any:
    """Return the link to Reachy's WhatsApp server, or None when photos to WhatsApp are not configured."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.whatsapp import WhatsAppLink
    from reachy_mini_conversation_app.tools.core_tools import whatsapp_photos_configured

    if not whatsapp_photos_configured():
        return None
    return WhatsAppLink(config.WHATSAPP_API_URL or "", config.WHATSAPP_API_AUTH or "")


def _build_voice_identity(instance_path: str | Path | None) -> Any:
    """Return voice recognition for the adults-only checks, or None when it is off or nobody is enrolled."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.voice_identity import VoiceIdentity, voices_path_for
    from reachy_mini_conversation_app.household_memory import memory_path_for_instance

    if not config.VOICE_RECOGNITION_ENABLED:
        return None
    service = VoiceIdentity(voices_path_for(memory_path_for_instance(instance_path).parent))
    return service if service.enrolled else None


def _prepare_photos(link: Any, faces: Any, speech: Any) -> None:
    """Load the face detector, put the photo phrases in the speech cache, then report WhatsApp's status."""
    from reachy_mini_conversation_app.quick_commands import PHOTO_PHRASES

    logger = logging.getLogger(__name__)
    faces.warm_up()

    async def cache_phrases() -> None:
        for text, language in PHOTO_PHRASES:  # a phrase already cached is only read from disk
            async for _ in speech.stream(text, language):
                pass

    try:
        asyncio.run(cache_phrases())
    except Exception as error:
        logger.warning("Photo phrases not cached: %s", type(error).__name__)
    time.sleep(WHATSAPP_STATUS_DELAY_S)
    status = asyncio.run(link.status())
    if status is None:
        logger.warning("WhatsApp server not reachable; photos will not be sent")
    elif not (status.connected and status.logged_in):
        logger.warning("WhatsApp server not ready; photos will not be sent (%s)", status.message)
    else:
        logger.info("WhatsApp server ready for photos")


def _build_games(deps: Any, runtime: Any, movement: Any, robot: Any, calls: Any) -> Any:
    """Build the game host (games/host.py) over the hybrid runtime, or None when games are not set up."""
    from reachy_mini_conversation_app.tools.core_tools import games_configured

    if not games_configured():
        return None
    import httpx
    from google import genai

    from reachy_mini_conversation_app import jev, decisions
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.games.base import SPEAK_TIMEOUT_S, Game, GameServices
    from reachy_mini_conversation_app.games.host import GameHost
    from reachy_mini_conversation_app.games.lights import GameLights
    from reachy_mini_conversation_app.camera_frames import capture_jpeg
    from reachy_mini_conversation_app.games.sheeple import Sheeple, SheepleSetup
    from reachy_mini_conversation_app.games.ballpark import Ballpark, BallparkSetup
    from reachy_mini_conversation_app.quick_commands import switch_wobble, restore_wobble
    from reachy_mini_conversation_app.games.big_brain import EDITIONS, BigBrain, BigBrainSetup
    from reachy_mini_conversation_app.tools.move_head import MoveHead
    from reachy_mini_conversation_app.games.color_hunt import ColorHunt
    from reachy_mini_conversation_app.games.detectives import Detectives, DetectivesSetup
    from reachy_mini_conversation_app.games.kids_audio import KidsAudio
    from reachy_mini_conversation_app.games.kids_lines import LINES as KIDS_LINES
    from reachy_mini_conversation_app.games.simon_says import SimonSays
    from reachy_mini_conversation_app.games.story_limit import StoryLimit
    from reachy_mini_conversation_app.games.freeze_dance import FreezeDance
    from reachy_mini_conversation_app.games.scribble_rush import ScribbleRush, GeminiGuesser, ScribbleSetup
    from reachy_mini_conversation_app.games.treasure_hunt import TreasureHunt
    from reachy_mini_conversation_app.tools.spotify_control import SpotifyControl
    from reachy_mini_conversation_app.games.detectives_witness import gemini_witness

    log = logging.getLogger(__name__)
    display = deps.display
    client = httpx.AsyncClient(timeout=10.0)

    async def speak(text: str, language: str) -> None:
        heard = asyncio.get_running_loop().create_future()

        def spoken() -> None:
            if not heard.done():
                heard.set_result(None)

        runtime.request_announcement(text, language, on_spoken=spoken, game=True)
        try:
            await asyncio.wait_for(heard, SPEAK_TIMEOUT_S)
        except asyncio.TimeoutError:
            log.info("Game line not heard in time; going on")

    def ask(text: str, language: str, answer: Callable[[str], Awaitable[object]]) -> None:
        runtime.request_announcement(text, language, answer=answer, game=True)

    async def say_audio(
        rate: int,
        samples: Any,
        text: str,
        language: str,
        answer: Callable[[str], Awaitable[object]] | None,
        *,
        listen_s: float | None = None,
        cloud: bool = True,
    ) -> None:
        """Play a game host's recorded line as Reachy's announcement; return once heard (then listen if asked)."""
        heard = asyncio.get_running_loop().create_future()

        def spoken() -> None:
            if not heard.done():
                heard.set_result(None)

        runtime.request_announcement(
            text,
            language,
            on_spoken=spoken,
            game=True,
            audio=(rate, samples),
            answer=answer,
            listen_s=listen_s,
            cloud_answer=cloud,
        )
        try:
            await asyncio.wait_for(heard, SPEAK_TIMEOUT_S + len(samples) / rate)
        except asyncio.TimeoutError:
            log.info("Game clip not heard in time; going on")

    def show(png: bytes) -> None:
        if display is not None:
            display.show(png, owner="game")

    def save_screen() -> Callable[[], None]:
        return display.saved() if display is not None else lambda: None

    def quiet_head(quiet: bool) -> None:
        """Hold the head still with the speech wobble off, so a pat shows; or let it move again."""
        movement.hold_still(quiet)
        if quiet:
            switch_wobble(robot, on=False)
        else:
            restore_wobble(robot)

    async def pause_music() -> None:
        spotify = SpotifyControl()
        status = await spotify(deps, action="status")
        if status.get("status") == "playing":
            await spotify(deps, action="pause")

    def camera() -> bytes | None:
        return capture_jpeg(deps.reachy_mini.media) if deps.camera_enabled else None

    async def ask_jev(
        state: dict[str, Any], questions: dict[str, dict[str, Any]], images: dict[str, bytes]
    ) -> dict[str, dict[str, Any]]:
        return await jev.ask(
            client,
            api_key=str(config.TYPESAFE_API_KEY),
            model=config.DISPLAY_CHECK_MODEL,
            state=state,
            questions=questions,
            images=images,
            feature="game_check",
        )

    async def gesture(direction: str) -> None:
        """Turn the head as a pose asks ("up", "left"), or back to the front."""
        await MoveHead()(deps, direction=direction)

    def emotion(intent: str) -> None:
        threading.Thread(target=queue_intent_move, args=(movement, intent), name="game-emotion", daemon=True).start()

    lights = GameLights(deps.home_hub) if deps.home_hub is not None else None

    async def parent_spoke(look: bool) -> bool:
        """Whether Eduardo or Adriana just asked (as for Claude): their voice, then with ``look`` the camera."""
        from reachy_mini_conversation_app.quick_commands import CALLER_CHECK_S, CALLER_CHECK_INTERVAL_S
        from reachy_mini_conversation_app.whatsapp_calls import allowed_person_in_front

        faces = deps.face_recognition if look else None
        person = await allowed_person_in_front(
            faces, config.CLAUDE_CODE_PEOPLE, CALLER_CHECK_S, CALLER_CHECK_INTERVAL_S, voice=deps.voice_identity
        )
        return person is not None

    gemini_key = (config.GEMINI_API_KEY or "").strip()

    async def ask_decisions(parts: Any, questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return await decisions.ask(
            client,
            api_key=gemini_key,
            parts=parts,
            questions=questions,
            feature="game_decision",
        )

    def recent_audio(seconds: float) -> bytes | None:
        return deps.voice_identity.recent_audio_wav(seconds) if deps.voice_identity is not None else None

    services = GameServices(
        speak=speak,
        ask=ask,
        expect_answer=runtime.expect_answer,
        play_audio=runtime.play_ambient_audio,
        show=show,
        save_screen=save_screen,
        quiet_head=quiet_head,
        touches=movement.head_touches,
        pause_music=pause_music,
        hand_over=runtime.request_when_free,
        camera=camera,
        jev=ask_jev,
        emotion=emotion,
        light=lights.effect if lights is not None else (lambda effect, color: None),
        room=lights.mood if lights is not None else (lambda mood: None),
        restore_lights=lights.restore if lights is not None else (lambda: None),
        call_busy=(lambda: bool(calls.busy)) if calls is not None else (lambda: False),
        picture=display.game_picture if display is not None else None,
        draw_pictures=display.draw_game_pictures if display is not None else None,
        gesture=gesture,
        say_audio=say_audio,
        hint_answers=runtime.set_answer_hints,
        screen_asleep_s=display.asleep_s if display is not None else (lambda: 0.0),
        parent_spoke=parent_spoke,
        decisions=ask_decisions if gemini_key else None,
        recent_audio=recent_audio if deps.voice_identity is not None else None,
    )
    game_data = Path(config.GAME_DATA_DIR)
    # The kids' games' recorded lines, sounds and music (games/kids_audio.py); without them, Richie's own voice.
    kids_audio = KidsAudio(game_data / "kids", KIDS_LINES)
    games: dict[str, Callable[[], Game]] = (
        {
            "colors": lambda: ColorHunt(audio=kids_audio),
            "treasure": lambda: TreasureHunt(audio=kids_audio),
            "simon": lambda: SimonSays(audio=kids_audio),
        }
        if deps.camera_enabled
        else {}
    )
    gemini_key = (config.GEMINI_API_KEY or "").strip()
    if deps.camera_enabled and gemini_key:
        games["freeze"] = lambda: FreezeDance(audio=kids_audio)
        scribble = ScribbleSetup(
            port=config.BIG_BRAIN_PORT,
            guess=GeminiGuesser(gemini_key, config.SCRIBBLE_VISION_MODEL),
            public_url=config.BIG_BRAIN_PUBLIC_URL,
        )
        games["scribble"] = lambda: ScribbleRush(scribble)
    if (game_data / "trivia-bank" / "bank.jsonl").is_file():
        setup = BigBrainSetup(
            data_dir=game_data,
            elevenlabs_key=config.ELEVENLABS_API_KEY,
            port=config.BIG_BRAIN_PORT,
            public_url=config.BIG_BRAIN_PUBLIC_URL,
        )
        games["bigbrain"] = lambda: BigBrain(setup)
    for key, edition in EDITIONS.items():  # a themed edition plays once its clue bank is made
        themed = BigBrainSetup(
            data_dir=game_data,
            elevenlabs_key=config.ELEVENLABS_API_KEY,
            port=config.BIG_BRAIN_PORT,
            public_url=config.BIG_BRAIN_PUBLIC_URL,
            edition=edition,
        )
        if themed.bank.is_file():
            games[key] = lambda themed=themed: BigBrain(themed)  # type: ignore[misc]
    sheeple = SheepleSetup(
        data_dir=game_data,
        port=config.BIG_BRAIN_PORT,
        public_url=config.BIG_BRAIN_PUBLIC_URL,
        elevenlabs_key=config.ELEVENLABS_API_KEY,
    )
    if sheeple.bank.is_file():  # one phone game at a time, so it shares Big Brain's port and public address
        games["sheeple"] = lambda: Sheeple(sheeple)
    ballpark = BallparkSetup(  # its questions ship with the app
        data_dir=game_data,
        port=config.BIG_BRAIN_PORT,
        public_url=config.BIG_BRAIN_PUBLIC_URL,
        elevenlabs_key=config.ELEVENLABS_API_KEY,
    )
    games["ballpark"] = lambda: Ballpark(ballpark)
    gemini_key = (config.GEMINI_API_KEY or "").strip()
    if gemini_key:  # the cases ship with the app; witnesses need the text model
        detectives = DetectivesSetup(
            data_dir=game_data,
            port=config.BIG_BRAIN_PORT,
            witness=gemini_witness(genai.Client(api_key=gemini_key), config.DETECTIVES_MODEL),
            public_url=config.BIG_BRAIN_PUBLIC_URL,
            elevenlabs_key=config.ELEVENLABS_API_KEY,
        )
        games["detectives"] = lambda: Detectives(detectives)
    games.update(_story_games(game_data))
    host = GameHost(services, games, StoryLimit(game_data / "stories-told.json"))
    runtime.set_cloud_gate(host.addressed, active=lambda: host.active)
    runtime.set_announcement_hold(host.holding)
    log.info("Games enabled: %s", ", ".join(games) or "none (no camera, no Big Brain clue bank)")
    return host


def _story_games(game_data: Path, screens: tuple[str, ...] = ("screens",)) -> dict[str, Callable[[], Any]]:
    """Return a factory for each story file that reads (games/story.py), recordings under ``game_data/stories``.

    ``screens`` are the pictures' folders, in order: the e-ink screens for Reachy; for a phone, the drawings
    ("pictures"), or the screens where a story's drawings were not copied to this computer.
    """
    from reachy_mini_conversation_app.games.story import StoryGame, StoryVoice
    from reachy_mini_conversation_app.games.catalog import GAMES
    from reachy_mini_conversation_app.games.kids_audio import KidsAudio
    from reachy_mini_conversation_app.games.story_file import StoryError, load_cast, load_common, load_stories

    log = logging.getLogger(__name__)
    try:
        cast, common, stories = load_cast(), load_common(), load_stories()
    except StoryError as error:
        log.warning("Stories not available: %s", error)
        return {}
    folder = game_data / "stories"
    sounds = KidsAudio(folder, {})  # stories/sounds/<name>/<take>.wav and chosen.json, as story_build.py makes them
    common_voice = StoryVoice(folder / "common", cast, screens)

    def factory(story: Any) -> Callable[[], Any]:
        voice = StoryVoice(folder / story.key, cast, screens)
        return lambda: StoryGame(story, GAMES[story.key], voice, common, common_voice, sounds)

    return {key: factory(story) for key, story in stories.items() if key in GAMES}


def _build_display() -> Any:
    """Return the TRMNL e-ink display, or None when TRMNL_ENABLED is off."""
    from reachy_mini_conversation_app.config import config

    if not config.TRMNL_ENABLED:
        return None
    from google import genai
    from openai import AsyncOpenAI

    from reachy_mini_conversation_app.eink_display import OPENAI_IMAGE_PREFIX, EInkDisplay, render_photo
    from reachy_mini_conversation_app.web_pictures import WebPictures

    api_key = (config.GEMINI_API_KEY or "").strip()
    openai_key = (config.OPENAI_API_KEY or "").strip()
    uses_openai = config.DISPLAY_IMAGE_MODEL.startswith(OPENAI_IMAGE_PREFIX)
    pictures = None
    if config.BRAVE_API_KEY and config.TYPESAFE_API_KEY:
        pictures = WebPictures(
            brave_api_key=config.BRAVE_API_KEY,
            typesafe_api_key=config.TYPESAFE_API_KEY,
            check_model=config.DISPLAY_CHECK_MODEL,
            screen_preview=render_photo,
        )
    return EInkDisplay(
        port=config.TRMNL_PORT,
        refresh_s=config.TRMNL_REFRESH_SECONDS,
        cache_dir=Path.home() / ".cache" / "reachy-mini-conversation-app" / "display",
        image_model=config.DISPLAY_IMAGE_MODEL,
        client=genai.Client(api_key=api_key) if api_key else None,
        openai_client=AsyncOpenAI(api_key=openai_key, max_retries=0) if openai_key and uses_openai else None,
        pictures=pictures,
    )


def _home_weather() -> Any:
    """Return the Open-Meteo forecast service for HOME_LOCATION, or None when no home is set."""
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.weather import Place, WeatherService

    if not config.HOME_LOCATION:
        return None
    home = None
    if config.HOME_LATITUDE is not None and config.HOME_LONGITUDE is not None:
        home = Place(config.HOME_LOCATION, config.HOME_LATITUDE, config.HOME_LONGITUDE)
    return WeatherService(home, home_name=config.HOME_LOCATION)


def _build_morning_page(display: Any) -> Any:
    """Return the morning page watcher for the e-ink screen, or None when the screen or the page is off."""
    from reachy_mini_conversation_app.config import config

    if display is None or not config.DISPLAY_MORNING_PAGE:
        return None
    from reachy_mini_conversation_app.morning_page import MorningPage

    return MorningPage(display, _home_weather())


def _build_window_planes(display: Any) -> Any:
    """Return the watcher that shows planes seen from the window, or None when it is off or has no window file."""
    from reachy_mini_conversation_app.config import config

    if display is None or not config.DISPLAY_WINDOW_PLANES:
        return None
    from reachy_mini_conversation_app.eink_display import PLANES_DIR
    from reachy_mini_conversation_app.window_planes import (
        ROUTES_LOG,
        WindowPlanes,
        load_window,
        adsb_fetcher,
        route_fetcher,
        aircraft_type_fetcher,
    )

    path = Path(config.WINDOW_PLANES_FILE)
    if not path.is_file():
        return None
    try:
        window = load_window(path)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        logging.getLogger(__name__).warning(
            "Planes out the window off: the window file is unreadable (%s)", type(error).__name__
        )
        return None
    return WindowPlanes(
        display,
        window,
        adsb_fetcher(window, config.ADSB_LOL_API_KEY),
        route_fetcher(),
        aircraft_type_fetcher(),
        routes_log=display.spool.parent / PLANES_DIR / ROUTES_LOG,
    )


def _build_now_playing(display: Any) -> Any:
    """Return the watcher that shows Spotify songs on the e-ink screen, or None when it is off or not set up."""
    from reachy_mini_conversation_app.config import config

    if display is None or not config.DISPLAY_NOW_PLAYING:
        return None
    from reachy_mini_conversation_app.now_playing import NowPlaying, spotify_fetcher
    from reachy_mini_conversation_app.tools.spotify_control import SPOTIFY_DUCKER, SpotifyDucker

    spotify = SpotifyDucker._configuration()
    if spotify is None:
        return None
    credentials_path, device_id = spotify
    now_playing = NowPlaying(
        display,
        spotify_fetcher(credentials_path, device_id),
        in_conversation=lambda: SPOTIFY_DUCKER.in_conversation,
        art_dir=display.spool.parent / "album-art",
    )
    SPOTIFY_DUCKER.playback_changed_callback = now_playing.refresh_soon
    return now_playing


def _start_calls(deps: Any, runtime: Any, movement: Any, quick: Any) -> Any:
    """Start the WhatsApp call manager when the call service is set up; announce incoming calls.

    The antennas flutter and the screen shows who is calling. Awake: "Te llama Eduardo" (again after 15 and
    30 s) and a yes answers. Asleep: no voice. A pat on his head (held still while it rings) answers either
    way. A conversation open when a call comes in closes. While privacy is on or in quiet hours it is declined.
    """
    from reachy_mini_conversation_app.config import config
    from reachy_mini_conversation_app.incoming_calls import IncomingRinger
    from reachy_mini_conversation_app.whatsapp_calls import Incoming, CallManager

    logger = logging.getLogger(__name__)
    token_file = Path(config.WHATSAPP_CALLS_TOKEN_FILE)
    try:
        token = token_file.read_text().strip()
    except OSError:
        return None
    if not token:
        return None
    from reachy_mini_conversation_app import quick_commands as words

    calls = CallManager(config.WHATSAPP_CALLS_URL, token)
    deps.calls = calls
    language = config.WHATSAPP_CALLS_LANGUAGE if config.WHATSAPP_CALLS_LANGUAGE in words.INCOMING_CALL else "es"
    ringer = IncomingRinger(calls, runtime, movement, deps.reachy_mini, quick, language)

    def on_incoming(incoming: Incoming) -> None:
        if PRIVACY.on or quiet_now():
            outcome = "declined_privacy" if PRIVACY.on else "declined_quiet_hours"
            calls.decline(outcome)
            logger.info("Incoming call %s", outcome)
            return
        display = deps.display
        if display is not None:
            from reachy_mini_conversation_app.eink_display import render_word

            card = render_word(
                incoming.name, header=words.INCOMING_CALL_HEADER[language], meaning=words.INCOMING_CALL_HINT[language]
            )
            display.show(card, owner="call", expires_after_s=75.0)
        if not runtime.asleep:
            runtime.request_close("incoming_call")
        ringer.start(incoming)

    def on_ringing_ended(_incoming: Incoming) -> None:
        ringer.stop()
        display = deps.display
        if display is not None and display.owner() == "call":
            display.show_home()

    calls.on_incoming = on_incoming
    calls.on_ringing_ended = on_ringing_ended
    calls.start()
    logger.info("WhatsApp calls enabled")
    return calls


def _build_quick_commands(deps: Any) -> tuple[Any, Any]:
    """Return the quick commands and their reply voice, or (None, None) when disabled."""
    from reachy_mini_conversation_app.config import config

    if not config.QUICK_COMMANDS_ENABLED:
        return None, None
    from reachy_mini_conversation_app.games.host import host_phrases
    from reachy_mini_conversation_app.local_speech import LocalSpeech
    from reachy_mini_conversation_app.photographer import FACES
    from reachy_mini_conversation_app.writing_mode import WRITING_PHRASES
    from reachy_mini_conversation_app.quick_commands import FIXED_PHRASES, QuickCommands
    from reachy_mini_conversation_app.games.color_hunt import color_hunt_phrases
    from reachy_mini_conversation_app.games.simon_says import simon_says_phrases
    from reachy_mini_conversation_app.games.treasure_hunt import treasure_hunt_phrases

    weather = _home_weather()
    speech = LocalSpeech(
        (config.GEMINI_API_KEY or "").strip() or None,
        config.GEMINI_VOICE,
        model=config.LOCAL_SPEECH_MODEL,
        cacheable=FIXED_PHRASES
        | WRITING_PHRASES
        | host_phrases()
        | color_hunt_phrases()
        | treasure_hunt_phrases()
        | simon_says_phrases(),
    )
    logging.getLogger(__name__).info(
        "Quick commands enabled (lights, music, TV, time, weather%s)", "" if weather else "; no HOME_LOCATION"
    )
    if deps.whatsapp is not None:
        threading.Thread(
            target=_prepare_photos, args=(deps.whatsapp, FACES, speech), name="photo-setup", daemon=True
        ).start()
    return QuickCommands(deps, weather=weather), speech.stream


def _start_inactivity_timeout_thread(
    timeout_minutes: float,
    stream_manager: LocalStream,
    logger: logging.Logger,
    app_stop_event: threading.Event | None,
    go_to_sleep: Callable[[], dict[str, Any]] | None = None,
) -> threading.Thread:
    """Start a daemon that puts the app to sleep after inactivity."""
    timeout_seconds = timeout_minutes * 60.0

    def poll_inactivity_timeout() -> None:
        logger.info("App inactivity timeout enabled: %.1f minutes.", timeout_minutes)
        while app_stop_event is None or not app_stop_event.is_set():
            elapsed = stream_manager.seconds_since_activity()
            if elapsed >= timeout_seconds:
                logger.info("No activity for %.1f minutes; going to sleep.", elapsed / 60.0)
                try:
                    if go_to_sleep is not None:
                        go_to_sleep()
                    else:
                        stream_manager.close()
                except Exception as e:
                    logger.error("Error while going to sleep after inactivity timeout: %s", e)
                    try:
                        stream_manager.close()
                    except Exception as close_error:
                        logger.error("Error while closing stream manager after inactivity timeout: %s", close_error)
                return
            time.sleep(1.0)

    thread = threading.Thread(target=poll_inactivity_timeout, daemon=True)
    thread.start()
    return thread


def _build_conversation_handler(
    deps: ToolDependencies,
    realtime_provider: str,
    instance_path: str | None,
    startup_voice: str | None,
    logger: logging.Logger,
) -> ConversationHandler:
    """Build the selected realtime handler without importing unused providers."""
    from reachy_mini_conversation_app.config import (
        HF_LOCAL_CONNECTION_MODE,
        REALTIME_PROVIDER_GEMINI,
        REALTIME_PROVIDER_HUGGINGFACE,
        REALTIME_PROVIDER_OPENAI_LIVE,
        get_hf_connection_selection,
    )

    if realtime_provider == REALTIME_PROVIDER_GEMINI:
        from reachy_mini_conversation_app.gemini_live import GeminiLiveHandler

        logger.info("Using Gemini Live realtime handler")
        return GeminiLiveHandler(
            deps,
            instance_path=instance_path,
            startup_voice=startup_voice,
        )

    if realtime_provider == REALTIME_PROVIDER_OPENAI_LIVE:
        from reachy_mini_conversation_app.openai_live import OpenAILiveHandler

        logger.info("Using OpenAI Live realtime handler")
        return OpenAILiveHandler(
            deps,
            instance_path=instance_path,
            startup_voice=startup_voice,
        )

    if realtime_provider != REALTIME_PROVIDER_HUGGINGFACE:
        raise ValueError(f"Unsupported realtime provider: {realtime_provider!r}.")

    from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler

    hf_connection_selection = get_hf_connection_selection()
    transport_label = (
        "Hugging Face direct websocket"
        if hf_connection_selection.mode == HF_LOCAL_CONNECTION_MODE and hf_connection_selection.has_target
        else "Hugging Face session proxy"
    )
    logger.info("Using Hugging Face realtime handler (%s)", transport_label)
    return HuggingFaceRealtimeHandler(
        deps,
        instance_path=instance_path,
        startup_voice=startup_voice,
    )


def main() -> None:
    """Entrypoint for the Reachy Mini conversation app."""
    args, _ = parse_args()
    if args.command == "tool-spaces":
        from reachy_mini_conversation_app.tool_spaces import handle_tool_spaces_command

        logger = setup_logger(args.debug)
        try:
            raise SystemExit(handle_tool_spaces_command(args))
        except Exception as exc:
            logger.error("tool-spaces command failed: %s", exc)
            raise SystemExit(1) from exc
    run(args)


def run(
    args: argparse.Namespace,
    robot: ReachyMini = None,
    app_stop_event: Optional[threading.Event] = None,
    settings_app: Optional[FastAPI] = None,
    instance_path: Optional[str] = None,
) -> None:
    """Run the Reachy Mini conversation app."""
    # Putting these dependencies here makes the dashboard faster to load when the conversation app is installed
    from reachy_mini_conversation_app.moves import MovementManager
    from reachy_mini_conversation_app.config import (
        REALTIME_PROVIDER_GEMINI,
        REALTIME_PROVIDER_OPENAI_LIVE,
        config,
        set_instance_path,
        get_realtime_provider,
        get_hf_connection_selection,
        resolve_app_timeout_minutes,
        refresh_runtime_config_from_env,
        resolve_rest_after_idle_minutes,
    )
    from reachy_mini_conversation_app.startup_settings import (
        StartupSettings,
        load_startup_settings_into_runtime,
    )

    logger = setup_logger(args.debug)
    logger.info("Starting Reachy Mini Conversation App")
    set_instance_path(instance_path)
    startup_settings = StartupSettings()

    if instance_path is not None:
        try:
            from dotenv import load_dotenv

            env_path = Path(instance_path) / ".env"
            if env_path.exists():
                load_dotenv(dotenv_path=str(env_path), override=True)
                refresh_runtime_config_from_env()
                logger.info("Loaded instance configuration from %s", env_path)
        except Exception as e:
            logger.warning("Failed to load instance configuration: %s", e)

        try:
            startup_settings = load_startup_settings_into_runtime(instance_path)
        except Exception as e:
            logger.warning("Failed to load startup settings: %s", e)

    for name in settings_behind_privacy_prompt(os.environ):
        logger.warning(
            "%s points into Desktop, Documents or Downloads, where macOS can hold a read on a privacy prompt and "
            "freeze Reachy until someone answers it; move it, for example under ~/.local/share",
            name,
        )

    acoustic_wake_detector: OpenWakeWordDetector | None = None
    wake_clips: WakeClipRecorder | None = None
    wake_store: WakeLearningStore | None = None
    if config.LOCAL_ACOUSTIC_WAKE_ENABLED:
        if not config.HYBRID_RUNTIME_ENABLED:
            raise ValueError("Acoustic wake requires HYBRID_RUNTIME_ENABLED=1")
        if not config.LOCAL_ACOUSTIC_WAKE_MODEL_DIR:
            raise ValueError("Acoustic wake requires LOCAL_ACOUSTIC_WAKE_MODEL_DIR")
        if config.WAKE_CLIPS_ENABLED:
            wake_clips = WakeClipRecorder(wake_clips_directory(), keep_days=config.WAKE_CLIPS_KEEP_DAYS)
            logger.info("Wake clips enabled: saving locally for %d days", config.WAKE_CLIPS_KEEP_DAYS)
        extra_head = (
            Path(config.LOCAL_ACOUSTIC_WAKE_EXTRA_HEAD).expanduser() if config.LOCAL_ACOUSTIC_WAKE_EXTRA_HEAD else None
        )
        extra_threshold = config.LOCAL_ACOUSTIC_WAKE_EXTRA_THRESHOLD
        shadow_head: Path | None = None
        shadow_threshold = 0.8
        feature_log: WakeFeatureLog | None = None
        if config.WAKE_LEARNING_ENABLED and wake_clips is not None:
            # The nightly job's live head replaces the configured extra head; a missing file never stops Reachy.
            wake_store = WakeLearningStore(wake_learning_directory())
            live, shadow = wake_store.live(), wake_store.shadow()
            if live is not None and wake_store.head_path(live).is_file():
                extra_head, extra_threshold = wake_store.head_path(live), live.threshold
            if (
                shadow is not None
                and wake_store.head_path(shadow).is_file()
                and (live is None or shadow.name != live.name)
            ):
                shadow_head, shadow_threshold = wake_store.head_path(shadow), shadow.threshold
            feature_log = WakeFeatureLog(wake_features_directory(), keep_days=config.WAKE_FEATURES_KEEP_DAYS)
            logger.info(
                "Wake learning enabled: live head %s, shadow head %s",
                extra_head.stem if extra_head else "none",
                shadow_head.stem if shadow_head else "none",
            )
        elif config.WAKE_LEARNING_ENABLED:
            logger.warning("WAKE_LEARNING_ENABLED needs WAKE_CLIPS_ENABLED=1; wake learning is off")
        acoustic_wake_detector = OpenWakeWordDetector.from_directory(
            Path(config.LOCAL_ACOUSTIC_WAKE_MODEL_DIR).expanduser(),
            threshold=config.LOCAL_ACOUSTIC_WAKE_THRESHOLD,
            event_observer=wake_clips.save_score_event if wake_clips is not None else None,
            extra_head=extra_head,
            extra_threshold=extra_threshold,
            shadow_head=shadow_head,
            shadow_threshold=shadow_threshold,
            frame_observer=feature_log.add if feature_log is not None else None,
        )
        logger.info(
            "Supervised official33 acoustic wake enabled; threshold=%.2f cooldown=3s",
            config.LOCAL_ACOUSTIC_WAKE_THRESHOLD,
        )
    elif config.WAKE_CLIPS_ENABLED:
        logger.warning("WAKE_CLIPS_ENABLED needs LOCAL_ACOUSTIC_WAKE_ENABLED=1; no wake clips are saved")

    conversation_recorder: ConversationRecorder | None = None
    if config.CONVERSATION_RECORD_ENABLED:
        if config.HYBRID_RUNTIME_ENABLED:
            conversation_recorder = ConversationRecorder(
                conversation_record_directory(), keep_days=config.CONVERSATION_RECORD_KEEP_DAYS
            )
            logger.info(
                "Conversation record enabled: saving locally for %d days", config.CONVERSATION_RECORD_KEEP_DAYS
            )
        else:
            logger.warning("CONVERSATION_RECORD_ENABLED needs HYBRID_RUNTIME_ENABLED=1; no conversations are recorded")

    realtime_provider = get_realtime_provider()
    if realtime_provider == REALTIME_PROVIDER_GEMINI:
        logger.info("Configured Gemini Live realtime backend")
    elif realtime_provider == REALTIME_PROVIDER_OPENAI_LIVE:
        logger.info("Configured OpenAI Live realtime backend")
        # Load lazy SDK modules before microphone capture can be stalled by imports.
        importlib.import_module("reachy_mini_conversation_app.openai_live")
        importlib.import_module("openai.resources.responses")
    else:
        logger.info(
            "Configured Hugging Face realtime backend, connection mode: %s",
            get_hf_connection_selection().mode,
        )

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies

    if robot is None:
        try:
            media_backend = getattr(args, "media_backend", "default")
            robot_kwargs: dict[str, Any] = {"media_backend": media_backend}
            if args.robot_name is not None:
                robot_kwargs["robot_name"] = args.robot_name

            logger.info("Initializing ReachyMini (media backend: %s)", media_backend)
            robot = ReachyMini(**robot_kwargs)

        except TimeoutError as e:
            logger.error(f"Connection timeout: Failed to connect to Reachy Mini daemon. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except ConnectionError as e:
            logger.error(f"Connection failed: Unable to establish connection to Reachy Mini. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except Exception as e:
            logger.error(f"Unexpected error during robot initialization: {type(e).__name__}: {e}")
            logger.error("Please check your configuration and try again.")
            sys.exit(1)

    # Restarted in the sleep pose: he rests there quietly until called, but a restart is not bedtime, so the
    # wake word alone wakes him (household choice, 2026-10-27, after the strict check missed two real calls
    # following an update). Only "go to sleep" makes the name check strict.
    started_asleep = app_lifecycle.wake_up_if_sleeping(robot, logger, stay_asleep=config.HYBRID_RUNTIME_ENABLED)
    started_asleep = started_asleep and config.HYBRID_RUNTIME_ENABLED

    daemon_client = getattr(robot, "client", None)
    daemon_url = f"http://{getattr(daemon_client, 'host', 'localhost')}:{getattr(daemon_client, 'port', 8000)}"
    speaker_direction = None
    if config.SPEAKER_FOLLOWING_ENABLED:
        from reachy_mini_conversation_app.moves import head_world_yaw
        from reachy_mini_conversation_app.speaker_direction import SpeakerDirection

        speaker_direction = SpeakerDirection(
            daemon_url,
            # The mic array is in the head, so its directions are relative to where the head faces.
            head_yaw=lambda: head_world_yaw(robot.get_current_head_pose()),
        )
    # Filled once the hybrid runtime exists: bending an antenna wakes Reachy as his name does.
    antenna_touch_handlers: list[Callable[[], None]] = []

    def on_antenna_touch() -> None:
        for handler in antenna_touch_handlers:
            handler()

    movement_manager = MovementManager(
        current_robot=robot,
        speaker_direction=speaker_direction.recent_speech_yaw if speaker_direction is not None else None,
        on_antenna_touch=on_antenna_touch if config.ANTENNA_TOUCH_WAKE else None,
    )
    if started_asleep:
        movement_manager.go_to_sleep()

    face_service = None
    if config.FACE_RECOGNITION_ENABLED and not args.no_camera:
        from reachy_mini_conversation_app.camera_frames import (
            encode_jpeg,
            decode_image,
            capture_frame,
            boost_dim_frame,
        )
        from reachy_mini_conversation_app.face_identity import FaceRegistry, FaceRecognitionService
        from reachy_mini_conversation_app.household_memory import memory_path_for_instance

        face_service = FaceRecognitionService(
            lambda: boost_dim_frame(capture_frame(robot.media)),
            FaceRegistry(memory_path_for_instance(instance_path).parent / "faces"),
            encode_jpeg=encode_jpeg,
            decode_image=decode_image,
        )

    voice_service = _build_voice_identity(instance_path)

    def current_person_id() -> str | None:
        """Return who the camera recognizes in front of the robot, if anyone."""
        seen = face_service.person_in_front() if face_service is not None else None
        return seen.match.person_id if seen is not None else None

    deps = ToolDependencies(
        reachy_mini=robot,
        movement_manager=movement_manager,
        instance_path=instance_path,
        camera_enabled=not args.no_camera,
        face_recognition=face_service,
        voice_identity=voice_service,
        current_person_id=current_person_id if face_service is not None else None,
    )
    deps.home_hub = _build_home_devices()
    deps.tv = _build_tv()
    deps.display = _build_display()
    deps.now_playing = _build_now_playing(deps.display)
    morning_page = _build_morning_page(deps.display)
    window_planes = _build_window_planes(deps.display)
    deps.maribel = _build_maribel()
    deps.claude_code = _build_claude_code(instance_path)
    deps.whatsapp = _build_whatsapp()

    def build_handler(startup_voice: Optional[str] = None) -> ConversationHandler:
        """Build the selected realtime handler for the current runtime config."""
        handler = _build_conversation_handler(
            deps,
            get_realtime_provider(),
            instance_path=instance_path,
            startup_voice=startup_voice,
            logger=logger,
        )
        if face_service is not None:
            handler.set_identity_hint_provider(face_service.identity_hint)
        return handler

    stream_manager: LocalStream | None = None
    hybrid_runtime: HybridRuntime | None = None
    phone_stories: PhoneStories | None = None
    if config.HYBRID_RUNTIME_ENABLED:
        from reachy_mini_conversation_app.ambient import AmbientAudioBuffer
        from reachy_mini_conversation_app.wake_word import TranscriptWakeWordDetector, transcript_aliases
        from reachy_mini_conversation_app.scribe_stt import ScribeTranscriber
        from reachy_mini_conversation_app.local_actions import LocalActionExecutor
        from reachy_mini_conversation_app.hybrid_runtime import HybridRuntime
        from reachy_mini_conversation_app.ambient_context import (
            AmbientContextConfig,
            AmbientContextStrategy,
            AmbientContextProcessor,
        )
        from reachy_mini_conversation_app.local_intent_router import LocalIntentRouter
        from reachy_mini_conversation_app.local_audio_backends import RmsEnergyVAD, OpenAICompatibleLocalSTT

        def build_hybrid_handler() -> ConversationHandler:
            """Build a provider only after an explicit hybrid activation."""
            startup_voice = startup_settings.voice
            if stream_manager is not None:
                startup_voice = stream_manager.get_startup_voice() or startup_voice
            return build_handler(startup_voice)

        def queue_activation_acknowledgement(reason: str) -> None:
            """Queue a small movement-layer acknowledgment without motor I/O, then face the speaker."""
            movement_manager.acknowledge_activation()
            # Whoever bent an antenna or put a hat on him is right there; the last voice heard may be someone else's. An awaited
            # answer or an announcement follows Reachy's own voice.
            if config.SPEAKER_FOLLOWING_ENABLED and reason not in (
                "antenna_touch",
                "awaited_answer",
                "announcement",
                "hat",
            ):
                movement_manager.turn_toward_speaker()
            if face_service is not None:
                # Start recognizing now so the name is known when the provider's startup context is sent.
                face_service.set_active(True)

        # People recognized during the current conversation, for per-person follow-up windows.
        conversation_people: set[str] = set()

        def follow_up_window_for() -> float:
            """Wait longer for an answer while someone who needs more time (e.g. Enzo) is in the conversation."""
            windows = config.HYBRID_FOLLOW_UP_BY_PERSON
            if not windows:
                return 0.0
            person = current_person_id() if face_service is not None else None
            if person:
                conversation_people.add(person)
            return max((windows.get(person_id, 0.0) for person_id in conversation_people), default=0.0)

        async def on_cloud_session(active: bool) -> None:
            """Follow faces and lower Spotify while a wake-word conversation is open; undo both afterwards."""
            from reachy_mini_conversation_app.tools.spotify_control import SPOTIFY_DUCKER

            conversation_people.clear()
            if deps.writing is not None:
                # A conversation pauses writing practice; it goes on from the same letter once it closes.
                deps.writing.pause() if active else deps.writing.resume()

            if config.SPEAKER_FOLLOWING_ENABLED:
                movement_manager.set_conversation_active(active)
            if face_service is not None:
                face_service.set_active(active)
            if active:
                await SPOTIFY_DUCKER.session_started()
            else:
                await SPOTIFY_DUCKER.session_ended()

        def silence_local_output() -> None:
            """Stop queued local movement and playback through their owners."""
            movement_manager.clear_move_queue()
            if stream_manager is not None:
                stream_manager.clear_audio_queue()

        context_processor: AmbientContextProcessor | None = None
        wake_detector: TranscriptWakeWordDetector | None = None
        intent_router: LocalIntentRouter | None = None
        action_executor: LocalActionExecutor | None = None
        local_processor: AmbientContextProcessor | None = None
        request_transcriber: RequestTranscriber | None = None
        name_check_transcriber: Callable[[Any], Awaitable[str]] | None = None
        if config.LOCAL_STT_BASE_URL is not None:
            context_strategy = (
                AmbientContextStrategy.CONTINUOUS_TRANSCRIPT
                if config.LOCAL_CONTEXT_STRATEGY == "continuous"
                else AmbientContextStrategy.ACTIVATION_BUFFER
            )
            local_stt = OpenAICompatibleLocalSTT(
                config.LOCAL_STT_BASE_URL,
                model=config.LOCAL_STT_MODEL,
                request_model=config.LOCAL_STT_REQUEST_MODEL,
                language=config.REALTIME_TRANSCRIPTION_LANGUAGE,
                timeout_seconds=config.LOCAL_STT_TIMEOUT_SECONDS,
                max_text_chars=config.LOCAL_CONTEXT_MAX_CHARS,
            )
            if config.LOCAL_STT_REQUEST_MODEL:
                request_transcriber = local_stt.transcribe_request
                # The ambient model checks the name in the wake audio first; the request model is the second try.
                name_check_transcriber = local_stt.transcribe
            context_processor = AmbientContextProcessor(
                vad=RmsEnergyVAD(threshold=config.LOCAL_VAD_RMS_THRESHOLD),
                stt=local_stt,
                config=AmbientContextConfig(
                    strategy=context_strategy,
                    transcript_window_seconds=config.LOCAL_CONTEXT_WINDOW_SECONDS,
                    max_transcript_chars=config.LOCAL_CONTEXT_MAX_CHARS,
                    min_silence_seconds=config.LOCAL_VAD_SILENCE_SECONDS,
                    stt_timeout_seconds=config.LOCAL_STT_TIMEOUT_SECONDS,
                    latin_script_only=config.LOCAL_STT_LATIN_ONLY,
                ),
            )
            if context_strategy is AmbientContextStrategy.CONTINUOUS_TRANSCRIPT:
                local_processor = context_processor
                # With acoustic wake too, this is the backup for a wake word spoken mid-sentence.
                wake_detector = TranscriptWakeWordDetector(
                    config.LOCAL_WAKE_WORD,
                    aliases=transcript_aliases(config.LOCAL_WAKE_WORD),
                    cooldown_seconds=config.LOCAL_WAKE_COOLDOWN_SECONDS,
                )
                context_processor.set_name_probe(wake_detector.mentions_wake_word)
                intent_router = LocalIntentRouter(wake_word=config.LOCAL_WAKE_WORD)
                action_executor = LocalActionExecutor(
                    deps,
                    stop_callback=silence_local_output,
                    silence_callback=silence_local_output,
                )
            else:
                logger.info(
                    "Activation-buffer context selected; transcript wake disabled and keyboard stays available"
                )
            logger.info(
                "Local ambient processing enabled strategy=%s endpoint=loopback",
                context_strategy.value,
            )
        else:
            logger.info("Local STT endpoint not configured; keyboard/acoustic activation needs no STT")

        from reachy_mini_conversation_app.hybrid_runtime import AddresseeChecker

        addressee_check: AddresseeChecker | None = None
        gemini_key = (config.GEMINI_API_KEY or "").strip()
        recent_audio_fn = (
            (
                lambda seconds: (
                    deps.voice_identity.recent_audio_wav(seconds) if deps.voice_identity is not None else None
                )
            )
            if deps.voice_identity is not None
            else None
        )
        if config.HYBRID_ADDRESSEE_CHECK_ENABLED and gemini_key:
            from reachy_mini_conversation_app.camera_frames import capture_jpeg
            from reachy_mini_conversation_app.addressee_check import GeminiAddresseeCheck

            addressee_check = GeminiAddresseeCheck(
                api_key=gemini_key,
                recent_audio=recent_audio_fn,
                camera=(lambda: capture_jpeg(deps.reachy_mini.media)) if deps.camera_enabled else None,
            )
            logger.info("Gemini multimodal addressee check enabled: side conversations and TV close early")
        elif config.HYBRID_ADDRESSEE_CHECK_ENABLED and (config.OPENAI_API_KEY or "").strip():
            from reachy_mini_conversation_app.addressee_check import AddresseeCheck

            addressee_check = AddresseeCheck(
                api_key=(config.OPENAI_API_KEY or "").strip(), model=config.OPENAI_LIVE_BACKEND_MODEL
            )
            logger.info("Addressee check enabled: side conversations close the conversation early")

        activation_router = None
        if config.ACTIVATION_ROUTER_ENABLED and gemini_key:
            from reachy_mini_conversation_app.activation_router import ActivationRouter

            activation_router = ActivationRouter(api_key=gemini_key, recent_audio=recent_audio_fn)
            logger.info("Gemini activation pre-router enabled: pre-loads skills, eager camera, child tone")

        quick, reply_speaker = _build_quick_commands(deps)
        command_guesser = None
        if quick is not None and gemini_key and config.COMMAND_GUESS != "off":
            from reachy_mini_conversation_app.command_guess import CommandGuesser

            command_guesser = CommandGuesser(
                api_key=gemini_key,
                routines=lambda: deps.home_hub.layout.routines if deps.home_hub is not None else (),
                act=config.COMMAND_GUESS == "on",
            )
            logger.info("Second opinion on unrecognized commands: %s", config.COMMAND_GUESS)

        async def on_listening(listening: bool) -> None:
            """Lower Spotify the moment Reachy hears his name, like a smart speaker; restore it afterwards."""
            from reachy_mini_conversation_app.tools.spotify_control import SPOTIFY_DUCKER

            if listening:
                if deps.home_hub is not None:
                    deps.home_hub.read_ahead()  # most requests are about the lights
                await SPOTIFY_DUCKER.session_started()
            else:
                await SPOTIFY_DUCKER.session_ended()

        # Game answers only (Eduardo agreed 2026-11-03): Scribe v2 in the cloud, the local model when it fails.
        game_transcriber = (
            ScribeTranscriber(config.ELEVENLABS_API_KEY)
            if config.ELEVENLABS_API_KEY and config.GAME_ANSWERS_SCRIBE
            else None
        )
        hybrid_runtime = HybridRuntime(
            build_hybrid_handler,
            ambient_buffer=AmbientAudioBuffer(max_seconds=config.HYBRID_AMBIENT_BUFFER_SECONDS),
            local_processor=local_processor,
            context_processor=context_processor,
            wake_detector=wake_detector,
            acoustic_wake_detector=acoustic_wake_detector,
            wake_clips=wake_clips,
            conversation_recorder=conversation_recorder,
            intent_router=intent_router,
            action_executor=action_executor,
            local_processing_close_callback=context_processor.close if context_processor is not None else None,
            acknowledgement_callback=queue_activation_acknowledgement,
            cloud_session_observer=on_cloud_session,
            inactivity_timeout_s=config.HYBRID_CLOUD_INACTIVITY_SECONDS or 0.0,
            follow_up_window_s=config.HYBRID_FOLLOW_UP_SECONDS,
            follow_up_window_for=follow_up_window_for,
            addressee_check=addressee_check,
            activation_router=activation_router,
            quick_commands=quick.handle if quick is not None else None,
            command_guesser=command_guesser,
            reply_speaker=reply_speaker,
            speaking_callback=getattr(movement_manager, "set_speaking", None),
            request_transcriber=request_transcriber,
            name_check_transcriber=name_check_transcriber,
            game_transcriber=game_transcriber,
            listening_observer=on_listening,
            # The thinking tilt starts when the speaker stops, not when Gemini hears the request again.
            thinking_observer=lambda thinking: (
                movement_manager.start_thinking() if thinking else movement_manager.stop_thinking()
            ),
            speaker_direction=speaker_direction.recent_speech_yaw if speaker_direction is not None else None,
            prewarm_connection=config.HYBRID_EARLY_CONNECT_ENABLED,
            wake_followup_timeout_s=config.LOCAL_WAKE_FOLLOWUP_TIMEOUT_SECONDS,
        )
        runtime_for_tools = hybrid_runtime
        if deps.tv is not None:
            tv = deps.tv
            hybrid_runtime.set_strict_wake(lambda: bool(tv.reported_on))
        if deps.now_playing is not None:
            now_playing = deps.now_playing
            hybrid_runtime.set_music_playing(lambda: bool(now_playing.playing))
        deps.expect_answer = hybrid_runtime.expect_answer
        deps.record_message = hybrid_runtime.record_message
        if wake_clips is not None:
            deps.mark_missed = hybrid_runtime.mark_missed
            deps.mark_false_wake = hybrid_runtime.mark_false_wake
        deps.stream_call = hybrid_runtime.stream_call
        calls = _start_calls(deps, hybrid_runtime, movement_manager, quick)
        import concurrent.futures

        from reachy_mini_conversation_app.timers import Timer, Timers, Ringing
        from reachy_mini_conversation_app.local_speech import SAMPLE_RATE
        from reachy_mini_conversation_app.quick_commands import switch_wobble, restore_wobble
        from reachy_mini_conversation_app.household_memory import memory_path_for_instance

        def quiet_head(quiet: bool) -> None:
            """Hold the head still with the speech wobble off, so a pat shows; or let it move again."""
            movement_manager.hold_still(quiet)
            if quiet:
                switch_wobble(robot, on=False)
            else:
                restore_wobble(robot)

        timer_runtime = hybrid_runtime

        def announce(text: str, language: str, audio: Any, on_spoken: Callable[[], None]) -> None:
            """Say ``text``, or play ``audio`` (local speech rate), once Reachy is free."""
            recorded = (SAMPLE_RATE, audio) if audio is not None else None
            timer_runtime.request_announcement(text, language, audio=recorded, on_spoken=on_spoken)

        ringing = Ringing(announce, quiet_head, movement_manager.head_touches)
        ringing.run()

        def ring(timer: Timer) -> None:
            """Have the open conversation say a timer is up; with none open, ring until someone stops it."""
            loop = timer_runtime.loop
            if loop is not None:
                note = f"[Your {timer.kind} '{timer.label}' just went off. Tell them now, in your own words: {timer.speak}]"
                telling = asyncio.run_coroutine_threadsafe(timer_runtime.tell_conversation(note), loop)
                try:
                    told = telling.result(5.0)
                except concurrent.futures.TimeoutError:
                    telling.cancel()
                    told = False
                if told:
                    return
            ringing.start(timer)

        deps.timers = Timers(memory_path_for_instance(instance_path).parent / "timers.json", ring)
        deps.timers.start()

        def antenna_touched() -> None:
            """Stop a ringing alarm; else wake him, unless privacy or quiet hours hold, or a call rings or is on."""
            if ringing.stop("antenna"):
                return
            if not listening_allowed():
                logging.getLogger(__name__).info("Antenna touched during privacy or quiet hours; ignored")
                return
            if calls is not None and calls.busy:
                logging.getLogger(__name__).info("Antenna touched during a call; ignored")
                return
            hybrid_runtime.request_activation("antenna_touch")

        antenna_touch_handlers.append(antenna_touched)
        if deps.display is not None:
            from reachy_mini_conversation_app.writing_mode import WritingMode

            deps.writing = WritingMode(
                display=deps.display,
                say=hybrid_runtime.request_announcement,
                quiet_head=quiet_head,
                touches=movement_manager.head_touches,
            )
        deps.games = _build_games(deps, hybrid_runtime, movement_manager, robot, calls)
        games, writing = deps.games, deps.writing
        # Stories told on a phone from the admin app, with its drawings and the same ways of hearing answers.
        phone_stories = PhoneStories(
            _story_games(Path(config.GAME_DATA_DIR), ("pictures", "screens")),
            cloud=game_transcriber,
            local=request_transcriber,
        )

        def room_heard(text: str) -> bool:
            """Offer a room transcript to a ringing alarm ("¡para!"), the game, then writing practice ("pausa", "¡ya!")."""
            return (
                ringing.heard(text)
                or (games is not None and games.heard(text))
                or (writing is not None and writing.hear(text))
            )

        hybrid_runtime.set_room_listener(room_heard)
        if deps.writing is not None:
            writing_gate = deps.writing
            game_gate = deps.games.addressed if deps.games is not None else None

            async def cloud_gate(text: str) -> Any:
                """Step writing practice on "¡Listo, Richie!", then let a game answer, before a conversation opens."""
                reply = writing_gate.addressed(text)
                if reply is not None:
                    return reply
                return await game_gate(text) if game_gate is not None else None

            games_host = deps.games
            hybrid_runtime.set_cloud_gate(
                cloud_gate,
                active=lambda: writing_gate.active or (games_host is not None and games_host.active),
            )
            hybrid_runtime.set_context_note(writing_gate.context_note)
        if deps.maribel is not None:
            from reachy_mini_conversation_app.maribel import MaribelReply
            from reachy_mini_conversation_app.quick_commands import guess_language

            def speak_late_reply(reply: MaribelReply) -> None:
                """Say a reply that came after Reachy stopped waiting, once he is free."""
                answer = quick.answer_maribel if quick is not None and reply.type == "question" else None
                runtime_for_tools.request_announcement(reply.speak, guess_language(reply.speak), answer=answer)

            deps.maribel.on_late_reply = speak_late_reply
        if deps.claude_code is not None:
            from reachy_mini_conversation_app.claude_code import (
                DONE,
                READY,
                DEPLOYED,
                QUESTION,
                Job,
                answer_handler,
            )

            claude_code = deps.claude_code

            def speak_claude_news(job: Job) -> None:
                """Say what Claude reported about a change once free; listen for an answer or follow-up reply."""
                if job.state == QUESTION:
                    answer = answer_handler(
                        claude_code, job, face_service, config.CLAUDE_CODE_PEOPLE, deps.voice_identity
                    )
                    runtime_for_tools.request_announcement(job.speak, job.language, answer=answer)
                elif job.state in (READY, DEPLOYED, DONE):
                    runtime_for_tools.request_announcement(job.speak, job.language, open_on_reply=True, listen_s=10.0)
                else:
                    runtime_for_tools.request_announcement(job.speak, job.language)

            claude_code.on_announce = speak_claude_news

        def go_to_standby() -> dict[str, Any]:
            """Sleep pose, then close the conversation after the good night; the wake word still works."""
            movement_manager.go_to_sleep()
            runtime_for_tools.request_close("go_to_sleep")
            return {
                "status": "sleeping",
                "wakes_on_name": True,
                "note": "Say one short good night now, once. You no longer hear the room.",
            }

        def end_conversation(goodbye: bool = True) -> dict[str, Any]:
            """Close the conversation after Reachy's goodbye (or his last line); the wake word starts a new one."""
            closing = runtime_for_tools.request_close("assistant_ended")
            if not closing:
                return {"status": "no_conversation"}
            if not goodbye:
                return {"status": "ending"}
            return {
                "status": "ending",
                "note": "Say one short goodbye now, once. You no longer hear the room; do not say goodbye again.",
            }

        deps.standby = go_to_standby
        deps.end_conversation = end_conversation
        deps.request_after_close = runtime_for_tools.request_after_close
        if context_processor is not None:
            # Also needed with acoustic wake: the runtime takes the request after the wake from local STT.
            context_processor.set_transcript_observer(hybrid_runtime.observe_local_transcript)
        from reachy_mini_conversation_app.tools.spotify_control import SPOTIFY_DUCKER

        SPOTIFY_DUCKER.music_playing_callback = getattr(hybrid_runtime, "request_music_wind_down", None)
        SPOTIFY_DUCKER.music_stopped_callback = getattr(hybrid_runtime, "cancel_music_wind_down", None)
        handler: ConversationHandler | HybridRuntime = hybrid_runtime
        logger.info("Hybrid runtime enabled; provider construction deferred until activation")
    else:
        handler = build_handler(startup_settings.voice)

    own_ui_server = None

    effective_settings_app = settings_app
    if args.ui and settings_app is None:
        effective_settings_app = FastAPI()

        @effective_settings_app.middleware("http")
        async def _no_cache(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            """Serve everything no-store so browsers don't keep stale UI modules."""
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

    stream_manager = LocalStream(
        handler,
        robot,
        settings_app=effective_settings_app,
        instance_path=instance_path,
        handler_factory=None if hybrid_runtime is not None else build_handler,
        startup_voice=startup_settings.voice,
        hybrid_runtime=hybrid_runtime,
        face_recognition=face_service,
        background_tasks=[
            task
            for task in (
                watch_event_loop,
                deps.now_playing.run if deps.now_playing is not None else None,
                morning_page.run if morning_page is not None else None,
                window_planes.run if window_planes is not None else None,
                deps.tv.watch if deps.tv is not None and hybrid_runtime is not None else None,
            )
            if task is not None
        ],
    )

    if voice_service is not None:
        if hybrid_runtime is not None:
            voice_service.own_voice_until = stream_manager.playback_until
            hybrid_runtime.set_voice_tap(voice_service.feed)
            voice_service.start()
        else:
            deps.voice_identity = None  # without the hybrid runtime no microphone frames reach it

    if speaker_direction is not None:
        # Reachy's own voice through his speaker is not someone to turn toward.
        speaker_direction.own_voice_until = stream_manager.playback_until

    # The page is served immediately, so the API must be live before the slow startup work below.
    if effective_settings_app is not None:
        stream_manager._init_settings_ui_if_needed()

    go_to_sleep_lock = threading.Lock()
    go_to_sleep_requested = threading.Event()

    def go_to_sleep_and_stop_app() -> dict[str, Any]:
        """Put Reachy to sleep, then stop the current app."""
        if not go_to_sleep_lock.acquire(blocking=False):
            return {"status": "already_requested"}

        try:
            if go_to_sleep_requested.is_set():
                return {"status": "already_requested"}
            go_to_sleep_requested.set()

            logger.info("Going to sleep before stopping conversation app.")
            sleep_error: str | None = None

            try:
                robot.disable_wobbling()
            except Exception as e:
                logger.debug("Error disabling wobbling before sleep: %s", e)

            movement_manager.stop(reset_to_neutral=False)

            try:
                robot.goto_sleep()
            except Exception as e:
                sleep_error = f"{type(e).__name__}: {e}"
                logger.error("Failed to move Reachy Mini to sleep pose: %s", e)

            stop_current_app_requested = False
            if app_stop_event is None or not app_stop_event.is_set():
                stop_current_app_requested = app_lifecycle.request_stop_current_app(robot, logger)
            local_stop_requested = True
            if app_stop_event is not None:
                app_stop_event.set()
            else:
                try:
                    stream_manager.close()
                except Exception as e:
                    local_stop_requested = False
                    logger.error("Error while closing stream manager after go_to_sleep: %s", e)

            result: dict[str, Any] = {
                "status": "sleeping" if sleep_error is None else "stop_requested",
                "stop_current_app_requested": stop_current_app_requested,
                "local_stop_requested": local_stop_requested,
            }
            if sleep_error is not None:
                result["error"] = f"go_to_sleep movement failed: {sleep_error}"
            return result
        finally:
            go_to_sleep_lock.release()

    deps.go_to_sleep = go_to_sleep_and_stop_app

    def run_go_to_sleep_tool() -> dict[str, Any]:
        return app_lifecycle.run_go_to_sleep_tool(deps, logger)

    if args.ui and settings_app is None and effective_settings_app is not None:
        import uvicorn

        own_ui_server = uvicorn.Server(
            uvicorn.Config(effective_settings_app, host="0.0.0.0", port=7860, log_level="warning")
        )
        threading.Thread(target=own_ui_server.run, daemon=True, name="ui-server").start()
        logger.info("Web UI available at http://localhost:7860")

    control = ControlApi(
        deps,
        hybrid_runtime,
        load_or_create_token(Path(config.APP_CONTROL_TOKEN_FILE)),
        wake_store=wake_store,
        phone_stories=phone_stories,
    )
    control_server = start_control_server(control, config.APP_CONTROL_PORT)

    def privacy_changed(on: bool) -> None:
        """Privacy on: asleep, any conversation closed, the e-ink card says so; off: his own card again."""
        if on:
            control.go_to_sleep()
        if deps.display is not None:
            deps.display.set_resting_card(render_text(["Privacy on"]) if on else None)
            if on:
                deps.display.show_home()

    rest_minutes = resolve_rest_after_idle_minutes()
    if hybrid_runtime is not None and rest_minutes is not None:
        from reachy_mini_conversation_app.rest_timer import RestTimer

        def kept_up() -> bool:
            """Return whether a game (playing or paused) or a WhatsApp call keeps him up."""
            games, calls = deps.games, deps.calls
            return bool((games is not None and games.active) or (calls is not None and calls.busy))

        RestTimer(
            rest_minutes * 60.0,
            runtime=hybrid_runtime,
            movement_manager=movement_manager,
            go_to_sleep=control.go_to_sleep,
            busy=kept_up,
        ).start()

    PRIVACY.add_listener(privacy_changed)

    def hat_may_wake() -> bool:
        """Return whether a hat may wake him: not quiet, and no call, game or story under way."""
        games, calls = deps.games, deps.calls
        return (
            listening_allowed() and not (games is not None and games.active) and not (calls is not None and calls.busy)
        )

    hat_greetings = HatGreetings(hat_may_wake)
    hat_stings = HatStings(Path(config.GAME_DATA_DIR) / "hats" / "sounds")

    def hat_changed(profile: str | None) -> None:
        """Close any open conversation so the next is in the hat's character and voice; taking a hat off is silent.

        A new hat gets a gasp, and Reachy wakes to greet in character when ``hat_greetings`` allows it; while he
        is still starting there is no loop yet and nothing to greet with. The hat's sting plays at once,
        while the conversation connects.
        """
        runtime = hybrid_runtime
        loop = runtime.loop if runtime is not None else None
        if profile is not None and runtime is not None and loop is not None and hat_greetings.claim():
            greeter, hat = runtime, profile

            async def greet_in_character() -> None:
                await stream_manager.request_backend_restart("hat_changed")
                sting = hat_stings.get(hat)
                await greeter.activate(
                    "hat",
                    opening_note=HAT_ON_NOTE,
                    opening_sound=(STING_RATE, sting) if sting is not None else None,
                )

            asyncio.run_coroutine_threadsafe(greet_in_character(), loop)
        else:
            stream_manager.mark_restart_requested("hat_changed")
        if profile is not None:
            queue_intent_move(movement_manager, "amazed")  # blocks while the move library first loads

    def card_changed(card: Card | None) -> None:
        """Play the story or game of a card put in his hat, waking him for it; pause it when the card comes out."""
        runtime, host = hybrid_runtime, deps.games
        loop = runtime.loop if runtime is not None else None
        if runtime is None or host is None or loop is None:
            return

        async def on_runtime_loop() -> None:
            if card is None:
                host.card_out()
                return
            if not listening_allowed() or (deps.calls is not None and deps.calls.busy):
                logger.info("Card not played: privacy, quiet hours or a call")
                return
            if movement_manager.sleeping:
                movement_manager.wake_up()
                runtime.set_asleep(False)
            runtime.request_close("card")
            host.card_in(card.game, card.language)

        asyncio.run_coroutine_threadsafe(on_runtime_loop(), loop)

    hats = HatWatcher(daemon_url, hat_changed, card_changed)
    if PRIVACY.on:
        privacy_changed(True)

    try:
        app_lifecycle.initialize_tools_with_default_fallback(instance_path, logger)
    except Exception as e:
        logger.error("Failed to initialize tools: %s", e)
        sys.exit(1)

    # Each async service → its own thread/loop
    movement_manager.start()
    hats.start()
    if speaker_direction is not None:
        speaker_direction.start()
        if hybrid_runtime is None:
            # Without the hybrid runtime the conversation is always open.
            movement_manager.set_conversation_active(True)
    if face_service is not None:
        face_service.start()
        if hybrid_runtime is None:
            face_service.set_active(True)
    if deps.display is not None:
        deps.display.start()
    # Audio-reactive head motion follows SDK playback. The explicit simulator
    # output bypass does not feed assistant PCM into this wobbler.
    if config.SPEECH_WOBBLE_ENABLED:
        robot.enable_wobbling()
    else:
        robot.disable_wobbling()
        logger.info("Speech wobbling disabled by configuration")

    timeout_minutes = resolve_app_timeout_minutes()
    if timeout_minutes is not None:
        _start_inactivity_timeout_thread(timeout_minutes, stream_manager, logger, app_stop_event, run_go_to_sleep_tool)

    def poll_stop_event() -> None:
        """Poll the stop event to allow graceful shutdown.

        Deliberately does NOT put the robot to sleep: an external stop
        (mobile app, dashboard, app switch) means "stop this app", not
        "power the robot down" — the daemon returns it to the neutral
        pose afterwards, awake and ready for the next app. Sleeping is
        reserved for the explicit paths (the voice go_to_sleep tool and
        the inactivity timeout).
        """
        if app_stop_event is not None:
            app_stop_event.wait()

        logger.info("App stop event detected, shutting down...")
        try:
            stream_manager.close()
        except Exception as e:
            logger.error(f"Error while closing stream manager: {e}")

    if app_stop_event:
        threading.Thread(target=poll_stop_event, daemon=True).start()

    try:
        stream_manager.launch()
    except KeyboardInterrupt:
        logger.info("Keyboard interruption in main thread... closing server.")
    finally:
        if own_ui_server is not None:
            own_ui_server.should_exit = True
        control_server.should_exit = True

        # Stop the motion writes without changing the robot's posture. If
        # the shutdown came from the voice go_to_sleep tool the robot is
        # already in the sleep pose; on a plain stop it stays awake and
        # the daemon returns it to neutral once the process exits.
        movement_manager.stop(reset_to_neutral=False)
        hats.stop()
        if speaker_direction is not None:
            speaker_direction.stop()
        if face_service is not None:
            face_service.stop()
        if deps.display is not None:
            deps.display.stop()
        try:
            robot.disable_wobbling()
        except Exception as e:
            logger.debug(f"Error disabling wobbling during shutdown: {e}")

        # Ensure media is explicitly closed before disconnecting
        try:
            robot.media.close()
        except Exception as e:
            logger.debug(f"Error closing media during shutdown: {e}")

        # A conversation open at exit leaves Spotify lowered or an episode paused; put it back.
        if hybrid_runtime is not None:
            from reachy_mini_conversation_app.tools.spotify_control import SPOTIFY_DUCKER

            SPOTIFY_DUCKER.restore_on_exit()

        # prevent connection to keep alive some threads
        robot.client.disconnect()
        time.sleep(1)
        logger.info("Shutdown complete.")


class ReachyMiniConversationApp(ReachyMiniApp):  # type: ignore[misc]
    """Reachy Mini Apps entry point for the conversation app."""

    custom_app_url = "http://0.0.0.0:7860/"
    dont_start_webserver = False

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the Reachy Mini conversation app."""
        asyncio.set_event_loop(asyncio.new_event_loop())

        args, _ = parse_args()

        instance_path = self._get_instance_path().parent
        run(
            args,
            robot=reachy_mini,
            app_stop_event=stop_event,
            settings_app=self.settings_app,
            instance_path=instance_path,
        )


if __name__ == "__main__":
    app = ReachyMiniConversationApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
