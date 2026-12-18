"""Stories on a phone: the story engine runs here, with a phone as its speaker and microphone (docs/features/phone-stories.md).

The admin app opens ``/phone-story`` on the control API through its relay and stays connected for the whole story.
Every line goes to the phone as audio, followed by a mark; the phone says when the mark has played, and for a
question it then records for the listening window and sends that back. Noises and the lines everybody says count
when the microphone gets clearly louder than the car's hum (no speech model); a choice and "¿Otro cuento?" are
heard by Scribe with the options as keyterms, or by the local speech model when Scribe is unavailable. Nothing is
kept: the audio is dropped once heard. Reachy himself is not used and can do other things meanwhile.
"""

import io
import json
import time
import base64
import asyncio
import logging
from typing import Any, Final
from collections.abc import Mapping, Callable, Awaitable

import numpy as np
from PIL import Image

from reachy_mini_conversation_app.games.base import Game, GameContext, GameServices
from reachy_mini_conversation_app.hybrid_runtime import GameTranscriber, RequestTranscriber
from reachy_mini_conversation_app.conversation_handler import AudioFrame
from reachy_mini_conversation_app.games.big_brain_audio import RATE, Audio


logger = logging.getLogger(__name__)

# The phone keeps listening this long past the story's own wait, so an answer started late is heard whole.
LISTEN_TAIL_S: Final[float] = 1.5
# What a question with no wait of its own listens for.
DEFAULT_LISTEN_S: Final[float] = 6.0
# A mark the phone never reports (a lost message) counts as played this long after it should have.
PLAYED_MARGIN_S: Final[float] = 10.0
# The listening window comes back within this much more than its length, or is taken as silence.
HEARD_MARGIN_S: Final[float] = 5.0
# The most microphone audio one answer may send (a phone that never stops is cut off here).
MAX_HEARD_S: Final[float] = 20.0
# Joining in, without a speech model: at least JOIN_S of 50 ms frames JOIN_DB over the window's hum (its quieter
# HUM_PERCENTILE of frames, the car's steady noise) and over JOIN_FLOOR_DB, so a quiet car needs a real noise too.
FRAME_S: Final[float] = 0.05
HUM_PERCENTILE: Final[float] = 20.0
JOIN_DB: Final[float] = 10.0
JOIN_FLOOR_DB: Final[float] = -45.0
JOIN_S: Final[float] = 0.3
# What a noise heard answers (the story only checks that something was said).
JOINED: Final[str] = "♪"
# Pictures go to the phone as JPEGs at most this wide.
PICTURE_SIDE: Final[int] = 1024
PICTURE_QUALITY: Final[int] = 75
_TICK_S: Final[float] = 0.05

# Something for the phone: JSON text, or story audio (RATE mono 16-bit little-endian PCM).
Send = Callable[[str | bytes], Awaitable[None]]
Answer = Callable[[str], Awaitable[object]]


def _frame_db(samples: Audio, rate: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return each FRAME_S frame's level in dB below full scale."""
    frame = max(1, int(rate * FRAME_S))
    usable = len(samples) // frame * frame
    if usable == 0:
        return np.zeros(0)
    power = np.mean((samples[:usable].astype(np.float64) / 32768.0).reshape(-1, frame) ** 2, axis=1)
    levels: np.ndarray[Any, np.dtype[np.float64]] = 10 * np.log10(np.maximum(power, 1e-12))
    return levels


def joined_in(samples: Audio, rate: int) -> bool:
    """Whether a noise stands out of ``samples``: JOIN_S of frames JOIN_DB over the hum and over JOIN_FLOOR_DB."""
    levels = _frame_db(samples, rate)
    if not len(levels):
        return False
    hum = float(np.percentile(levels, HUM_PERCENTILE))
    loud = int(np.count_nonzero(levels >= max(hum + JOIN_DB, JOIN_FLOOR_DB)))
    joined = loud * FRAME_S >= JOIN_S
    logger.info(
        "Phone story noise hum_db=%.0f peak_db=%.0f loud_s=%.2f joined=%s", hum, levels.max(), loud * FRAME_S, joined
    )
    return joined


def phone_picture(png: bytes) -> str | None:
    """Return a story picture as a JPEG data URL small enough to send, or None when it cannot be read."""
    try:
        with Image.open(io.BytesIO(png)) as image:
            image.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
            jpeg = io.BytesIO()
            image.convert("RGB").save(jpeg, "JPEG", quality=PICTURE_QUALITY)
    except (OSError, ValueError) as error:
        logger.warning("Phone story picture unreadable: %s", type(error).__name__)
        return None
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode("ascii")


class PhoneStory:
    """One phone telling stories: the first one named, then any the children pick at "¿Otro cuento?"."""

    def __init__(
        self,
        stories: Mapping[str, Callable[[], Game]],
        send: Send,
        *,
        cloud: GameTranscriber | None = None,
        local: RequestTranscriber | None = None,
    ) -> None:
        """Tell ``stories`` (key to game factory) through ``send``; answers heard by ``cloud``, else ``local``."""
        self._stories = stories
        self._send = send
        self._cloud = cloud
        self._local = local
        self._outbox: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self._marks = 0
        self._played: dict[int, asyncio.Future[None]] = {}
        self._heard: dict[int, asyncio.Future[None]] = {}
        self._mic: dict[int, list[bytes]] = {}
        self._listening: int | None = None
        self._hints: tuple[str, ...] = ()
        self._context: GameContext | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    # From the phone ------------------------------------------------------------------------------

    def received(self, message: str | bytes) -> None:
        """Take a message from the phone: microphone audio while it listens, or a mark played, heard, a pause."""
        if isinstance(message, bytes):
            heard = self._mic.get(self._listening) if self._listening is not None else None
            if heard is not None and len(message) % 2 == 0 and sum(map(len, heard)) < MAX_HEARD_S * RATE * 2:
                heard.append(message)
            return
        try:
            payload = json.loads(message)
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        if isinstance(mark := payload.get("played"), int):
            if mark in self._mic:
                self._listening = mark
            self._settle(self._played, mark)
        elif isinstance(mark := payload.get("heard"), int):
            if self._listening == mark:
                self._listening = None
            self._settle(self._heard, mark)
        elif isinstance(paused := payload.get("pause"), bool) and self._context is not None:
            if paused:
                self._context.running.clear()
            else:
                self._context.running.set()
            logger.info("Phone story %s", "paused" if paused else "resumed")

    @staticmethod
    def _settle(waiting: dict[int, asyncio.Future[None]], mark: int) -> None:
        future = waiting.get(mark)
        if future is not None and not future.done():
            future.set_result(None)

    # Telling -------------------------------------------------------------------------------------

    async def tell(self, key: str, language: str) -> None:
        """Tell story ``key`` in ``language``, then the next one picked, until one ends without another."""
        writer = asyncio.create_task(self._write())
        try:
            self._post({"ready": True, "rate": RATE})
            following: str | None = key
            while following is not None and following in self._stories:
                following = await self._tell_one(following, language)
            self._post({"end": True})
            self._outbox.put_nowait(None)
            await writer
        finally:
            writer.cancel()
            for task in list(self._tasks):
                task.cancel()

    async def _tell_one(self, key: str, language: str) -> str | None:
        game = self._stories[key]()
        # Started from the admin app, so a parent's: the kids' story limit does not apply.
        context = GameContext(info=game.info, language=language, services=self._services(), by_parent=True)
        context.running.set()
        self._context = context
        title = game.info.title.get(language) or game.info.title.get("en") or key
        self._post({"story": key, "title": title})
        logger.info("Phone story started: %s (%s)", key, language)
        clock = asyncio.create_task(self._tick(context))
        try:
            await game.play(context)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Phone story %s failed", key)
            return None
        finally:
            clock.cancel()
        logger.info("Phone story over: %s", key)
        return context.next_game

    @staticmethod
    async def _tick(context: GameContext) -> None:
        """Count playing time, as the game host does for Reachy's games: a pause stops it."""
        last = time.monotonic()
        while True:
            await asyncio.sleep(_TICK_S)
            now = time.monotonic()
            if context.running.is_set():
                context.played_s += now - last
            last = now

    def _post(self, message: dict[str, object] | bytes) -> None:
        self._outbox.put_nowait(message if isinstance(message, bytes) else json.dumps(message))

    async def _write(self) -> None:
        """Send the outbox to the phone in order (audio pieces and marks must not overtake each other)."""
        while (message := await self._outbox.get()) is not None:
            await self._send(message)

    def _services(self) -> GameServices:
        async def speak(text: str, language: str) -> None:
            logger.info("Phone story: a line without a recording is skipped (chars=%d)", len(text))

        def ask(text: str, language: str, answer: Answer) -> None:
            logger.info("Phone story: a question without a recording is skipped (chars=%d)", len(text))
            self._spawn(answer(""))

        def play_audio(rate: int, samples: Audio) -> bool:
            self._post(self._pcm(rate, samples))
            return True

        def show(png: bytes) -> None:
            picture = phone_picture(png)
            if picture is not None:
                self._post({"picture": picture})

        def hint_answers(words: list[str]) -> None:
            self._hints = tuple(words)

        async def pause_music() -> None:
            return None

        return GameServices(
            speak=speak,
            ask=ask,
            expect_answer=lambda answer, language: None,
            play_audio=play_audio,
            show=show,
            save_screen=lambda: lambda: None,
            quiet_head=lambda quiet: None,
            touches=lambda: 0,
            pause_music=pause_music,
            hand_over=lambda request: None,
            camera=lambda: None,
            jev=None,
            emotion=lambda intent: None,
            say_audio=self._say_audio,
            hint_answers=hint_answers,
            can_pat=False,
        )

    @staticmethod
    def _pcm(rate: int, samples: Audio) -> bytes:
        """Return ``samples`` as RATE PCM (story audio is already RATE; anything else is resampled crudely)."""
        if rate != RATE and len(samples):
            positions = np.linspace(0, len(samples) - 1, int(len(samples) * RATE / rate))
            samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.int16)
        return samples.astype("<i2").tobytes()

    def _spawn(self, coroutine: Awaitable[object]) -> None:
        async def run() -> None:
            await coroutine

        task = asyncio.create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _say_audio(
        self,
        rate: int,
        samples: Audio,
        text: str,
        language: str,
        answer: Answer | None,
        *,
        listen_s: float | None = None,
        cloud: bool = True,
    ) -> None:
        """Play a line on the phone and return once it has played; with ``answer``, then listen and hand it on."""
        self._marks += 1
        mark = self._marks
        loop = asyncio.get_running_loop()
        played: asyncio.Future[None] = loop.create_future()
        self._played[mark] = played
        listen = (listen_s if listen_s is not None else DEFAULT_LISTEN_S) + LISTEN_TAIL_S if answer else 0.0
        if answer is not None:
            self._heard[mark] = loop.create_future()
            self._mic[mark] = []
        self._post(self._pcm(rate, samples))
        self._post({"clip": mark, "listen": listen})
        try:
            await self._wait_playing(played, len(samples) / rate + PLAYED_MARGIN_S)
        finally:
            self._played.pop(mark, None)
        if answer is not None:
            self._spawn(self._answer(mark, listen, language, cloud, answer))

    async def _wait_playing(self, future: asyncio.Future[None], seconds: float) -> None:
        """Wait for ``future`` up to ``seconds`` of playing time (a paused phone stops the clock)."""
        context = self._context
        waited = 0.0
        while not future.done() and waited < seconds:
            await asyncio.wait({future}, timeout=_TICK_S)
            if context is None or context.running.is_set():
                waited += _TICK_S
        if not future.done():
            logger.info("Phone story: a mark was not reported; going on")

    async def _answer(self, mark: int, listen_s: float, language: str, cloud: bool, answer: Answer) -> None:
        """Wait for what the phone heard after ``mark``, make it text and hand it to ``answer``."""
        try:
            await self._wait_playing(self._heard[mark], listen_s + HEARD_MARGIN_S)
        finally:
            self._heard.pop(mark, None)
            pieces = self._mic.pop(mark, [])
            if self._listening == mark:
                self._listening = None
        samples = np.frombuffer(b"".join(pieces), dtype="<i2").astype(np.int16)
        text = ""
        if len(samples):
            text = (
                await self._transcribe((RATE, samples), language)
                if cloud
                else (JOINED if joined_in(samples, RATE) else "")
            )
        await answer(text)

    async def _transcribe(self, audio: AudioFrame, language: str) -> str:
        """Return what was said: Scribe with the hints, the local speech model when it fails, "" without either."""
        if self._cloud is not None:
            try:
                return await self._cloud(audio, self._hints)
            except Exception as error:
                logger.warning(
                    "Phone story answer not heard by Scribe (%s); trying the local model", type(error).__name__
                )
        if self._local is not None:
            try:
                return await self._local(audio, language=language)
            except Exception as error:
                logger.warning("Phone story answer not heard locally: %s", type(error).__name__)
        return ""


class PhoneStories:
    """The stories a phone may tell, one phone at a time."""

    def __init__(
        self,
        stories: Mapping[str, Callable[[], Game]],
        *,
        cloud: GameTranscriber | None = None,
        local: RequestTranscriber | None = None,
    ) -> None:
        """Tell ``stories`` (key to game factory), with answers heard by ``cloud``, else ``local``."""
        self.stories = stories
        self._cloud = cloud
        self._local = local
        self.busy = False

    def refusal(self, key: str) -> str:
        """Return why ``key`` cannot start on a phone now ("" when it can)."""
        if key not in self.stories:
            return "That story isn't here."
        if self.busy:
            return "A story is already playing on a phone."
        return ""

    def session(self, send: Send) -> PhoneStory:
        """Return a new session that talks to the phone through ``send``."""
        return PhoneStory(self.stories, send, cloud=self._cloud, local=self._local)
