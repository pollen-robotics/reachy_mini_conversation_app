"""Stories on a phone: the story engine runs here, with a phone as its speaker and microphone (docs/features/phone-stories.md).

The admin app opens ``/phone-story`` on the control API through its relay and stays connected for the whole story.
The story's sound goes to the phone as one MP3 stream (ffmpeg), silence filling the gaps, so the phone plays it in
a plain ``<audio>`` element: Android keeps that going with the screen locked, as it does music. Each line comes
with a mark, the place in the stream where it ends. Lines are queued one after another without waiting for the
phone, so its delay never opens a gap between them. Only a question waits: the phone says when it has played that
far, records for the listening window and sends that back, then skips the silence left before the next line. Noises and the lines everybody says count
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
from collections import deque
from collections.abc import Mapping, Callable, Sequence, Awaitable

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
# Listening ends early once the kids have joined in and then been quiet this long.
QUIET_S: Final[float] = 1.0
# The start of a window never ends it: the end of the question may still come out of the car's speakers.
ECHO_S: Final[float] = 0.5
# Checks of a choice before its window is over: at most this many, each this long.
EARLY_CHECKS: Final[int] = 2
EARLY_CHECK_S: Final[float] = 2.5
# What a noise heard answers (the story only checks that something was said).
JOINED: Final[str] = "♪"
# Silence runs this far ahead of the stream's clock: little, as what is said next comes after it.
STREAM_LEAD_S: Final[float] = 1.0
# Lines and music run this far ahead, so the phone has some sound in hand when the cell network stalls.
AUDIO_LEAD_S: Final[float] = 4.0
# After audio, silence waits this long: the story gets to queue the next line first.
SILENCE_GRACE_S: Final[float] = 0.3
# Silence after each line, on top of the recordings' own (about 0.35 s between two of them).
LINE_GAP_S: Final[float] = 0.2
# A mark is reported this much after its place in the stream: the MP3 encoder puts about 70 ms of silence first.
MARK_DELAY_S: Final[float] = 0.15
# RATE mono 16-bit PCM in, MP3 out as it is made (about 6 KB/s).
ENCODER: Final[tuple[str, ...]] = (
    "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
    "-c:a", "libmp3lame", "-b:a", "48k", "-flush_packets", "1", "-f", "mp3", "pipe:1",
)  # fmt: skip
# Music is levelled to sit well under Richie's voice in a room (kids_audio.MUSIC_DB); on a phone in a car it is often
# all there is to hear (the Nutcracker's dances), so it is turned up this much, peaks clipped.
MUSIC_GAIN_DB: Final[float] = 8.0
# Pictures go to the phone as JPEGs at most this wide.
PICTURE_SIDE: Final[int] = 1024
PICTURE_QUALITY: Final[int] = 75
_TICK_S: Final[float] = 0.05

# Something for the phone: JSON text, or a piece of the story's MP3 stream.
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


def _loud(levels: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Return which frames stand out: JOIN_DB over the hum and over JOIN_FLOOR_DB."""
    loud: np.ndarray[Any, np.dtype[np.bool_]] = levels >= max(
        float(np.percentile(levels, HUM_PERCENTILE)) + JOIN_DB, JOIN_FLOOR_DB
    )
    return loud


def answered_by(samples: Audio, rate: int) -> int | None:
    """Return the frame where the kids stopped, once they have joined in and been quiet for QUIET_S; else None."""
    levels = _frame_db(samples, rate)
    if not len(levels):
        return None
    loud = np.flatnonzero(_loud(levels))
    if np.count_nonzero(loud >= round(ECHO_S / FRAME_S)) * FRAME_S < JOIN_S:
        return None
    last = int(loud[-1])
    return last if (len(levels) - 1 - last) * FRAME_S >= QUIET_S else None


def joined_in(samples: Audio, rate: int) -> bool:
    """Whether a noise stands out of ``samples``: JOIN_S of frames JOIN_DB over the hum and over JOIN_FLOOR_DB."""
    levels = _frame_db(samples, rate)
    if not len(levels):
        return False
    hum = float(np.percentile(levels, HUM_PERCENTILE))
    loud = int(np.count_nonzero(_loud(levels)))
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


class AudioStream:
    """The story's sound as one endless stream: queued audio in order, silence between, paced by its own clock.

    Audio is written AUDIO_LEAD_S ahead of its clock and silence STREAM_LEAD_S; the clock stops while paused. A place in the stream (in
    seconds) is a moment on the phone's playback clock.
    """

    def __init__(self, post: Callable[[bytes], None], encoder: Sequence[str] = ENCODER) -> None:
        """Encode with ``encoder`` (PCM on stdin, the stream on stdout) and hand each piece made to ``post``."""
        self._post = post
        self._encoder = encoder
        self._pending: deque[Audio] = deque()
        self._pending_samples = 0
        self._written = 0
        self._clock_s = 0.0
        self.paused = False

    def queue(self, samples: Audio) -> float:
        """Add ``samples`` after everything queued; return where they end in the stream, in seconds."""
        end = self._written + self._pending_samples + len(samples)
        if len(samples):
            self._pending.append(samples)
            self._pending_samples += len(samples)
        return end / RATE

    @property
    def end_s(self) -> float:
        """Where the next audio queued starts in the stream, in seconds."""
        return (self._written + self._pending_samples) / RATE

    @property
    def pending_s(self) -> float:
        """Seconds of queued audio not written yet."""
        return self._pending_samples / RATE

    @property
    def clock_s(self) -> float:
        """The stream's clock, in seconds."""
        return self._clock_s

    def skip_ahead(self) -> float:
        """Move the clock over the silence already written, for a phone that skips it too; return where to."""
        self._clock_s = max(self._clock_s, self.end_s)
        return self.end_s

    def _take(self, count: int) -> Audio:
        """Return the next ``count`` samples: queued audio first, then silence."""
        pieces: list[Audio] = []
        while count > 0 and self._pending:
            head = self._pending[0]
            piece, rest = head[:count], head[count:]
            pieces.append(piece)
            count -= len(piece)
            self._pending_samples -= len(piece)
            if len(rest):
                self._pending[0] = rest
            else:
                self._pending.popleft()
        if count > 0:
            pieces.append(np.zeros(count, dtype=np.int16))
        return np.concatenate(pieces)

    async def run(self) -> None:
        """Run the encoder until cancelled; raises OSError when it cannot start."""
        process = await asyncio.create_subprocess_exec(
            *self._encoder,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert process.stdin is not None and process.stdout is not None
        stdin, stdout = process.stdin, process.stdout

        async def read() -> None:
            while piece := await stdout.read(4096):
                self._post(piece)

        reading = asyncio.create_task(read())
        last = time.monotonic()
        audio_at = last - SILENCE_GRACE_S
        try:
            while not reading.done():
                now = time.monotonic()
                if not self.paused:
                    self._clock_s += now - last
                last = now
                silence_due = int((self._clock_s + STREAM_LEAD_S) * RATE) - self._written
                audio_due = int((self._clock_s + AUDIO_LEAD_S) * RATE) - self._written
                if self._pending:
                    due = min(audio_due, self._pending_samples)
                    audio_at = now
                else:
                    due = silence_due if now - audio_at >= SILENCE_GRACE_S else 0
                if due > 0:
                    stdin.write(self._take(due).astype("<i2").tobytes())
                    self._written += due
                    await stdin.drain()
                await asyncio.sleep(_TICK_S)
        finally:
            reading.cancel()
            if process.returncode is None:
                process.kill()
            await process.wait()


class PhoneStory:
    """One phone telling stories: the first one named, then any the children pick at "¿Otro cuento?"."""

    def __init__(
        self,
        stories: Mapping[str, Callable[[], Game]],
        send: Send,
        *,
        cloud: GameTranscriber | None = None,
        local: RequestTranscriber | None = None,
        encoder: Sequence[str] = ENCODER,
    ) -> None:
        """Tell ``stories`` (key to game factory) through ``send``; answers heard by ``cloud``, else ``local``."""
        self._stories = stories
        self._send = send
        self._cloud = cloud
        self._local = local
        self._outbox: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self._stream = AudioStream(self._post, encoder)
        self._marks = 0
        self._played: dict[int, asyncio.Future[None]] = {}
        self._heard: dict[int, asyncio.Future[None]] = {}
        self._mic: dict[int, list[bytes]] = {}
        self._listening: int | None = None
        self._last_mark: tuple[int, float] | None = None  # the last line's mark and where it ends
        self._after_question = False  # the next sound follows a listening window
        self._hints: tuple[str, ...] = ()
        self._clear: Callable[[str], bool] | None = None  # whether a transcript answers the question already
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
            self._stream.paused = paused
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
        streaming = asyncio.create_task(self._stream.run())
        try:
            self._post({"ready": True, "audio": "audio/mpeg"})
            await asyncio.sleep(0)  # the encoder starts, or fails to
            if streaming.done() and streaming.exception() is not None:
                logger.warning("Phone story encoder did not start: %s", type(streaming.exception()).__name__)
                self._post({"error": "Stories on the phone need ffmpeg on the Mac mini."})
            else:
                following: str | None = key
                while following is not None and following in self._stories:
                    following = await self._tell_one(following, language)
                await self._wait_last_line()
                self._post({"end": True})
            self._outbox.put_nowait(None)
            await writer
        finally:
            writer.cancel()
            streaming.cancel()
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
            # Only music comes this way: lines and sounds come through say_audio.
            louder = self._at_rate(rate, samples).astype(np.float32) * 10 ** (MUSIC_GAIN_DB / 20)
            self._skip_silence()
            self._stream.queue(np.clip(louder, -32768, 32767).astype(np.int16))
            return True

        def show(png: bytes) -> None:
            picture = phone_picture(png)
            if picture is not None:
                self._post({"picture": picture, "at": round(self._stream.end_s, 3)})

        def hint_answers(words: list[str]) -> None:
            self._hints = tuple(words)

        def clear_answers(check: Callable[[str], bool] | None) -> None:
            self._clear = check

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
            clear_answers=clear_answers,
            can_pat=False,
        )

    @staticmethod
    def _at_rate(rate: int, samples: Audio) -> Audio:
        """Return ``samples`` at RATE (story audio already is; anything else is resampled crudely)."""
        if rate != RATE and len(samples):
            positions = np.linspace(0, len(samples) - 1, int(len(samples) * RATE / rate))
            samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.int16)
        return samples

    def _spawn(self, coroutine: Awaitable[object]) -> None:
        async def run() -> None:
            await coroutine

        task = asyncio.create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _skip_silence(self) -> None:
        """After a question, have the phone jump over the silence left before the sound about to be queued."""
        if self._after_question:
            self._after_question = False
            self._post({"skip": round(self._stream.skip_ahead(), 3)})

    async def _wait_last_line(self) -> None:
        """Wait until the phone has played the last line, so the end does not cut it off."""
        if self._last_mark is None:
            return
        mark, at = self._last_mark
        played = self._played.get(mark)
        if played is not None:
            await self._wait_playing(played, max(0.0, at - self._stream.clock_s) + PLAYED_MARGIN_S)

    async def _wait_written(self) -> None:
        """Wait until everything queued is in the stream: what is queued next then follows it without a gap."""
        left = self._stream.pending_s + PLAYED_MARGIN_S  # more than it takes, in case the encoder died
        while self._stream.pending_s > 0 and left > 0:
            await asyncio.sleep(_TICK_S)
            if not self._stream.paused:
                left -= _TICK_S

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
        """Put a line in the stream and return in time for the next to follow it.

        With ``answer``, return once the phone has played it, then listen and hand on what was heard.
        """
        self._marks += 1
        mark = self._marks
        loop = asyncio.get_running_loop()
        played: asyncio.Future[None] = loop.create_future()
        self._played[mark] = played
        listen = (listen_s if listen_s is not None else DEFAULT_LISTEN_S) + LISTEN_TAIL_S if answer else 0.0
        if answer is not None:
            self._heard[mark] = loop.create_future()
            self._mic[mark] = []
        self._skip_silence()
        at = self._stream.queue(self._at_rate(rate, samples)) + MARK_DELAY_S
        if self._last_mark is not None:
            self._played.pop(self._last_mark[0], None)
        self._last_mark = (mark, at)
        self._post({"clip": mark, "at": round(at, 3), "listen": listen})
        if answer is None:
            self._stream.queue(np.zeros(int(LINE_GAP_S * RATE), dtype=np.int16))
            await self._wait_written()
            return
        await self._wait_playing(played, max(0.0, at - self._stream.clock_s) + PLAYED_MARGIN_S)
        self._after_question = True
        self._spawn(self._answer(mark, listen, language, cloud, answer))

    async def _wait_playing(
        self, future: asyncio.Future[None], seconds: float, early: asyncio.Task[str | None] | None = None
    ) -> None:
        """Wait for ``future`` up to ``seconds`` of playing time (a paused phone stops the clock).

        ``early`` ends the wait too, once it has something to return.
        """
        context = self._context
        waited = 0.0
        while not future.done() and waited < seconds:
            await asyncio.wait({future}, timeout=_TICK_S)
            if early is not None and early.done() and early.result() is not None:
                return
            if context is None or context.running.is_set():
                waited += _TICK_S
        if not future.done():
            logger.info("Phone story: a mark was not reported; going on")

    async def _answer(self, mark: int, listen_s: float, language: str, cloud: bool, answer: Answer) -> None:
        """Wait for what the phone heard after ``mark``, make it text and hand it to ``answer``.

        Once the kids have clearly answered and gone quiet, the phone is told to stop listening.
        """
        early = asyncio.create_task(self._early(mark, cloud))
        text: str | None = None
        try:
            await self._wait_playing(self._heard[mark], listen_s + HEARD_MARGIN_S, early)
            if early.done():
                text = early.result()
            if text is not None:
                self._post({"enough": mark})
                logger.info("Phone story: answered, listening ended early")
        finally:
            early.cancel()
            self._heard.pop(mark, None)
            pieces = self._mic.pop(mark, [])
            if self._listening == mark:
                self._listening = None
        if text is not None:
            await answer(text)
            return
        samples = self._samples(pieces)
        text = ""
        if len(samples):
            text = (
                await self._transcribe((RATE, samples), language)
                if cloud
                else (JOINED if joined_in(samples, RATE) else "")
            )
        await answer(text)

    @staticmethod
    def _samples(pieces: Sequence[bytes]) -> Audio:
        samples: Audio = np.frombuffer(b"".join(pieces), dtype="<i2").astype(np.int16)
        return samples

    async def _early(self, mark: int, cloud: bool) -> str | None:
        """Return the answer as soon as it is in, or None when only the whole window can tell.

        A noise is in once the kids stop; a choice only when Scribe hears a clear answer, else listening goes on.
        """
        clear, checks, checked = self._clear, 0, -1
        if cloud and (clear is None or self._cloud is None):
            return None
        while True:
            await asyncio.sleep(2 * _TICK_S)
            samples = self._samples(self._mic.get(mark, []))
            last = answered_by(samples, RATE)
            if last is None or last <= checked:
                continue
            if not cloud:
                return JOINED
            assert clear is not None and self._cloud is not None
            checked = last
            checks += 1
            try:
                text = await asyncio.wait_for(self._cloud((RATE, samples), self._hints), EARLY_CHECK_S)
            except Exception as error:
                logger.info("Phone story early check failed (%s); hearing the whole window", type(error).__name__)
                return None
            if clear(text):
                return text
            if checks >= EARLY_CHECKS:
                return None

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
        encoder: Sequence[str] = ENCODER,
    ) -> None:
        """Tell ``stories`` (key to game factory), with answers heard by ``cloud``, else ``local``, sound by ``encoder``."""
        self.stories = stories
        self._cloud = cloud
        self._local = local
        self._encoder = encoder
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
        return PhoneStory(self.stories, send, cloud=self._cloud, local=self._local, encoder=self._encoder)
