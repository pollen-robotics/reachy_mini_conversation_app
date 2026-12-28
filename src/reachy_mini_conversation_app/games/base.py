"""What a game sees of Reachy while it plays, and what every game provides.

A game is one coroutine (``Game.play``) that runs while the host says it may: ``GameContext.sleep`` and
``GameContext.playing`` hold it while the game is paused, so timers count playing time only. The host owns
starting, pausing, ending and putting things back; a game only plays.
"""

import time
import asyncio
from typing import Any, Callable, Optional, Protocol, Awaitable, Coroutine
from dataclasses import field, dataclass
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.games.catalog import GameInfo
from reachy_mini_conversation_app.games.story_limit import StoryLimit


# How long a game waits for one of its lines to be heard before going on without it.
SPEAK_TIMEOUT_S = 20.0
# What a question with its own short wait (``listen_s``) gets when someone spoke but the speech model wrote nothing
# (2026-11-01: "Pacific", 1.6 s, no text); silence gets "".
UNCLEAR_ANSWER = "…"
_TICK_S = 0.05


class SayAudio(Protocol):
    """Play recorded speech (rate, samples) as Reachy's line, then hand the next thing heard to ``answer``."""

    def __call__(
        self,
        rate: int,
        samples: NDArray[np.int16],
        text: str,
        language: str,
        answer: Optional[Callable[[str], Awaitable[object]]],
        *,
        listen_s: Optional[float] = None,
        cloud: bool = True,
    ) -> Coroutine[Any, Any, None]:
        """Play the line; ``listen_s`` is how long the answer may take to start (Reachy's default when None).

        ``cloud`` False keeps the answer on the local speech model (only whether someone spoke matters).
        """
        ...


async def _nobody(look: bool) -> bool:
    return False


JevAsk = Callable[[dict[str, Any], dict[str, dict[str, Any]], dict[str, bytes]], Awaitable[dict[str, dict[str, Any]]]]
DecisionAsk = Callable[[Sequence[dict[str, Any]], dict[str, dict[str, Any]]], Awaitable[dict[str, dict[str, Any]]]]


@dataclass
class GameServices:
    """Reachy's parts a game host uses; main.py wires them, tests fake them."""

    # Say a line once Reachy is free and return once it has been heard (or SPEAK_TIMEOUT_S passed).
    speak: Callable[[str, str], Awaitable[None]]
    # Say a line, then hand the next thing heard (without the name) to the answer handler.
    ask: Callable[[str, str, Callable[[str], Awaitable[object]]], None]
    expect_answer: Callable[[Callable[[str], Awaitable[object]], str], None]
    # Play sound while Reachy waits for his name; False while he is busy.
    play_audio: Callable[[int, NDArray[np.int16]], bool]
    show: Callable[[bytes], None]
    # The screen before the game, and putting it back.
    save_screen: Callable[[], Callable[[], None]]
    quiet_head: Callable[[bool], None]
    touches: Callable[[], int]
    pause_music: Callable[[], Awaitable[None]]
    # Carry out a request as if just asked, after the game ended for it.
    hand_over: Callable[[str], None]
    camera: Callable[[], Optional[bytes]]
    jev: Optional[JevAsk]
    emotion: Callable[[str], None]
    # The kept drawing of a subject for a game's screen, or None when it is not made yet (never waits for one).
    picture: Optional[Callable[[str], Any]] = None
    # Make the drawings of these subjects that are not made yet (in the background, a few cents each, once).
    draw_pictures: Optional[Callable[[list[str]], Coroutine[Any, Any, None]]] = None
    # Reachy does a pose too: "up" or "left" with his head, "front" back to looking ahead.
    gesture: Optional[Callable[[str], Awaitable[None]]] = None
    # Play recorded speech (sample rate, samples, its text for the transcript, language) as Reachy's line once he
    # is free, and return once it has been heard; with an answer handler, listen for the next thing said.
    say_audio: Optional[SayAudio] = None
    # The words the game's spoken answers are likely to be (its board's answers, its names), so the speech model
    # leans toward them; the host clears them when the game ends.
    hint_answers: Callable[[list[str]], None] = lambda words: None
    # Whether a transcript already answers the next question, so a phone can stop listening early (None: any wait).
    clear_answers: Callable[[Callable[[str], bool] | None], None] = lambda check: None
    # Glow ("glow") or flash ("flash") the home's color lights in a color named in ``LIGHT_COLORS``, in the
    # background; and put them back as they were (the host does, on a pause and at the end).
    light: Callable[[str, str], None] = lambda effect, color: None
    # Dim the room's lights to a mood ("show", "cozy", "tense") or pulse them for a winner ("party").
    room: Callable[[str], None] = lambda mood: None
    restore_lights: Callable[[], None] = lambda: None
    # A call rings or is on.
    call_busy: Callable[[], bool] = lambda: False
    # How long the e-ink screen has gone without checking in (0 while it is awake); it naps 5 minutes after a
    # failed check-in, and its back button wakes it.
    screen_asleep_s: Callable[[], float] = lambda: 0.0
    # Whether Eduardo or Adriana just asked: their voice on the last thing said, then with ``True`` the camera
    # (up to 8 s), as the adults-only checks do. Stories past the kids' limit need it.
    parent_spoke: Callable[[bool], Awaitable[bool]] = _nobody
    # Ask Gemini Decision 2 about multimodal parts (text, images, audio, video); None when no Gemini key is set.
    decisions: Optional[DecisionAsk] = None
    # Up to the last N seconds of room audio (16 kHz mono WAV, excluding Reachy's own voice), or None.
    recent_audio: Optional[Callable[[float], Optional[bytes]]] = None
    # Whether there is a head to pat: False when a story plays on a phone (phone_story.py).
    can_pat: bool = True
    clock: Callable[[], float] = time.monotonic


@dataclass
class GameContext:
    """One game's view of Reachy; built by the host for each game."""

    info: GameInfo
    language: str
    services: GameServices
    # Set while the game may play; cleared while it is paused.
    running: asyncio.Event = field(default_factory=asyncio.Event)
    # Playing seconds so far: time spent paused is not counted.
    played_s: float = 0.0
    # The game's last screen, shown again when a pause ends.
    screen: bytes = b""
    # What the admin app shows ("Round 2 of 5, 1 star").
    progress: str = ""
    # When the game last saw someone play (a find, an answer); the host ends it after a long quiet.
    active_at: float = 0.0
    # Play on after a pause, as "sigue" would (a phone's Continue button); the host sets it.
    resume: Callable[[], None] = lambda: None
    # Start in kids mode (chosen in the admin app); the phone lobby can still change it.
    kids: bool = False
    # The address phones open to join (the QR code), for the admin app; empty for games without phones.
    join_url: str = ""
    # The game to start as this one ends ("no, ¡el tesoro!" after "¿Otra vez?"); the game sets it, the host starts it.
    next_game: str | None = None
    # Stories: the kids' count (None: no limit); whether a parent or the admin app started this one (not counted);
    # and whether a parent asked for the next game (set with ``next_game``).
    stories: Optional[StoryLimit] = None
    by_parent: bool = False
    next_by_parent: bool = False

    async def playing(self) -> None:
        """Return once the game is not paused."""
        await self.running.wait()

    async def sleep(self, seconds: float) -> None:
        """Wait ``seconds`` of playing time."""
        target = self.played_s + seconds
        while self.played_s < target:
            await self.playing()
            await asyncio.sleep(min(_TICK_S, target - self.played_s))

    async def say(self, text: str) -> None:
        """Say ``text`` and return once it has been heard."""
        await self.playing()
        await self.services.speak(text, self.language)

    def show(self, png: bytes) -> None:
        """Put the game's screen up (and remember it for after a pause)."""
        self.screen = png
        self.services.show(png)

    def played(self) -> None:
        """Note that someone is playing, so the game does not end for quiet."""
        self.active_at = self.services.clock()


class Game:
    """One game: its info, its fixed lines (cached by the reply voice), and how it plays."""

    info: GameInfo
    # The head is held still while playing too, so a pat on it counts (la gallina loca passes turns by pats).
    holds_head: bool = False
    # The room's mood while it plays ("show", "cozy"), or None to leave the lights alone (the camera games need them).
    ambience: str | None = None

    @classmethod
    def phrases(cls) -> frozenset[str]:
        """Every fixed line the game says, in both languages, for the speech cache."""
        return frozenset()

    async def play(self, context: GameContext) -> None:
        """Play until the game is over; the host cancels it when it ends early."""
        raise NotImplementedError

    def heard(self, context: GameContext, text: str) -> bool:
        """Act on a room transcript (no name) meant for the game; False when it is not."""
        return False

    def paused(self, context: GameContext) -> None:
        """Stop anything playing now: the game was paused."""
