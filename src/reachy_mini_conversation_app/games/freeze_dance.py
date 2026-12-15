"""Freeze Dance ("juguemos a las estatuas"): dance while the music plays, freeze when it stops.

Each round Reachy plays a bouncy tune for a few seconds, then cuts it suddenly and calls "¡Estatua!" / "Freeze!".
A short video clip from his camera goes to Gemini Decision 2, which checks whether anyone wiggled. Staying frozen
wins a star; wiggling gets a playful laugh and nobody is out. Five rounds, then "¿Otra vez?" (``ask_again``).
"""

import random
import asyncio
import logging
from typing import Any, Final

from reachy_mini_conversation_app.decisions import DecisionError, encode_mp4, video_part
from reachy_mini_conversation_app.games.base import Game, GameContext
from reachy_mini_conversation_app.games.hunt import (
    STARS,
    THANKS,
    WELL_DONE,
    ask_again,
    beep_note,
    hunt_phrases,
)
from reachy_mini_conversation_app.eink_display import render_game_prompt
from reachy_mini_conversation_app.local_speech import SAMPLE_RATE
from reachy_mini_conversation_app.games.catalog import FREEZE_DANCE
from reachy_mini_conversation_app.games.kids_audio import KidsAudio


logger = logging.getLogger(__name__)

ROUNDS: Final[int] = 5
DANCE_MIN_S: Final[float] = 5.0
DANCE_MAX_S: Final[float] = 8.0
# Brief pause after "Freeze!" so kids finish stopping before the camera clip starts.
SETTLE_S: Final[float] = 0.4
FREEZE_CLIP_S: Final[float] = 2.0
FREEZE_FPS: Final[float] = 4.0
# Generous for 2-4 year olds: only obvious wiggles count as moving, not tiny balance wobbles.
MIN_MOVED: Final[float] = 0.72

_TUNE: Final[tuple[float, ...]] = (523.25, 659.25, 783.99, 1046.5, 783.99, 659.25)
_BEAT_S: Final[float] = 0.32

_QUESTIONS: Final[dict[str, dict[str, Any]]] = {
    "present": {
        "type": "noul",
        "instructions": "Is there at least one person visible in this video clip?",
    },
    "moved": {
        "type": "noul",
        "instructions": (
            "In this video clip, did any person visibly move, wiggle, walk, dance, or wave instead of staying "
            "frozen still like a statue? Ignore tiny breathing or camera noise."
        ),
    },
}

_START: Final[dict[str, str]] = {
    "es": "¡Vamos a jugar a las estatuas! Cuando pare la música, ¡quédate quieto como una estatua!",
    "en": "Let's play freeze dance! When the music stops, freeze like a statue!",
}
_DANCE: Final[dict[str, tuple[str, ...]]] = {
    "es": (
        "¡A bailar! ¡Baila como un robot!",
        "¡Baila como un dinosaurio!",
        "¡Baila dando vueltas!",
        "¡Baila saltando como una ranita!",
        "¡Baila en cámara lenta!",
        "¡Baila como un monstruo chistoso!",
        "¡Baila libre, como tú quieras!",
    ),
    "en": (
        "Dance! Dance like a robot!",
        "Dance like a dinosaur!",
        "Spin and dance!",
        "Hop and dance like a frog!",
        "Dance in slow motion!",
        "Dance like a silly monster!",
        "Freestyle dance!",
    ),
}
_FREEZE: Final[dict[str, tuple[str, ...]]] = {
    "es": ("¡Estatua! ¡No te muevas!", "¡Congelado! ¡Quietico!"),
    "en": ("Freeze! Don't move!", "Statue! Hold still!"),
}
_FROZEN_PRAISE: Final[dict[str, tuple[str, ...]]] = {
    "es": ("¡Qué estatua tan perfecta!", "¡Ni un poquito te moviste! ¡Muy bien!", "¡Súper estatua!"),
    "en": ("What a perfect statue!", "You didn't move a muscle! Awesome!", "Super statue!"),
}
_WIGGLED: Final[dict[str, tuple[str, ...]]] = {
    "es": ("¡Jaja, te vi moverte! ¡Vamos otra vez!", "¡Uy, alguien se movió! ¡Qué risa!"),
    "en": ("Haha, I saw you wiggle! Let's go again!", "Ooh, somebody wiggled! So funny!"),
}
_SCREEN_DANCE: Final[dict[str, str]] = {"es": "¡A bailar!", "en": "Dance!"}
_SCREEN_FREEZE: Final[dict[str, str]] = {"es": "¡ESTATUA!", "en": "FREEZE!"}
_CAPTION: Final[dict[str, str]] = {"es": "Estatuas…", "en": "Freeze dance…"}


def freeze_dance_phrases() -> frozenset[str]:
    """Every fixed line Freeze Dance says, in both languages, for the speech cache."""
    lines: set[str] = set(hunt_phrases())
    for language in ("es", "en"):
        lines.add(_START[language])
        lines |= (
            set(_DANCE[language]) | set(_FREEZE[language]) | set(_FROZEN_PRAISE[language]) | set(_WIGGLED[language])
        )
    return frozenset(lines)


class FreezeDance(Game):
    """Five rounds of dancing, freezing, and checking a short video clip for wiggles."""

    info = FREEZE_DANCE

    def __init__(self, rng: random.Random | None = None, audio: KidsAudio | None = None) -> None:
        """Pick dance durations and lines with ``rng`` (seeded in tests); use ``audio`` when given."""
        self._rng = rng or random.Random()
        self._audio = audio
        self._stars = 0

    @classmethod
    def phrases(cls) -> frozenset[str]:
        """Every fixed line, for the speech cache."""
        return freeze_dance_phrases()

    async def _say(self, context: GameContext, moment: str, text: str, *, sounds: tuple[str, ...] = ()) -> None:
        if self._audio is None:
            await context.say(text)
        else:
            await self._audio.say(context, moment, sounds=sounds)

    async def play(self, context: GameContext) -> None:
        """Play sets of five freeze-dance rounds until nobody wants another."""
        language = context.language
        audio = self._audio
        await self._say(context, "freeze_start", _START[language], sounds=("intro_simon",))
        while True:
            self._stars = 0
            for number in range(1, ROUNDS + 1):
                if await self._round(context, number, ROUNDS):
                    self._stars += 1
            context.show(render_game_prompt(WELL_DONE[language], self._stars, ROUNDS))
            celebrate = ("celebrate",) if self._stars else ()
            await self._say(context, f"stars_{self._stars}", STARS[language][self._stars], sounds=celebrate)
            following = await ask_again(context, audio)
            if following == self.info.key:
                continue
            context.next_game = following
            if following is None:
                await self._say(context, "thanks", THANKS[language])
            return

    async def _round(self, context: GameContext, number: int, total: int) -> bool:
        """One round: play dance music with Reachy dancing, stop suddenly, judge a short freeze clip."""
        language = context.language
        context.progress = f"Round {number} of {total}"
        context.show(render_game_prompt(_SCREEN_DANCE[language], self._stars, total, _CAPTION[language]))
        context.services.room("party")
        await context.say(self._rng.choice(_DANCE[language]))
        context.services.emotion("dance")

        dance_s = self._rng.uniform(DANCE_MIN_S, DANCE_MAX_S)
        await self._play_dance_music(context, dance_s)

        context.services.light("glow", "blue")
        context.show(render_game_prompt(_SCREEN_FREEZE[language], self._stars, total, _CAPTION[language]))
        await context.say(self._rng.choice(_FREEZE[language]))
        await context.sleep(SETTLE_S)

        wiggled = await self._check_wiggle(context)
        context.played()
        if wiggled:
            await context.say(self._rng.choice(_WIGGLED[language]))
            await context.sleep(0.8)
            return False

        context.services.emotion("happy")
        await context.say(self._rng.choice(_FROZEN_PRAISE[language]))
        context.show(render_game_prompt(_SCREEN_FREEZE[language], self._stars + 1, total, _CAPTION[language]))
        await context.sleep(0.8)
        return True

    async def _play_dance_music(self, context: GameContext, duration_s: float) -> None:
        """Play recorded kids' music (or the bouncy arpeggio fallback) for ``duration_s``."""
        started = context.played_s
        if self._audio is not None:
            music = asyncio.get_running_loop().create_task(
                self._audio.play_music(context, lambda _: "pose", lambda: context.played_s - started >= duration_s),
                name="freeze-music",
            )
            try:
                await context.sleep(duration_s)
            finally:
                music.cancel()
            return

        step = 0
        while context.played_s - started < duration_s:
            note = beep_note(_TUNE[step % len(_TUNE)], _BEAT_S)
            context.services.play_audio(SAMPLE_RATE, note)
            step += 1
            await context.sleep(_BEAT_S)

    async def _check_wiggle(self, context: GameContext) -> bool:
        """Capture a short video clip and ask Gemini Decision 2 whether anyone moved."""
        decisions = context.services.decisions
        if decisions is None:
            return False
        frame_interval = 1.0 / FREEZE_FPS
        target_frames = max(2, round(FREEZE_CLIP_S * FREEZE_FPS))
        frames: list[bytes] = []
        for _ in range(target_frames):
            frame = await asyncio.to_thread(context.services.camera)
            if frame:
                frames.append(frame)
            await context.sleep(frame_interval)
        if len(frames) < 2:
            return False
        try:
            mp4 = await asyncio.to_thread(encode_mp4, frames, fps=FREEZE_FPS)
            answers = await decisions([video_part(mp4)], _QUESTIONS)
            moved = float(answers["moved"]["noul"])
            present = float(answers["present"]["noul"])
        except (DecisionError, KeyError, TypeError, ValueError) as error:
            logger.info("Freeze Dance check failed: %s", type(error).__name__)
            return False
        logger.info("Freeze Dance: present=%.2f moved=%.2f", present, moved)
        return moved >= MIN_MOVED
