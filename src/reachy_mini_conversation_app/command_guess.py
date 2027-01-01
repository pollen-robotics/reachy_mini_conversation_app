"""Ask Gemini Decision 2 which everyday command a misheard request most likely was.

Local speech recognition writes "Likes" for "lights" or "Haga la luz" for "Apaga la luz", which no quick command
matches, so the request took ~28 s through the conversation instead of ~6 s (2026-12). Only short requests to Reachy
that no quick command took are asked about, as text. The answer is one of a few harmless commands, handed back in
words the quick commands know, or none of them.
"""

import json
import asyncio
import logging
from typing import Any, Final
from collections.abc import Callable, Sequence

import httpx

from reachy_mini_conversation_app import decisions
from reachy_mini_conversation_app.decisions import DecisionError, text_part
from reachy_mini_conversation_app.home_devices import Routine
from reachy_mini_conversation_app.quick_commands import parse, normalize, guess_language, strip_politeness


logger = logging.getLogger(__name__)

GUESS_TIMEOUT_S: Final[float] = 0.4
MIN_COMMAND_P: Final[float] = 0.9
# Commands are short; a longer request says something a guess would lose.
MAX_WORDS: Final[int] = 8

# Choice: what it means to the model, and how to say it to the quick commands in each language.
COMMANDS: Final[dict[str, tuple[str, dict[str, str]]]] = {
    "lights_on": (
        "Turn the lights on (turn on the lights, prende/enciende la luz, accendi la luce, acende a luz).",
        {"en": "turn on the lights", "es": "enciende las luces"},
    ),
    "lights_off": (
        "Turn the lights off (turn off the lights, apaga la luz, spegni la luce).",
        {"en": "turn off the lights", "es": "apaga las luces"},
    ),
    "lights_full": (
        "All the lights to one hundred percent, full brightness.",
        {"en": "set the lights to 100 percent", "es": "pon las luces al 100 por ciento"},
    ),
    "music_pause": ("Stop or pause the music.", {"en": "pause the music", "es": "pausa la música"}),
    "music_resume": (
        "Play or resume the music, naming no song, artist or style.",
        {"en": "resume the music", "es": "sigue la música"},
    ),
    "music_next": ("Skip to the next song.", {"en": "next song", "es": "siguiente canción"}),
    "volume_up": ("Louder, volume up.", {"en": "volume up", "es": "sube el volumen"}),
    "volume_down": ("Quieter, volume down.", {"en": "volume down", "es": "baja el volumen"}),
}
_OTHER: Final[str] = (
    "Anything else: a question, chat, a negated command (don't turn off, no apagues), a request about one particular "
    "room, lamp, colour or time, two requests at once, words that only share a sound with a command but make sense "
    "as something else (pay the bill, she likes the movie), or unclear."
)
_INSTRUCTIONS: Final[str] = (
    "This is an imperfect speech-to-text transcript of what someone said to a household robot right after its name, "
    "in Spanish, English, Italian or Portuguese. Words may be misheard as similar-sounding ones. Which command did "
    "they most likely give?"
)


class CommandGuesser:
    """Second opinion on a request no quick command took."""

    def __init__(
        self,
        *,
        api_key: str,
        routines: Callable[[], Sequence[Routine]] = tuple,
        act: bool = False,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = GUESS_TIMEOUT_S,
    ) -> None:
        """Offer ``routines`` besides the fixed commands; unless ``act``, guesses are only logged."""
        self._api_key = api_key
        self._routines = routines
        self._act = act
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout_s + 0.5)
        self._timeout_s = timeout_s
        self._background: set[asyncio.Task[str | None]] = set()

    async def __call__(self, text: str) -> str | None:
        """Return the command ``text`` most likely was, in words the quick commands know, or None."""
        known = parse(text)
        # "Turn off the lice" is a lights command whose lamp does not exist, so worth asking about. Any other known
        # command got here because its tool failed, and running "next song" again could skip two.
        if len(text.split()) > MAX_WORDS or (known is not None and known.kind not in ("power", "brightness")):
            return None
        if self._act:
            return await self._guess(text)
        task = asyncio.create_task(self._guess(text), name="command-guess")
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return None

    async def _guess(self, text: str) -> str | None:
        # Falling asleep by mistake would leave him deaf to what comes next, so those routines are not offered.
        routines = {f"routine_{index}": r for index, r in enumerate(self._routines()) if not r.sleep}
        criteria = {name: meaning for name, (meaning, _) in COMMANDS.items()}
        criteria |= {name: f"The household routine called {' / '.join(r.say)}." for name, r in routines.items()}
        question: dict[str, Any] = {
            "type": "choice",
            "instructions": _INSTRUCTIONS,
            "criteria": criteria | {"other": _OTHER},
        }
        try:
            answers = await asyncio.wait_for(
                decisions.ask(
                    self._client,
                    api_key=self._api_key,
                    parts=[text_part(json.dumps({"transcript": text}, ensure_ascii=False))],
                    questions={"command": question},
                    feature="command_guess",
                ),
                self._timeout_s,
            )
            choice = str(answers["command"]["choice"])
            probability = float(answers["command"]["probabilities"][choice])
        except (DecisionError, TimeoutError, KeyError, TypeError, ValueError) as error:
            logger.info("Command guess unavailable: %s", type(error).__name__)
            return None
        sure = choice in criteria and probability >= MIN_COMMAND_P
        logger.info("Command guess choice=%s probability=%.2f sure=%s act=%s", choice, probability, sure, self._act)
        if not sure:
            return None
        if choice in routines:
            return routines[choice].name
        command = COMMANDS[choice][1]["en" if guess_language(text, default="es") == "en" else "es"]
        # A household can name a sleep routine "turn off the lights"; the quick commands would run that instead.
        phrase = strip_politeness(normalize(command))
        if any(r.sleep and phrase in {strip_politeness(normalize(said)) for said in r.say} for r in self._routines()):
            return None
        return command
