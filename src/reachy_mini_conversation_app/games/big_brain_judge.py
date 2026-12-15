"""Judging a Big Brain answer: code first, then Jev, and the same answer always gets the same ruling.

Code accepts an answer that matches any accepted form of the clue's answer (both languages) once case, accents,
articles, punctuation and lead-ins ("creo que", "is it") are set aside, with small spelling or hearing slips,
or a surname alone for a person. Anything else goes to Jev with fixed rules: right, wrong, or right but too broad
("un barco" for the Titanic), which earns one "¿más específico?". Spoken answers are what speech recognition
wrote, often in the other language's spelling ("Téphanis" for "Tiffany's", 2026-11-01), so Jev also says whether
the text would sound like an accepted answer read aloud. Every Jev ruling is kept per clue and answer
(``rulings.json``), so a family arguing about an answer gets the same ruling next time too.
"""

import re
import json
import difflib
import logging
import unicodedata
from enum import Enum
from typing import Any, Final, Callable, Awaitable
from pathlib import Path
from collections.abc import Sequence

from reachy_mini_conversation_app.decisions import DecisionError, text_part, audio_part


logger = logging.getLogger(__name__)

# A slip ("Bogdanovic", "Tereshkova" heard as "Tereskova") still counts above this similarity.
CLOSE_ENOUGH: Final[float] = 0.84
RIGHT_P: Final[float] = 0.5
TOO_BROAD_P: Final[float] = 0.6
# Tried 2026-11-01: misheard answers scored 0.76 to 0.89, other words 0.04 to 0.15.
SOUNDS_LIKE_P: Final[float] = 0.5

_ARTICLES: Final[frozenset[str]] = frozenset({"the", "a", "an", "el", "la", "los", "las", "un", "una", "unos", "unas", "lo"})  # fmt: skip
_LEAD_INS: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:yo )?creo que (?:es |son |era |fue )?|es |son |seria |sera |quizas |tal vez |a ver |eh |em |mm |"
    r"i think (?:its |it is |it was |they are )?|its |it is |is it |was it |maybe |um |uh |who is |what is |"
    r"who are |what are |que es |quien es |quienes son )+"
)

# Hesitations alone are no answer (2026-11-01: "Um." was heard as "Om", the sacred syllable, and counted).
_FILLERS: Final[frozenset[str]] = frozenset(
    {
        "um",
        "uh",
        "eh",
        "em",
        "mm",
        "hmm",
        "mmm",
        "ah",
        "er",
        "erm",
        "este",
        "pues",
        "bueno",
        "a ver",
        "no se",
        "i dont know",
    }
)
# Words a place's or thing's name often carries or drops: "Pacific" for "Pacific Ocean", "el Amazonas" for "río
# Amazonas".
_GENERIC: Final[frozenset[str]] = frozenset(
    {
        "ocean",
        "oceans",
        "sea",
        "river",
        "lake",
        "mount",
        "mountain",
        "mountains",
        "island",
        "islands",
        "desert",
        "city",
        "state",
        "kingdom",
        "republic",
        "empire",
        "company",
        "co",
        "inc",
        "and",
        "of",
        "oceano",
        "oceanos",
        "mar",
        "rio",
        "lago",
        "monte",
        "montana",
        "montanas",
        "isla",
        "islas",
        "desierto",
        "ciudad",
        "estado",
        "reino",
        "republica",
        "imperio",
        "compania",
        "y",
        "de",
        "del",
    }
)

JevAsk = Callable[[dict[str, Any], dict[str, dict[str, Any]], dict[str, bytes]], Awaitable[dict[str, dict[str, Any]]]]
DecisionAsk = Callable[[Sequence[dict[str, Any]], dict[str, dict[str, Any]]], Awaitable[dict[str, dict[str, Any]]]]

_AUDIO_QUESTIONS: Final[dict[str, dict[str, Any]]] = {
    "right": {
        "type": "noul",
        "instructions": (
            "Listen to the player's spoken answer in the audio clip (ignore spelling mistakes in `asr_transcript`). "
            "Is what the player said a correct answer to the quiz clue `clue`, given that any of `accepted_answers` "
            "is right? Accept English or Spanish, minor pronunciation slips, a surname alone for a person, other "
            "common names for the same thing, and missing or extra articles. A different thing, person, place or "
            "number is wrong. An answer too broad to single out the right one is not correct."
        ),
    },
    "too_broad": {
        "type": "noul",
        "instructions": (
            "Listen to the player's spoken answer in the audio clip. Is it on the right track for the quiz clue "
            "`clue` (whose answer is any of `accepted_answers`) but too broad or incomplete to count, such as 'a "
            "ship' for the Titanic, 'a painter' for Frida Kahlo, or a first name alone when the surname matters?"
        ),
    },
}

_QUESTIONS: Final[dict[str, dict[str, Any]]] = {
    "right": {
        "type": "noul",
        "instructions": (
            "Is `player_answer` a correct answer to the quiz clue `clue`, given that any of `accepted_answers` is "
            "right? Accept either language, small spelling or hearing slips, a surname alone for a person, other "
            "common names for the same thing, and missing or extra articles. A different thing, person, place or "
            "number is wrong. An answer too broad to single out the right one (a category instead of the thing) "
            "is not correct."
        ),
    },
    "too_broad": {
        "type": "noul",
        "instructions": (
            "Is `player_answer` on the right track for the quiz clue `clue` (whose answer is any of "
            "`accepted_answers`) but too broad or incomplete to count, such as 'a ship' for the Titanic, 'a "
            "painter' for Frida Kahlo, or a first name alone when the surname matters?"
        ),
    },
    "sounds_like": {
        "type": "noul",
        "instructions": (
            "`player_answer` is what speech recognition wrote down when a player said a quiz answer aloud. Players "
            "speak English or Spanish, and the recognizer often spells a word in the wrong language ('Téphanis' "
            "for 'Tiffany's', 'Shato brian' for 'Chateaubriand'). Read `player_answer` aloud: would it sound nearly "
            "the same as one of `accepted_answers`, so the player most likely said that answer? A different word "
            "that only shares a few sounds is no."
        ),
    },
}


class Ruling(Enum):
    """What the host does with an answer."""

    RIGHT = "right"
    WRONG = "wrong"
    SPECIFIC = "specific"  # on the right track: ask once for more


def plain(text: str) -> str:
    """Lowercase ``text`` without accents, punctuation, lead-ins or leading articles."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(text.split())
    text = _LEAD_INS.sub("", text).strip()
    words = text.split()
    while words and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(words)


def matches(said: str, accept: list[str]) -> bool:
    """Whether ``said`` is one of the ``accept`` forms by code alone (no model)."""
    heard = plain(said)
    if not heard:
        return False
    for form in accept:
        target = plain(form)
        if not target:
            continue
        if heard == target:
            return True
        bare = [word for word in target.split() if word not in _GENERIC]
        if bare and [word for word in heard.split() if word not in _GENERIC] == bare:
            return True
        if difflib.SequenceMatcher(None, heard, target).ratio() >= CLOSE_ENOUGH:
            return True
        words = target.split()
        # A surname alone for a person ("Garbo" for "Greta Garbo"), when it is a real word.
        if len(words) >= 2 and len(words[-1]) >= 4 and words[-1] not in _GENERIC and heard == words[-1]:
            return True
        # "Greta Garbo, la actriz": the answer said with a few more words around it.
        if f" {target} " in f" {heard} " and len(heard.split()) <= len(words) + 3:
            return True
    return False


class Judge:
    """Rules on answers; keeps Jev's rulings in ``path``."""

    def __init__(self, path: Path, jev: JevAsk | None, decisions: DecisionAsk | None = None) -> None:
        """Read the kept rulings."""
        self._path = path
        self._jev = jev
        self._decisions = decisions
        try:
            self._rulings: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._rulings = {}

    async def rule(
        self,
        clue_id: str,
        clue_text: str,
        accept: list[str],
        said: str,
        *,
        spoken: bool = True,
        audio: bytes | None = None,
        prefer_audio: bool = False,
    ) -> Ruling:
        """Return the ruling on ``said`` for a clue; WRONG when nothing was said or no judge can be reached.

        With ``prefer_audio`` (direct-audio mode, cloud ASR skipped), raw ``audio`` goes straight to Gemini
        Decision 1 and falls back to text matching + Jev only on error. Otherwise code matching runs first, then
        Gemini Decision 2 audio (when present), then Jev text judging. Typed answers must be right on text alone.
        """
        cleaned = plain(said)
        has_text = bool(cleaned) and cleaned not in _FILLERS
        key = f"{clue_id}|{cleaned}" + ("" if spoken else "|typed") if has_text else ""

        if prefer_audio and spoken and audio and self._decisions is not None:
            ruling = await self._rule_audio(clue_text, accept, said, audio)
            if ruling is not None:
                return ruling

        if has_text and matches(said, accept):
            return Ruling.RIGHT
        if not has_text and not (spoken and audio and self._decisions is not None):
            return Ruling.WRONG
        if key and key in self._rulings:
            return Ruling(self._rulings[key])

        if not prefer_audio and spoken and audio and self._decisions is not None:
            ruling = await self._rule_audio(clue_text, accept, said, audio)
            if ruling is not None:
                if key:
                    self._save_ruling(key, ruling)
                return ruling

        if not has_text or self._jev is None:
            return Ruling.WRONG
        try:
            questions = _QUESTIONS if spoken else {k: v for k, v in _QUESTIONS.items() if k != "sounds_like"}
            answers = await self._jev(
                {"clue": clue_text, "accepted_answers": accept, "player_answer": said}, questions, {}
            )
            right = float(answers["right"]["noul"])
            broad = float(answers["too_broad"]["noul"])
            heard_right = spoken and float(answers["sounds_like"]["noul"]) >= SOUNDS_LIKE_P
        except Exception as error:
            logger.warning("Big Brain answer not judged by Jev: %s", type(error).__name__)
            return Ruling.WRONG
        ruling = (
            Ruling.RIGHT
            if right >= RIGHT_P or heard_right
            else Ruling.SPECIFIC
            if broad >= TOO_BROAD_P
            else Ruling.WRONG
        )
        self._save_ruling(key, ruling)
        return ruling

    async def _rule_audio(self, clue_text: str, accept: list[str], said: str, audio: bytes) -> Ruling | None:
        """Judge raw spoken audio via Gemini Decision 2; return None on failure so callers may fall back."""
        assert self._decisions is not None
        context = json.dumps(
            {"clue": clue_text, "accepted_answers": accept, "asr_transcript": said}, ensure_ascii=False
        )
        try:
            answers = await self._decisions([text_part(context), audio_part(audio)], _AUDIO_QUESTIONS)
            right = float(answers["right"]["noul"])
            broad = float(answers["too_broad"]["noul"])
        except (DecisionError, KeyError, TypeError, ValueError) as error:
            logger.warning("Big Brain audio not judged by Gemini Decision 2: %s", type(error).__name__)
            return None
        return Ruling.RIGHT if right >= RIGHT_P else Ruling.SPECIFIC if broad >= TOO_BROAD_P else Ruling.WRONG

    def _save_ruling(self, key: str, ruling: Ruling) -> None:
        self._rulings[key] = ruling.value
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._rulings, ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            logger.warning("Big Brain ruling not kept: %s", type(error).__name__)

    def overrule(self, clue_id: str, said: str) -> None:
        """Keep the room's verdict: this answer counts for this clue from now on."""
        self._rulings[f"{clue_id}|{plain(said)}"] = Ruling.RIGHT.value
        try:
            self._path.write_text(json.dumps(self._rulings, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
