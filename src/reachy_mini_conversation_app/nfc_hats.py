"""Hats with NFC tags: a hat on Reachy's head makes him play its character, in its voice.

The Reachy Mini daemon (1.15 and later) owns the NFC reader in the head and serves the tag on it at
``/api/nfc/tag``; this module polls that route, never the serial port. A tag carries a profile name in the format
Pollen's conversation app writes (``hf_<profile>`` for a bundled profile, ``usr_<profile>`` for one under
``user_personalities/``), so the hats of Pollen's accessory pack work as they come. While a hat is worn, its profile's
instructions are added to the household's own (prompts.py) and its voice replaces his (console.py); taking it off
puts both back.

The reader also takes story and game cards, slipped into the book hat: ``card:<game>:<language>``. A card in plays
its story or game; taken out, it pauses (``GameHost.card_in`` and ``card_out``).
"""

import re
import json
import time
import logging
import threading
import urllib.request
from typing import Any, Final
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.config import USER_PERSONALITIES_DIRNAME
from reachy_mini_conversation_app.games.catalog import GAMES
from reachy_mini_conversation_app.profile_store import ProfileFormatError, read_profile
from reachy_mini_conversation_app.games.kids_audio import JINGLE_DB, leveled
from reachy_mini_conversation_app.games.big_brain_audio import RATE, Audio, Sounds


logger = logging.getLogger(__name__)

TAG_PATH: Final[str] = "/api/nfc/tag"
BUILTIN_PREFIX: Final[str] = "hf_"
USER_PREFIX: Final[str] = "usr_"
CARD_PREFIX: Final[str] = "card"
POLL_INTERVAL_S: Final[float] = 0.5
# No reader (an older daemon, the kit not plugged in, the daemon restarting): ask less often.
UNAVAILABLE_POLL_INTERVAL_S: Final[float] = 5.0
REQUEST_TIMEOUT_S: Final[float] = 2.0
# A hat knocked askew, or a card that misses a read as he moves, is not two changes.
REMOVAL_GRACE_S: Final[float] = 2.0
# Reachy wakes and greets a hat put on him at most this often: kids swap hats, and each greeting opens a session.
HAT_GREETING_INTERVAL_S: Final[float] = 5.0
# The first turn of the conversation a hat opens: he speaks first, in character.
# The stings' sample rate (the games' sounds are 24 kHz mono).
STING_RATE: Final[int] = RATE
HAT_ON_NOTE: Final[str] = (
    "[Someone just put a hat on your head: you are now the character under WEARING A HAT. Make a big, funny entrance "
    "in character, with the voice, accent and attitude turned all the way up, in the language of the house, in one "
    "or two short sentences, then let them talk.]"
)
_PROFILE_NAME = re.compile(r"[A-Za-z0-9_-]+")

TagFetcher = Callable[[], "dict[str, Any]"]


def hat_token(profile: str) -> str:
    """Return the text written on a tag for ``profile`` (``hf_<name>`` or ``usr_<name>``)."""
    user_prefix = f"{USER_PERSONALITIES_DIRNAME}/"
    if profile.startswith(user_prefix):
        return f"{USER_PREFIX}{profile[len(user_prefix) :]}"
    return f"{BUILTIN_PREFIX}{profile}"


def hat_profile(token: str | None) -> str | None:
    """Return the profile a tag's text names, or None when it names none this robot has."""
    text = (token or "").strip()
    if text.startswith(USER_PREFIX):
        name, profile = text[len(USER_PREFIX) :], f"{USER_PERSONALITIES_DIRNAME}/{text[len(USER_PREFIX) :]}"
    elif text.startswith(BUILTIN_PREFIX):
        name = profile = text[len(BUILTIN_PREFIX) :]
    else:
        return None
    if _PROFILE_NAME.fullmatch(name) is None:  # the text comes from a tag anyone can write
        return None
    try:
        read_profile(profile)
    except (FileNotFoundError, ProfileFormatError):
        return None
    return profile


@dataclass(frozen=True)
class Card:
    """A story or game card: the game it plays (a ``GAMES`` key) and in which language."""

    game: str
    language: str


def card_token(card: Card) -> str:
    """Return the text written on the tag of ``card``."""
    return f"{CARD_PREFIX}:{card.game}:{card.language}"


def tag_card(token: str | None) -> Card | None:
    """Return the card a tag's text makes, or None when it names no game here or a language it is not played in."""
    parts = (token or "").strip().split(":")
    if len(parts) != 3 or parts[0] != CARD_PREFIX:
        return None
    game = GAMES.get(parts[1])
    return Card(game.key, parts[2]) if game is not None and parts[2] in game.languages else None


_worn: str | None = None


def worn_hat() -> str | None:
    """Return the profile of the hat Reachy wears now, or None."""
    return _worn


def hat_voice() -> str | None:
    """Return the voice of the hat Reachy wears, or None when he wears none or it has no voice of its own."""
    hat = _worn
    if hat is None:
        return None
    try:
        return read_profile(hat).voice
    except (FileNotFoundError, ProfileFormatError) as error:
        logger.warning("Hat %s has no readable profile: %s", hat, error)
        return None


class HatGreetings:
    """Decide whether a hat just put on Reachy wakes him to greet in character."""

    def __init__(self, may_wake: Callable[[], bool], *, clock: Callable[[], float] = time.monotonic) -> None:
        """``may_wake`` says he may wake now (not quiet, not busy with a call, a game or a story)."""
        self._may_wake = may_wake
        self._clock = clock
        self._last = -HAT_GREETING_INTERVAL_S

    def claim(self) -> bool:
        """Return whether to greet now, counting it toward ``HAT_GREETING_INTERVAL_S`` if so."""
        now = self._clock()
        if now - self._last < HAT_GREETING_INTERVAL_S or not self._may_wake():
            return False
        self._last = now
        return True


class HatStings:
    """The short sound that plays the moment a hat goes on, by the hat's profile; None for a hat without one.

    The greeting takes a few seconds to come (a new session, then the character's first sentence), so each hat
    has a sting that fills them: ``scripts/big_brain_sounds.py --set hats`` makes them into ``folder``.
    """

    def __init__(self, folder: Path) -> None:
        """Use the stings under ``folder`` (``<profile>/<take>.wav`` and ``chosen.json``)."""
        self._sounds = Sounds(folder)
        self._levelled: dict[str, Audio | None] = {}

    def get(self, profile: str) -> Audio | None:
        """Return the sting of ``profile`` at a jingle's level, or None when it was not made."""
        if profile not in self._levelled:
            samples = self._sounds.get(profile)
            self._levelled[profile] = leveled(samples, JINGLE_DB) if samples is not None else None
        return self._levelled[profile]


@dataclass(frozen=True)
class TagReading:
    """What the reader holds: nothing, a tag whose text did not come through yet, or a tag with its text."""

    present: bool
    uid: str | None = None
    content: str | None = None
    readable: bool = True


def tag_reading(payload: dict[str, Any]) -> TagReading:
    """Read the daemon's ``/api/nfc/tag`` answer."""
    present = bool(payload.get("present"))
    content = payload.get("content")
    return TagReading(
        present=present,
        uid=payload.get("uid") or None,
        content=content if isinstance(content, str) and content.strip() else None,
        # A blank tag reads fine: it says nothing. Only a failed read is unreadable.
        readable=not present or bool(payload.get("readable")) or bool(payload.get("blank")),
    )


class HatWatcher:
    """Poll the daemon's NFC reader in the background and report each hat put on or taken off, and each card."""

    def __init__(
        self,
        daemon_url: str,
        on_change: Callable[[str | None], None],
        on_card: Callable[[Card | None], None],
        *,
        fetch: TagFetcher | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Prepare a watcher for the daemon at ``daemon_url``; ``on_change`` gets the new hat's profile, or None.

        ``on_card`` gets the card put in, or None when it is taken out.
        """
        self._url = daemon_url.rstrip("/") + TAG_PATH
        self._on_change = on_change
        self._on_card = on_card
        self._fetch = fetch if fetch is not None else self._fetch_http
        self._clock = clock
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._available: bool | None = None
        self._answered = False  # whether the reader has ever answered
        self._last_uid: str | None = None
        self._absent_since: float | None = None
        self._unknown_token: str | None = None
        self._card: Card | None = None
        self._last_read: tuple[str | None, str | None] | None = None  # UID and text of the last tag that read
        self._last_read_at = 0.0

    def start(self) -> None:
        """Start polling; a no-op when already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="nfc-hats", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop polling and wait for the thread to exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=REQUEST_TIMEOUT_S + 1.0)
            self._thread = None

    def poll_once(self) -> bool:
        """Read the reader once and act on it; return whether the reader answered."""
        try:
            reading = tag_reading(self._fetch())
        except (OSError, ValueError) as error:  # URLError and timeouts are OSErrors; bad JSON a ValueError
            if self._available is not False:
                logger.info("No NFC reader (needs Reachy Mini daemon 1.15 or later): %s", type(error).__name__)
            self._available = False
            return False
        if self._available is False:
            logger.info("NFC reader available")
        self._available = True
        self._settle(reading)
        return True

    def _settle(self, reading: TagReading) -> None:
        global _worn
        now = self._clock()
        if reading.present and not reading.readable:
            # Its text has not come through yet: the same tag stays what it was (older daemons give no UID, so
            # any tag is the same one); a new tag is no hat until its text reads.
            if reading.uid is None or reading.uid == self._last_uid:
                self._absent_since = None
                return
            wanted, card = None, None
        else:
            wanted = hat_profile(reading.content) if reading.present else None
            card = tag_card(reading.content) if reading.present else None
        unknown = reading.present and wanted is None and card is None
        if unknown and reading.content and reading.content != self._unknown_token:
            logger.info("A tag on the reader names no profile, story or game this robot has")
        self._unknown_token = reading.content if unknown else None
        self._last_uid = reading.uid if reading.present else self._last_uid
        # A card in the slot when the app starts, or written where it lies (the admin app), was not just put in.
        already_there = not self._answered or self._just_written(reading, now)
        self._answered = True
        if reading.present and reading.readable:
            self._last_read, self._last_read_at = (reading.uid, reading.content), now
        if wanted == _worn and card == self._card:
            self._absent_since = None
            return
        if not reading.present:
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since < REMOVAL_GRACE_S:
                return
        self._absent_since = None
        if wanted != _worn:
            _worn = wanted
            logger.info("Hat %s", f"on: {wanted}" if wanted is not None else "off")
            try:
                self._on_change(wanted)
            except Exception as error:  # the watcher must outlive whatever the app does with a change
                logger.warning("Reacting to a hat change failed: %s", error)
        if card != self._card:
            self._card = card
            logger.info("Card %s", f"in: {card.game} ({card.language})" if card is not None else "out")
            if card is not None and already_there:
                return
            try:
                self._on_card(card)
            except Exception as error:
                logger.warning("Reacting to a card failed: %s", error)

    def _just_written(self, reading: TagReading, now: float) -> bool:
        """Whether the tag that lay here a moment ago is still here, with another text."""
        if self._last_read is None or reading.uid is None or now - self._last_read_at >= REMOVAL_GRACE_S:
            return False
        uid, content = self._last_read
        return reading.uid == uid and reading.content != content

    def _run(self) -> None:
        while not self._stop_event.is_set():
            answered = self.poll_once()
            self._stop_event.wait(POLL_INTERVAL_S if answered else UNAVAILABLE_POLL_INTERVAL_S)

    def _fetch_http(self) -> dict[str, Any]:
        with urllib.request.urlopen(self._url, timeout=REQUEST_TIMEOUT_S) as response:
            payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("unexpected NFC tag answer")
        return payload
