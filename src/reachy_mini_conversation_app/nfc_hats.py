"""Hats with NFC tags: a hat on Reachy's head makes him play its character, in its voice.

The Reachy Mini daemon (1.15 and later) owns the NFC reader in the head and serves the tag on it at
``/api/nfc/tag``; this module polls that route, never the serial port. A tag carries a profile name in the format
Pollen's conversation app writes (``hf_<profile>`` for a bundled profile, ``usr_<profile>`` for one under
``user_personalities/``), so the hats of Pollen's accessory pack work as they come. While a hat is worn, its profile's
instructions are added to the household's own (prompts.py) and its voice replaces his (console.py); taking it off
puts both back.
"""

import re
import json
import time
import logging
import threading
import urllib.request
from typing import Any, Final
from dataclasses import dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.config import USER_PERSONALITIES_DIRNAME
from reachy_mini_conversation_app.profile_store import ProfileFormatError, read_profile


logger = logging.getLogger(__name__)

TAG_PATH: Final[str] = "/api/nfc/tag"
BUILTIN_PREFIX: Final[str] = "hf_"
USER_PREFIX: Final[str] = "usr_"
POLL_INTERVAL_S: Final[float] = 0.5
# No reader (an older daemon, the kit not plugged in, the daemon restarting): ask less often.
UNAVAILABLE_POLL_INTERVAL_S: Final[float] = 5.0
REQUEST_TIMEOUT_S: Final[float] = 2.0
# A hat knocked askew and put straight again is not two changes of character.
REMOVAL_GRACE_S: Final[float] = 2.0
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
    """Poll the daemon's NFC reader in the background and report when Reachy puts on or takes off a hat."""

    def __init__(
        self,
        daemon_url: str,
        on_change: Callable[[str | None], None],
        *,
        fetch: TagFetcher | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Prepare a watcher for the daemon at ``daemon_url``; ``on_change`` gets the new hat's profile, or None."""
        self._url = daemon_url.rstrip("/") + TAG_PATH
        self._on_change = on_change
        self._fetch = fetch if fetch is not None else self._fetch_http
        self._clock = clock
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._available: bool | None = None
        self._last_uid: str | None = None
        self._absent_since: float | None = None
        self._unknown_token: str | None = None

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
        if reading.present and not reading.readable:
            # Its text has not come through yet: the same tag stays what it was (older daemons give no UID, so
            # any tag is the same one); a new tag is no hat until its text reads.
            if reading.uid is None or reading.uid == self._last_uid:
                self._absent_since = None
                return
            wanted = None
        else:
            wanted = hat_profile(reading.content) if reading.present else None
        if reading.present and reading.content and wanted is None and reading.content != self._unknown_token:
            logger.info("A tag on the reader names no profile this robot has")
        self._unknown_token = reading.content if reading.present and wanted is None else None
        self._last_uid = reading.uid if reading.present else self._last_uid
        if wanted == _worn:
            self._absent_since = None
            return
        if wanted is None and not reading.present:
            now = self._clock()
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since < REMOVAL_GRACE_S:
                return
        self._absent_since = None
        _worn = wanted
        logger.info("Hat %s", f"on: {wanted}" if wanted is not None else "off")
        try:
            self._on_change(wanted)
        except Exception as error:  # the watcher must outlive whatever the app does with a change
            logger.warning("Reacting to a hat change failed: %s", error)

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
