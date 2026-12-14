"""Timers and alarms: Reachy keeps them, and rings and speaks when one goes off.

A timer goes off after a while ("diez minutos para la pasta"); an alarm at a clock time ("a las siete"), the next
time that clock time comes. Both are kept on disk so a restart does not lose them; one missed by more than
``MISSED_AFTER_S`` while Reachy was off is dropped rather than rung late. One that goes off with nobody talking to
him rings again and again (``Ringing``) until someone says "para" or touches his head or an antenna.
"""

import json
import time
import uuid
import logging
import threading
from typing import Callable
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.local_speech import SAMPLE_RATE, beep
from reachy_mini_conversation_app.quick_commands import normalize


logger = logging.getLogger(__name__)

POLL_S = 1.0
MISSED_AFTER_S = 600.0  # 10 minutes
RING_GAP_S = 6.0  # quiet between rings, to hear "para"
RING_FOR_S = 300.0  # an alarm nobody stops gives up after 5 minutes
HOLD_RENEW_S = 60.0  # the head hold (moves.HEAD_HOLD_MAX_S) is renewed well before it lapses
# A short utterance with one of these stops a ringing alarm ("¡para!", "Richie, para", "stop", "basta ya"); not "ya",
# which starts many of his own sentences ("¡Ya está la pasta!").
STOP_WORDS = frozenset(
    {"para", "parale", "basta", "stop", "silencio", "apaga", "apagala", "callate", "ferma", "pare", "chega"}
)
STOP_MAX_WORDS = 4


@dataclass(frozen=True)
class Timer:
    """One timer or alarm: when it goes off (Unix time) and what Reachy says then."""

    id: str
    kind: str  # "timer" or "alarm"
    due: float
    label: str
    speak: str
    language: str


def next_clock_time(clock_time: str, now: datetime) -> datetime:
    """Return the next local ``HH:MM`` after ``now``: today if still ahead, else tomorrow; ValueError if malformed."""
    hour, minute = (int(part) for part in clock_time.strip().split(":"))
    due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return due if due > now else due + timedelta(days=1)


def ring_tone() -> NDArray[np.int16]:
    """Return the chime that rings before Reachy says a timer is up: three beeps, at ``local_speech.SAMPLE_RATE``."""
    gap = np.zeros(SAMPLE_RATE // 5, dtype=np.int16)
    return np.concatenate([beep(), gap] * 3)


class Timers:
    """The household's timers and alarms; ``ring`` is called once for each as it goes off."""

    def __init__(self, path: Path, ring: Callable[[Timer], None], clock: Callable[[], float] = time.time) -> None:
        """Keep timers in ``path``; ``ring`` runs on the timers' own thread."""
        self._path = path
        self._ring = ring
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._timers = self._load()

    def add(self, kind: str, due: float, label: str, speak: str, language: str) -> Timer:
        """Keep a new timer or alarm and return it."""
        timer = Timer(uuid.uuid4().hex[:8], kind, due, label, speak, language)
        with self._lock:
            self._timers.append(timer)
            self._save()
        logger.info("%s set to go off in %.0f s", kind.capitalize(), due - self._clock())
        return timer

    def pending(self) -> list[Timer]:
        """Return the timers and alarms still to go off, soonest first."""
        with self._lock:
            return sorted(self._timers, key=lambda timer: timer.due)

    def cancel(self, label: str = "") -> list[Timer]:
        """Drop the ones whose label contains ``label`` (all when empty) and return them."""
        wanted = label.strip().lower()
        with self._lock:
            cancelled = [timer for timer in self._timers if wanted in timer.label.lower()]
            self._timers = [timer for timer in self._timers if timer not in cancelled]
            self._save()
        logger.info("Cancelled %d timers", len(cancelled))
        return cancelled

    def check(self) -> list[Timer]:
        """Ring every timer that is due, once, and return them."""
        now = self._clock()
        with self._lock:
            due = [timer for timer in self._timers if timer.due <= now]
            if not due:
                return []
            self._timers = [timer for timer in self._timers if timer.due > now]
            self._save()
        for timer in due:
            logger.info("%s went off", timer.kind.capitalize())
            try:
                self._ring(timer)
            except Exception as error:  # one failed ring must not stop the others
                logger.error("Could not ring a %s: %s", timer.kind, error)
        return due

    def start(self) -> None:
        """Start checking on a daemon thread."""
        threading.Thread(target=self._run, name="timers", daemon=True).start()

    def stop(self) -> None:
        """Stop checking."""
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            self.check()

    def _load(self) -> list[Timer]:
        try:
            timers = [Timer(**item) for item in json.loads(self._path.read_text())]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError) as error:
            logger.warning("Timers file unreadable (%s); starting empty", type(error).__name__)
            return []
        missed_before = self._clock() - MISSED_AFTER_S
        missed = [timer for timer in timers if timer.due < missed_before]
        if missed:
            logger.info("Dropped %d timers that went off while Reachy was off", len(missed))
        return [timer for timer in timers if timer.due >= missed_before]

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_suffix(".tmp")
            temporary.write_text(json.dumps([asdict(timer) for timer in self._timers], indent=1))
            temporary.replace(self._path)
        except OSError as error:
            logger.warning("Timers file not saved: %s", type(error).__name__)


class Ringing:
    """Ring due timers (chime, then their sentences) until stopped by voice or touch, or ``RING_FOR_S`` passes."""

    def __init__(
        self,
        announce: Callable[[str, str, NDArray[np.int16] | None, Callable[[], None]], None],
        hold_head: Callable[[bool], None],
        touches: Callable[[], int],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``announce(text, language, audio, on_spoken)`` says text (or plays audio) once Reachy is free."""
        self._announce = announce
        self._hold_head = hold_head
        self._touches = touches
        self._clock = clock
        self._lock = threading.Lock()
        self._timers: list[Timer] = []
        self._started_at = 0.0
        self._held_at = 0.0
        self._touches_seen = 0
        self._next_ring_at = 0.0
        self._speaking = False

    @property
    def ringing(self) -> bool:
        """Return whether an alarm is ringing now."""
        with self._lock:
            return bool(self._timers)

    def start(self, timer: Timer) -> None:
        """Start ringing ``timer``; one going off while another rings joins it."""
        with self._lock:
            already = bool(self._timers)
            self._timers.append(timer)
            if already:
                return
            now = self._clock()
            self._started_at = self._held_at = self._next_ring_at = now
            self._touches_seen = self._touches()
        self._hold_head(True)  # a touch shows only on a head held still
        self.check()

    def stop(self, why: str) -> bool:
        """Stop ringing; return whether it was."""
        with self._lock:
            if not self._timers:
                return False
            self._timers = []
            self._speaking = False
        logger.info("Alarm stopped: %s", why)
        self._hold_head(False)
        return True

    def heard(self, text: str) -> bool:
        """Stop on "para" (or another stop word) said in a few words while ringing; return whether it did."""
        words = normalize(text).split()
        if not self.ringing or not 0 < len(words) <= STOP_MAX_WORDS or STOP_WORDS.isdisjoint(words):
            return False
        return self.stop("told")

    def check(self) -> None:
        """Stop on a touch or after ``RING_FOR_S``; otherwise ring again once the last ring and its gap are over."""
        now = self._clock()
        with self._lock:
            if not self._timers:
                return
            touched = self._touches() > self._touches_seen
            expired = now - self._started_at >= RING_FOR_S
            renew = now - self._held_at >= HOLD_RENEW_S
            if renew:
                self._held_at = now
            due = not self._speaking and now >= self._next_ring_at
            if due:
                self._speaking = True
            language = self._timers[0].language
        if touched or expired:
            self.stop("touch" if touched else "nobody stopped it")
            return
        if renew:
            self._hold_head(True)
        if due:
            self._announce("", language, ring_tone(), self._say_sentences)

    def run(self) -> None:
        """Check on a daemon thread."""
        threading.Thread(target=self._run, name="alarm-ringing", daemon=True).start()

    def _run(self) -> None:
        while True:
            time.sleep(POLL_S / 4)
            self.check()

    def _say_sentences(self) -> None:
        with self._lock:
            if not self._timers:
                return
            text = " ".join(timer.speak for timer in self._timers)
            language = self._timers[0].language
        self._announce(text, language, None, self._rung)

    def _rung(self) -> None:
        with self._lock:
            self._speaking = False
            self._next_ring_at = self._clock() + RING_GAP_S
