"""Timers and alarms: Reachy keeps them, and rings and speaks when one goes off.

A timer goes off after a while ("diez minutos para la pasta"); an alarm at a clock time ("a las siete"), the next
time that clock time comes. Both are kept on disk so a restart does not lose them; one missed by more than
``MISSED_AFTER_S`` while Reachy was off is dropped rather than rung late.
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


logger = logging.getLogger(__name__)

POLL_S = 1.0
MISSED_AFTER_S = 600.0  # 10 minutes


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
