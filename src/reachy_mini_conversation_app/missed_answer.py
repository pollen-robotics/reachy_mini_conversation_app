"""Notice an answer to Reachy's question that the live model never reacted to.

On 2027-01-01 he asked "¿Quieres que prenda la luz?", the answer came on the heels of his own voice, and GPT-Live
neither transcribed it nor replied: he sat silent until the conversation closed. 27 synthetic sessions did not show
why, so this watches the microphone instead of trusting one cause.
"""

import math
from typing import Final
from collections import deque

import numpy as np
from numpy.typing import NDArray


START_WITHIN_S: Final[float] = 6.0  # an answer starts this soon after he stops talking
OWN_VOICE_TAIL_S: Final[float] = 0.3  # his own voice lingers in the room this long after he stops
MIN_LOUD_S: Final[float] = 0.3  # shorter bursts are knocks, not words
MAX_ANSWER_S: Final[float] = 5.0  # longer talk is people chatting
END_SILENCE_S: Final[float] = 0.6
REACT_WITHIN_S: Final[float] = 2.0  # GPT-Live reacted within 1.5 s in every probe where it heard the answer
LEAD_S: Final[float] = 0.4
OVER_FLOOR: Final[float] = 4.0  # 12 dB above the room
MIN_RMS: Final[float] = 1600.0  # about -26 dBFS
_BLOCK_S: Final[float] = 0.1
_FLOOR_BLOCKS: Final[int] = 200  # the room's quiet level comes from the last 20 s


class MissedAnswerWatch:
    """Collects what is said after each question; one answer per question, kept in memory only."""

    def __init__(self) -> None:
        """Start with no question asked."""
        self._levels: deque[float] = deque(maxlen=_FLOOR_BLOCKS)
        self._block = np.empty(0, dtype=np.int16)
        self._rate = 0
        self._question_at = -math.inf  # when he finished the question being watched
        self._asked = False
        self._forget()

    def _forget(self) -> None:
        self._audio: list[NDArray[np.int16]] = []
        self._loud_s = 0.0
        self._quiet_s = 0.0
        self._started_at: float | None = None
        self._ended_at: float | None = None

    def feed(
        self, rate: int, samples: NDArray[np.int16], now: float, *, question_ended_at: float | None, reacted_at: float
    ) -> tuple[int, NDArray[np.int16]] | None:
        """Take microphone audio; return the unanswered speech once it is due, else None.

        ``question_ended_at`` is when Reachy's voice stopped if his last words were a question, None while he talks
        or when they were not. ``reacted_at`` is the live model's latest sign of life (words, sound or an action).
        """
        if rate != self._rate:
            self._rate, self._block = rate, np.empty(0, dtype=np.int16)
            self._forget()
        if question_ended_at is None:
            self._asked = False
            self._forget()
        elif question_ended_at != self._question_at:
            self._question_at, self._asked = question_ended_at, True
            self._forget()
        self._block = np.concatenate([self._block, samples])
        size = int(rate * _BLOCK_S)
        while self._block.size >= size:
            block, self._block = self._block[:size], self._block[size:]
            self._observe(block, now)
        if self._started_at is None:
            return None
        if reacted_at >= self._started_at or self._loud_s > MAX_ANSWER_S:
            self._asked = False  # heard after all, or people chatting
            self._forget()
            return None
        if self._ended_at is None or now - self._ended_at < REACT_WITHIN_S:
            return None
        audio = np.concatenate(self._audio)
        self._asked = False
        self._forget()
        return rate, audio

    def _observe(self, block: NDArray[np.int16], now: float) -> None:
        rms = float(np.sqrt(np.mean(np.square(block.astype(np.float32)))))
        floor = float(np.percentile(self._levels, 30)) if self._levels else 0.0
        if self._started_at is None:
            self._levels.append(rms)  # speech itself must not pass for a loud room
        if not self._asked or self._ended_at is not None:
            return
        loud = rms >= max(MIN_RMS, floor * OVER_FLOOR) and now - self._question_at >= OWN_VOICE_TAIL_S
        self._audio.append(block)
        if self._started_at is None:
            if not loud:
                del self._audio[: -round(LEAD_S / _BLOCK_S)]
                if now - self._question_at > START_WITHIN_S:
                    self._asked = False
                    self._forget()
                return
            self._started_at = now
        if loud:
            self._loud_s += _BLOCK_S + self._quiet_s
            self._quiet_s = 0.0
            return
        self._quiet_s += _BLOCK_S
        if self._quiet_s < END_SILENCE_S - _BLOCK_S / 2:
            return
        if self._loud_s < MIN_LOUD_S - _BLOCK_S / 2:
            self._forget()  # a knock: the answer may still come
        else:
            self._ended_at = now - self._quiet_s
