"""Tests for noticing an answer the live model did not react to."""

import numpy as np
import pytest

from reachy_mini_conversation_app.missed_answer import MissedAnswerWatch


RATE = 16_000
QUIET, LOUD = 100, 4_000


def _run(
    levels: list[tuple[int, float]], *, question_ended_at: float | None = 1.0, reacted_at: float = 0.5
) -> tuple[float, float] | None:
    """Play (level, seconds) blocks from second 1.0; return (when it came back, its length) or None."""
    watch, now = MissedAnswerWatch(), 1.0
    for level, seconds in levels:
        for _ in range(round(seconds / 0.02)):
            due = watch.feed(
                RATE,
                np.full(320, level, dtype=np.int16),
                now,
                question_ended_at=question_ended_at,
                reacted_at=reacted_at if now >= reacted_at else 0.0,
            )
            if due is not None:
                return round(now, 1), due[1].size / RATE
            now += 0.02
    return None


def test_an_answer_nobody_reacted_to_comes_back_without_the_talk_after_it() -> None:
    """It stops at the first pause: on the real recording, later talk turned "apaga" into "abajo"."""
    due = _run([(QUIET, 0.5), (LOUD, 1.0), (QUIET, 0.7), (LOUD, 1.0), (QUIET, 3.0)])
    assert due is not None
    at, seconds = due
    assert 4.3 <= at <= 4.7  # 2 s after the answer ended
    assert 1.8 <= seconds <= 2.2  # a little before it, the answer, the pause


@pytest.mark.parametrize(
    ("levels", "question_ended_at", "reacted_at"),
    [
        ([(QUIET, 0.5), (LOUD, 1.0), (QUIET, 4.0)], 1.0, 3.0),  # the live model reacted
        ([(QUIET, 0.5), (LOUD, 1.0), (QUIET, 4.0)], None, 0.5),  # no question
        ([(QUIET, 6.5), (LOUD, 1.0), (QUIET, 4.0)], 1.0, 0.5),  # too long after it
        ([(QUIET, 0.5), (LOUD, 0.1), (QUIET, 4.0)], 1.0, 0.5),  # a knock
        ([(LOUD, 0.25), (QUIET, 5.0)], 1.0, 0.5),  # the end of his own voice
        ([(QUIET, 0.5), (LOUD, 6.0), (QUIET, 4.0)], 1.0, 0.5),  # people chatting
    ],
)
def test_other_sounds_are_left_alone(
    levels: list[tuple[int, float]], question_ended_at: float | None, reacted_at: float
) -> None:
    """Only a short reply soon after a question, with no reaction, counts."""
    assert _run(levels, question_ended_at=question_ended_at, reacted_at=reacted_at) is None
