"""Tests for telling when the person talking to Reachy has stopped."""

import numpy as np

from reachy_mini_conversation_app.request_endpoint import RequestSpeech


RATE = 16_000


def _frame(level: int, seconds: float = 0.1) -> tuple[int, np.ndarray]:
    return RATE, np.full(int(RATE * seconds), level, dtype=np.int16)


def test_a_quieter_television_is_not_the_speaker_going_on() -> None:
    """The TV is over the fixed threshold, which kept the clip open to its cap in 55 of 83 wakes."""
    speech = RequestSpeech(300.0)
    assert all(speech.is_talking(_frame(3_000)) for _ in range(5))
    assert not any(speech.is_talking(_frame(600)) for _ in range(10))
    assert speech.is_talking(_frame(2_000))  # the speaker again, a little quieter


def test_the_name_says_how_loud_the_speaker_is() -> None:
    """A TV heard before the request begins is not taken for it; the request itself may be quieter than the name."""
    speech = RequestSpeech(300.0, _frame(6_000, 1.0))
    assert not speech.is_talking(_frame(600))
    assert speech.is_talking(_frame(1_500))


def test_without_a_louder_voice_the_threshold_decides() -> None:
    """Quiet speech alone is heard; silence and an empty frame are not."""
    speech = RequestSpeech(300.0)
    assert speech.is_talking(_frame(400))
    assert not speech.is_talking(_frame(100))
    assert not speech.is_talking((RATE, np.empty(0, dtype=np.int16)))


def test_a_clap_does_not_drown_the_speaker() -> None:
    """One loud 10 ms frame barely moves the smoothed level."""
    speech = RequestSpeech(300.0)
    for _ in range(5):
        speech.is_talking(_frame(2_000))
    speech.is_talking(_frame(30_000, 0.01))
    assert speech.is_talking(_frame(1_500))
