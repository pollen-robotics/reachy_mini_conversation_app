"""Tell when the person talking to Reachy has stopped, with a television or other people still going.

A fixed loudness threshold hears any room sound as the request going on, so the clip ran to its cap. The person
who called him is usually the loudest voice, so once they are heard, only sound near their own level counts.
"""

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.streaming import audio_to_mono_int16
from reachy_mini_conversation_app.conversation_handler import AudioFrame
from reachy_mini_conversation_app.local_audio_backends import pcm16_rms


# Sound this far under the speaker's own level is not them (about -10 dB).
SPEAKER_SHARE = 0.3
# A name is often called louder than what follows it, so it only counts for half.
NAME_SHARE = 0.5
_LEVEL_S = 0.15  # the level is smoothed over this, so a clap does not set it
_NAME_WINDOW_S = 1.0
_PIECE_S = 0.03


class RequestSpeech:
    """Judge, frame by frame after a wake, whether the person who called is still talking."""

    def __init__(self, threshold: float, wake_audio: AudioFrame | None = None) -> None:
        """Use ``threshold`` as the least level of any speech; ``wake_audio`` gives the caller's own level."""
        self._threshold = threshold
        self._level = 0.0
        self._loudest = NAME_SHARE * _name_level(*wake_audio) if wake_audio is not None else 0.0

    def is_talking(self, frame: AudioFrame) -> bool:
        """Return whether ``frame`` is loud enough to be the same person."""
        sample_rate, samples = frame
        mono = audio_to_mono_int16(samples)
        if not mono.size:
            return False
        rms = pcm16_rms(mono)
        self._level += (rms - self._level) * min(1.0, mono.size / sample_rate / _LEVEL_S)
        self._loudest = max(self._loudest, self._level)
        return rms > 0.0 and rms >= max(self._threshold, SPEAKER_SHARE * self._loudest)


def _name_level(sample_rate: int, samples: NDArray[np.int16]) -> float:
    """Return how loud the name was: the level only a tenth of the last second goes over."""
    piece = max(1, int(_PIECE_S * sample_rate))
    recent = samples[-int(_NAME_WINDOW_S * sample_rate) :]
    levels = [pcm16_rms(recent[at : at + piece]) for at in range(0, recent.size, piece)]
    return float(np.percentile(levels, 90)) if levels else 0.0
