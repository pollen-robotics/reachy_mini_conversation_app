from typing import Callable
from pathlib import Path
from datetime import datetime

import pytest

from reachy_mini_conversation_app.timers import (
    RING_FOR_S,
    RING_GAP_S,
    Timer,
    Timers,
    Ringing,
    ring_tone,
    next_clock_time,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _timers(path: Path, clock: _Clock) -> tuple[Timers, list[Timer]]:
    rung: list[Timer] = []
    return Timers(path, rung.append, clock=clock), rung


def test_a_timer_rings_once_when_it_is_due(tmp_path: Path) -> None:
    """It stays quiet before its time, rings once at its time, and is gone after."""
    clock = _Clock()
    timers, rung = _timers(tmp_path / "timers.json", clock)
    timers.add("timer", clock.now + 600, "pasta", "¡Ya está la pasta!", "es")

    clock.now += 599
    assert timers.check() == []
    clock.now += 1
    assert [timer.speak for timer in timers.check()] == ["¡Ya está la pasta!"]
    assert [timer.label for timer in rung] == ["pasta"]
    clock.now += 60
    assert timers.check() == [] and timers.pending() == []


def test_timers_survive_a_restart_but_one_missed_long_ago_is_dropped(tmp_path: Path) -> None:
    """After a restart the pending ones are still there; one that went off long before is not rung late."""
    clock = _Clock()
    path = tmp_path / "timers.json"
    timers, _ = _timers(path, clock)
    timers.add("alarm", clock.now + 3600, "despertar", "¡Buenos días!", "es")
    timers.add("timer", clock.now + 60, "té", "El té está listo.", "es")

    clock.now += 60 + 3600 - 60  # the tea timer went off 59 minutes ago, while Reachy was off
    restarted, rung = _timers(path, clock)
    assert [timer.label for timer in restarted.pending()] == ["despertar"]
    clock.now += 60
    restarted.check()
    assert [timer.label for timer in rung] == ["despertar"]


def test_cancel_drops_by_label_or_all(tmp_path: Path) -> None:
    """Cancelling by a word drops only the matching ones; an empty label drops every one."""
    clock = _Clock()
    timers, _ = _timers(tmp_path / "timers.json", clock)
    timers.add("timer", clock.now + 60, "Pasta", "¡Pasta!", "es")
    timers.add("alarm", clock.now + 120, "despertar", "¡Arriba!", "es")

    assert [timer.label for timer in timers.cancel("pasta")] == ["Pasta"]
    assert [timer.label for timer in timers.pending()] == ["despertar"]
    assert len(timers.cancel("")) == 1 and timers.pending() == []


def test_a_failed_ring_does_not_stop_the_others(tmp_path: Path) -> None:
    """When saying one fails, the next one due still rings."""
    clock = _Clock()
    rung: list[str] = []

    def ring(timer: Timer) -> None:
        if timer.label == "broken":
            raise RuntimeError("speaker gone")
        rung.append(timer.label)

    timers = Timers(tmp_path / "timers.json", ring, clock=clock)
    timers.add("timer", clock.now + 1, "broken", "x", "es")
    timers.add("timer", clock.now + 1, "pasta", "y", "es")
    clock.now += 1
    assert len(timers.check()) == 2
    assert rung == ["pasta"]


@pytest.mark.parametrize(
    ("clock_time", "expected"),
    [("07:00", datetime(2026, 12, 15, 7, 0)), ("23:30", datetime(2026, 12, 14, 23, 30))],
)
def test_an_alarm_goes_off_the_next_time_that_clock_time_comes(clock_time: str, expected: datetime) -> None:
    """At 22:00, "07:00" is tomorrow morning and "23:30" is tonight."""
    assert next_clock_time(clock_time, datetime(2026, 12, 14, 22, 0)) == expected


@pytest.mark.parametrize("clock_time", ["7", "25:00", "siete"])
def test_a_malformed_clock_time_is_refused(clock_time: str) -> None:
    """Anything that is not a real HH:MM raises ValueError."""
    with pytest.raises(ValueError):
        next_clock_time(clock_time, datetime(2026, 12, 14, 22, 0))


def test_the_ring_tone_is_three_beeps() -> None:
    """The chime is audible audio, a little over a second long."""
    tone = ring_tone()
    assert 1.0 < tone.size / 24000 < 2.0 and abs(int(tone.max())) > 1000


class _Room:
    """Reachy's side of a ringing alarm: what he says, his head hold, and pats on his head."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.said: list[str] = []
        self.holds: list[bool] = []
        self.pats = 0
        self.heard_soon = True

    def announce(self, text: str, language: str, audio: object, on_spoken: Callable[[], None]) -> None:
        self.said.append("<chime>" if audio is not None else text)
        if self.heard_soon:
            on_spoken()

    def ringing(self) -> Ringing:
        return Ringing(self.announce, self.holds.append, lambda: self.pats, clock=self.clock)


def _pasta() -> Timer:
    return Timer("t1", "timer", 0.0, "pasta", "¡Ya está la pasta!", "es")


def test_an_alarm_rings_again_until_someone_says_para() -> None:
    """Chime and sentence, a pause, again; "¡Para!" stops it and lets the head move again."""
    clock = _Clock()
    room = _Room(clock)
    ringing = room.ringing()
    ringing.start(_pasta())
    assert room.said == ["<chime>", "¡Ya está la pasta!"] and room.holds == [True]

    clock.now += RING_GAP_S - 1
    ringing.check()
    assert len(room.said) == 2
    clock.now += 1
    ringing.check()
    assert room.said[2:] == ["<chime>", "¡Ya está la pasta!"]

    assert not ringing.heard("la pasta está para chuparse los dedos")  # a long sentence is not a stop
    assert ringing.heard("¡Richie, para!")
    assert not ringing.ringing and room.holds == [True, False]
    clock.now += RING_GAP_S
    ringing.check()
    assert len(room.said) == 4
    assert not ringing.heard("para")  # nothing rings any more


def test_a_pat_on_the_head_stops_it() -> None:
    """A touch counted on the held head stops the ringing at the next check."""
    clock = _Clock()
    room = _Room(clock)
    ringing = room.ringing()
    ringing.start(_pasta())
    room.pats += 1
    ringing.check()
    assert not ringing.ringing and room.holds == [True, False]


def test_it_waits_for_each_ring_to_be_heard_and_gives_up_after_a_while() -> None:
    """While Reachy is busy no rings pile up; nobody stopping it ends it after RING_FOR_S."""
    clock = _Clock()
    room = _Room(clock)
    room.heard_soon = False
    ringing = room.ringing()
    ringing.start(_pasta())
    clock.now += 60
    ringing.check()
    assert room.said == ["<chime>"]
    clock.now += RING_FOR_S
    ringing.check()
    assert not ringing.ringing


def test_a_second_alarm_joins_the_one_ringing() -> None:
    """One going off while another rings joins it: the next ring says both sentences, and one "para" stops both."""
    clock = _Clock()
    room = _Room(clock)
    ringing = room.ringing()
    ringing.start(_pasta())
    ringing.start(Timer("t2", "timer", 0.0, "té", "El té está listo.", "es"))
    clock.now += RING_GAP_S
    ringing.check()
    assert room.said[2:] == ["<chime>", "¡Ya está la pasta! El té está listo."] and room.holds == [True]
    assert ringing.heard("stop") and not ringing.ringing
