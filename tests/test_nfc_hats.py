"""Hats with NFC tags: what a tag names, when a hat counts as on or off, and what a worn hat changes."""

import asyncio
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from reachy_mini.media.media_manager import MediaBackend
from reachy_mini_conversation_app import nfc_hats
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.prompts import get_session_instructions
from reachy_mini_conversation_app.nfc_hats import HatWatcher, worn_hat, hat_token, hat_voice, hat_profile
from reachy_mini_conversation_app.personality import save_user_personality


PIRATE = {"present": True, "uid": "04A1", "content": "hf_captain_circuit", "readable": True, "blank": False}
QUEEN = {"present": True, "uid": "04B2", "content": "hf_queen_antennette", "readable": True, "blank": False}
NOTHING = {"present": False}


@pytest.fixture(autouse=True)
def no_hat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with Reachy wearing no hat."""
    monkeypatch.setattr(nfc_hats, "_worn", None)


class Reader:
    """A fake daemon reader: answers what is on it, or fails like a daemon that is down or too old."""

    def __init__(self) -> None:
        """Start empty."""
        self.tag: dict[str, Any] = NOTHING
        self.error: Exception | None = None

    def __call__(self) -> dict[str, Any]:
        """Answer one ``/api/nfc/tag`` request."""
        if self.error is not None:
            raise self.error
        return self.tag


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


def watcher(reader: Reader, clock: Clock, changes: list[str | None]) -> HatWatcher:
    """Return a watcher over ``reader`` that records each change in ``changes``."""
    return HatWatcher("http://daemon", changes.append, fetch=reader, clock=clock)


def test_a_tag_names_a_bundled_or_a_user_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tags use the format Pollen's app writes, so the hats of the accessory pack work as they come."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    selection = save_user_personality("dragon", "Be a friendly dragon.")

    assert hat_token("queen_antennette") == "hf_queen_antennette"
    assert hat_profile("hf_queen_antennette") == "queen_antennette"
    assert hat_token(selection) == "usr_dragon"
    assert hat_profile("usr_dragon") == selection


@pytest.mark.parametrize(
    "text", ["hf_nobody_here", "usr_missing", "hf_../household_companion", "hf_", "pirate", "", None]
)
def test_a_tag_naming_no_profile_here_is_no_hat(text: str | None) -> None:
    """Unknown names, empty names, path tricks and other text name nothing."""
    assert hat_profile(text) is None


def test_putting_on_a_hat_reports_it_once() -> None:
    """A hat on the reader is worn at once, and reading it again changes nothing."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE

    assert hats.poll_once()
    hats.poll_once()

    assert changes == ["captain_circuit"]
    assert worn_hat() == "captain_circuit"


def test_taking_off_a_hat_waits_a_moment() -> None:
    """A hat knocked askew and put straight again is not two changes; one left off is taken off."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE
    hats.poll_once()

    reader.tag = NOTHING
    hats.poll_once()
    clock.now = 1.0
    hats.poll_once()
    reader.tag = PIRATE
    clock.now = 1.5
    hats.poll_once()
    assert changes == ["captain_circuit"]

    reader.tag = NOTHING
    clock.now = 3.0
    hats.poll_once()
    clock.now = 4.0
    hats.poll_once()
    assert changes == ["captain_circuit"]
    clock.now = 5.0
    hats.poll_once()
    assert changes == ["captain_circuit", None]
    assert worn_hat() is None


def test_swapping_hats_changes_character_at_once() -> None:
    """Another hat with a character goes on without waiting."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE
    hats.poll_once()
    reader.tag = QUEEN
    hats.poll_once()

    assert changes == ["captain_circuit", "queen_antennette"]


def test_an_unreadable_read_of_the_same_hat_keeps_it_on() -> None:
    """A read whose text did not come through is the same hat still on, not a hat with nothing on it."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE
    hats.poll_once()

    reader.tag = {"present": True, "uid": "04A1", "content": None, "readable": False, "blank": False}
    clock.now = 10.0
    hats.poll_once()
    reader.tag = {"present": True, "uid": None, "content": None, "readable": False, "blank": False}
    hats.poll_once()

    assert changes == ["captain_circuit"]


def test_an_unreadable_new_tag_takes_the_hat_off() -> None:
    """A different tag that cannot be read yet is not the hat that was on."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE
    hats.poll_once()

    reader.tag = {"present": True, "uid": "0999", "content": None, "readable": False, "blank": False}
    hats.poll_once()

    assert changes == ["captain_circuit", None]


@pytest.mark.parametrize(
    "tag",
    [
        {"present": True, "uid": "0777", "content": None, "readable": True, "blank": True},
        {"present": True, "uid": "0777", "content": "hf_somebody_else", "readable": True, "blank": False},
    ],
    ids=["blank", "unknown"],
)
def test_a_blank_or_unknown_tag_is_no_hat(tag: dict[str, Any]) -> None:
    """A blank hat, or one written for a profile this robot lacks, leaves him as himself."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.tag = PIRATE
    hats.poll_once()
    reader.tag = tag
    hats.poll_once()
    hats.poll_once()

    assert changes == ["captain_circuit", None]


def test_no_reader_changes_nothing() -> None:
    """A daemon that is down, or too old to have the NFC routes, is no hat and no error."""
    reader, clock, changes = Reader(), Clock(), []
    hats = watcher(reader, clock, changes)
    reader.error = OSError("connection refused")

    assert not hats.poll_once()
    reader.error = ValueError("not JSON")
    assert not hats.poll_once()
    assert changes == []
    assert worn_hat() is None


def test_a_failing_reaction_does_not_stop_the_watcher() -> None:
    """What the app does with a change may fail; the hat still counts as worn."""
    reader = Reader()
    reader.tag = PIRATE
    hats = HatWatcher("http://daemon", MagicMock(side_effect=RuntimeError("busy")), fetch=reader, clock=Clock())

    assert hats.poll_once()
    assert worn_hat() == "captain_circuit"


def test_a_worn_hat_adds_its_character_to_his_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With a hat on he keeps his own instructions and plays the hat's character on top."""
    monkeypatch.setattr(config, "HOUSEHOLD_MEMORY_ENABLED", False)
    monkeypatch.setattr(config, "PERSONALITY_DIR", str(tmp_path / "personality"))
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "noir_detective")
    own = get_session_instructions(tmp_path)

    monkeypatch.setattr(nfc_hats, "_worn", "queen_antennette")
    worn = get_session_instructions(tmp_path)

    assert worn.startswith(own)
    assert "## WEARING A HAT" in worn
    assert "Queen Antennette" in worn


def test_a_hat_of_his_own_personality_adds_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A hat linked to the personality he already has does not repeat it."""
    monkeypatch.setattr(config, "HOUSEHOLD_MEMORY_ENABLED", False)
    monkeypatch.setattr(config, "PERSONALITY_DIR", str(tmp_path / "personality"))
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "captain_circuit")
    own = get_session_instructions(tmp_path)

    monkeypatch.setattr(nfc_hats, "_worn", "captain_circuit")

    assert get_session_instructions(tmp_path) == own


def test_a_worn_hat_speaks_in_its_own_voice() -> None:
    """The next conversation uses the hat's voice over any saved voice, and his own again once it is off."""
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    robot = SimpleNamespace(media=SimpleNamespace(audio=SimpleNamespace(), backend=MediaBackend.WEBRTC))
    stream = LocalStream(handler, robot, startup_voice="Puck")
    assert hat_voice() is None
    assert stream.get_startup_voice() == "Puck"

    nfc_hats._worn = "chef_bot_appetit"
    assert hat_voice() == "Charon"
    assert stream.get_startup_voice() == "Charon"

    nfc_hats._worn = None
    assert stream.get_startup_voice() == "Puck"
