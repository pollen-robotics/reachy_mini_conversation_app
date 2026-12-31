"""Hats with NFC tags: what a tag names, when a hat counts as on or off, and what a worn hat changes."""

import asyncio
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.media.media_manager import MediaBackend
from reachy_mini_conversation_app import nfc_hats
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.prompts import get_session_instructions
from reachy_mini_conversation_app.nfc_hats import (
    STING_RATE,
    REMOVAL_GRACE_S,
    HAT_GREETING_INTERVAL_S,
    Card,
    HatStings,
    HatWatcher,
    HatGreetings,
    tag_card,
    worn_hat,
    hat_token,
    hat_voice,
    card_token,
    hat_profile,
)
from reachy_mini_conversation_app.personality import save_user_personality
from reachy_mini_conversation_app.games.big_brain_audio import write_wav


PIRATE = {"present": True, "uid": "04A1", "content": "hf_captain_circuit", "readable": True, "blank": False}
QUEEN = {"present": True, "uid": "04B2", "content": "hf_queen_antennette", "readable": True, "blank": False}
HEN = {"present": True, "uid": "04C3", "content": "card:gallinita_roja:es", "readable": True, "blank": False}
SIMON = {"present": True, "uid": "04D4", "content": "card:simon:en", "readable": True, "blank": False}
BLANK = {"present": True, "uid": "04C3", "content": None, "readable": True, "blank": True}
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


def watcher(
    reader: Reader, clock: Clock, changes: list[str | None], cards: list[Card | None] | None = None
) -> HatWatcher:
    """Return a watcher over ``reader`` that records each hat change in ``changes`` and each card in ``cards``."""
    on_card = cards.append if cards is not None else MagicMock()
    return HatWatcher("http://daemon", changes.append, on_card, fetch=reader, clock=clock)


def card_watcher() -> tuple[Reader, Clock, list[Card | None], HatWatcher]:
    """Return a watcher that has already seen an empty reader, with the cards it reports."""
    reader, clock, cards = Reader(), Clock(), []
    hats = watcher(reader, clock, [], cards)
    hats.poll_once()
    return reader, clock, cards, hats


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
    hats = HatWatcher(
        "http://daemon", MagicMock(side_effect=RuntimeError("busy")), MagicMock(), fetch=reader, clock=Clock()
    )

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
    assert "KING ANTENNÓN" in worn
    assert "replace your usual VOICE" in worn  # the hat overrides his low-key everyday tone


def test_a_hat_of_his_own_personality_adds_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A hat linked to the personality he already has does not repeat it."""
    monkeypatch.setattr(config, "HOUSEHOLD_MEMORY_ENABLED", False)
    monkeypatch.setattr(config, "PERSONALITY_DIR", str(tmp_path / "personality"))
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "captain_circuit")
    own = get_session_instructions(tmp_path)

    monkeypatch.setattr(nfc_hats, "_worn", "captain_circuit")

    assert get_session_instructions(tmp_path) == own


@pytest.mark.parametrize(("provider", "voice"), [("gemini", "Charon"), ("openai_live", "bossa")])
def test_a_worn_hat_speaks_in_its_own_voice(monkeypatch: pytest.MonkeyPatch, provider: str, voice: str) -> None:
    """The next conversation uses the hat's voice for the selected model over any saved voice, then his own again."""
    monkeypatch.setattr(config, "REALTIME_PROVIDER", provider)
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    robot = SimpleNamespace(media=SimpleNamespace(audio=SimpleNamespace(), backend=MediaBackend.WEBRTC))
    stream = LocalStream(handler, robot, startup_voice="Puck")
    assert hat_voice() is None
    assert stream.get_startup_voice() == "Puck"

    nfc_hats._worn = "chef_bot_appetit"
    assert hat_voice() == voice
    assert stream.get_startup_voice() == voice

    nfc_hats._worn = None
    assert stream.get_startup_voice() == "Puck"


def test_a_new_hat_wakes_him_only_when_he_may_and_not_too_often() -> None:
    """No greeting while quiet or busy; after one, the next waits ``HAT_GREETING_INTERVAL_S``."""
    clock, allowed = Clock(), [False]
    greetings = HatGreetings(lambda: allowed[0], clock=clock)

    assert not greetings.claim()
    allowed[0] = True
    assert greetings.claim()
    clock.now = HAT_GREETING_INTERVAL_S - 1
    assert not greetings.claim()
    clock.now = HAT_GREETING_INTERVAL_S
    assert greetings.claim()


def test_a_hat_plays_its_own_sting_and_one_without_plays_none(tmp_path: Path) -> None:
    """The sting is the chosen take named by the hat's profile, at a jingle's level; a hat without one is silent."""
    (tmp_path / "captain_circuit").mkdir()
    tone = (np.sin(np.arange(STING_RATE) / 10) * 3000).astype(np.int16)
    write_wav(tmp_path / "captain_circuit" / "take-1.wav", tone)
    (tmp_path / "chosen.json").write_text('{"captain_circuit": "take-1.wav"}', encoding="utf-8")
    stings = HatStings(tmp_path)

    sting = stings.get("captain_circuit")
    assert sting is not None
    assert len(sting) == STING_RATE
    assert np.abs(sting).max() > np.abs(tone).max()  # levelled up to a jingle's loudness
    assert stings.get("chef_bot_appetit") is None
    assert HatStings(tmp_path / "missing").get("captain_circuit") is None


def test_a_card_names_a_game_and_its_language() -> None:
    """What the admin app writes reads back as the same card."""
    card = Card("gallinita_roja", "it")
    assert tag_card(card_token(card)) == card
    assert hat_profile(card_token(card)) is None


@pytest.mark.parametrize("text", ["card:nobody:es", "card:gallinita_roja:en", "card:gallinita_roja", "hf_x", "", None])
def test_other_text_is_no_card(text: str | None) -> None:
    """A game that is not here, a language it is not played in, or anything else plays nothing."""
    assert tag_card(text) is None


def test_a_card_is_reported_in_then_out_after_a_moment() -> None:
    """A card plays at once; a missed read is not a removal, and a card taken out is one after the grace."""
    reader, clock, cards, hats = card_watcher()
    reader.tag = HEN
    hats.poll_once()
    hats.poll_once()
    reader.tag = NOTHING
    hats.poll_once()
    reader.tag = HEN
    clock.now = 1.0
    hats.poll_once()
    assert cards == [Card("gallinita_roja", "es")]
    assert worn_hat() is None

    reader.tag = NOTHING
    hats.poll_once()
    clock.now += REMOVAL_GRACE_S
    hats.poll_once()
    reader.tag = HEN
    hats.poll_once()
    assert cards == [Card("gallinita_roja", "es"), None, Card("gallinita_roja", "es")]


def test_swapping_cards_reports_the_new_one_at_once() -> None:
    """Another card does not wait for the first to count as out."""
    reader, _, cards, hats = card_watcher()
    reader.tag = HEN
    hats.poll_once()
    reader.tag = SIMON
    hats.poll_once()
    assert cards == [Card("gallinita_roja", "es"), Card("simon", "en")]


def test_a_card_already_in_when_the_app_starts_does_not_play() -> None:
    """A restart with a card left in his hat, even with the daemon up late, starts no story."""
    reader, clock, cards = Reader(), Clock(), []
    hats = watcher(reader, clock, [], cards)
    reader.error = OSError("connection refused")
    hats.poll_once()
    reader.error, reader.tag = None, HEN
    hats.poll_once()
    assert cards == []


def test_a_card_written_in_place_plays_only_once_it_is_put_back() -> None:
    """Making cards in the admin app does not start each one's story."""
    reader, clock, cards, hats = card_watcher()
    reader.tag = BLANK
    hats.poll_once()
    reader.tag = HEN
    clock.now = 0.5
    hats.poll_once()
    assert cards == []

    reader.tag = NOTHING
    hats.poll_once()
    clock.now = 3.0
    hats.poll_once()
    reader.tag = HEN
    hats.poll_once()
    assert cards == [None, Card("gallinita_roja", "es")]


def test_a_card_whose_text_comes_a_read_later_still_plays() -> None:
    """The tag is seen before its text: that is not a card written in place."""
    reader, _, cards, hats = card_watcher()
    reader.tag = {**HEN, "content": None, "readable": False}
    hats.poll_once()
    reader.tag = HEN
    hats.poll_once()
    assert cards == [Card("gallinita_roja", "es")]
