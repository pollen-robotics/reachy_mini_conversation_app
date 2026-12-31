"""The admin app's hats: reading the hat on Reachy's head and giving it a character, against a fake daemon."""

import json
import asyncio
from typing import Any

import httpx
import pytest

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.admin.hats import HatError, link_hat, clear_hat, link_card, read_hats


DAEMON = "http://daemon"


class Daemon:
    """A fake Reachy Mini daemon with the NFC routes of 1.15 and later."""

    def __init__(self) -> None:
        """Start with the reader connected and nothing on it."""
        self.status: dict[str, Any] | None = {"connected": True, "error_code": None, "error": None}
        self.tag: dict[str, Any] = {"present": False}
        self.result: tuple[int, dict[str, Any]] = (200, {"success": True})
        self.written: list[tuple[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one daemon request."""
        path = request.url.path
        if self.status is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        if path == "/api/nfc/status":
            return httpx.Response(200, json=self.status)
        if path == "/api/nfc/tag":
            return httpx.Response(200, json=self.tag)
        self.written.append((path, json.loads(request.content)))
        status_code, body = self.result
        return httpx.Response(status_code, json=body)


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Daemon:
    """Return a fake daemon, with the household's own profile as Reachy's everyday personality."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "household_companion")
    return Daemon()


def hats(daemon: Daemon, call: Any) -> Any:
    """Run ``call`` with an HTTP client that reaches ``daemon``."""

    async def go() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(daemon)) as http:
            return await call(http)

    return asyncio.run(go())


def test_the_hat_on_his_head_is_named(daemon: Daemon) -> None:
    """A hat of the accessory pack reads as its character; his own personality is not offered."""
    daemon.tag = {"present": True, "content": "hf_queen_antennette", "blank": False}

    payload = hats(daemon, lambda http: read_hats(http, DAEMON))

    assert payload["reader"] is True
    assert payload["hat"] == {"profile": "queen_antennette", "card": None, "blank": False, "unknown": False}
    assert "captain_circuit" in payload["choices"]
    assert "household_companion" not in payload["choices"]
    assert "default" not in payload["choices"]


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ({"present": False}, None),
        (
            {"present": True, "content": None, "blank": True},
            {"profile": None, "card": None, "blank": True, "unknown": False},
        ),
        (
            {"present": True, "content": "usr_gone", "blank": False},
            {"profile": None, "card": None, "blank": False, "unknown": True},
        ),
    ],
    ids=["nothing", "blank", "unknown"],
)
def test_no_hat_a_blank_hat_and_a_strange_hat(daemon: Daemon, tag: dict[str, Any], expected: Any) -> None:
    """The sheet tells an empty head, a hat with no character and one written elsewhere apart."""
    daemon.tag = tag

    assert hats(daemon, lambda http: read_hats(http, DAEMON))["hat"] == expected


def test_an_old_daemon_asks_for_an_update(daemon: Daemon) -> None:
    """A daemon without the NFC routes says what to do about it."""
    daemon.status = None

    payload = hats(daemon, lambda http: read_hats(http, DAEMON))

    assert payload["reader"] is False
    assert "1.15" in payload["problem"]


def test_an_unplugged_reader_says_so(daemon: Daemon) -> None:
    """No board found is the cable, not a fault."""
    daemon.status = {"connected": False, "error_code": "NO_BOARD", "error": "no NFC reader board found"}

    payload = hats(daemon, lambda http: read_hats(http, DAEMON))

    assert payload == {
        "reader": False,
        "problem": "The hat reader is not plugged in.",
        "hat": None,
        "choices": payload["choices"],
    }


def test_linking_writes_the_character_on_the_hat(daemon: Daemon) -> None:
    """The tag gets the same text Pollen's app writes, so the hat works on any robot."""
    hats(daemon, lambda http: link_hat(http, DAEMON, "chef_bot_appetit"))
    hats(daemon, lambda http: clear_hat(http, DAEMON))

    assert daemon.written == [("/api/nfc/write", {"text": "hf_chef_bot_appetit"}), ("/api/nfc/erase", {"full": False})]


def test_only_known_personalities_can_be_linked(daemon: Daemon) -> None:
    """A name that is no personality here, or his everyday one, writes nothing."""
    for profile in ("nobody", "household_companion"):
        with pytest.raises(ValueError):
            hats(daemon, lambda http: link_hat(http, DAEMON, profile))
    assert daemon.written == []


def test_a_card_in_his_hat_is_named_and_cards_can_be_made(daemon: Daemon) -> None:
    """A card reads as its game and language; making one writes both on the tag."""
    daemon.tag = {"present": True, "content": "card:gallinita_roja:it", "blank": False}

    payload = hats(daemon, lambda http: read_hats(http, DAEMON))
    hats(daemon, lambda http: link_card(http, DAEMON, "simon", "en"))

    assert payload["hat"] == {
        "profile": None,
        "card": {"game": "gallinita_roja", "language": "it"},
        "blank": False,
        "unknown": False,
    }
    assert {"game": "gallinita_roja", "languages": ["es", "it"]} in payload["cards"]
    assert daemon.written == [("/api/nfc/write", {"text": "card:simon:en"})]


@pytest.mark.parametrize(("game", "language"), [("nobody", "es"), ("gallinita_roja", "en"), ("bigbrain", "es")])
def test_only_stories_and_kids_games_make_cards(daemon: Daemon, game: str, language: str) -> None:
    """An unknown game, a language a story is not told in, or a party game writes nothing."""
    with pytest.raises(ValueError):
        hats(daemon, lambda http: link_card(http, DAEMON, game, language))
    assert daemon.written == []


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ((200, {"success": False, "error": "NO_TAG"}), "There is no hat or card on his head."),
        ((200, {"success": False, "error": "SOMETHING_NEW"}), "The tag was not changed."),
        ((503, {"detail": "NFC reader disabled"}), "The hat reader is switched off."),
    ],
)
def test_a_failed_write_says_why(daemon: Daemon, result: tuple[int, dict[str, Any]], message: str) -> None:
    """The daemon's result codes become sentences for the household."""
    daemon.result = result

    with pytest.raises(HatError, match=message):
        hats(daemon, lambda http: link_hat(http, DAEMON, "captain_circuit"))
