"""Hats as the admin app shows them: the hat on the reader in Reachy's head, and giving it a character.

Talks to the Reachy Mini daemon's NFC routes (``/api/nfc``) directly; the running app only reads tags (nfc_hats.py).
"""

from typing import Any, Final

import httpx

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.nfc_hats import hat_token, hat_profile
from reachy_mini_conversation_app.personality import list_personalities
from reachy_mini_conversation_app.profile_store import DEFAULT_PROFILE_NAME, canonical_profile_name


# Writing waits for a tag on the reader; the daemon gives up first.
WRITE_TIMEOUT_S: Final[float] = 15.0
# The daemon's stable result codes, as the household reads them.
WRITE_ERRORS: Final[dict[str, str]] = {
    "NO_TAG": "There is no hat on his head.",
    "TOO_LONG": "That name does not fit on this hat's tag.",
    "LOCKED": "This hat's tag is locked and cannot be changed.",
    "UNKNOWN_TAG": "This hat's tag is not one the reader can write.",
    "COLLISION": "There is more than one tag on the reader. Put on just one hat.",
    "BUSY": "The reader is busy. Try again.",
    "NOT_CONNECTED": "The hat reader is not connected.",
    "LINK_LOST": "The hat reader stopped answering.",
    "DRIVER_MISSING": "The hat reader's driver is missing. Update the Reachy Mini software.",
}


class HatError(Exception):
    """A hat could not be read or written; the message is for the household."""


def hat_choices() -> list[str]:
    """Return the profiles a hat can be given: every personality but his everyday one."""
    everyday = canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE)
    return [name for name in list_personalities() if name not in (everyday, DEFAULT_PROFILE_NAME)]


async def read_hats(http: httpx.AsyncClient, daemon_url: str) -> dict[str, Any]:
    """Return whether the reader works, the hat on it (its profile, or blank or unknown) and the choices."""
    choices = hat_choices()
    try:
        status = await http.get(f"{daemon_url}/api/nfc/status")
        tag = await http.get(f"{daemon_url}/api/nfc/tag")
    except httpx.HTTPError:
        return {"reader": False, "problem": "Reachy's daemon is not running.", "hat": None, "choices": choices}
    if status.status_code == 404:
        return {
            "reader": False,
            "problem": "Update the Reachy Mini software to 1.15 or later.",
            "hat": None,
            "choices": choices,
        }
    reader: dict[str, Any] = status.json() if status.status_code == 200 else {}
    if not reader.get("connected"):
        problem = "The hat reader is not plugged in." if reader.get("error_code") == "NO_BOARD" else None
        return {
            "reader": False,
            "problem": problem or reader.get("error") or "The hat reader is not working.",
            "hat": None,
            "choices": choices,
        }
    on_reader: dict[str, Any] = tag.json() if tag.status_code == 200 else {}
    hat = None
    if on_reader.get("present"):
        content = on_reader.get("content") if isinstance(on_reader.get("content"), str) else None
        profile = hat_profile(content)
        hat = {"profile": profile, "blank": bool(on_reader.get("blank")), "unknown": profile is None and bool(content)}
    return {"reader": True, "problem": None, "hat": hat, "choices": choices}


async def _write(http: httpx.AsyncClient, url: str, body: dict[str, Any]) -> None:
    try:
        response = await http.post(url, json=body, timeout=WRITE_TIMEOUT_S)
    except httpx.HTTPError as error:
        raise HatError("Reachy's daemon is not answering.") from error
    if response.status_code == 503:
        raise HatError("The hat reader is switched off.")
    if response.status_code != 200:
        raise HatError("The hat was not changed.")
    result = response.json()
    if not result.get("success"):
        code = str(result.get("error") or "")
        raise HatError(WRITE_ERRORS.get(code, "The hat was not changed."))


async def link_hat(http: httpx.AsyncClient, daemon_url: str, profile: str) -> None:
    """Give the hat on Reachy's head the character ``profile``."""
    if profile not in hat_choices():
        raise ValueError(f"unknown personality {profile!r}")
    await _write(http, f"{daemon_url}/api/nfc/write", {"text": hat_token(profile)})


async def clear_hat(http: httpx.AsyncClient, daemon_url: str) -> None:
    """Make the hat on Reachy's head blank again."""
    await _write(http, f"{daemon_url}/api/nfc/erase", {"full": False})
