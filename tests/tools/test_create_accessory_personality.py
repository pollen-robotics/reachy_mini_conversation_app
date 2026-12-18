"""The create_accessory_personality tool never changes a personality the user already has."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.tools.create_accessory_personality as tool_mod
from reachy_mini_conversation_app.config import config, refresh_available_voices
from reachy_mini_conversation_app.personality import save_user_personality
from reachy_mini_conversation_app.profile_store import read_profile_from_directory
from reachy_mini_conversation_app.personality_tag import to_tag_token


class _Client:
    def __init__(self) -> None:
        self.written: list[str] = []

    def write_tag_in_background(self, code: str) -> None:
        self.written.append(code)


@pytest.fixture
def instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the app at a writable throwaway instance directory."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(tool_mod, "LOCKED_PROFILE", None)
    return tmp_path


def _deps() -> SimpleNamespace:
    return SimpleNamespace(
        blank_tag_present=True,
        nfc_client=_Client(),
        pending_nfc_write=None,
        recently_written_codes=set(),
    )


async def _call(deps: SimpleNamespace, **kwargs: object) -> dict[str, object]:
    return await tool_mod.CreateAccessoryPersonality()(deps, **kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_accessory_voice_choices_follow_backend_switches(
    monkeypatch: pytest.MonkeyPatch, voice_request: MagicMock
) -> None:
    """A reused tool must offer voices for the current connection mode."""
    tool = tool_mod.CreateAccessoryPersonality()
    await refresh_available_voices()
    deployed = tool.spec()
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    local = tool.spec()

    assert voice_request.return_value.json()["voices"] == deployed["parameters"]["properties"]["voice"]["enum"]
    assert "fr-warm_f" not in local["parameters"]["properties"]["voice"]["enum"]
    assert "Serena" in local["parameters"]["properties"]["voice"]["enum"]


@pytest.mark.asyncio
async def test_a_taken_name_is_reported_not_overwritten(instance: Path) -> None:
    """Tags carry the name: overwriting would change every accessory already linked to it."""
    save_user_personality("pirate", "The user's own pirate.", voice="Serena")
    deps = _deps()

    result = await _call(deps, name="pirate", instructions="A model-made pirate.")

    assert result["status"] == "exists"
    assert deps.nfc_client.written == []
    profile = read_profile_from_directory("pirate", instance / "user_personalities" / "pirate")
    assert profile.instructions.strip() == "The user's own pirate."


@pytest.mark.asyncio
async def test_reusing_an_existing_personality_links_it_unchanged(instance: Path) -> None:
    """The user chose to put the pirate they already have on this accessory."""
    selection = save_user_personality("pirate", "The user's own pirate.", voice="Serena")
    deps = _deps()

    result = await _call(deps, name="pirate", reuse_existing=True)

    assert result["status"] == "writing"
    assert deps.nfc_client.written == [to_tag_token(selection)]
    profile = read_profile_from_directory("pirate", instance / "user_personalities" / "pirate")
    assert profile.instructions.strip() == "The user's own pirate."


@pytest.mark.asyncio
async def test_reusing_a_personality_that_does_not_exist_is_refused(instance: Path) -> None:
    """Nothing to link: the model has to create it instead."""
    deps = _deps()

    result = await _call(deps, name="ghost", reuse_existing=True)

    assert "error" in result
    assert deps.nfc_client.written == []


@pytest.mark.asyncio
async def test_a_new_name_creates_the_personality(instance: Path) -> None:
    """The usual path still works."""
    deps = _deps()

    result = await _call(deps, name="chef", instructions="A French chef.", voice="Serena")

    assert result["status"] == "writing"
    assert (instance / "user_personalities" / "chef").is_dir()


@pytest.mark.asyncio
async def test_a_locked_robot_creates_nothing(instance: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """LOCKED_PROFILE pins the personality: the model must not add one."""
    monkeypatch.setattr(tool_mod, "LOCKED_PROFILE", "default")
    deps = _deps()

    result = await _call(deps, name="chef", instructions="A French chef.")

    assert "error" in result
    assert not (instance / "user_personalities" / "chef").exists()
