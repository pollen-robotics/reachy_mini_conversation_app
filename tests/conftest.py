"""Pytest configuration for path setup."""

import os
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1].resolve()
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))
# Release tooling under utils/ lives outside the package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


# Make tests reproducible by ignoring machine-specific profile/tool env config.
# Without this, importing config during test collection can pick up a developer's
# local .env and fail before tests run.
os.environ["REACHY_MINI_SKIP_DOTENV"] = "1"
os.environ.pop("REACHY_MINI_CUSTOM_PROFILE", None)
os.environ.pop("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", None)
os.environ.pop("REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY", None)
# Gestures are on in the app, but a test must not download the gesture model; the ones that need them turn them on.
os.environ["GESTURES_ENABLED"] = "false"


@pytest.fixture(autouse=True)
def _no_daemon_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a robot daemon's stored HF sign-in on this machine out of the tests."""
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_hf_token", lambda: None)


@pytest.fixture(autouse=True)
def _no_gesture_model_on_disk_or_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test away from the network and this machine's model caches; tests that need files fake them."""
    import reachy_mini_conversation_app.gestures as gestures

    def refuse(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("tests must not download the gesture model")

    monkeypatch.setattr(gestures, "hf_hub_download", refuse)
    monkeypatch.setattr(gestures, "try_to_load_from_cache", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gestures, "user_cache_dir", lambda *_args, **_kwargs: str(tmp_path / "app-cache"))
    monkeypatch.setattr(gestures, "_session", None)
    monkeypatch.setattr(gestures, "_fetch_thread", None)
