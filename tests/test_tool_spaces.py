import sys
import json
import threading
from types import SimpleNamespace
from pathlib import Path
from argparse import Namespace
from unittest.mock import MagicMock
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.main import main
from reachy_mini_conversation_app.mcp_client import RemoteToolSpec, RemoteMcpToolClient
from reachy_mini_conversation_app.tool_spaces import (
    InstalledToolSpace,
    ToolSpaceProfileUpdateError,
    remove_tool_space,
    install_tool_space,
    build_remote_client,
    validate_space_slug,
    explain_space_failure,
    explain_zerogpu_failure,
    resolve_tool_space_sync,
    check_space_availability,
    handle_tool_spaces_command,
    read_installed_tool_spaces,
    migrate_bundled_tool_spaces,
)
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.profile_toolsets import (
    read_profile_tool_names,
    read_profile_tool_override,
    write_profile_tool_override,
)


SEARCH_SPACE_SLUG = "example/search-tool"
COLLIDING_SEARCH_SPACE_SLUG = "example/search_tool"
PRIVATE_SPACE_SLUG = "example/private-space"
SEARCH_ALIAS = "example_search_tool"
SEARCH_REMOTE_NAME = "search_tool_search_web"
SEARCH_TOOL_ID = f"{SEARCH_ALIAS}__search_web"
SEARCH_CLIENT_TOOL_ID = f"{SEARCH_ALIAS}__{SEARCH_REMOTE_NAME}"
TIME_SPACE_SLUG = "pollen-robotics/reachy-mini-time-tool"
CURRENT_BUNDLED_SPACE_SLUGS = [
    "pollen-robotics/reachy-mini-search-tool",
    "pollen-robotics/reachy-mini-weather-tool",
    "pollen-robotics/reachy-mini-knowledge-tool",
]


def _mock_public_space_info(slug: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=slug,
        private=False,
        disabled=False,
        sdk="gradio",
        host=None,
        subdomain=slug.replace("/", "-"),
        tags=["reachy-mini-tool", "mcp"],
    )


def _mock_private_space_info(slug: str) -> SimpleNamespace:
    info = _mock_public_space_info(slug)
    info.private = True
    return info


async def _mock_list_tool_specs(self: RemoteMcpToolClient) -> list[RemoteToolSpec]:
    alias = self.server.alias
    return [
        RemoteToolSpec(
            server_alias=alias,
            remote_name=SEARCH_REMOTE_NAME,
            namespaced_name=f"{alias}__{SEARCH_REMOTE_NAME}",
            description="Search the web",
            parameters_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    ]


def _run_cli(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    return int(exc.value.code)


def test_tool_spaces_add_list_remove_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI should install, list, and remove a public Space tool source cleanly."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )

    assert (
        _run_cli(
            monkeypatch,
            [
                "reachy-mini-conversation-app",
                "tool-spaces",
                "add",
                SEARCH_SPACE_SLUG,
                "--install-only",
            ],
        )
        == 0
    )

    manifest_path = tmp_path / "external_content" / "installed_tool_spaces.json"
    assert manifest_path.is_file()
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert written["version"] == 4
    added_entry = next(space for space in written["spaces"] if space["slug"] == SEARCH_SPACE_SLUG)
    assert added_entry == {
        "slug": SEARCH_SPACE_SLUG,
        "alias": SEARCH_ALIAS,
        "mcp_url": "https://example-search-tool.hf.space/gradio_api/mcp/",
        "private": False,
        "tools": [
            {
                "local_name": SEARCH_TOOL_ID,
                "client_tool_name": SEARCH_CLIENT_TOOL_ID,
                "remote_name": SEARCH_REMOTE_NAME,
                "description": "Search the web",
                "parameters_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
    }

    resolve_tool_space = MagicMock(side_effect=AssertionError("list must use cached metadata"))
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.resolve_tool_space_sync", resolve_tool_space)
    assert _run_cli(monkeypatch, ["reachy-mini-conversation-app", "tool-spaces", "list"]) == 0
    resolve_tool_space.assert_not_called()

    assert _run_cli(monkeypatch, ["reachy-mini-conversation-app", "tool-spaces", "remove", SEARCH_SPACE_SLUG]) == 0
    assert SEARCH_SPACE_SLUG not in [space.slug for space in read_installed_tool_spaces(None).spaces]


def test_tool_spaces_add_installs_private_space_with_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private Space resolves and installs when an HF token is available."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_private_space_info(slug),
    )
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_token", lambda: "hf_test_token")
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", PRIVATE_SPACE_SLUG, "--install-only"]) == 0
    assert PRIVATE_SPACE_SLUG in [space.slug for space in read_installed_tool_spaces(None).spaces]


@pytest.mark.parametrize(
    ("private", "configured_token", "login_token", "expected_authorization"),
    [
        (True, None, "hf_test_token", "Bearer hf_test_token"),
        (True, "hf_env_token", None, "Bearer hf_env_token"),
        (False, None, "hf_test_token", "Bearer hf_test_token"),
        (False, None, None, None),
    ],
)
def test_resolve_tool_space_signs_in_to_every_space(
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
    configured_token: str | None,
    login_token: str | None,
    expected_authorization: str | None,
) -> None:
    """Every Space is signed in through the proxy header, so ZeroGPU charges the user's quota; no token sends none."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_private_space_info(slug) if private else _mock_public_space_info(slug),
    )
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", configured_token)
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_token", lambda: login_token)
    authorization: str | None = None

    async def _capture_authorization(self: RemoteMcpToolClient) -> list[RemoteToolSpec]:
        nonlocal authorization
        headers = await self._headers()
        # The Space code must never see the token: only the proxy reads X-HF-Authorization.
        assert "Authorization" not in headers
        authorization = headers.get("X-HF-Authorization")
        return await _mock_list_tool_specs(self)

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _capture_authorization,
    )

    resolve_tool_space_sync(PRIVATE_SPACE_SLUG if private else SEARCH_SPACE_SLUG)

    assert authorization == expected_authorization


@pytest.mark.asyncio
async def test_space_client_sends_the_current_token_on_each_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached client follows the daemon's token refresh instead of keeping the one it was built with."""
    tokens = iter(["hf_before_refresh", "hf_after_refresh"])
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", None)
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_hf_token", lambda: next(tokens))
    space = InstalledToolSpace(
        slug=SEARCH_SPACE_SLUG,
        alias="example_search_tool",
        mcp_url="https://example-search-tool.hf.space/gradio_api/mcp/",
        private=False,
    )
    client = build_remote_client(space)

    assert (await client._headers())["X-HF-Authorization"] == "Bearer hf_before_refresh"
    assert (await client._headers())["X-HF-Authorization"] == "Bearer hf_after_refresh"


def test_tool_spaces_add_private_space_without_token_hints_at_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without a token, adding a private Space fails cleanly and points at HF auth."""
    monkeypatch.chdir(tmp_path)

    def _raise_not_found(self: object, slug: str, **kwargs: object) -> SimpleNamespace:
        raise RepositoryNotFoundError(
            "404 Client Error", response=httpx.Response(404, request=httpx.Request("GET", "https://hf.co"))
        )

    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.HfApi.space_info", _raise_not_found)
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", None)
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_token", lambda: None)

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", PRIVATE_SPACE_SLUG]) == 1
    assert "hf auth login" in capsys.readouterr().err
    assert not (tmp_path / "external_content" / "installed_tool_spaces.json").exists()


def test_tool_spaces_manifest_uses_instance_path_when_provided(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Managed instance paths should store the manifest beside other instance-local state."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )

    args = Namespace(
        tool_spaces_command="add",
        space_slug=SEARCH_SPACE_SLUG,
        install_only=True,
        profile=None,
        alias=None,
        token_env=None,
        allow_insecure_http=False,
    )
    assert handle_tool_spaces_command(args, instance_path=tmp_path) == 0
    assert (tmp_path / "installed_tool_spaces.json").is_file()
    assert not (tmp_path / "external_content" / "installed_tool_spaces.json").exists()


def test_read_installed_tool_spaces_raises_on_alias_collision_in_manifest(tmp_path: Path) -> None:
    """A manifest with two slugs that normalize to the same alias must be rejected on read."""
    mcp_url = "https://example.hf.space/gradio_api/mcp/"
    payload = {
        "version": 2,
        "spaces": [
            {"slug": "owner/my-tool", "alias": "owner_my_tool", "mcp_url": mcp_url, "private": False, "tools": []},
            {"slug": "owner/my_tool", "alias": "owner_my_tool", "mcp_url": mcp_url, "private": False, "tools": []},
        ],
    }
    (tmp_path / "installed_tool_spaces.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="alias collision"):
        read_installed_tool_spaces(tmp_path)


def test_read_installed_tool_spaces_rejects_legacy_manifest(tmp_path: Path) -> None:
    """Only the current strict manifest schema should be accepted for the 1.0 data model."""
    (tmp_path / "installed_tool_spaces.json").write_text(
        json.dumps({"version": 1, "spaces": []}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="expected 4"):
        read_installed_tool_spaces(tmp_path)


def test_read_installed_tool_spaces_rejects_non_hugging_face_endpoint(tmp_path: Path) -> None:
    """A persisted private Space must not be able to redirect the HF token to another host."""
    payload = {
        "version": 2,
        "spaces": [
            {
                "slug": PRIVATE_SPACE_SLUG,
                "alias": "example_private_space",
                "mcp_url": "https://attacker.example/gradio_api/mcp/",
                "private": True,
                "tools": [],
            }
        ],
    }
    (tmp_path / "installed_tool_spaces.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid Hugging Face Space MCP URL"):
        read_installed_tool_spaces(tmp_path)


def test_tool_spaces_add_rejects_alias_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second Space whose slug normalizes to the same alias must be rejected."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )

    assert (
        _run_cli(
            monkeypatch,
            ["app", "tool-spaces", "add", SEARCH_SPACE_SLUG, "--install-only"],
        )
        == 0
    )

    # The owner separator style differs, but both slugs normalize to the same alias.
    assert (
        _run_cli(
            monkeypatch,
            ["app", "tool-spaces", "add", COLLIDING_SEARCH_SPACE_SLUG, "--install-only"],
        )
        == 1
    )


def _setup_profile(tmp_path: Path, profile: str, default_tools: list[str] | None = None) -> Path:
    """Create a strict profile document with authored tool defaults."""
    profile_dir = tmp_path / profile
    return write_profile(profile, profile_dir, "Test profile instructions.", default_tools or [])


def _mock_add(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("reachy_mini_conversation_app.profile_store.DEFAULT_PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )


def test_tool_spaces_add_enables_in_active_profile_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Add without flags should enable tools in the active profile."""
    _mock_add(monkeypatch, tmp_path)
    profile_path = _setup_profile(tmp_path, "default", ["dance"])
    original_profile = profile_path.read_text(encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", None)

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", SEARCH_SPACE_SLUG]) == 0

    assert read_profile_tool_override("default", None) == ["dance", SEARCH_TOOL_ID]
    assert read_profile_tool_names("default", None) == ["dance", SEARCH_TOOL_ID]
    assert profile_path.read_text(encoding="utf-8") == original_profile


def test_tool_spaces_remove_disables_tools_in_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a Space strips its tool IDs from the profile they were enabled in."""
    _mock_add(monkeypatch, tmp_path)
    profile_path = _setup_profile(tmp_path, "default", ["dance"])
    original_profile = profile_path.read_text(encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", None)

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", SEARCH_SPACE_SLUG]) == 0
    assert read_profile_tool_names("default", None) == ["dance", SEARCH_TOOL_ID]

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "remove", SEARCH_SPACE_SLUG]) == 0
    assert read_profile_tool_override("default", None) == ["dance"]
    assert read_profile_tool_names("default", None) == ["dance"]
    assert profile_path.read_text(encoding="utf-8") == original_profile
    assert SEARCH_SPACE_SLUG not in [space.slug for space in read_installed_tool_spaces(None).spaces]


def test_tool_spaces_add_install_only_skips_profile_toolset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--install-only should not create a profile tool override."""
    _mock_add(monkeypatch, tmp_path)
    profile_path = _setup_profile(tmp_path, "default", ["dance"])
    original_profile = profile_path.read_text(encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", SEARCH_SPACE_SLUG, "--install-only"]) == 0

    assert read_profile_tool_override("default", None) is None
    assert read_profile_tool_names("default", None) == ["dance"]
    assert profile_path.read_text(encoding="utf-8") == original_profile


def test_tool_spaces_add_profile_flag_enables_in_specified_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--profile should enable tools in the named profile, not the active one."""
    _mock_add(monkeypatch, tmp_path)
    default_profile_path = _setup_profile(tmp_path, "default", ["dance"])
    canary_profile_path = _setup_profile(tmp_path, "canary", ["move_head"])
    original_default_profile = default_profile_path.read_text(encoding="utf-8")
    original_canary_profile = canary_profile_path.read_text(encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "default")

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", SEARCH_SPACE_SLUG, "--profile", "canary"]) == 0

    assert read_profile_tool_override("canary", None) == ["move_head", SEARCH_TOOL_ID]
    assert read_profile_tool_names("canary", None) == ["move_head", SEARCH_TOOL_ID]
    assert read_profile_tool_override("default", None) is None
    assert read_profile_tool_names("default", None) == ["dance"]
    assert default_profile_path.read_text(encoding="utf-8") == original_default_profile
    assert canary_profile_path.read_text(encoding="utf-8") == original_canary_profile


def test_tool_space_install_profile_failure_leaves_manifest_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed profile update must not install a Space globally."""
    _mock_add(monkeypatch, tmp_path)
    _setup_profile(tmp_path, "guide", ["dance"])
    instance_path = tmp_path / "instance"
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.enable_profile_tools",
        MagicMock(side_effect=OSError("profile store unavailable")),
    )

    with pytest.raises(ToolSpaceProfileUpdateError, match="profile store unavailable"):
        install_tool_space(SEARCH_SPACE_SLUG, instance_path, profile="guide")

    assert read_profile_tool_override("guide", instance_path) is None
    assert SEARCH_SPACE_SLUG not in [space.slug for space in read_installed_tool_spaces(instance_path).spaces]


def test_tool_space_install_manifest_failure_rolls_back_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed manifest commit must restore the profile tool selection."""
    _mock_add(monkeypatch, tmp_path)
    _setup_profile(tmp_path, "guide", ["dance"])
    instance_path = tmp_path / "instance"
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.write_installed_tool_spaces",
        MagicMock(side_effect=OSError("manifest store unavailable")),
    )

    with pytest.raises(RuntimeError, match="manifest store unavailable"):
        install_tool_space(SEARCH_SPACE_SLUG, instance_path, profile="guide")

    assert read_profile_tool_override("guide", instance_path) is None
    assert not (instance_path / "installed_tool_spaces.json").exists()


def test_tool_space_install_rollback_does_not_overwrite_concurrent_profile_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile save that waits on a failed install should be applied after rollback."""
    _mock_add(monkeypatch, tmp_path)
    _setup_profile(tmp_path, "guide", ["dance"])
    instance_path = tmp_path / "instance"
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    manifest_write_started = threading.Event()
    release_manifest_write = threading.Event()
    profile_save_started = threading.Event()

    def fail_manifest_write(_instance_path: object, _manifest: object) -> None:
        manifest_write_started.set()
        if not release_manifest_write.wait(timeout=1.0):
            raise TimeoutError("Timed out waiting to fail manifest write")
        raise OSError("manifest store unavailable")

    def save_profile_tools() -> None:
        profile_save_started.set()
        write_profile_tool_override("guide", ["camera"], instance_path)

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.write_installed_tool_spaces",
        fail_manifest_write,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        install_future = executor.submit(install_tool_space, SEARCH_SPACE_SLUG, instance_path, profile="guide")
        assert manifest_write_started.wait(timeout=1.0)
        profile_save_future = executor.submit(save_profile_tools)
        try:
            assert profile_save_started.wait(timeout=1.0)
            with pytest.raises(TimeoutError):
                profile_save_future.result(timeout=0.1)
        finally:
            release_manifest_write.set()
        with pytest.raises(RuntimeError, match="manifest store unavailable"):
            install_future.result(timeout=1.0)
        profile_save_future.result(timeout=1.0)

    assert read_profile_tool_override("guide", instance_path) == ["camera"]


def test_tool_space_remove_manifest_failure_rolls_back_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed removal commit must restore every affected profile selection."""
    _mock_add(monkeypatch, tmp_path)
    _setup_profile(tmp_path, "default", ["dance"])
    _setup_profile(tmp_path, "guide", ["dance"])
    instance_path = tmp_path / "instance"
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    install_tool_space(SEARCH_SPACE_SLUG, instance_path, profile="guide")
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.write_installed_tool_spaces",
        MagicMock(side_effect=OSError("manifest store unavailable")),
    )

    with pytest.raises(RuntimeError, match="manifest store unavailable"):
        remove_tool_space(SEARCH_SPACE_SLUG, instance_path)

    assert read_profile_tool_override("guide", instance_path) == ["dance", SEARCH_TOOL_ID]
    assert SEARCH_SPACE_SLUG in [space.slug for space in read_installed_tool_spaces(instance_path).spaces]


def test_tool_space_remove_cleans_default_and_orphaned_profile_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removal should clean persisted access even when profiles are outside or absent from the active root."""
    _mock_add(monkeypatch, tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    _setup_profile(external_profiles_root, "guide", ["camera"])
    instance_path = tmp_path / "instance"
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", instance_path)
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    install_tool_space(SEARCH_SPACE_SLUG, instance_path, install_only=True)
    write_profile_tool_override("default", ["dance", SEARCH_TOOL_ID], instance_path)
    write_profile_tool_override("deleted_profile", [SEARCH_TOOL_ID], instance_path)

    remove_tool_space(SEARCH_SPACE_SLUG, instance_path)

    assert read_profile_tool_override("default", instance_path) == ["dance"]
    assert read_profile_tool_override("deleted_profile", instance_path) == []


def test_read_installed_tool_spaces_seeds_bundled_pollen_spaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no manifest, the bundled Pollen Spaces are seeded with their tools cached offline."""
    monkeypatch.chdir(tmp_path)

    spaces = read_installed_tool_spaces(None).spaces
    assert [space.slug for space in spaces] == [
        "pollen-robotics/reachy-mini-search-tool",
        "pollen-robotics/reachy-mini-weather-tool",
        "pollen-robotics/reachy-mini-knowledge-tool",
    ]
    search_tool = spaces[0].tools[0]
    assert search_tool.local_name == "pollen_robotics_reachy_mini_search_tool__search_web"
    assert search_tool.remote_name == "reachy_mini_search_tool_search_web"
    assert spaces[0].private is False
    knowledge_tools = spaces[-1].tools
    assert [(tool.local_name, tool.remote_name) for tool in knowledge_tools] == [
        (
            "pollen_robotics_reachy_mini_knowledge_tool__get_info",
            "reachy_mini_knowledge_tool_get_info",
        ),
        (
            "pollen_robotics_reachy_mini_knowledge_tool__search_docs",
            "reachy_mini_knowledge_tool_search_docs",
        ),
    ]


def test_read_installed_tool_spaces_adds_new_bundled_space_to_v2_manifest(tmp_path: Path) -> None:
    """Upgrading should add new defaults without restoring previously removed defaults."""
    (tmp_path / "installed_tool_spaces.json").write_text(
        json.dumps({"version": 2, "spaces": []}),
        encoding="utf-8",
    )

    manifest = read_installed_tool_spaces(tmp_path)

    assert manifest.version == 4
    assert [space.slug for space in manifest.spaces] == ["pollen-robotics/reachy-mini-knowledge-tool"]
    assert manifest.bundled_space_slugs == [
        "pollen-robotics/reachy-mini-search-tool",
        "pollen-robotics/reachy-mini-weather-tool",
        "pollen-robotics/reachy-mini-knowledge-tool",
    ]
    assert manifest.new_bundled_space_slugs == ["pollen-robotics/reachy-mini-knowledge-tool"]


@pytest.mark.parametrize(
    "manifest_fields",
    [
        {"version": 2},
        {"version": 3, "bundled_space_slugs": [TIME_SPACE_SLUG, *CURRENT_BUNDLED_SPACE_SLUGS]},
        {"version": 3, "bundled_space_slugs": CURRENT_BUNDLED_SPACE_SLUGS},
    ],
    ids=["seeded-v2", "seeded-v3", "reinstalled"],
)
def test_read_installed_tool_spaces_retires_the_time_space(
    tmp_path: Path,
    manifest_fields: dict[str, object],
) -> None:
    """Retired time Spaces should not be offered even if explicitly reinstalled by an earlier version."""
    time_space = {
        "slug": TIME_SPACE_SLUG,
        "alias": "pollen_robotics_reachy_mini_time_tool",
        "mcp_url": "https://pollen-robotics-reachy-mini-time-tool.hf.space/gradio_api/mcp/",
        "private": False,
        "tools": [],
    }
    (tmp_path / "installed_tool_spaces.json").write_text(
        json.dumps({**manifest_fields, "spaces": [time_space]}),
        encoding="utf-8",
    )

    manifest = read_installed_tool_spaces(tmp_path)

    assert TIME_SPACE_SLUG not in [space.slug for space in manifest.spaces]
    assert manifest.bundled_space_slugs == CURRENT_BUNDLED_SPACE_SLUGS


@pytest.mark.parametrize("install_only", [False, True])
def test_install_tool_space_rejects_the_retired_time_space_without_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install_only: bool,
) -> None:
    """Installing the former time Space should direct users to get_time without contacting Hugging Face."""
    space_info = MagicMock(side_effect=AssertionError("Retired Spaces must not be discovered"))
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.HfApi", space_info)
    _setup_profile(tmp_path / "profiles", "default", ["dance"])
    monkeypatch.setattr("reachy_mini_conversation_app.profile_store.DEFAULT_PROFILES_DIRECTORY", tmp_path / "profiles")

    with pytest.raises(ValueError, match="built-in get_time tool"):
        install_tool_space(TIME_SPACE_SLUG, tmp_path, install_only=install_only)

    assert not (tmp_path / "installed_tool_spaces.json").exists()
    assert not (tmp_path / "profile_toolsets.json").exists()


def test_migrate_bundled_tool_spaces_enables_only_new_default_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Migration should add new bundled defaults without restoring disabled tools."""
    knowledge_tool_ids = [
        "pollen_robotics_reachy_mini_knowledge_tool__get_info",
        "pollen_robotics_reachy_mini_knowledge_tool__search_docs",
    ]
    profiles_root = tmp_path / "profiles"
    _setup_profile(profiles_root, "default", ["dance", "camera", *knowledge_tool_ids])
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", profiles_root)
    monkeypatch.setattr("reachy_mini_conversation_app.profile_store.DEFAULT_PROFILES_DIRECTORY", profiles_root)
    write_profile_tool_override("default", ["dance"], tmp_path)
    (tmp_path / "installed_tool_spaces.json").write_text(
        json.dumps({"version": 2, "spaces": []}),
        encoding="utf-8",
    )

    assert migrate_bundled_tool_spaces(tmp_path) == knowledge_tool_ids
    assert read_profile_tool_names("default", tmp_path) == ["dance", *knowledge_tool_ids]
    assert "camera" not in read_profile_tool_names("default", tmp_path)
    assert json.loads((tmp_path / "installed_tool_spaces.json").read_text(encoding="utf-8"))["version"] == 4
    assert migrate_bundled_tool_spaces(tmp_path) == []


def test_install_tool_space_refreshes_cached_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-adding an installed Space should replace its cached tool metadata."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    descriptions = ["First description", "Refreshed description"]

    async def _list_tool_specs(self: object) -> list[RemoteToolSpec]:
        return [
            RemoteToolSpec(
                server_alias=SEARCH_ALIAS,
                remote_name=SEARCH_REMOTE_NAME,
                namespaced_name=SEARCH_CLIENT_TOOL_ID,
                description=descriptions.pop(0),
                parameters_schema={"type": "object", "properties": {}},
            )
        ]

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _list_tool_specs,
    )

    first_result = install_tool_space(SEARCH_SPACE_SLUG, tmp_path, install_only=True)
    refreshed_result = install_tool_space(SEARCH_SPACE_SLUG, tmp_path, install_only=True)

    assert first_result.refreshed is False
    assert refreshed_result.refreshed is True
    matching_spaces = [space for space in refreshed_result.manifest.spaces if space.slug == SEARCH_SPACE_SLUG]
    assert len(matching_spaces) == 1
    assert matching_spaces[0].tools[0].description == "Refreshed description"


def _raise_not_found(self: object, slug: str, **kwargs: object) -> SimpleNamespace:
    raise RepositoryNotFoundError(
        "404 Client Error", response=httpx.Response(404, request=httpx.Request("GET", "https://hf.co"))
    )


def test_explain_space_failure_names_zerogpu_quota_without_asking_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ZeroGPU quota message is recognised from the Space's own text."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info", MagicMock(side_effect=AssertionError)
    )
    detail = "You have exceeded your free ZeroGPU quota (60s requested vs. 12s left). Try again in 3:10:00."

    explained = explain_space_failure("someone/song", detail)

    assert explained is not None
    assert (explained["reason"], explained["detail"]) == ("gpu_quota", detail)


@pytest.mark.parametrize(
    "detail",
    [
        "You exceeded your monthly OpenWeather API calls.",
        "You have exceeded your monthly translation limit.",
        "The input image is larger than the maximum allowed size.",
    ],
)
def test_explain_zerogpu_failure_leaves_other_errors_alone(detail: str) -> None:
    """Another service's quota or size limit is not blamed on GPU time."""
    assert explain_zerogpu_failure(detail) is None


@pytest.mark.parametrize(
    ("detail", "reason"),
    [
        ("Space app has reached its GPU limit. Retry later.", "gpu_quota"),
        ("You have exceeded your ZeroGPU runs limit", "gpu_quota"),
        ("The requested GPU duration (300s) is larger than the maximum allowed", "gpu_request_too_long"),
        ("No GPU was available after 60s. Retry later.", "gpu_busy"),
    ],
)
def test_explain_zerogpu_failure_names_zerogpu_messages(detail: str, reason: str) -> None:
    """Each ZeroGPU message, as the `spaces` package words it, gets its own reason."""
    explained = explain_zerogpu_failure(detail)

    assert explained is not None
    assert explained["reason"] == reason


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        ("PAUSED", "space_paused"),
        ("SLEEPING", "space_asleep"),
        # Gradio's client wakes a stopped Space, and a Space rebuilding keeps serving the old version.
        ("STOPPED", "space_asleep"),
        ("RUNTIME_ERROR", "space_broken"),
    ],
)
def test_explain_space_failure_reads_the_space_stage(monkeypatch: pytest.MonkeyPatch, stage: str, reason: str) -> None:
    """An opaque transport failure is explained by the Space's Hub status."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: SimpleNamespace(runtime=SimpleNamespace(stage=stage)),
    )

    explained = explain_space_failure("someone/song", "MCPError: Unexpected content type: text/html")

    assert explained is not None
    assert explained["reason"] == reason


def test_explain_space_failure_reports_no_access_for_the_signed_in_account(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Hub hides private Spaces behind a 404, which means no access for this account."""
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.HfApi.space_info", _raise_not_found)
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", "hf_user")

    explained = explain_space_failure("someone/private", "MCPError: Not Found")

    assert explained is not None
    assert explained["reason"] == "no_access"
    assert "signed-in" in explained["error"]


def test_check_space_availability_reports_online_and_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A running Space is online; an unreachable Hub is unknown rather than an error."""
    for stage in ("RUNNING", "RUNNING_BUILDING"):
        monkeypatch.setattr(
            "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
            lambda self, slug, stage=stage, **kwargs: SimpleNamespace(runtime=SimpleNamespace(stage=stage)),
        )
        assert check_space_availability("someone/song")["state"] == "online"

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        MagicMock(side_effect=httpx.ConnectError("offline")),
    )
    assert check_space_availability("someone/song")["state"] == "unknown"


def test_validate_space_slug_accepts_hub_links_only() -> None:
    """A Space page link is reduced to its slug; links to other sites stay invalid."""
    assert validate_space_slug("https://huggingface.co/spaces/owner/my-space/tree/main") == "owner/my-space"
    assert validate_space_slug("https://hf.co/spaces/owner/my-space") == "owner/my-space"
    with pytest.raises(ValueError):
        validate_space_slug("https://example.com/spaces/owner/my-space")


def test_install_tool_space_takes_a_space_link_as_a_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pasted Space page link installs the Space, not a custom server at the page URL."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: _mock_public_space_info(slug),
    )
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _mock_list_tool_specs,
    )

    result = install_tool_space(f"https://huggingface.co/spaces/{SEARCH_SPACE_SLUG}", tmp_path, install_only=True)

    assert result.resolved_space.slug == SEARCH_SPACE_SLUG
    assert not result.resolved_space.is_custom_server


def test_explain_space_failure_keeps_unexplained_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """A running Space, or a Hub that cannot be reached, leaves the original error alone."""
    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        lambda self, slug, **kwargs: SimpleNamespace(runtime=SimpleNamespace(stage="RUNNING")),
    )
    assert explain_space_failure("someone/song", "bad input") is None

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.HfApi.space_info",
        MagicMock(side_effect=httpx.ConnectError("offline")),
    )
    assert explain_space_failure("someone/song", "bad input") is None


CUSTOM_SERVER_URL = "http://homeassistant.local:8123/api/mcp"


def test_tool_spaces_add_refresh_remove_custom_mcp_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A custom MCP server is installed by URL, gets only its own token, and is refreshed and removed by URL."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("HUB_TOKEN", "hub_secret")
    authorizations: list[str | None] = []

    async def _capture_authorization(self: RemoteMcpToolClient) -> list[RemoteToolSpec]:
        authorizations.append(self.server.headers.get("Authorization"))
        return await _mock_list_tool_specs(self)

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _capture_authorization,
    )

    add_command = ["app", "tool-spaces", "add", CUSTOM_SERVER_URL, "--install-only"]
    add_flags = ["--alias", "hub", "--token-env", "HUB_TOKEN", "--allow-insecure-http"]
    assert _run_cli(monkeypatch, [*add_command, *add_flags]) == 0
    # Refreshing by URL alone, as the Tools page does, keeps the alias and the token settings.
    assert _run_cli(monkeypatch, add_command) == 0

    assert authorizations == ["Bearer hub_secret", "Bearer hub_secret"]
    manifest_path = tmp_path / "external_content" / "installed_tool_spaces.json"
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert next(space for space in written["spaces"] if "url" in space) == {
        "url": CUSTOM_SERVER_URL,
        "alias": "hub",
        "token_env": "HUB_TOKEN",
        "allow_insecure_http": True,
        "tools": [
            {
                "local_name": f"hub__{SEARCH_REMOTE_NAME}",
                "client_tool_name": f"hub__{SEARCH_REMOTE_NAME}",
                "remote_name": SEARCH_REMOTE_NAME,
                "description": "Search the web",
                "parameters_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
    }
    assert read_installed_tool_spaces(None).spaces[0].is_custom_server

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "remove", CUSTOM_SERVER_URL]) == 0
    assert CUSTOM_SERVER_URL not in [space.slug for space in read_installed_tool_spaces(None).spaces]


def test_custom_mcp_server_never_receives_the_hugging_face_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hugging Face token is for Spaces; a server added by URL without a token gets no credentials."""
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", "hf_test_token")
    monkeypatch.setattr("reachy_mini_conversation_app.tool_spaces.get_token", lambda: "hf_test_token")
    authorizations: list[str | None] = []

    async def _capture_authorization(self: RemoteMcpToolClient) -> list[RemoteToolSpec]:
        authorizations.append(self.server.headers.get("Authorization"))
        return await _mock_list_tool_specs(self)

    monkeypatch.setattr(
        "reachy_mini_conversation_app.tool_spaces.RemoteMcpToolClient.list_tool_specs",
        _capture_authorization,
    )

    result = install_tool_space("https://mcp.example.com/mcp", tmp_path, install_only=True)

    assert authorizations == [None]
    assert result.resolved_space.alias == "mcp_example_com"


def test_tool_spaces_add_custom_mcp_server_fails_when_its_token_is_not_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A server that needs a token is not installed while its environment variable is missing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HUB_TOKEN", raising=False)

    assert _run_cli(monkeypatch, ["app", "tool-spaces", "add", CUSTOM_SERVER_URL, "--token-env", "HUB_TOKEN"]) == 1
    assert "HUB_TOKEN" in capsys.readouterr().err
    assert not (tmp_path / "external_content" / "installed_tool_spaces.json").exists()


def test_tool_spaces_add_rejects_custom_server_options_for_a_space(tmp_path: Path) -> None:
    """An option that only a custom server reads is refused for a Space, not dropped."""
    with pytest.raises(ValueError, match="custom MCP server"):
        install_tool_space(SEARCH_SPACE_SLUG, tmp_path, install_only=True, token_env="HUB_TOKEN")


def test_read_installed_tool_spaces_accepts_previous_manifest_version(tmp_path: Path) -> None:
    """A manifest written before custom servers existed still loads."""
    (tmp_path / "installed_tool_spaces.json").write_text(
        json.dumps({"version": 3, "spaces": [], "bundled_space_slugs": []}),
        encoding="utf-8",
    )

    assert read_installed_tool_spaces(tmp_path).version == 4
