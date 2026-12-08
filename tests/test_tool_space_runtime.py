import sys
import json
import importlib
from types import ModuleType
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import reachy_mini_conversation_app.config as config_mod
import reachy_mini_conversation_app.tool_spaces as tool_spaces_mod
from reachy_mini_conversation_app.mcp_client import McpToolTimeoutError, McpToolInvocationError
from reachy_mini_conversation_app.tool_spaces import (
    InstalledToolSpace,
    InstalledToolSpaceTool,
    InstalledToolSpacesManifest,
    write_installed_tool_spaces,
)
from reachy_mini_conversation_app.profile_store import write_profile


SEARCH_SPACE_SLUG = "example/search-tool"
SEARCH_ALIAS = "example_search_tool"
SEARCH_TOOL_ID = f"{SEARCH_ALIAS}__search_web"
SEARCH_CLIENT_TOOL_ID = f"{SEARCH_ALIAS}__search_tool_search_web"
SEARCH_MCP_URL = "https://example-search-tool.hf.space/gradio_api/mcp/"
TIME_SPACE_SLUG = "pollen-robotics/reachy-mini-time-tool"
TIME_SPACE_ALIAS = "pollen_robotics_reachy_mini_time_tool"
TIME_SPACE_TOOL_ID = f"{TIME_SPACE_ALIAS}__get_time"


def _reload_core_tools() -> ModuleType:
    for module_name in list(sys.modules):
        if module_name.startswith("reachy_mini_conversation_app.tools."):
            sys.modules.pop(module_name, None)

    sys.modules.pop("reachy_mini_conversation_app.tools.core_tools", None)
    return importlib.import_module("reachy_mini_conversation_app.tools.core_tools")


def _installed_search_space() -> InstalledToolSpace:
    return InstalledToolSpace(
        slug=SEARCH_SPACE_SLUG,
        alias=SEARCH_ALIAS,
        mcp_url=SEARCH_MCP_URL,
        private=False,
        tools=[
            InstalledToolSpaceTool(
                local_name=SEARCH_TOOL_ID,
                client_tool_name=SEARCH_CLIENT_TOOL_ID,
                remote_name="search_tool_search_web",
                description="Search the web",
                parameters_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ],
    )


@pytest.mark.asyncio
async def test_initialize_tools_loads_enabled_installed_remote_tools_and_dispatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled public Space tools should join the registry and dispatch through the normal path."""
    monkeypatch.chdir(tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "mcp_profile"
    write_profile("mcp_profile", profile_dir, "hello", [SEARCH_TOOL_ID])

    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "mcp_profile")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)

    client = AsyncMock()
    client.call_tool.return_value = {
        "status": "ok",
        "server_alias": SEARCH_ALIAS,
        "remote_tool_name": "reachy_mini_search_tool_search_web",
        "namespaced_tool_name": SEARCH_CLIENT_TOOL_ID,
        "content_blocks": [],
        "text": "hello",
    }
    captured_cached_tools: list[InstalledToolSpaceTool] | None = None

    def _build_remote_client(space: InstalledToolSpace) -> AsyncMock:
        nonlocal captured_cached_tools
        assert space.alias == SEARCH_ALIAS
        assert space.mcp_url == SEARCH_MCP_URL
        assert space.private is False
        captured_cached_tools = space.tools
        return client

    monkeypatch.setattr(tool_spaces_mod, "build_remote_client", _build_remote_client)

    write_installed_tool_spaces(
        None,
        InstalledToolSpacesManifest(spaces=[_installed_search_space()]),
    )

    core_tools_mod = _reload_core_tools()
    core_tools_mod.initialize_tools()

    assert SEARCH_TOOL_ID in core_tools_mod.ALL_TOOLS
    assert captured_cached_tools == _installed_search_space().tools
    tool_specs = core_tools_mod.get_tool_specs()
    assert any(spec["name"] == SEARCH_TOOL_ID for spec in tool_specs)

    result = await core_tools_mod.dispatch_tool_call(
        SEARCH_TOOL_ID,
        json.dumps({"query": "hello"}),
        core_tools_mod.ToolDependencies(
            reachy_mini=object(),
            movement_manager=object(),
        ),
    )

    assert result["namespaced_tool_name"] == SEARCH_TOOL_ID
    assert result["tool_space_slug"] == SEARCH_SPACE_SLUG
    client.call_tool.assert_awaited_once_with(SEARCH_CLIENT_TOOL_ID, {"query": "hello"})


def test_initialize_tools_warns_when_enabled_tool_missing_from_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A tool enabled in the profile but absent from the cached manifest is skipped with a warning."""
    monkeypatch.chdir(tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "remote_profile"
    write_profile("remote_profile", profile_dir, "hello", [SEARCH_TOOL_ID])

    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "remote_profile")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)

    write_installed_tool_spaces(
        None,
        InstalledToolSpacesManifest(
            spaces=[
                InstalledToolSpace(
                    slug=SEARCH_SPACE_SLUG,
                    alias=SEARCH_ALIAS,
                    mcp_url=SEARCH_MCP_URL,
                    private=False,
                ),
            ]
        ),
    )

    core_tools_mod = _reload_core_tools()
    with caplog.at_level("WARNING"):
        core_tools_mod.initialize_tools()

    assert any(SEARCH_SPACE_SLUG in record.message for record in caplog.records)
    assert SEARCH_TOOL_ID not in core_tools_mod.ALL_TOOLS


def test_initialize_tools_respects_empty_profile_tool_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strict profile with no authored tools should not inherit another profile's tools."""
    monkeypatch.chdir(tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "inherit_default"
    write_profile("inherit_default", profile_dir, "hello", [])

    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "inherit_default")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)

    core_tools_mod = _reload_core_tools()
    core_tools_mod.initialize_tools()

    assert "dance" not in core_tools_mod.ALL_TOOLS


def test_initialize_tools_loads_the_core_time_tool_for_a_profile_saved_with_the_time_space(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upgraded install should register the core get_time tool and not the seeded time Space."""
    monkeypatch.chdir(tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "upgraded"
    profile_dir.mkdir(parents=True)
    # Written raw: saving through the app today would already store the new tool ID.
    (profile_dir / "profile.md").write_text(
        f'+++\nschema_version = 1\ndefault_tools = ["{TIME_SPACE_TOOL_ID}"]\n+++\n\nhello\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "upgraded")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    write_installed_tool_spaces(
        None,
        InstalledToolSpacesManifest(
            spaces=[
                InstalledToolSpace(
                    slug=TIME_SPACE_SLUG,
                    alias=TIME_SPACE_ALIAS,
                    mcp_url="https://pollen-robotics-reachy-mini-time-tool.hf.space/gradio_api/mcp/",
                    private=False,
                    tools=[
                        InstalledToolSpaceTool(
                            local_name=TIME_SPACE_TOOL_ID,
                            client_tool_name=f"{TIME_SPACE_ALIAS}__reachy_mini_time_tool_get_time",
                            remote_name="reachy_mini_time_tool_get_time",
                            description="Get the current time",
                            parameters_schema={"type": "object", "properties": {}, "required": []},
                        )
                    ],
                )
            ],
            bundled_space_slugs=[TIME_SPACE_SLUG],
        ),
    )

    core_tools_mod = _reload_core_tools()
    core_tools_mod.initialize_tools()

    assert "get_time" in core_tools_mod.ALL_TOOLS
    assert TIME_SPACE_TOOL_ID not in core_tools_mod.ALL_TOOLS


def _mcp_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "mcp_profile"
    write_profile("mcp_profile", profile_dir, "hello", [SEARCH_TOOL_ID])
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "mcp_profile")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)


@pytest.mark.asyncio
async def test_remote_tool_retries_once_after_transport_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient remote transport failures should get one fast retry."""
    monkeypatch.chdir(tmp_path)
    _mcp_profile(tmp_path, monkeypatch)

    client = AsyncMock()
    client.call_tool.side_effect = [
        McpToolInvocationError("connection reset"),
        {
            "status": "ok",
            "server_alias": SEARCH_ALIAS,
            "remote_tool_name": "reachy_mini_search_tool_search_web",
            "namespaced_tool_name": SEARCH_CLIENT_TOOL_ID,
            "content_blocks": [],
            "text": "hello",
        },
    ]
    monkeypatch.setattr(tool_spaces_mod, "build_remote_client", lambda *a, **k: client)
    write_installed_tool_spaces(None, InstalledToolSpacesManifest(spaces=[_installed_search_space()]))

    core_tools_mod = _reload_core_tools()
    monkeypatch.setattr(core_tools_mod, "_REMOTE_TOOL_RETRY_DELAY_S", 0.0)
    core_tools_mod.initialize_tools()

    result = await core_tools_mod.dispatch_tool_call(
        SEARCH_TOOL_ID,
        json.dumps({"query": "hello"}),
        core_tools_mod.ToolDependencies(reachy_mini=object(), movement_manager=object()),
    )

    assert result["status"] == "ok"
    assert client.call_tool.await_count == 2


@pytest.mark.asyncio
async def test_remote_tool_does_not_retry_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remote timeouts should fail once instead of doubling the user wait."""
    monkeypatch.chdir(tmp_path)
    _mcp_profile(tmp_path, monkeypatch)

    client = AsyncMock()
    client.call_tool.side_effect = McpToolTimeoutError("slow tool")
    monkeypatch.setattr(tool_spaces_mod, "build_remote_client", lambda *a, **k: client)
    monkeypatch.setattr(tool_spaces_mod, "explain_space_failure", lambda slug, detail: None)
    write_installed_tool_spaces(None, InstalledToolSpacesManifest(spaces=[_installed_search_space()]))

    core_tools_mod = _reload_core_tools()
    core_tools_mod.initialize_tools()

    result = await core_tools_mod.dispatch_tool_call(
        SEARCH_TOOL_ID,
        json.dumps({"query": "hello"}),
        core_tools_mod.ToolDependencies(reachy_mini=object(), movement_manager=object()),
    )

    assert result["error"] == "McpToolTimeoutError: slow tool"
    assert client.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_remote_tool_transport_failure_reports_the_space_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Space that cannot be reached reports why (here: paused), with the raw error kept as detail."""
    monkeypatch.chdir(tmp_path)
    _mcp_profile(tmp_path, monkeypatch)

    client = AsyncMock()
    client.call_tool.side_effect = McpToolInvocationError("Unexpected content type: text/html")
    explanations: list[tuple[str, str]] = []

    def _explain(slug: str, detail: str) -> dict[str, str]:
        explanations.append((slug, detail))
        return {"error": "The Space is paused by its owner.", "reason": "space_paused", "detail": detail}

    monkeypatch.setattr(tool_spaces_mod, "build_remote_client", lambda *a, **k: client)
    monkeypatch.setattr(tool_spaces_mod, "explain_space_failure", _explain)
    write_installed_tool_spaces(None, InstalledToolSpacesManifest(spaces=[_installed_search_space()]))

    core_tools_mod = _reload_core_tools()
    monkeypatch.setattr(core_tools_mod, "_REMOTE_TOOL_RETRY_DELAY_S", 0.0)
    core_tools_mod.initialize_tools()

    result = await core_tools_mod.dispatch_tool_call(
        SEARCH_TOOL_ID,
        json.dumps({"query": "hello"}),
        core_tools_mod.ToolDependencies(reachy_mini=object(), movement_manager=object()),
    )

    assert (result["reason"], result["tool_space_slug"]) == ("space_paused", SEARCH_SPACE_SLUG)
    assert explanations == [(SEARCH_SPACE_SLUG, "McpToolInvocationError: Unexpected content type: text/html")]


@pytest.mark.asyncio
async def test_remote_tool_error_result_is_explained_when_known(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Space-side error with a known cause becomes a tool error; other Space errors pass through."""
    monkeypatch.chdir(tmp_path)
    _mcp_profile(tmp_path, monkeypatch)

    quota_text = "You have exceeded your free ZeroGPU quota (60s requested vs. 12s left)."
    client = AsyncMock()
    client.call_tool.side_effect = [
        {"status": "error", "namespaced_tool_name": SEARCH_CLIENT_TOOL_ID, "text": quota_text},
        {"status": "error", "namespaced_tool_name": SEARCH_CLIENT_TOOL_ID, "text": "query too long"},
    ]
    monkeypatch.setattr(tool_spaces_mod, "build_remote_client", lambda *a, **k: client)
    monkeypatch.setattr(
        tool_spaces_mod,
        "explain_space_failure",
        lambda slug, detail: (
            {"error": "quota", "reason": "gpu_quota", "detail": detail} if "quota" in detail else None
        ),
    )
    write_installed_tool_spaces(None, InstalledToolSpacesManifest(spaces=[_installed_search_space()]))

    core_tools_mod = _reload_core_tools()
    core_tools_mod.initialize_tools()
    deps = core_tools_mod.ToolDependencies(reachy_mini=object(), movement_manager=object())

    explained = await core_tools_mod.dispatch_tool_call(SEARCH_TOOL_ID, json.dumps({"query": "a"}), deps)
    passed_through = await core_tools_mod.dispatch_tool_call(SEARCH_TOOL_ID, json.dumps({"query": "b"}), deps)

    assert (explained["reason"], explained["detail"]) == ("gpu_quota", quota_text)
    assert (passed_through["status"], passed_through["text"]) == ("error", "query too long")


def test_initialize_tools_survives_a_corrupt_installed_spaces_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A damaged manifest should cost the Space tools, not the whole tool registry.

    `read_installed_tool_spaces` raises RuntimeError for a malformed payload and
    ValueError straight out of `validate_space_slug` / `validate_space_mcp_url`
    for a bad entry (see the reader's own tests). Either one used to propagate
    out of tool initialization, so a single bad character in the manifest left
    the app with no tools at all instead of just no Space tools.
    """
    monkeypatch.chdir(tmp_path)
    external_profiles_root = tmp_path / "external_profiles"
    profile_dir = external_profiles_root / "remote_profile"
    write_profile("remote_profile", profile_dir, "hello", [SEARCH_TOOL_ID])

    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "remote_profile")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)

    # A well-formed envelope whose entry trips the URL validator (ValueError),
    # which is the path that no exception handler covered.
    manifest_path = tmp_path / "external_content" / "installed_tool_spaces.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "version": 2,
                "spaces": [
                    {
                        "slug": SEARCH_SPACE_SLUG,
                        "alias": SEARCH_ALIAS,
                        "mcp_url": "https://attacker.example/gradio_api/mcp/",
                        "private": True,
                        "tools": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    core_tools_mod = _reload_core_tools()
    with caplog.at_level("ERROR"):
        core_tools_mod.initialize_tools()

    assert any("Skipping installed tool Spaces" in record.message for record in caplog.records)
    assert SEARCH_TOOL_ID not in core_tools_mod.ALL_TOOLS
    # The registry still came up: built-in tools are unaffected by a bad manifest.
    assert core_tools_mod.ALL_TOOLS


def test_initialize_tools_skips_custom_server_whose_token_is_not_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A custom server missing its token is skipped with a warning and the other tools still load."""
    monkeypatch.chdir(tmp_path)
    server_url = "https://mcp.example.com/mcp"
    server_tool = InstalledToolSpaceTool(
        local_name="hub__turn_on",
        client_tool_name="hub__turn_on",
        remote_name="turn_on",
        description="Turn a device on",
        parameters_schema={"type": "object", "properties": {}},
    )
    external_profiles_root = tmp_path / "external_profiles"
    write_profile("mcp_profile", external_profiles_root / "mcp_profile", "hello", [SEARCH_TOOL_ID, "hub__turn_on"])
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "mcp_profile")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", external_profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.delenv("HUB_TOKEN", raising=False)
    write_installed_tool_spaces(
        None,
        InstalledToolSpacesManifest(
            spaces=[
                InstalledToolSpace(
                    slug=server_url,
                    alias="hub",
                    mcp_url=server_url,
                    private=False,
                    tools=[server_tool],
                    token_env="HUB_TOKEN",
                ),
                _installed_search_space(),
            ]
        ),
    )

    core_tools_mod = _reload_core_tools()
    with caplog.at_level("WARNING"):
        core_tools_mod.initialize_tools()

    assert any("HUB_TOKEN" in record.message for record in caplog.records)
    assert "hub__turn_on" not in core_tools_mod.ALL_TOOLS
    assert SEARCH_TOOL_ID in core_tools_mod.ALL_TOOLS
