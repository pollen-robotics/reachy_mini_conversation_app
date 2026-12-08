"""Manage installed tool sources for the conversation app: Hugging Face Spaces and custom MCP servers."""

import os
import re
import json
import asyncio
import logging
import argparse
import itertools
import threading
from typing import Any
from pathlib import Path
from collections import Counter
from dataclasses import field, asdict, replace, dataclass
from urllib.parse import urlsplit
from collections.abc import Mapping, Callable, Sequence

import httpx
from dotenv import set_key, unset_key, dotenv_values
from huggingface_hub import HfApi, SpaceInfo, get_token
from huggingface_hub.errors import RepositoryNotFoundError

from reachy_mini.apps.sources.hf_auth import get_hf_token
from reachy_mini_conversation_app.config import USER_PERSONALITIES_DIRNAME, config
from reachy_mini_conversation_app.mcp_client import (
    McpClientError,
    RemoteToolSpec,
    RemoteMcpToolClient,
    RemoteMcpServerConfig,
    redact_mcp_url,
    validate_http_mcp_url,
    apply_name_normalization,
    build_namespaced_tool_name,
)
from reachy_mini_conversation_app.profile_store import DEFAULT_PROFILE_NAME, list_profile_names
from reachy_mini_conversation_app.profile_toolsets import (
    ProfileToolsets,
    enable_profile_tools,
    read_profile_toolsets,
    write_profile_toolsets,
    read_profile_tool_names,
    get_profile_toolsets_path,
    profile_toolsets_transaction,
    disable_profile_tools_by_prefix,
    read_profile_default_tool_names,
)


logger = logging.getLogger(__name__)

INSTALLED_TOOL_SPACES_FILENAME = "installed_tool_spaces.json"
INSTALLED_TOOL_SPACES_VERSION = 4
TERMINAL_EXTERNAL_CONTENT_DIRECTORY = Path("external_content")
_MANIFEST_LOCK = threading.RLock()
# Bundled Pollen Spaces seeded when no manifest exists, so startup needs no Hugging Face discovery.
PREINSTALLED_TOOL_SPACE_SPECS = {
    "pollen-robotics/reachy-mini-search-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_search_tool",
            remote_name="reachy_mini_search_tool_search_web",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_search_tool", "reachy_mini_search_tool_search_web"
            ),
            description=(
                "Search the public web for current or general information and return a short list of results "
                "(title, snippet, url). "
                "Call this directly whenever the user asks to search, check the web, look something up, "
                "find today's events, or learn what is happening now. Use the knowledge tools instead for "
                "official Pollen Robotics product facts and troubleshooting. Do not just say you'll look it up."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
            },
        ),
    ),
    "pollen-robotics/reachy-mini-weather-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_weather_tool",
            remote_name="reachy_mini_weather_tool_get_weather",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_weather_tool", "reachy_mini_weather_tool_get_weather"
            ),
            description=(
                "Get today's weather for a place: current conditions, high and low temperature, and rain chance. "
                "Call this directly whenever the user asks about the weather, forecast, or temperature for "
                "somewhere. Do not just say you'll check."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "Place name for the weather lookup."},
                },
                "required": ["location"],
            },
        ),
    ),
    "pollen-robotics/reachy-mini-knowledge-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_knowledge_tool",
            remote_name="reachy_mini_knowledge_tool_get_info",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_knowledge_tool", "reachy_mini_knowledge_tool_get_info"
            ),
            description=(
                "Read the official Pollen Robotics product or company page for an overview, capabilities, versions, "
                "and prices. Use this when the user asks what Reachy Mini, MicroDuck, or Pollen Robotics is, or about "
                "buying one. Use search_docs for setup or troubleshooting and search_web for current news."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": ["microduck", "pollen_robotics", "reachy_mini"],
                        "description": "Product or company page to read.",
                    },
                },
                "required": ["topic"],
            },
        ),
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_knowledge_tool",
            remote_name="reachy_mini_knowledge_tool_search_docs",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_knowledge_tool", "reachy_mini_knowledge_tool_search_docs"
            ),
            description=(
                "Search the official Reachy Mini FAQ and troubleshooting documentation. Call this directly for setup, "
                "assembly, updates, Wi-Fi, boot, motor, or other technical support questions. Use get_info instead for "
                "basic product or company overviews, versions, and prices. Do not just say you'll look it up."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look up in the docs."},
                },
                "required": ["query"],
            },
        ),
    ),
}
_V2_BUNDLED_SPACE_SLUGS = (
    "pollen-robotics/reachy-mini-search-tool",
    "pollen-robotics/reachy-mini-time-tool",
    "pollen-robotics/reachy-mini-weather-tool",
)
# Formerly bundled Spaces now replaced by core tools; earlier installs still list their seeded copy.
_RETIRED_BUNDLED_SPACE_SLUGS = ("pollen-robotics/reachy-mini-time-tool",)
_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
# A Space page link, as copied from the browser: https://huggingface.co/spaces/owner/name[/...].
_SPACE_URL_PATTERN = re.compile(r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/spaces/([^/?#]+/[^/?#]+)")
_SEARCH_RESULT_LIMIT = 8


@dataclass(frozen=True)
class InstalledToolSpaceTool:
    """App-facing metadata for one remote tool exposed by an installed Space."""

    local_name: str
    client_tool_name: str
    remote_name: str
    description: str
    parameters_schema: dict[str, Any]


@dataclass(frozen=True)
class InstalledToolSpace:
    """Metadata for one Space or custom MCP server and its discovered tools."""

    slug: str  # A custom server has no slug and goes by its URL.
    alias: str
    mcp_url: str
    private: bool
    tools: list[InstalledToolSpaceTool] = field(default_factory=list)
    token_env: str | None = None
    allow_insecure_http: bool = False

    @property
    def is_custom_server(self) -> bool:
        """Whether this is an MCP server added by URL, not a Hugging Face Space."""
        return self.slug == self.mcp_url

    @property
    def name(self) -> str:
        """Name to show and log: a Space's slug, or a custom server's alias, since its URL can hold a secret."""
        return self.alias if self.is_custom_server else self.slug


@dataclass(frozen=True)
class InstalledToolSpacesManifest:
    """Persisted manifest of installed Space tool sources."""

    version: int = INSTALLED_TOOL_SPACES_VERSION
    spaces: list[InstalledToolSpace] = field(default_factory=list)
    bundled_space_slugs: list[str] = field(default_factory=lambda: list(PREINSTALLED_TOOL_SPACE_SPECS))
    new_bundled_space_slugs: list[str] = field(default_factory=list, compare=False, repr=False)


class ToolSpaceAliasConflictError(RuntimeError):
    """Raised when two Space slugs resolve to the same local alias."""


class ToolSpaceNotInstalledError(RuntimeError):
    """Raised when removing a Space that is not installed."""


class ToolSpaceProfileUpdateError(RuntimeError):
    """Raised when installed Space tools cannot be updated in profiles."""


@dataclass(frozen=True)
class ToolSpaceInstallResult:
    """Result of installing or refreshing one Space tool source."""

    resolved_space: InstalledToolSpace
    manifest: InstalledToolSpacesManifest
    manifest_path: Path
    refreshed: bool
    enabled_profile: str | None
    added_tool_ids: list[str]


@dataclass(frozen=True)
class ToolSpaceRemovalResult:
    """Result of removing one installed Space tool source."""

    removed_space: InstalledToolSpace
    manifest: InstalledToolSpacesManifest
    disabled_profiles: list[tuple[str, list[str]]]


def get_installed_tool_spaces_path(instance_path: str | Path | None) -> Path:
    """Return the installed tool-spaces manifest path for the current mode."""
    if instance_path is not None:
        return Path(instance_path) / INSTALLED_TOOL_SPACES_FILENAME
    return TERMINAL_EXTERNAL_CONTENT_DIRECTORY / INSTALLED_TOOL_SPACES_FILENAME


def _preinstalled_installed_spaces() -> list[InstalledToolSpace]:
    """Build the bundled Pollen Spaces as manifest entries with their tools cached from static specs."""
    spaces: list[InstalledToolSpace] = []
    for slug, remote_specs in PREINSTALLED_TOOL_SPACE_SPECS.items():
        alias = normalize_space_alias(slug)
        spaces.append(
            InstalledToolSpace(
                slug=slug,
                alias=alias,
                mcp_url=f"https://{slug.replace('/', '-')}.hf.space/gradio_api/mcp/",
                private=False,
                tools=_build_installed_tool_space_tools(slug=slug, alias=alias, remote_specs=list(remote_specs)),
            )
        )
    return spaces


def read_installed_tool_spaces(instance_path: str | Path | None) -> InstalledToolSpacesManifest:
    """Read the installed tool-spaces manifest, or seed the bundled Pollen Spaces when none exists."""
    with _MANIFEST_LOCK:
        manifest_path = get_installed_tool_spaces_path(instance_path)
        if not manifest_path.exists():
            return InstalledToolSpacesManifest(spaces=_preinstalled_installed_spaces())

        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to read installed tool spaces from {manifest_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid installed tool spaces payload in {manifest_path}: expected a JSON object.")

    version = payload.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 2 <= version <= INSTALLED_TOOL_SPACES_VERSION:
        raise RuntimeError(
            f"Unsupported installed tool spaces version in {manifest_path}: expected {INSTALLED_TOOL_SPACES_VERSION}."
        )

    expected_manifest_fields = {"version", "spaces"} if version == 2 else {"version", "spaces", "bundled_space_slugs"}
    if set(payload) != expected_manifest_fields:
        invalid_fields = sorted(set(payload) ^ expected_manifest_fields)
        raise RuntimeError(
            f"Invalid installed tool spaces payload in {manifest_path}: missing or unknown fields: "
            f"{', '.join(invalid_fields)}."
        )

    if version == 2:
        bundled_space_slugs = list(_V2_BUNDLED_SPACE_SLUGS)
    else:
        raw_bundled_space_slugs = payload["bundled_space_slugs"]
        if not isinstance(raw_bundled_space_slugs, list) or not all(
            isinstance(slug, str) for slug in raw_bundled_space_slugs
        ):
            raise RuntimeError(
                f"Invalid installed tool spaces payload in {manifest_path}: 'bundled_space_slugs' must be a list "
                "of strings."
            )
        bundled_space_slugs = [validate_space_slug(slug) for slug in raw_bundled_space_slugs]
        if len(bundled_space_slugs) != len(set(bundled_space_slugs)):
            raise RuntimeError(
                f"Invalid installed tool spaces payload in {manifest_path}: 'bundled_space_slugs' contains duplicates."
            )

    raw_spaces = payload["spaces"]
    if not isinstance(raw_spaces, list):
        raise RuntimeError(f"Invalid installed tool spaces payload in {manifest_path}: 'spaces' must be a list.")

    spaces: list[InstalledToolSpace] = []
    seen_slugs: set[str] = set()
    seen_aliases: set[str] = set()
    for raw_space in raw_spaces:
        if not isinstance(raw_space, dict):
            raise RuntimeError(f"Invalid installed tool spaces entry in {manifest_path}: expected an object.")

        custom_server = "url" in raw_space
        expected_space_fields = (
            {"url", "alias", "token_env", "allow_insecure_http", "tools"}
            if custom_server
            else {"slug", "alias", "mcp_url", "private", "tools"}
        )
        if set(raw_space) != expected_space_fields:
            invalid_fields = sorted(set(raw_space) ^ expected_space_fields)
            raise RuntimeError(
                f"Invalid installed tool spaces entry in {manifest_path}: missing or unknown fields: "
                f"{', '.join(invalid_fields)}."
            )
        if not isinstance(raw_space["alias"], str):
            raise RuntimeError(f"Invalid installed tool spaces entry in {manifest_path}: 'alias' must be a string.")
        if not isinstance(raw_space["tools"], list):
            raise RuntimeError(f"Invalid installed tool spaces entry in {manifest_path}: 'tools' must be a list.")
        if custom_server:
            if (
                not isinstance(raw_space["url"], str)
                or not isinstance(raw_space["token_env"], str | None)
                or not isinstance(raw_space["allow_insecure_http"], bool)
            ):
                raise RuntimeError(
                    f"Invalid installed tool spaces entry in {manifest_path}: 'url' must be a string, "
                    "'token_env' a string or null, and 'allow_insecure_http' a boolean."
                )
            slug = validate_http_mcp_url(raw_space["url"])
            alias = normalize_space_alias(raw_space["alias"])
        else:
            if not isinstance(raw_space["slug"], str):
                raise RuntimeError(f"Invalid installed tool spaces entry in {manifest_path}: 'slug' must be a string.")
            if not isinstance(raw_space["mcp_url"], str):
                raise RuntimeError(
                    f"Invalid installed tool spaces entry in {manifest_path}: 'mcp_url' must be a string."
                )
            if not isinstance(raw_space["private"], bool):
                raise RuntimeError(
                    f"Invalid installed tool spaces entry in {manifest_path}: 'private' must be a boolean."
                )
            slug = validate_space_slug(raw_space["slug"])
            alias = normalize_space_alias(slug)
        name = raw_space["alias"] if custom_server else slug
        if raw_space["alias"] != alias:
            raise RuntimeError(f"Invalid installed tool space '{name}' in {manifest_path}: alias must be '{alias}'.")
        if slug in seen_slugs:
            raise RuntimeError(f"Duplicate installed tool space '{name}' found in {manifest_path}.")
        if alias in seen_aliases:
            raise RuntimeError(
                f"Installed tool spaces manifest contains alias collision '{alias}' in {manifest_path}. "
                "Remove one of the conflicting spaces with 'tool-spaces remove'."
            )
        mcp_url = slug if custom_server else validate_space_mcp_url(raw_space["mcp_url"])
        cached_tools: list[InstalledToolSpaceTool] = []
        seen_local_names: set[str] = set()
        seen_client_tool_names: set[str] = set()
        for raw_tool in raw_space["tools"]:
            if not isinstance(raw_tool, dict):
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: expected an object."
                )
            expected_tool_fields = {
                "local_name",
                "client_tool_name",
                "remote_name",
                "description",
                "parameters_schema",
            }
            if set(raw_tool) != expected_tool_fields:
                invalid_fields = sorted(set(raw_tool) ^ expected_tool_fields)
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: missing or unknown "
                    f"fields: {', '.join(invalid_fields)}."
                )
            if not all(
                isinstance(raw_tool[field_name], str)
                for field_name in ("local_name", "client_tool_name", "remote_name", "description")
            ):
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: tool names and "
                    "descriptions must be strings."
                )
            if not isinstance(raw_tool["parameters_schema"], dict):
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: "
                    "'parameters_schema' must be an object."
                )

            local_name = raw_tool["local_name"].strip()
            client_tool_name = raw_tool["client_tool_name"].strip()
            remote_name = raw_tool["remote_name"].strip()
            if not local_name.startswith(f"{alias}__") or not client_tool_name.startswith(f"{alias}__"):
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: tool names must use "
                    f"the '{alias}__' prefix."
                )
            if not remote_name:
                raise RuntimeError(
                    f"Invalid cached tool for installed Space '{name}' in {manifest_path}: remote_name is empty."
                )
            if local_name in seen_local_names or client_tool_name in seen_client_tool_names:
                raise RuntimeError(f"Duplicate cached tool found for installed Space '{name}' in {manifest_path}.")
            seen_local_names.add(local_name)
            seen_client_tool_names.add(client_tool_name)
            cached_tools.append(
                InstalledToolSpaceTool(
                    local_name=local_name,
                    client_tool_name=client_tool_name,
                    remote_name=remote_name,
                    description=raw_tool["description"],
                    parameters_schema=dict(raw_tool["parameters_schema"]),
                )
            )
        seen_slugs.add(slug)
        seen_aliases.add(alias)
        spaces.append(
            InstalledToolSpace(
                slug=slug,
                alias=alias,
                mcp_url=mcp_url,
                private=raw_space.get("private", False),
                tools=cached_tools,
                token_env=raw_space.get("token_env"),
                allow_insecure_http=raw_space.get("allow_insecure_http", False),
            )
        )
    known_bundled_slugs = set(bundled_space_slugs)
    spaces = [space for space in spaces if space.slug not in _RETIRED_BUNDLED_SPACE_SLUGS]
    new_bundled_space_slugs: list[str] = []
    for bundled_space in _preinstalled_installed_spaces():
        if bundled_space.slug not in known_bundled_slugs:
            new_bundled_space_slugs.append(bundled_space.slug)
            if bundled_space.slug not in seen_slugs:
                spaces.append(bundled_space)

    return InstalledToolSpacesManifest(
        spaces=spaces,
        bundled_space_slugs=[
            slug
            for slug in dict.fromkeys([*bundled_space_slugs, *PREINSTALLED_TOOL_SPACE_SPECS])
            if slug not in _RETIRED_BUNDLED_SPACE_SLUGS
        ],
        new_bundled_space_slugs=new_bundled_space_slugs,
    )


def write_installed_tool_spaces(
    instance_path: str | Path | None,
    manifest: InstalledToolSpacesManifest,
) -> Path:
    """Persist the installed tool-spaces manifest."""
    with _MANIFEST_LOCK:
        manifest_path = get_installed_tool_spaces_path(instance_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": manifest.version,
            "spaces": [
                {
                    "url": space.mcp_url,
                    "alias": space.alias,
                    "token_env": space.token_env,
                    "allow_insecure_http": space.allow_insecure_http,
                    "tools": [asdict(tool) for tool in space.tools],
                }
                if space.is_custom_server
                else {
                    "slug": space.slug,
                    "alias": space.alias,
                    "mcp_url": space.mcp_url,
                    "private": space.private,
                    "tools": [asdict(tool) for tool in space.tools],
                }
                for space in manifest.spaces
            ],
            "bundled_space_slugs": manifest.bundled_space_slugs,
        }
        temporary_path = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
        try:
            temporary_path.write_text(f"{json.dumps(payload, indent=2, sort_keys=True)}\n", encoding="utf-8")
            temporary_path.replace(manifest_path)
        finally:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to remove temporary Tool Space manifest %s: %s", temporary_path, exc)
        return manifest_path


def migrate_bundled_tool_spaces(instance_path: str | Path | None) -> list[str]:
    """Persist newly bundled Spaces and enable their authored default tools."""
    manifest_path = get_installed_tool_spaces_path(instance_path)
    if not manifest_path.exists():
        return []

    with _MANIFEST_LOCK, profile_toolsets_transaction():
        manifest = read_installed_tool_spaces(instance_path)
        if not manifest.new_bundled_space_slugs:
            return []

        new_bundled_slugs = set(manifest.new_bundled_space_slugs)
        default_tool_names = set(read_profile_default_tool_names(DEFAULT_PROFILE_NAME))
        new_default_tool_names = [
            tool.local_name
            for space in manifest.spaces
            if space.slug in new_bundled_slugs
            for tool in space.tools
            if tool.local_name in default_tool_names
        ]
        enabled_tool_names = enable_profile_tools(DEFAULT_PROFILE_NAME, new_default_tool_names, instance_path)
        write_installed_tool_spaces(instance_path, manifest)
        return enabled_tool_names


def _restore_profile_toolsets(
    instance_path: str | Path | None,
    toolsets: ProfileToolsets,
    settings_existed: bool,
) -> None:
    settings_path = get_profile_toolsets_path(instance_path)
    if settings_existed:
        write_profile_toolsets(instance_path, toolsets)
    else:
        settings_path.unlink(missing_ok=True)


def _is_custom_server_url(source: str) -> bool:
    candidate = source.strip()
    # A Space page link is a Space, not a server URL.
    return candidate.lower().startswith(("http://", "https://")) and not _SPACE_URL_PATTERN.match(candidate)


def server_token_env_name(alias: str) -> str:
    """Name the instance `.env` variable that holds a token entered on the Tools page."""
    return f"MCP_TOKEN_{alias.upper()}"


def _validate_server_token(token: str) -> str:
    # The token is written to the instance .env, where a line break would start another assignment (#532).
    if not token or any(character.isspace() or not character.isprintable() for character in token):
        raise ValueError("A token cannot be empty or contain spaces or line breaks.")
    return token


def _set_instance_env_value(instance_path: str | Path, env_name: str, value: str | None) -> None:
    env_path = Path(instance_path) / ".env"
    if value is None:
        if env_path.exists():
            unset_key(env_path, env_name)
        return
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.touch(mode=0o600, exist_ok=True)
    set_key(env_path, env_name, value, quote_mode="always")


def _set_process_env_value(env_name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(env_name, None)
    else:
        os.environ[env_name] = value


def _stage_server_token(instance_path: str | Path, env_name: str, token: str) -> Callable[[], None]:
    """Save a token for discovery and later runs, and return a function that puts back the previous value."""
    previous_process_value = os.environ.get(env_name)
    env_path = Path(instance_path) / ".env"
    previous_file_value = dotenv_values(env_path).get(env_name) if env_path.exists() else None
    _set_process_env_value(env_name, token)
    try:
        _set_instance_env_value(instance_path, env_name, token)
    except OSError as exc:
        _set_process_env_value(env_name, previous_process_value)
        raise RuntimeError(f"Could not save the token to {env_path}: {exc}") from exc

    def restore() -> None:
        _set_process_env_value(env_name, previous_process_value)
        try:
            _set_instance_env_value(instance_path, env_name, previous_file_value)
        except OSError as exc:
            logger.warning("Could not restore %s in %s: %s", env_name, env_path, exc)

    return restore


def validate_space_slug(slug: str) -> str:
    """Validate an HF Space slug, also accepting the Space's page URL."""
    candidate = slug.strip()
    if url_match := _SPACE_URL_PATTERN.match(candidate):
        candidate = url_match.group(1)
    if _SLUG_PATTERN.fullmatch(candidate) is None:
        raise ValueError(
            f"Invalid Space slug '{slug}'. Expected the form 'owner/space-name' with alnum, '.', '_' or '-'."
        )
    return candidate


def validate_space_mcp_url(mcp_url: str) -> str:
    """Validate a standard HTTPS MCP endpoint hosted by Hugging Face Spaces."""
    candidate = mcp_url.strip()
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid Hugging Face Space MCP URL '{mcp_url}'.") from exc
    hostname = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or not hostname.endswith(".hf.space")
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
        or parsed.path != "/gradio_api/mcp/"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Invalid Hugging Face Space MCP URL '{mcp_url}'.")
    return candidate


def normalize_space_alias(slug: str) -> str:
    """Derive a local alias from a Space slug."""
    normalized = apply_name_normalization(slug)
    if not normalized:
        raise ValueError(f"Space slug '{slug}' cannot be normalized into a local alias.")
    if normalized[0].isdigit():
        normalized = f"space_{normalized}"
    return normalized


def _normalize_segment(value: str) -> str:
    normalized = apply_name_normalization(value)
    if not normalized:
        return "tool"
    if normalized[0].isdigit():
        normalized = f"tool_{normalized}"
    return normalized


def _clean_space_tool_name(slug: str, alias: str, remote_name: str) -> str:
    normalized_remote_name = _normalize_segment(remote_name)
    space_name = slug.split("/", maxsplit=1)[1]
    normalized_space_name = _normalize_segment(space_name)
    redundant_prefix = f"{normalized_space_name}_"

    if normalized_remote_name.startswith(redundant_prefix):
        cleaned_name = normalized_remote_name[len(redundant_prefix) :]
        if cleaned_name:
            return f"{alias}__{cleaned_name}"
    return f"{alias}__{normalized_remote_name}"


def _build_installed_tool_space_tools(
    *,
    slug: str,
    alias: str,
    remote_specs: Sequence[RemoteToolSpec],
) -> list[InstalledToolSpaceTool]:
    cleaned_names = [_clean_space_tool_name(slug, alias, spec.remote_name) for spec in remote_specs]
    collisions = {name for name, count in Counter(cleaned_names).items() if count > 1}

    tools: list[InstalledToolSpaceTool] = []
    for remote_spec, cleaned_name in zip(remote_specs, cleaned_names, strict=True):
        local_name = remote_spec.namespaced_name if cleaned_name in collisions else cleaned_name
        tools.append(
            InstalledToolSpaceTool(
                local_name=local_name,
                client_tool_name=remote_spec.namespaced_name,
                remote_name=remote_spec.remote_name,
                description=remote_spec.description,
                parameters_schema=dict(remote_spec.parameters_schema),
            )
        )
    return tools


def _build_space_mcp_url(space_info: SpaceInfo, slug: str) -> str:
    host = (space_info.host or "").strip()
    if host:
        if host.startswith("http://") or host.startswith("https://"):
            return f"{host.rstrip('/')}/gradio_api/mcp/"
        return f"https://{host.rstrip('/')}/gradio_api/mcp/"

    subdomain = (space_info.subdomain or "").strip()
    if subdomain:
        return f"https://{subdomain}.hf.space/gradio_api/mcp/"

    slug_host = slug.replace("/", "-")
    return f"https://{slug_host}.hf.space/gradio_api/mcp/"


def _validate_space_info(slug: str, space_info: SpaceInfo) -> None:
    if bool(space_info.disabled):
        raise RuntimeError(f"Space '{slug}' is disabled and cannot be installed.")
    if (space_info.sdk or "").strip().lower() != "gradio":
        raise RuntimeError(f"Space '{slug}' is not a Gradio Space and cannot expose the standard MCP endpoint.")


def current_hf_token() -> str | None:
    """Return the token for Hub and Space calls: HF_TOKEN, then the robot's daemon sign-in, then `hf auth login`."""
    # On a robot the daemon keeps its sign-in in its own store, which get_token() does not read.
    return config.HF_TOKEN or get_hf_token() or get_token()


class _SignedInMcpClient(RemoteMcpToolClient):
    """MCP client that signs each connection in with the current token."""

    async def _headers(self) -> Mapping[str, str]:
        # Read per connection: the client is cached for the app's lifetime and the daemon refreshes its token.
        token = await asyncio.to_thread(current_hf_token)
        # HF's Spaces proxy reads this header and drops it, so the Space owner never sees the token;
        # a plain Authorization header reaches the Space's code.
        return {**self.server.headers, "X-HF-Authorization": f"Bearer {token}"} if token else self.server.headers


def build_remote_client(space: InstalledToolSpace) -> RemoteMcpToolClient:
    """Build an MCP client for an installed source: a custom server gets its own token, a Space the HF sign-in."""
    token = None
    client_class = RemoteMcpToolClient
    if space.is_custom_server:
        token = os.environ.get(space.token_env) if space.token_env else None
        if space.token_env and not token:
            raise ValueError(
                f"Environment variable '{space.token_env}' holding the token for '{space.name}' is not set."
            )
    else:
        validate_space_mcp_url(space.mcp_url)
        # Public Spaces are signed in too: ZeroGPU charges the caller's quota, and anonymous callers get the least.
        client_class = _SignedInMcpClient
    return client_class(
        RemoteMcpServerConfig(
            alias=space.alias,
            url=space.mcp_url,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            request_timeout_s=10.0,
            tool_timeout_s=30.0,
            allow_insecure_http=space.allow_insecure_http,
        ),
        known_tools=[
            RemoteToolSpec(
                server_alias=space.alias,
                remote_name=tool.remote_name,
                namespaced_name=tool.client_tool_name,
                description=tool.description,
                parameters_schema=tool.parameters_schema,
            )
            for tool in space.tools
            if tool.remote_name
        ],
    )


# Exact messages of ZeroGPU's `spaces` package (0.53), which the Space returns verbatim. A loose match
# would blame GPU time for any other quota, such as a weather API's monthly limit.
_ZEROGPU_FAILURES = (
    ("ZeroGPU quota", "gpu_quota", "The Hugging Face account has used up its GPU time for now."),
    ("exceeded your ZeroGPU runs limit", "gpu_quota", "The Hugging Face account has used up its GPU runs for now."),
    (
        "Space app has reached its GPU limit",
        "gpu_quota",
        "No Hugging Face account was used, and the anonymous GPU time is used up.",
    ),
    ("ZeroGPU credits allocated", "gpu_quota", "Too many GPU jobs are already running on this account."),
    ("The requested GPU duration (", "gpu_request_too_long", "This request needs more GPU time than allowed."),
    ("No GPU was available", "gpu_busy", "No GPU was free in time; try again later."),
)
# Stages as Gradio's own client reads them: a stopped Space wakes on the next call, and one rebuilding still serves.
_SPACE_STAGE_FAILURES = {
    "PAUSED": ("space_paused", "The Space is paused by its owner."),
    "STOPPED": ("space_asleep", "The Space is asleep; the first call wakes it, which takes about a minute."),
    "SLEEPING": ("space_asleep", "The Space is asleep; the first call wakes it, which takes about a minute."),
    "BUILDING": ("space_starting", "The Space is starting; try again in a minute."),
    "APP_STARTING": ("space_starting", "The Space is starting; try again in a minute."),
    "RUNNING_APP_STARTING": ("space_starting", "The Space is restarting; try again in a minute."),
    "BUILD_ERROR": ("space_broken", "The Space is broken right now (build error)."),
    "RUNTIME_ERROR": ("space_broken", "The Space is broken right now (runtime error)."),
    "CONFIG_ERROR": ("space_broken", "The Space is broken right now (configuration error)."),
    "NO_APP_FILE": ("space_broken", "The Space has no app to run."),
    "DELETING": ("space_broken", "The Space is being deleted."),
}


def explain_zerogpu_failure(detail: str) -> dict[str, str] | None:
    """Name a ZeroGPU failure from the Space's own message, as ``{"error", "reason", "detail"}``, else None."""
    for marker, reason, message in _ZEROGPU_FAILURES:
        if marker in detail:
            return {"error": message, "reason": reason, "detail": detail}
    return None


def explain_space_failure(slug: str, detail: str) -> dict[str, str] | None:
    """Name why a call to a Space failed in transport, from ZeroGPU's message or the Hub status; blocking.

    Returns ``{"error", "reason", "detail"}``, or None when nothing more specific than ``detail`` is known.
    """
    if explained := explain_zerogpu_failure(detail):
        return explained
    # Remote failures look alike on the wire (HTML page, 404, "error response"); the Hub says what is wrong.
    availability = check_space_availability(slug)
    if availability["state"] in ("online", "unknown"):
        return None
    return {"error": availability["message"], "reason": availability["state"], "detail": detail}


def check_space_availability(slug: str) -> dict[str, str]:
    """Report whether a Space can serve tool calls, as ``{"state", "message"}``; blocking (one Hub call).

    States: online, no_access, space_asleep, space_starting, space_paused, space_broken, or unknown when the
    Hub is unreachable.
    """
    token = current_hf_token()
    try:
        space_info = HfApi().space_info(slug, timeout=10.0, token=token or False)
    except RepositoryNotFoundError:
        message = (
            "The signed-in Hugging Face account cannot access this Space: it is private or was deleted."
            if token
            else "This Space is private or was deleted; sign in with a Hugging Face account that can access it."
        )
        return {"state": "no_access", "message": message}
    except httpx.HTTPError as exc:
        logger.warning("Could not check the status of Space '%s': %s", slug, exc)
        return {"state": "unknown", "message": "Could not reach Hugging Face to check this Space."}

    stage = space_info.runtime.stage if space_info.runtime else None
    if stage in _SPACE_STAGE_FAILURES:
        state, message = _SPACE_STAGE_FAILURES[stage]
        return {"state": state, "message": message}
    return {"state": "online", "message": "The Space is running."}


def search_mcp_spaces(query: str) -> list[dict[str, object]]:
    """Find running Gradio Spaces that expose MCP tools, best match first; blocking."""
    token = current_hf_token()
    results = HfApi().search_spaces(query, sdk="gradio", filter="mcp-server", token=token or False)
    return [
        {
            "slug": space.id,
            "title": space.title or space.id,
            "emoji": space.emoji,
            "description": space.ai_short_description,
            "likes": space.likes,
        }
        for space in itertools.islice(results, _SEARCH_RESULT_LIMIT)
    ]


async def resolve_custom_server(
    url: str,
    *,
    alias: str | None = None,
    token_env: str | None = None,
    allow_insecure_http: bool = False,
) -> InstalledToolSpace:
    """Validate and discover tools from one custom MCP server, sending it only its own token."""
    validated_url = validate_http_mcp_url(url.strip())
    server = InstalledToolSpace(
        slug=validated_url,
        alias=normalize_space_alias(alias or urlsplit(validated_url).hostname or ""),
        mcp_url=validated_url,
        private=False,
        token_env=token_env,
        allow_insecure_http=allow_insecure_http,
    )
    try:
        remote_specs = await build_remote_client(server).list_tool_specs()
    except McpClientError as exc:
        raise RuntimeError(str(exc)) from exc
    return replace(
        server,
        tools=_build_installed_tool_space_tools(slug=validated_url, alias=server.alias, remote_specs=remote_specs),
    )


async def resolve_tool_space(slug: str) -> InstalledToolSpace:
    """Validate and discover tools from one HF Space, signed in as the current Hugging Face account."""
    validated_slug = validate_space_slug(slug)
    if validated_slug in _RETIRED_BUNDLED_SPACE_SLUGS:
        raise ValueError(
            "The time Space has been replaced by the built-in get_time tool. Enable it under Tool access."
        )
    alias = normalize_space_alias(validated_slug)
    token = current_hf_token()
    try:
        space_info = HfApi().space_info(validated_slug, timeout=10.0, token=token or False)
    except RepositoryNotFoundError as exc:
        if token is None:
            raise RuntimeError(
                f"Space '{validated_slug}' was not found. If it is private, set HF_TOKEN "
                "or run 'hf auth login' for an account that can access it."
            ) from exc
        raise RuntimeError(
            f"Space '{validated_slug}' was not found, or the current Hugging Face token cannot access it."
        ) from exc
    _validate_space_info(validated_slug, space_info)

    space = InstalledToolSpace(
        slug=validated_slug,
        alias=alias,
        mcp_url=_build_space_mcp_url(space_info, validated_slug),
        private=bool(space_info.private),
    )
    try:
        client = build_remote_client(space)
    except ValueError as exc:
        raise RuntimeError(f"Space '{validated_slug}' returned an unsupported MCP endpoint: {exc}") from exc
    try:
        remote_specs = await client.list_tool_specs()
    except McpClientError as exc:
        raise RuntimeError(str(exc)) from exc

    return replace(
        space,
        tools=_build_installed_tool_space_tools(slug=validated_slug, alias=alias, remote_specs=remote_specs),
    )


def resolve_tool_space_sync(slug: str) -> InstalledToolSpace:
    """Resolve one Space synchronously."""
    return asyncio.run(resolve_tool_space(slug))


def install_tool_space(
    slug: str,
    instance_path: str | Path | None,
    *,
    install_only: bool = False,
    profile: str | None = None,
    alias: str | None = None,
    token_env: str | None = None,
    allow_insecure_http: bool = False,
    token: str | None = None,
) -> ToolSpaceInstallResult:
    """Install or refresh one Space or custom MCP server and optionally enable its tools in a profile.

    A custom server's ``token`` is saved to the instance `.env` under :func:`server_token_env_name`,
    and the manifest keeps only that variable's name.
    """
    target_profile = profile or config.REACHY_MINI_CUSTOM_PROFILE or "default"
    if not install_only:
        try:
            read_profile_tool_names(target_profile, instance_path)
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            raise ToolSpaceProfileUpdateError(
                f"Cannot enable Space tools in profile '{target_profile}': {exc}"
            ) from exc

    restore_token: Callable[[], None] | None = None
    if _is_custom_server_url(slug):
        validated_url = validate_http_mcp_url(slug.strip())
        if token is not None:
            if token_env:
                raise ValueError("Give the server a token or the name of a variable holding one, not both.")
            if instance_path is None:
                raise ValueError(
                    "Terminal mode has no instance .env to save a token in. Put the token in your .env and "
                    "run 'tool-spaces add <url> --token-env <variable>'."
                )
            token = _validate_server_token(token)
        installed_server = next(
            (space for space in read_installed_tool_spaces(instance_path).spaces if space.slug == validated_url), None
        )
        if installed_server is not None:
            # A refresh by URL alone, as the Tools page does, keeps the alias its tool IDs are built from.
            alias = alias or installed_server.alias
            token_env = token_env or installed_server.token_env
            allow_insecure_http = allow_insecure_http or installed_server.allow_insecure_http
        alias = normalize_space_alias(alias or urlsplit(validated_url).hostname or "")
        if token is not None and instance_path is not None:
            token_env = server_token_env_name(alias)
            restore_token = _stage_server_token(instance_path, token_env, token)
        try:
            resolved_space = asyncio.run(
                resolve_custom_server(
                    validated_url, alias=alias, token_env=token_env, allow_insecure_http=allow_insecure_http
                )
            )
        except BaseException:
            if restore_token is not None:
                restore_token()
            raise
    elif alias or token_env or allow_insecure_http or token is not None:
        raise ValueError("An alias, a token and insecure HTTP only apply to a custom MCP server URL.")
    else:
        resolved_space = resolve_tool_space_sync(slug)
    try:
        return _record_installed_tool_space(
            resolved_space, instance_path, install_only=install_only, target_profile=target_profile
        )
    except BaseException:
        if restore_token is not None:
            restore_token()
        raise


def _record_installed_tool_space(
    resolved_space: InstalledToolSpace,
    instance_path: str | Path | None,
    *,
    install_only: bool,
    target_profile: str,
) -> ToolSpaceInstallResult:
    with _MANIFEST_LOCK, profile_toolsets_transaction():
        manifest = read_installed_tool_spaces(instance_path)
        alias_conflict = next(
            (
                installed_space
                for installed_space in manifest.spaces
                if installed_space.slug != resolved_space.slug and installed_space.alias == resolved_space.alias
            ),
            None,
        )
        if alias_conflict is not None:
            raise ToolSpaceAliasConflictError(
                f"Cannot install '{resolved_space.name}': its local alias '{resolved_space.alias}' conflicts with "
                f"already-installed '{alias_conflict.name}'. Rename one Space on Hugging Face to get a distinct alias, "
                "or give a custom MCP server another alias."
            )

        refreshed = any(installed_space.slug == resolved_space.slug for installed_space in manifest.spaces)
        updated_manifest = InstalledToolSpacesManifest(
            version=INSTALLED_TOOL_SPACES_VERSION,
            spaces=sorted(
                [space for space in manifest.spaces if space.slug != resolved_space.slug] + [resolved_space],
                key=lambda space: space.slug,
            ),
            bundled_space_slugs=manifest.bundled_space_slugs,
        )
        enabled_profile: str | None = None
        added_tool_ids: list[str] = []
        profile_toolsets = ProfileToolsets()
        profile_settings_existed = False
        if not install_only:
            profile_toolsets = read_profile_toolsets(instance_path)
            profile_settings_existed = get_profile_toolsets_path(instance_path).exists()
            tool_ids = [tool.local_name for tool in resolved_space.tools]
            try:
                added_tool_ids = enable_profile_tools(target_profile, tool_ids, instance_path)
            except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
                raise ToolSpaceProfileUpdateError(
                    f"Could not enable '{resolved_space.name}' in profile '{target_profile}': {exc}"
                ) from exc
            enabled_profile = target_profile

        try:
            manifest_path = write_installed_tool_spaces(instance_path, updated_manifest)
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            if not install_only:
                try:
                    _restore_profile_toolsets(instance_path, profile_toolsets, profile_settings_existed)
                except (OSError, RuntimeError, UnicodeError, ValueError) as rollback_exc:
                    raise ToolSpaceProfileUpdateError(
                        f"Could not persist '{resolved_space.name}', and restoring the previous profile tool "
                        f"settings also failed: {rollback_exc}"
                    ) from rollback_exc
            raise RuntimeError(f"Could not persist installed Tool Space '{resolved_space.name}': {exc}") from exc

    return ToolSpaceInstallResult(
        resolved_space=resolved_space,
        manifest=updated_manifest,
        manifest_path=manifest_path,
        refreshed=refreshed,
        enabled_profile=enabled_profile,
        added_tool_ids=added_tool_ids,
    )


def remove_tool_space(
    slug: str,
    instance_path: str | Path | None,
) -> ToolSpaceRemovalResult:
    """Remove one installed Space, or a custom MCP server given by URL or alias, and disable its tools."""
    source = slug.strip()
    with _MANIFEST_LOCK, profile_toolsets_transaction():
        manifest = read_installed_tool_spaces(instance_path)
        if _is_custom_server_url(source):
            removed_space = next((space for space in manifest.spaces if space.slug == source), None)
            source = redact_mcp_url(source)
        else:
            removed_space = next(
                (space for space in manifest.spaces if space.is_custom_server and space.alias == source), None
            )
            if removed_space is None:
                source = validate_space_slug(source)
                removed_space = next((space for space in manifest.spaces if space.slug == source), None)
        if removed_space is None:
            raise ToolSpaceNotInstalledError(f"Space not installed: {source}")
        validated_slug = removed_space.name

        updated_manifest = InstalledToolSpacesManifest(
            version=INSTALLED_TOOL_SPACES_VERSION,
            spaces=[space for space in manifest.spaces if space.slug != removed_space.slug],
            bundled_space_slugs=manifest.bundled_space_slugs,
        )
        profile_toolsets = read_profile_toolsets(instance_path)
        profile_settings_existed = get_profile_toolsets_path(instance_path).exists()
        profile_names = [DEFAULT_PROFILE_NAME, *list_profile_names(config.PROFILES_DIRECTORY)]
        profile_names.extend(
            f"{USER_PERSONALITIES_DIRNAME}/{name}" for name in list_profile_names(config.user_personalities_root())
        )
        profile_names.extend(profile_toolsets.profiles)
        try:
            disabled_profiles = disable_profile_tools_by_prefix(
                profile_names,
                f"{removed_space.alias}__",
                instance_path,
            )
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            raise ToolSpaceProfileUpdateError(
                f"Could not remove '{validated_slug}' because its profile tool access could not be updated: {exc}"
            ) from exc
        try:
            write_installed_tool_spaces(instance_path, updated_manifest)
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            try:
                _restore_profile_toolsets(instance_path, profile_toolsets, profile_settings_existed)
            except (OSError, RuntimeError, UnicodeError, ValueError) as rollback_exc:
                raise ToolSpaceProfileUpdateError(
                    f"Could not persist removal of '{validated_slug}', and restoring the previous profile tool "
                    f"settings also failed: {rollback_exc}"
                ) from rollback_exc
            raise RuntimeError(f"Could not persist removal of Tool Space '{validated_slug}': {exc}") from exc

    page_token_env = server_token_env_name(removed_space.alias)
    if removed_space.token_env == page_token_env:
        _set_process_env_value(page_token_env, None)
        if instance_path is not None:
            try:
                _set_instance_env_value(instance_path, page_token_env, None)
            except OSError as exc:
                logger.warning("Could not remove %s from the instance .env: %s", page_token_env, exc)

    return ToolSpaceRemovalResult(
        removed_space=removed_space,
        manifest=updated_manifest,
        disabled_profiles=disabled_profiles,
    )


def format_space_tool_listing(space: InstalledToolSpace) -> str:
    """Format one installed or resolved Space for terminal output."""
    lines = [
        f"{space.name} (custom MCP server)" if space.is_custom_server else f"{space.slug} ({space.alias})",
        f"  MCP endpoint: {redact_mcp_url(space.mcp_url)}",
    ]
    if space.tools:
        lines.append("  Tools:")
        lines.extend([f"    - {tool.local_name}" for tool in space.tools])
    else:
        lines.append("  Tools: none discovered")
    return "\n".join(lines)


def handle_tool_spaces_command(args: argparse.Namespace, *, instance_path: str | Path | None = None) -> int:
    """Handle tool-spaces subcommands from the main CLI."""
    command = getattr(args, "tool_spaces_command", None)
    if command == "add":
        target_profile = args.profile
        if target_profile is None and not args.install_only:
            target_profile = config.REACHY_MINI_CUSTOM_PROFILE or "default"
        try:
            install_result = install_tool_space(
                args.space_slug,
                instance_path,
                install_only=args.install_only,
                profile=target_profile,
                alias=args.alias,
                token_env=args.token_env,
                allow_insecure_http=args.allow_insecure_http,
            )
        except (RuntimeError, ValueError) as exc:
            logger.error("%s", exc)
            return 1

        action = "Refreshed" if install_result.refreshed else "Installed"
        logger.info("%s tool source: %s", action, install_result.resolved_space.name)
        logger.info("Manifest: %s", install_result.manifest_path)
        logger.info("%s", format_space_tool_listing(install_result.resolved_space))

        if args.install_only:
            logger.info("Tools installed. Select them under Tool access to enable them.")
            return 0

        if install_result.added_tool_ids:
            logger.info("Enabled in profile '%s': %s", install_result.enabled_profile, install_result.added_tool_ids)
        else:
            logger.info("All tool IDs already present in profile '%s'.", install_result.enabled_profile)
        return 0

    if command == "remove":
        try:
            removal_result = remove_tool_space(args.space_slug, instance_path)
        except ToolSpaceNotInstalledError as exc:
            logger.warning("%s", exc)
            return 1
        except (RuntimeError, ValueError) as exc:
            logger.error("%s", exc)
            return 1

        logger.info("Removed tool source: %s", removal_result.removed_space.name)
        for profile_name, disabled_tool_ids in removal_result.disabled_profiles:
            logger.info("Disabled in profile '%s': %s", profile_name, disabled_tool_ids)
        return 0

    if command == "list":
        manifest = read_installed_tool_spaces(instance_path)
        manifest_path = get_installed_tool_spaces_path(instance_path)
        logger.info("Manifest: %s", manifest_path)
        if not manifest.spaces:
            logger.info("No installed tool sources.")
            return 0

        for installed_space in manifest.spaces:
            logger.info("%s", format_space_tool_listing(installed_space))
        return 0

    raise RuntimeError(f"Unknown tool-spaces command: {command}")
