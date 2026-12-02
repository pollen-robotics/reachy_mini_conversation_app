from __future__ import annotations
import logging

import pytest


pytest.importorskip("mcp_types")

from mcp_types import Tool, TextContent, CallToolResult, ListToolsResult

from reachy_mini_conversation_app.mcp_client import (
    RemoteToolSpec,
    RemoteMcpToolClient,
    RemoteMcpServerConfig,
    RemoteToolCallResponse,
    redact_mcp_url,
    validate_http_mcp_url,
    build_namespaced_tool_name,
)


def test_validate_http_mcp_url_rejects_non_http_scheme() -> None:
    """Only HTTP(S) MCP endpoints are supported."""
    with pytest.raises(ValueError, match="Unsupported MCP URL scheme"):
        validate_http_mcp_url("stdio://local-server")


def test_validate_http_mcp_url_rejects_non_local_plain_http() -> None:
    """Remote servers must use HTTPS unless they are local development endpoints."""
    with pytest.raises(ValueError, match="must use HTTPS"):
        validate_http_mcp_url("http://example.com/mcp")


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.20:8123/api/mcp",
        "http://homeassistant.local:8123/api/mcp",
        "http://[::1]:8000/mcp",
    ],
)
def test_validate_http_mcp_url_allows_plain_http_on_the_local_network(url: str) -> None:
    """A server on the local network, such as a home automation hub, rarely has a certificate."""
    assert validate_http_mcp_url(url) == url


def test_validate_http_mcp_url_rejects_plain_http_to_a_mapped_public_address() -> None:
    """An IPv4-mapped IPv6 address is judged by the IPv4 address it carries."""
    with pytest.raises(ValueError, match="must use HTTPS"):
        validate_http_mcp_url("http://[::ffff:8.8.8.8]/mcp")


def test_validate_http_mcp_url_rejects_a_user_name_and_password() -> None:
    """Credentials in the URL would be shown and logged with it; a token is kept apart."""
    with pytest.raises(ValueError, match="user name or password") as error:
        validate_http_mcp_url("https://alice:hunter2@mcp.example.com/mcp")
    assert "hunter2" not in str(error.value)


@pytest.mark.parametrize(
    ("url", "redacted"),
    [
        ("https://mcp.example.com/mcp?key=SECRET#frag", "https://mcp.example.com/mcp"),
        ("http://homeassistant.local:8123/api/mcp/assist", "http://homeassistant.local:8123/api/mcp/assist"),
        ("http://[::1]:8000/mcp?token=SECRET", "http://[::1]:8000/mcp"),
    ],
)
def test_redact_mcp_url_drops_the_query_and_fragment(url: str, redacted: str) -> None:
    """Logs and messages name the server without a secret its URL may carry."""
    assert redact_mcp_url(url) == redacted


@pytest.mark.parametrize("debug", [False, True])
def test_setup_logger_keeps_mcp_request_urls_out_of_the_log(monkeypatch: pytest.MonkeyPatch, debug: bool) -> None:
    """httpx2 logs each request URL at INFO, and the journal is readable on the LAN."""
    from reachy_mini_conversation_app.utils import setup_logger

    monkeypatch.setattr(logging, "basicConfig", lambda **_kwargs: None)
    setup_logger(debug)

    assert logging.getLogger("httpx2").level == logging.WARNING


def test_server_config_sends_a_token_over_plain_http_only_when_allowed() -> None:
    """A token in clear text can leave the machine only after an explicit opt-in."""
    token = {"Authorization": "Bearer secret"}

    with pytest.raises(ValueError, match="plain HTTP"):
        RemoteMcpServerConfig(alias="hub", url="http://192.168.1.20:8123/api/mcp", headers=token)

    RemoteMcpServerConfig(alias="hub", url="http://192.168.1.20:8123/api/mcp", headers=token, allow_insecure_http=True)
    RemoteMcpServerConfig(alias="hub", url="http://127.0.0.1:8000/mcp", headers=token)
    RemoteMcpServerConfig(alias="hub", url="https://example.com/mcp", headers=token)


def test_build_namespaced_tool_name_normalizes_tool_segment() -> None:
    """Remote tool names are normalized into app-safe tool IDs."""
    assert build_namespaced_tool_name("gradio_docs", "search-docs") == "gradio_docs__search_docs"


def test_remote_tool_spec_translates_to_function_spec() -> None:
    """Discovered MCP tools should translate into app function specs."""
    tool = Tool(
        name="search-docs",
        description="Search the docs",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )

    spec = RemoteToolSpec.from_mcp_tool("gradio_docs", tool)

    assert spec.remote_name == "search-docs"
    assert spec.namespaced_name == "gradio_docs__search_docs"
    assert spec.to_function_spec() == {
        "type": "function",
        "name": "gradio_docs__search_docs",
        "description": "Search the docs",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }


def test_remote_tool_error_result_maps_to_app_payload() -> None:
    """Remote tool errors should remain visible after response mapping."""
    result = CallToolResult(
        content=[TextContent(type="text", text="Search backend unavailable")],
        structured_content=None,
        is_error=True,
    )

    payload = RemoteToolCallResponse.from_call_tool_result(
        server_alias="gradio_docs",
        remote_tool_name="search-docs",
        result=result,
    ).to_tool_result()

    assert payload["status"] == "error"
    assert payload["error"] == "Search backend unavailable"
    assert payload["namespaced_tool_name"] == "gradio_docs__search_docs"
    assert payload["text"] == "Search backend unavailable"


def test_remote_tool_spec_reads_fields_the_sdk_actually_exposes() -> None:
    """Pins the v1→v2 rename: the wire names are pydantic *aliases*, not attributes.

    Reading `tool.inputSchema` returns nothing on v2, which silently degrades every
    remote tool to an empty parameters schema instead of raising anywhere.
    """
    tool = Tool(
        name="search-docs",
        description="Search the docs",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    assert not hasattr(tool, "inputSchema")

    spec = RemoteToolSpec.from_mcp_tool("gradio_docs", tool)
    assert spec.parameters_schema["properties"] == {"query": {"type": "string"}}
    assert spec.parameters_schema["required"] == ["query"]


def test_remote_tool_call_response_reads_fields_the_sdk_actually_exposes() -> None:
    """Same rename on results: `isError`/`structuredContent` are aliases, so an error would read as success."""
    result = CallToolResult(
        content=[TextContent(type="text", text="done")],
        structured_content={"rows": 2},
        is_error=True,
    )
    assert not hasattr(result, "isError")
    assert not hasattr(result, "structuredContent")

    response = RemoteToolCallResponse.from_call_tool_result(
        server_alias="gradio_docs",
        remote_tool_name="search-docs",
        result=result,
    )
    assert response.status == "error"
    assert response.structured_content == {"rows": 2}


@pytest.mark.asyncio
async def test_list_all_tools_follows_the_pagination_cursor() -> None:
    """Pins the v1→v2 rename on the *paging* field, which fails silently.

    `nextCursor` is a pydantic alias on v2, so a client still reading it gets
    None on a page that genuinely has a successor: discovery stops after page
    one and every tool beyond it simply never exists, with no error raised
    anywhere. Servers with a small tool count hide this, which is why it
    survives casual testing.
    """
    first = ListToolsResult(
        tools=[Tool(name="alpha", description="first page", input_schema={"type": "object"})],
        nextCursor="page-2",
    )
    last = ListToolsResult(
        tools=[Tool(name="omega", description="second page", input_schema={"type": "object"})],
    )
    assert not hasattr(first, "nextCursor")

    pages = [first, last]
    seen_cursors: list[str | None] = []

    class _PagingClient:
        async def list_tools(self, *, cursor: str | None = None) -> ListToolsResult:
            seen_cursors.append(cursor)
            return pages[len(seen_cursors) - 1]

    client = RemoteMcpToolClient(RemoteMcpServerConfig(alias="gradio_docs", url="https://example.invalid/mcp"))
    tools = await client._list_all_tools(_PagingClient())

    assert [tool.name for tool in tools] == ["alpha", "omega"]
    assert seen_cursors == [None, "page-2"]
