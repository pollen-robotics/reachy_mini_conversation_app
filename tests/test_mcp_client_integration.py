from __future__ import annotations
import asyncio
from collections.abc import AsyncIterator

import pytest
import uvicorn
import pytest_asyncio
from starlette.responses import PlainTextResponse


pytest.importorskip("mcp.server")

from mcp.server import MCPServer

from reachy_mini_conversation_app.mcp_client import (
    RemoteToolSpec,
    McpTransportError,
    McpToolTimeoutError,
    RemoteMcpToolClient,
    RemoteMcpServerConfig,
    McpToolInvocationError,
)


class _BearerAuthMiddleware:
    def __init__(self, app: object, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: dict, receive: object, send: object) -> None:
        if scope["type"] == "http" and scope["path"].startswith("/mcp"):
            headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope.get("headers", [])}
            if headers.get("authorization") != f"Bearer {self.token}":
                response = PlainTextResponse("Unauthorized", status_code=401)
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


def _build_local_mcp_app(required_token: str) -> object:
    mcp_server = MCPServer("Reachy Test MCP")

    @mcp_server.tool()
    def echo_text(message: str) -> dict[str, str]:
        """Echo text as structured JSON."""
        return {"echo": message}

    @mcp_server.tool()
    async def slow_echo(message: str, delay_s: float = 0.2) -> dict[str, str]:
        """Delay, then echo text as structured JSON."""
        await asyncio.sleep(delay_s)
        return {"echo": message}

    app = mcp_server.streamable_http_app(json_response=True, stateless_http=True)
    return _BearerAuthMiddleware(app, required_token)


async def _wait_for_server(host: str, port: int) -> None:
    deadline = asyncio.get_running_loop().time() + 5
    while asyncio.get_running_loop().time() < deadline:
        try:
            reader, writer = await asyncio.open_connection(host, port)
        except OSError:
            await asyncio.sleep(0.05)
            continue

        writer.close()
        await writer.wait_closed()
        return

    raise RuntimeError(f"Timed out waiting for local MCP server on {host}:{port}")


@pytest_asyncio.fixture
async def local_mcp_server(unused_tcp_port: int) -> AsyncIterator[tuple[str, str]]:
    """Run a local HTTP MCP server that requires a bearer token."""
    token = "local-test-token"
    app = _build_local_mcp_app(token)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=unused_tcp_port,
            log_level="error",
            access_log=False,
            ws="none",
        )
    )

    task = asyncio.create_task(server.serve())
    await _wait_for_server("127.0.0.1", unused_tcp_port)

    try:
        yield (f"http://127.0.0.1:{unused_tcp_port}/mcp", token)
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_remote_mcp_tool_client_calls_known_tool_without_discovery(
    local_mcp_server: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached tool spec should let the first call skip remote discovery."""
    server_url, token = local_mcp_server
    client = RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias="gradio_docs",
            url=server_url,
            headers={"Authorization": f"Bearer {token}"},
            request_timeout_s=2.0,
            tool_timeout_s=1.0,
        ),
        known_tools=[
            RemoteToolSpec(
                server_alias="gradio_docs",
                remote_name="echo_text",
                namespaced_name="gradio_docs__echo_text",
                description="Echo text",
                parameters_schema={
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                },
            )
        ],
    )

    async def _fail_list_tool_specs() -> list[RemoteToolSpec]:
        raise AssertionError("discovery should not run")

    monkeypatch.setattr(client, "list_tool_specs", _fail_list_tool_specs)

    result = await client.call_tool("gradio_docs__echo_text", {"message": "hello"})

    assert result["status"] == "ok"
    assert result["structured_content"] == {"echo": "hello"}


@pytest.mark.asyncio
async def test_remote_mcp_tool_client_discovers_calls_and_handles_timeout(
    local_mcp_server: tuple[str, str],
) -> None:
    """The client should discover tools, map schemas, invoke tools, and handle timeouts/auth."""
    server_url, token = local_mcp_server
    client = RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias="gradio_docs",
            url=server_url,
            headers={"Authorization": f"Bearer {token}"},
            request_timeout_s=2.0,
            tool_timeout_s=1.0,
        )
    )

    function_specs = await client.list_function_specs()
    function_names = sorted(spec["name"] for spec in function_specs)
    assert function_names == ["gradio_docs__echo_text", "gradio_docs__slow_echo"]

    echo_spec = next(spec for spec in function_specs if spec["name"] == "gradio_docs__echo_text")
    assert echo_spec["parameters"]["properties"]["message"]["type"] == "string"

    result = await client.call_tool("gradio_docs__echo_text", {"message": "hello"})
    assert result["status"] == "ok"
    assert result["structured_content"] == {"echo": "hello"}
    assert result["namespaced_tool_name"] == "gradio_docs__echo_text"

    timeout_client = RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias="gradio_docs",
            url=server_url,
            headers={"Authorization": f"Bearer {token}"},
            request_timeout_s=2.0,
            tool_timeout_s=0.05,
        )
    )
    with pytest.raises(McpToolTimeoutError, match="Timed out calling MCP tool"):
        await timeout_client.call_tool(
            "gradio_docs__slow_echo",
            {"message": "hello", "delay_s": 0.2},
        )

    unauthorized_client = RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias="gradio_docs",
            url=server_url,
            request_timeout_s=2.0,
            tool_timeout_s=1.0,
        )
    )
    with pytest.raises(McpTransportError, match="Failed to discover MCP tools") as discovery_error:
        await unauthorized_client.list_tool_specs()
    assert "TaskGroup" not in str(discovery_error.value)
    assert "HTTP 401 Unauthorized. Check the server's token." in str(discovery_error.value)
    assert "Server returned an error response" not in str(discovery_error.value)


@pytest.mark.asyncio
async def test_remote_mcp_tool_client_call_error_names_its_cause(local_mcp_server: tuple[str, str]) -> None:
    """A rejected call reports the server's error, not the SDK's task group wrapper."""
    server_url, _token = local_mcp_server
    client = RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias="gradio_docs",
            url=server_url,
            headers={"Authorization": "Bearer wrong-token"},
            request_timeout_s=2.0,
            tool_timeout_s=1.0,
        ),
        known_tools=[
            RemoteToolSpec(
                server_alias="gradio_docs",
                remote_name="echo_text",
                namespaced_name="gradio_docs__echo_text",
                description="Echo text",
                parameters_schema={"type": "object", "properties": {"message": {"type": "string"}}},
            )
        ],
    )

    with pytest.raises(McpToolInvocationError, match="from 'gradio_docs'") as call_error:
        await client.call_tool("gradio_docs__echo_text", {"message": "hello"})
    assert "TaskGroup" not in str(call_error.value)
    assert "HTTP 401 Unauthorized" in str(call_error.value)
