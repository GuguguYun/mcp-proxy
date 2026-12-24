"""Tests for forwarding a client's cancellation to the proxied server."""

# ruff: noqa: SLF001
from contextlib import suppress

import anyio
from mcp import types
from mcp.client.session import ClientSession
from mcp.server import Server
from mcp.shared.exceptions import McpError
from mcp.shared.memory import (
    create_client_server_memory_streams,
    create_connected_server_and_client_session,
)
from mcp.shared.message import SessionMessage

# main has no ProxyClientSession: run the same test with the SDK session main uses.
from mcp.client.session import ClientSession as ProxyClientSession
from mcp_proxy.proxy_server import create_proxy_server


async def test_cancelled_tool_call_is_cancelled_on_the_proxied_server() -> None:
    """A client's notifications/cancelled reaches the server behind the proxy.

    Two calls are in flight and only the cancelled one is cancelled upstream, where the
    proxy's request ids run one ahead of the client's.
    """
    upstream: Server[object] = Server("upstream")
    started = {"a": anyio.Event(), "b": anyio.Event()}
    a_cancelled = anyio.Event()
    release_b = anyio.Event()
    cancelled: list[str] = []

    @upstream.list_tools()  # type: ignore[no-untyped-call,misc]
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name="wait", inputSchema={"type": "object"})]

    @upstream.call_tool()  # type: ignore[misc]
    async def call_tool(_name: str, arguments: dict[str, object]) -> list[types.Content]:
        key = str(arguments["key"])
        started[key].set()
        try:
            if key == "a":
                await anyio.sleep_forever()
            await release_b.wait()
        except anyio.get_cancelled_exc_class():
            cancelled.append(key)
            a_cancelled.set()
            raise
        return [types.TextContent(type="text", text=key)]

    results: dict[str, str] = {}

    async def call(session: ClientSession, key: str) -> None:
        with suppress(McpError):
            result = await session.call_tool("wait", {"key": key})
            results[key] = result.content[0].text  # type: ignore[union-attr]

    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        anyio.create_task_group() as upstream_task,
    ):
        upstream_task.start_soon(
            lambda: upstream.run(*server_streams, upstream.create_initialization_options()),
        )
        async with ProxyClientSession(*client_streams) as remote:
            proxy = await create_proxy_server(remote)
            await remote.send_ping()  # the proxy's ids towards upstream now run one ahead
            async with (
                create_connected_server_and_client_session(proxy) as session,
                anyio.create_task_group() as calls,
            ):
                with anyio.fail_after(5):
                    request_a = session._request_id
                    calls.start_soon(call, session, "a")
                    await started["a"].wait()
                    calls.start_soon(call, session, "b")
                    await started["b"].wait()
                    await session.send_notification(
                        types.ClientNotification(
                            types.CancelledNotification(
                                params=types.CancelledNotificationParams(requestId=request_a),
                            ),
                        ),
                    )
                    await a_cancelled.wait()
                    release_b.set()
        upstream_task.cancel_scope.cancel()

    assert cancelled == ["a"]
    assert results == {"b": "b"}
