"""Tests for SlimServer's player registration."""

import asyncio
import sys
import time
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from aioslimproto.models import EventType
from aioslimproto.server import SlimServer

_PLAYER_ID = "aa:bb:cc:dd:ee:ff"


@pytest.mark.asyncio
async def test_unregistered_socket_disconnect_keeps_registered_player() -> None:
    """A second socket of the same player that drops must not unregister it."""
    server = SlimServer(cli_port=None, cli_port_json=None, ip_address="127.0.0.1")
    events = []
    server.subscribe(events.append)
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001
    client_callback = slim_client_cls.call_args.args[2]
    registered = Mock(player_id=_PLAYER_ID, connected=True)
    client_callback(registered, EventType.PLAYER_CONNECTED)
    await asyncio.sleep(0)
    events.clear()

    client_callback(Mock(player_id=_PLAYER_ID), EventType.PLAYER_DISCONNECTED)
    await asyncio.sleep(0)

    assert server.get_player(_PLAYER_ID) is registered
    assert events == []


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.version_info[:2] == (3, 12),
    reason="3.12 has no Server.close_clients(), stop() waits for the read timeout",
)
async def test_stop_closes_unregistered_connection() -> None:
    """Stop must not hang on a connection that never registered as a player."""
    server = SlimServer(cli_port=None, cli_port_json=None, ip_address="127.0.0.1")
    server._server = await asyncio.start_server(  # noqa: SLF001
        server._create_client,  # noqa: SLF001
        "127.0.0.1",
        0,
    )
    port = server._server.sockets[0].getsockname()[1]  # noqa: SLF001
    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    await asyncio.sleep(0.1)
    try:
        async with asyncio.timeout(5):
            await server.stop()
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_clients_get_the_server_clock() -> None:
    """Every client of a server runs on the clock the server was given."""

    def clock() -> float:
        return 5_000_000.0

    server = SlimServer(
        cli_port=None, cli_port_json=None, ip_address="127.0.0.1", clock=clock
    )
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001

    assert slim_client_cls.call_args.kwargs["clock"] is clock


@pytest.mark.asyncio
async def test_clients_get_the_initial_volume_callback() -> None:
    """Every client of a server asks the server's callback for its initial volume."""
    initial_volume = AsyncMock(return_value=None)
    server = SlimServer(
        cli_port=None,
        cli_port_json=None,
        ip_address="127.0.0.1",
        initial_volume=initial_volume,
    )
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001

    assert slim_client_cls.call_args.kwargs["initial_volume"] is initial_volume


@pytest.mark.asyncio
async def test_clients_get_the_initial_power_callback() -> None:
    """Every client of a server asks the server's callback for its initial power."""
    initial_power = AsyncMock(return_value=None)
    server = SlimServer(
        cli_port=None,
        cli_port_json=None,
        ip_address="127.0.0.1",
        initial_power=initial_power,
    )
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001

    assert slim_client_cls.call_args.kwargs["initial_power"] is initial_power


@pytest.mark.asyncio
async def test_a_reconnecting_player_keeps_the_alarm_it_was_given() -> None:
    """The alarm is the player's, not the socket's: a new connection keeps it."""
    server = SlimServer(cli_port=None, cli_port_json=None, ip_address="127.0.0.1")
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001
    client_callback = slim_client_cls.call_args.args[2]
    alarm = _alarm(int(time.time()) + 3600)
    first = Mock(player_id=_PLAYER_ID, connected=True, alarm=alarm)
    client_callback(first, EventType.PLAYER_CONNECTED)
    client_callback(first, EventType.PLAYER_DISCONNECTED)
    await asyncio.sleep(0)

    second = Mock(player_id=_PLAYER_ID, connected=True, alarm=None)
    client_callback(second, EventType.PLAYER_CONNECTED)
    await asyncio.sleep(0)

    second.restore_alarm.assert_called_once_with(alarm)


@pytest.mark.asyncio
async def test_a_reconnecting_player_gets_no_alarm_it_cleared() -> None:
    """An alarm the host cleared stays cleared: the next connection gets nothing."""
    server = SlimServer(cli_port=None, cli_port_json=None, ip_address="127.0.0.1")
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001
    client_callback = slim_client_cls.call_args.args[2]
    first = Mock(player_id=_PLAYER_ID, connected=True, alarm=None)
    client_callback(first, EventType.PLAYER_CONNECTED)
    client_callback(first, EventType.PLAYER_DISCONNECTED)
    await asyncio.sleep(0)

    second = Mock(player_id=_PLAYER_ID, connected=True)
    client_callback(second, EventType.PLAYER_CONNECTED)
    await asyncio.sleep(0)

    second.restore_alarm.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True], ids=["cleared", "changed"])
async def test_a_replaced_connection_hands_over_its_current_alarm(
    *, changed: bool
) -> None:
    """Reconnect after an explicit disconnect uses the latest alarm setting."""
    server = SlimServer(cli_port=None, cli_port_json=None, ip_address="127.0.0.1")
    with patch("aioslimproto.server.SlimClient") as slim_client_cls:
        await server._create_client(Mock(), Mock())  # noqa: SLF001
    client_callback = slim_client_cls.call_args.args[2]
    # Start with a normal outage to exercise the alarm cache.
    older = _alarm(int(time.time()) + 3600)
    first = Mock(player_id=_PLAYER_ID, connected=True, alarm=older)
    client_callback(first, EventType.PLAYER_CONNECTED)
    client_callback(first, EventType.PLAYER_DISCONNECTED)
    second = Mock(player_id=_PLAYER_ID, connected=True)
    client_callback(second, EventType.PLAYER_CONNECTED)
    current = _alarm(int(time.time()) + 7200) if changed else None
    second.alarm = current
    second.connected = False

    third = Mock(player_id=_PLAYER_ID, connected=True)
    client_callback(third, EventType.PLAYER_CONNECTED)
    await asyncio.sleep(0)

    if changed:
        third.restore_alarm.assert_called_once_with(current)
    else:
        third.restore_alarm.assert_not_called()


def _alarm(next_at: int) -> dict[str, Any]:
    """Return an alarm as SlimClient.alarm reports it."""
    return {"alarm_state": "set", "alarm_next": next_at, "alarm_days": "1111111"}
