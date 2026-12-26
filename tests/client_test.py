"""Tests for SlimClient's stream start and next-media promotion."""

import asyncio
from collections.abc import Awaitable, Callable
import logging
import struct
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, call

import pytest

from aioslimproto.cli import SlimProtoCLI
from aioslimproto.client import SlimClient
from aioslimproto.models import (
    ButtonCode,
    EventType,
    MediaDetails,
    PlayerState,
    PlayerStatus,
    RemoteCode,
)
from aioslimproto.server import SlimServer

# a cont frame as LMS sends it: metaint (no ICY metadata), loop and guid count
_CONT_PAYLOAD = struct.pack("!IBH", 0, 0, 0)
_TRACK_URL = "http://127.0.0.1:8080/track.wav"
_NEXT_URL = "http://127.0.0.1:8080/next.wav"
_RESP_OK = b"HTTP/1.0 200 OK\r\nContent-Type: audio/wav\r\n\r\n"


@pytest.fixture
def writer() -> Mock:
    """Create a mocked player connection writer."""
    result = Mock()
    result.drain = AsyncMock()
    result.is_closing.return_value = False
    result.can_write_eof.return_value = False
    result.wait_closed = AsyncMock()
    result.get_extra_info.return_value = None
    return result


@pytest.fixture
async def client(writer: Mock) -> SlimClient:
    """Create a SlimClient whose socket already reports EOF, and a stubbed play_url."""
    reader = asyncio.StreamReader()
    reader.feed_eof()
    slim_client = SlimClient(reader, writer, Mock())
    slim_client.play_url = AsyncMock()
    return slim_client


@pytest.fixture
async def live_client(writer: Mock) -> SlimClient:
    """Create a SlimClient with a real play_url and a stubbed strm sender."""
    reader = asyncio.StreamReader()
    reader.feed_eof()
    slim_client = SlimClient(reader, writer, Mock())
    slim_client._send_strm = AsyncMock()  # noqa: SLF001
    slim_client._powered = True  # noqa: SLF001
    return slim_client


def _enqueue_next_media(client: SlimClient) -> MediaDetails:
    """Simulate a track already enqueued via play_url(enqueue=True)."""
    media = MediaDetails(url="http://example.com/next.mp3")
    client._next_media = media  # noqa: SLF001
    return media


def _frame(operation: bytes, payload: bytes) -> bytes:
    """Build a packet as the player sends it: operation, payload length, payload."""
    return operation + struct.pack("!I", len(payload)) + payload


class TestPromoteNextMediaOnStmu:
    """STMu (decoder underrun) can race ahead of the STMd that normally promotes."""

    @pytest.mark.asyncio
    async def test_promotes_enqueued_media_instead_of_dropping_it(
        self, client: SlimClient
    ) -> None:
        """A pre-enqueued track should be started rather than discarded."""
        media = _enqueue_next_media(client)

        await client._process_stat_stmu(b"")  # noqa: SLF001

        client.play_url.assert_called_once_with(
            url=media.url,
            mime_type=media.mime_type,
            metadata=media.metadata,
            transition=media.transition,
            transition_duration=media.transition_duration,
            enqueue=False,
            autostart=True,
            send_flush=False,
            stream_threshold=media.stream_threshold,
            output_threshold=media.output_threshold,
        )
        assert client.next_media is None

    @pytest.mark.asyncio
    async def test_stops_normally_without_enqueued_media(
        self, client: SlimClient
    ) -> None:
        """With nothing enqueued, STMu should still stop playback as before."""
        await client._process_stat_stmu(b"")  # noqa: SLF001

        client.play_url.assert_not_called()
        assert client.state == PlayerState.STOPPED


class TestDecoderReadyPromotesAtEnqueueTime:
    """With large buffers STMd can pass before the enqueue; don't wait for STMu."""

    @pytest.mark.asyncio
    async def test_enqueue_after_stmd_starts_immediately(
        self, live_client: SlimClient
    ) -> None:
        """A track enqueued after STMd should start right away (gapless handoff)."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._process_stat_stmd(b"")  # noqa: SLF001

        await live_client.play_url(
            url="http://127.0.0.1:8080/next.mp3",
            enqueue=True,
            send_flush=False,
        )

        assert live_client._send_strm.call_args.kwargs["command"] == b"s"  # noqa: SLF001
        assert live_client.next_media is None
        assert live_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_enqueue_without_decoder_ready_is_stored(
        self, live_client: SlimClient
    ) -> None:
        """Without a preceding STMd, an enqueued track is stored for later promotion."""
        await live_client.play_url(
            url="http://127.0.0.1:8080/next.mp3",
            enqueue=True,
            send_flush=False,
        )

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.next_media is not None

    @pytest.mark.asyncio
    async def test_stop_clears_decoder_readiness(self, live_client: SlimClient) -> None:
        """An enqueue after stop() must be stored, not started from a stale STMd."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._process_stat_stmd(b"")  # noqa: SLF001
        await live_client.stop()
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client.play_url(
            url="http://127.0.0.1:8080/next.mp3",
            enqueue=True,
            send_flush=False,
        )

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.next_media is not None

    @pytest.mark.asyncio
    async def test_late_stmd_after_stop_does_not_rearm(
        self, live_client: SlimClient
    ) -> None:
        """An STMd arriving after stop() must not let an enqueue restart playback."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        await live_client.stop()
        live_client._send_strm.reset_mock()  # noqa: SLF001
        live_client._process_stat_stmd(b"")  # noqa: SLF001

        await live_client.play_url(
            url="http://127.0.0.1:8080/next.mp3",
            enqueue=True,
            send_flush=False,
        )

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.next_media is not None


class TestGaplessHandoffState:
    """The current track plays on from the output buffer until the next one starts."""

    @staticmethod
    async def _hand_off(client: SlimClient) -> None:
        """Enqueue the next track and let STMd and STMc start its stream."""
        await client.play_url(
            url="http://127.0.0.1:8080/next.mp3",
            enqueue=True,
            send_flush=False,
        )
        client._process_stat_stmd(b"")  # noqa: SLF001
        await asyncio.sleep(0)  # let the promotion task send the strm-s
        assert client._send_strm.call_args.kwargs["command"] == b"s"  # noqa: SLF001
        client._process_stat_stmc(b"")  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_playing_player_keeps_playing_until_the_next_track_starts(
        self, live_client: SlimClient
    ) -> None:
        """The player reports playing throughout the handoff, not buffering."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001

        await self._hand_off(live_client)
        assert live_client.state == PlayerState.PLAYING

        await live_client._process_stat_stms(b"")  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING
        assert live_client.current_media is not None
        assert live_client.current_media.url == "http://127.0.0.1:8080/next.mp3"

    @pytest.mark.asyncio
    async def test_pause_key_pauses_during_the_handoff(
        self, live_client: SlimClient
    ) -> None:
        """Toggling pause while the next track is queued pauses the current one."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        await self._hand_off(live_client)

        await live_client.toggle_pause()

        live_client._send_strm.assert_called_with(b"p")  # noqa: SLF001
        assert live_client.state == PlayerState.PAUSED

    @pytest.mark.asyncio
    async def test_paused_player_stays_paused_and_can_resume(
        self, live_client: SlimClient
    ) -> None:
        """A handoff while paused (decoder done near the track end) keeps it paused."""
        live_client._state = PlayerState.PAUSED  # noqa: SLF001

        await self._hand_off(live_client)
        assert live_client.state == PlayerState.PAUSED

        await live_client.play()
        live_client._send_strm.assert_called_with(b"u", flags=0)  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("state", "send_flush"),
        [(PlayerState.PLAYING, True), (PlayerState.STOPPED, False)],
    )
    async def test_new_stream_without_audio_ahead_reports_buffering(
        self, live_client: SlimClient, state: PlayerState, *, send_flush: bool
    ) -> None:
        """A flushed or stopped player has nothing to play until the stream starts."""
        live_client._state = state  # noqa: SLF001

        await live_client.play_url(url=_TRACK_URL, send_flush=send_flush)
        live_client._process_stat_stmc(b"")  # noqa: SLF001

        assert live_client.state == PlayerState.BUFFERING


class TestCurrentMediaOfANewStream:
    """As in LMS, a flushed track is over, while a gapless one plays until STMs."""

    @staticmethod
    async def _play(client: SlimClient, url: str) -> None:
        """Start a track the way the player reports it."""
        await client.play_url(url=url)
        client._process_stat_stmc(b"")  # noqa: SLF001
        await client._process_stat_stms(b"")  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_a_flush_makes_the_new_stream_current_before_it_starts(
        self, live_client: SlimClient
    ) -> None:
        """The stream that replaces a flushed one is current while it buffers."""
        await self._play(live_client, _TRACK_URL)

        await live_client.play_url(url=_NEXT_URL)

        assert live_client.current_media is not None
        assert live_client.current_media.url == _NEXT_URL

    @pytest.mark.asyncio
    async def test_a_gapless_stream_is_current_once_it_starts(
        self, live_client: SlimClient
    ) -> None:
        """The playing track stays current until the enqueued one starts."""
        await self._play(live_client, _TRACK_URL)
        live_client._process_stat_stmd(b"")  # noqa: SLF001

        await live_client.play_url(url=_NEXT_URL, enqueue=True)
        assert live_client.current_media is not None
        assert live_client.current_media.url == _TRACK_URL

        await live_client._process_stat_stms(b"")  # noqa: SLF001
        assert live_client.current_media is not None
        assert live_client.current_media.url == _NEXT_URL


def _press(client: SlimClient, kind: str, key: str, timestamp: int = 1000) -> None:
    """Let the player report a press of play or pause, on a button or the remote."""
    if kind == "butn":
        client._process_butn(struct.pack("!LL", timestamp, ButtonCode[key]))  # noqa: SLF001
    else:
        client._process_ir(struct.pack("!LxxL", timestamp, RemoteCode[key]))  # noqa: SLF001


def _button_events(client: SlimClient) -> list[dict[str, int | str]]:
    """Return the button events the host was given."""
    callback: Mock = client.callback  # type: ignore[assignment]
    return [
        event_call.args[2]
        for event_call in callback.call_args_list
        if event_call.args[1] == EventType.PLAYER_BTN_EVENT
    ]


@pytest.mark.parametrize("kind", ["butn", "ir"])
class TestTransportKeys:
    """The player acts on play and pause itself where it can, the host gets the rest."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("state", "key", "command", "after"),
        [
            (PlayerState.PLAYING, "PAUSE", call(b"p"), PlayerState.PAUSED),
            (PlayerState.PAUSED, "PAUSE", call(b"u", flags=0), PlayerState.PLAYING),
            (PlayerState.PAUSED, "PLAY", call(b"u", flags=0), PlayerState.PLAYING),
        ],
    )
    async def test_a_key_the_player_can_follow_stays_with_the_player(
        self,
        live_client: SlimClient,
        kind: str,
        state: PlayerState,
        key: str,
        command: object,
        after: PlayerState,
    ) -> None:
        """Pause on a playing player and either key on a paused one need no host."""
        live_client._state = state  # noqa: SLF001

        _press(live_client, kind, key)
        await asyncio.sleep(0)

        assert live_client._send_strm.call_args_list == [command]  # noqa: SLF001
        assert live_client.state == after
        assert _button_events(live_client) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("state", "key"),
        [
            (PlayerState.STOPPED, "PLAY"),
            (PlayerState.STOPPED, "PAUSE"),
            (PlayerState.BUFFERING, "PLAY"),
            (PlayerState.BUFFERING, "PAUSE"),
            (PlayerState.BUFFER_READY, "PLAY"),
            (PlayerState.BUFFER_READY, "PAUSE"),
            (PlayerState.PLAYING, "PLAY"),
        ],
    )
    async def test_a_key_the_player_can_not_follow_goes_to_the_host(
        self, live_client: SlimClient, kind: str, state: PlayerState, key: str
    ) -> None:
        """A stopped player has nothing to resume: the host decides what plays."""
        live_client._state = state  # noqa: SLF001

        _press(live_client, kind, key)
        await asyncio.sleep(0)

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.state == state
        if kind == "butn":
            expected = {"type": "butn", "timestamp": 1000, "button": ButtonCode[key]}
        else:
            expected = {"type": "ir", "timestamp": 1000, "code": RemoteCode[key]}
        assert _button_events(live_client) == [expected]

    @pytest.mark.asyncio
    async def test_a_pause_is_not_turned_into_a_resume_by_a_pause_before_it(
        self, live_client: SlimClient, kind: str
    ) -> None:
        """A press is decided on the state it was made in, not what its task finds."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001

        _press(live_client, kind, "PAUSE")
        # a pause of the host lands before the task of the press runs
        live_client._state = PlayerState.PAUSED  # noqa: SLF001
        await asyncio.sleep(0)

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.state == PlayerState.PAUSED


class TestEnqueueNeverFlushes:
    """An enqueued track goes after the current one, whatever send_flush says."""

    @pytest.mark.asyncio
    async def test_stored_enqueue_keeps_the_current_track(
        self, live_client: SlimClient
    ) -> None:
        """An enqueue with the default send_flush leaves the playing track alone."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._elapsed_milliseconds = 42_000  # noqa: SLF001

        await live_client.play_url(url="http://127.0.0.1:8080/next.mp3", enqueue=True)

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.next_media is not None
        assert live_client.state == PlayerState.PLAYING
        assert live_client.elapsed_milliseconds >= 42_000

    @pytest.mark.asyncio
    async def test_enqueue_after_stmd_starts_without_flushing(
        self, live_client: SlimClient
    ) -> None:
        """An enqueue that starts right away only adds the next stream."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._elapsed_milliseconds = 42_000  # noqa: SLF001
        live_client._process_stat_stmd(b"")  # noqa: SLF001

        await live_client.play_url(url="http://127.0.0.1:8080/next.mp3", enqueue=True)

        live_client._send_strm.assert_called_once()  # noqa: SLF001
        assert live_client._send_strm.call_args.kwargs["command"] == b"s"  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING
        assert live_client.elapsed_milliseconds >= 42_000


class TestStopInvalidatesEnqueuedMedia:
    """An explicit stop() must not be overridden by a late STMu."""

    @pytest.mark.asyncio
    async def test_late_stmu_after_stop_does_not_resume(
        self, client: SlimClient
    ) -> None:
        """A STMu that arrives after stop() should not resume the enqueued track."""
        _enqueue_next_media(client)

        await client.stop()
        assert client.next_media is None

        await client._process_stat_stmu(b"")  # noqa: SLF001

        client.play_url.assert_not_called()
        assert client.state == PlayerState.STOPPED


class TestStreamThresholds:
    """The buffer thresholds given to play_url reach the player's strm-s."""

    @pytest.mark.asyncio
    async def test_play_url_uses_default_thresholds(
        self, live_client: SlimClient
    ) -> None:
        """Without thresholds, the player buffers 200 KB and 2 seconds."""
        await live_client.play_url(
            url="http://127.0.0.1:8080/track.wav",
            mime_type="audio/wav",
        )

        strm = live_client._send_strm.call_args.kwargs  # noqa: SLF001
        assert (strm["threshold"], strm["output_threshold"]) == (200, 20)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("start", ["direct", "stmu", "next"])
    async def test_custom_thresholds_reach_the_player(
        self, live_client: SlimClient, *, start: str
    ) -> None:
        """Custom thresholds apply however the url gets started, enqueued or not."""
        await live_client.play_url(
            url="http://127.0.0.1:8080/radio.flac",
            enqueue=start != "direct",
            send_flush=False,
            stream_threshold=64,
            output_threshold=1,
        )
        if start == "stmu":
            await live_client._process_stat_stmu(b"")  # noqa: SLF001
        elif start == "next":
            await live_client.next()

        strm = live_client._send_strm.call_args.kwargs  # noqa: SLF001
        assert strm["command"] == b"s"
        assert (strm["threshold"], strm["output_threshold"]) == (64, 1)


class TestStreamBodyWaitsForCont:
    """The player must not read the stream body before our codc resets its buffer."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("autostart", "expected"), [(False, b"2"), (True, b"3")])
    async def test_play_url_holds_body_until_cont(
        self, live_client: SlimClient, *, autostart: bool, expected: bytes
    ) -> None:
        """Both start modes make the player wait for cont before reading the body."""
        await live_client.play_url(
            url="http://127.0.0.1:8080/track.wav",
            mime_type="audio/wav",
            autostart=autostart,
        )

        strm = live_client._send_strm.call_args.kwargs  # noqa: SLF001
        assert strm["command"] == b"s"
        assert strm["autostart"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("autostart", [False, True])
    async def test_resp_sends_cont_after_codc(
        self, client: SlimClient, *, autostart: bool
    ) -> None:
        """The cont that releases the body always follows the codc."""
        client._auto_play = autostart  # noqa: SLF001
        client.send_frame = AsyncMock()

        await client._process_resp(  # noqa: SLF001
            b"HTTP/1.0 200 OK\r\n"
            b"Content-Type: audio/wav;rate=44100;bitrate=24;channels=2\r\n\r\n"
        )

        assert client.send_frame.await_args_list == [
            call(b"codc", b"p2321"),
            call(b"cont", _CONT_PAYLOAD),
        ]

    @pytest.mark.asyncio
    async def test_error_response_still_releases_the_player(
        self, client: SlimClient
    ) -> None:
        """A player holding back an error body would otherwise wait forever."""
        client.send_frame = AsyncMock()

        await client._process_resp(b"HTTP/1.0 404 Not Found\r\n\r\n")  # noqa: SLF001

        client.send_frame.assert_awaited_once_with(b"cont", _CONT_PAYLOAD)
        assert client.state == PlayerState.STOPPED

    @pytest.mark.asyncio
    async def test_resp_without_content_type_still_sends_cont(
        self, client: SlimClient
    ) -> None:
        """Without a codc to wait for, the body is released right away."""
        client.send_frame = AsyncMock()

        await client._process_resp(b"HTTP/1.0 200 OK\r\n\r\n")  # noqa: SLF001

        client.send_frame.assert_awaited_once_with(b"cont", _CONT_PAYLOAD)


class TestCodcSampleRate:
    """The codc of a PCM stream carries the slimproto code of its sample rate."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rate", "code"),
        [(8000, b"5"), (11025, b"0"), (22050, b"1"), (32000, b"2"), (44100, b"3")],
    )
    async def test_resp_sends_rate_code(
        self, client: SlimClient, *, rate: int, code: bytes
    ) -> None:
        """Each rate gets its slimproto code, then the cont follows."""
        client.send_frame = AsyncMock()

        await client._process_resp(  # noqa: SLF001
            b"HTTP/1.0 200 OK\r\n"
            b"Content-Type: audio/wav;rate=%d;bitrate=16;channels=2\r\n\r\n" % rate
        )

        assert client.send_frame.await_args_list == [
            call(b"codc", b"p1" + code + b"21"),
            call(b"cont", _CONT_PAYLOAD),
        ]


class TestStaleRespIsIgnored:
    """A RESP of a stream the player already dropped must not reach the new stream."""

    @pytest.mark.asyncio
    async def test_resp_before_stmc_is_ignored(self, live_client: SlimClient) -> None:
        """A RESP read between strm-s and its STMc belongs to the dropped stream."""
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        live_client.send_frame = AsyncMock()

        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        live_client.send_frame.assert_not_called()

    @pytest.mark.asyncio
    async def test_resp_after_stmc_is_handled(self, live_client: SlimClient) -> None:
        """The new stream's own RESP, which follows its STMc, gets codc and cont."""
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        live_client.send_frame = AsyncMock()

        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        assert live_client.send_frame.await_args_list == [
            call(b"codc", b"p1321"),
            call(b"cont", _CONT_PAYLOAD),
        ]

    @pytest.mark.asyncio
    async def test_resp_read_together_with_its_stmc_is_handled(
        self, writer: Mock
    ) -> None:
        """Packets from one read are handled in the order the player sent them."""
        reader = asyncio.StreamReader()
        slim_client = SlimClient(reader, writer, Mock())
        slim_client._send_strm = AsyncMock()  # noqa: SLF001
        slim_client._powered = True  # noqa: SLF001
        slim_client._process_stat_stmc(b"")  # noqa: SLF001
        await slim_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        cont_sent = asyncio.Event()

        async def send_frame(command: bytes, _data: bytes) -> None:
            if command == b"cont":
                cont_sent.set()

        slim_client.send_frame = AsyncMock(side_effect=send_frame)

        # STMc with its status fields zeroed, directly followed by the RESP
        reader.feed_data(
            _frame(b"STAT", b"STMc" + bytes(49)) + _frame(b"RESP", _RESP_OK)
        )

        try:
            await asyncio.wait_for(cont_sent.wait(), 1)
        finally:
            slim_client._reader_task.cancel()  # noqa: SLF001
        assert slim_client.send_frame.await_args_list == [
            call(b"codc", b"p1321"),
            call(b"cont", _CONT_PAYLOAD),
        ]

    @pytest.mark.asyncio
    async def test_stored_enqueue_keeps_current_resp(
        self, live_client: SlimClient
    ) -> None:
        """A stored enqueue sends no strm-s, so the current stream keeps its RESP."""
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(
            url="http://127.0.0.1:8080/next.wav", enqueue=True, send_flush=False
        )
        live_client.send_frame = AsyncMock()

        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        assert live_client.send_frame.await_args_list == [
            call(b"codc", b"p1321"),
            call(b"cont", _CONT_PAYLOAD),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "old_resp",
        [_RESP_OK, b"HTTP/1.0 404 Not Found\r\n\r\n"],
        ids=["ok", "not found"],
    )
    @pytest.mark.parametrize("stmc_seen", [True, False])
    async def test_resp_of_a_stream_replaced_before_its_stmc_is_ignored(
        self, live_client: SlimClient, old_resp: bytes, *, stmc_seen: bool
    ) -> None:
        """The STMc of a replaced stream leaves the RESP of that stream unhandled."""
        if stmc_seen:
            live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        await live_client.play_url(url=_NEXT_URL, mime_type="audio/wav")
        live_client.send_frame = AsyncMock()

        # the player only now takes up the first stream, and gets its response
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client._process_resp(old_resp)  # noqa: SLF001

        live_client.send_frame.assert_not_called()
        assert live_client.state == PlayerState.BUFFERING
        assert live_client.current_media is not None
        assert live_client.current_media.url == _NEXT_URL

        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        assert live_client.send_frame.await_args_list == [
            call(b"codc", b"p1321"),
            call(b"cont", _CONT_PAYLOAD),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("gap", "handled"), [(5.0, True), (4.9, False)], ids=["dropped", "slow"]
    )
    async def test_a_stream_without_its_stmc_is_waited_for_a_limited_time(
        self, live_client: SlimClient, gap: float, *, handled: bool
    ) -> None:
        """A stream the player never confirms does not silence the ones after it."""
        now = [100.0]
        live_client._clock = lambda: now[0]  # noqa: SLF001
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        await live_client.stop()

        now[0] += gap
        await live_client.play_url(url=_NEXT_URL, mime_type="audio/wav")
        live_client.send_frame = AsyncMock()
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        assert live_client.send_frame.await_args_list == (
            [call(b"codc", b"p1321"), call(b"cont", _CONT_PAYLOAD)] if handled else []
        )

    @pytest.mark.asyncio
    async def test_player_without_stmc_still_gets_cont(
        self, live_client: SlimClient
    ) -> None:
        """A player that never sent STMc can't be guarded, so its RESP is handled."""
        await live_client.play_url(url=_TRACK_URL, mime_type="audio/wav")
        live_client.send_frame = AsyncMock()

        await live_client._process_resp(_RESP_OK)  # noqa: SLF001

        assert live_client.send_frame.await_args_list == [
            call(b"codc", b"p1321"),
            call(b"cont", _CONT_PAYLOAD),
        ]


class TestStaleEndOfPlaybackIsIgnored:
    """The end of a stream the player already dropped must not end the new stream."""

    @staticmethod
    async def _report(client: SlimClient, *events: bytes) -> None:
        """Let the player report the given STAT events, in order."""
        for event in events:
            await client._process_stat(event + bytes(47), received=0.0)  # noqa: SLF001

    @classmethod
    async def _play_first_track(cls, client: SlimClient) -> None:
        """Start a first track the way the player reports it."""
        await client.play_url(
            url="http://127.0.0.1:8080/one.wav", metadata={"title": "One"}
        )
        await cls._report(client, b"STMc", b"STMs")

    @staticmethod
    async def _listed_tracks(client: SlimClient) -> list[str]:
        """Return the tracks the menu-mode CLI status of the player lists."""
        server = SimpleNamespace(
            name="testserver",
            logger=logging.getLogger(),
            get_player=lambda _player_id: client,
        )
        cli = SlimProtoCLI(cast("SlimServer", server))
        status = await cli._handle_status(client.player_id, "-", 10, menu="menu")  # noqa: SLF001
        return [item["text"] for item in status.get("item_loop", [])]

    @pytest.mark.asyncio
    async def test_a_late_end_of_the_flushed_stream_keeps_the_new_stream(
        self, live_client: SlimClient
    ) -> None:
        """An STMd and STMu sent before the new stream's STMc leave its media."""
        await self._play_first_track(live_client)

        await live_client.play_url(url=_TRACK_URL, metadata={"title": "Two"})
        await self._report(live_client, b"STMd", b"STMu")
        await self._report(live_client, b"STMc", b"STMs")

        assert live_client.state == PlayerState.PLAYING
        assert live_client.current_media is not None
        assert live_client.current_media.url == _TRACK_URL
        assert await self._listed_tracks(live_client) == ["Two"]

    @pytest.mark.asyncio
    async def test_the_end_of_a_stream_replaced_before_its_stmc_keeps_the_new_stream(
        self, live_client: SlimClient
    ) -> None:
        """An STMu after the STMc of a replaced stream leaves the stream after it."""
        await self._play_first_track(live_client)

        await live_client.play_url(url=_NEXT_URL, metadata={"title": "Two"})
        await live_client.play_url(url=_TRACK_URL, metadata={"title": "Three"})
        await self._report(live_client, b"STMc", b"STMd", b"STMu")
        await self._report(live_client, b"STMc", b"STMs")

        assert live_client.state == PlayerState.PLAYING
        assert live_client.current_media is not None
        assert live_client.current_media.url == _TRACK_URL
        assert await self._listed_tracks(live_client) == ["Three"]

    @pytest.mark.asyncio
    async def test_the_end_of_a_stream_that_never_started_stops_the_player(
        self, live_client: SlimClient
    ) -> None:
        """A stream that was told to play but carried no audio ends without STMs."""
        await self._play_first_track(live_client)

        await live_client.play_url(
            url=_TRACK_URL, metadata={"title": "Two"}, autostart=False
        )
        await self._report(live_client, b"STMc")
        await live_client.unpause_at(0)
        await self._report(live_client, b"STMr", b"STMd", b"STMu")

        assert live_client.state == PlayerState.STOPPED
        assert live_client.current_media is None
        assert await self._listed_tracks(live_client) == []


class TestRedirect:
    """A redirect restarts the stream being set up at the new location."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("autostart", [False, True])
    async def test_redirect_keeps_media_and_start_mode(
        self, client: SlimClient, *, autostart: bool
    ) -> None:
        """The new stream keeps the details and start mode it was requested with."""
        media = MediaDetails(
            url=_TRACK_URL,
            mime_type="audio/wav",
            metadata={"title": "Track"},
            stream_threshold=100,
            output_threshold=5,
        )
        client._buffering_media = media  # noqa: SLF001
        client._auto_play = autostart  # noqa: SLF001

        await client._process_resp(  # noqa: SLF001
            b"HTTP/1.0 302 Found\r\nLocation: http://127.0.0.1:8081/track.wav\r\n\r\n"
        )

        client.play_url.assert_awaited_once_with(
            "http://127.0.0.1:8081/track.wav",
            media.mime_type,
            media.metadata,
            media.transition,
            media.transition_duration,
            send_flush=False,
            stream_threshold=media.stream_threshold,
            output_threshold=media.output_threshold,
            autostart=autostart,
        )

    @pytest.mark.asyncio
    async def test_redirect_during_gapless_handoff_keeps_playing(
        self, live_client: SlimClient
    ) -> None:
        """Redirecting the next track's stream doesn't stop the current track."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._elapsed_milliseconds = 42_000  # noqa: SLF001
        await live_client.play_url(url=_TRACK_URL, send_flush=False)
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client._process_resp(  # noqa: SLF001
            b"HTTP/1.0 302 Found\r\nLocation: http://127.0.0.1:8081/track.wav\r\n\r\n"
        )

        live_client._send_strm.assert_called_once()  # noqa: SLF001
        assert live_client._send_strm.call_args.kwargs["command"] == b"s"  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING
        assert live_client.elapsed_milliseconds >= 42_000


class TestUpdateMetadata:
    """A stream that plays on can be given the metadata of what it carries now."""

    @pytest.mark.asyncio
    async def test_replaces_the_metadata_of_the_playing_media(
        self, live_client: SlimClient
    ) -> None:
        """The media that plays reports the new metadata, and the display shows it."""
        await live_client.play_url(
            url=_TRACK_URL, metadata={"title": "One", "artist": "First"}
        )
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        live_client.callback.reset_mock()
        live_client.display_control.set_lines = AsyncMock()
        live_client.extra_data["playlist_timestamp"] = 0

        await live_client.update_metadata({"title": "Two", "artist": "Second"})

        assert live_client.current_media is not None
        assert live_client.current_media.url == _TRACK_URL
        assert live_client.current_media.metadata == {
            "title": "Two",
            "artist": "Second",
        }
        # clients that follow the playlist are told that it changed
        assert live_client.extra_data["playlist_timestamp"] > 0
        live_client.callback.assert_called_once_with(
            live_client, EventType.PLAYER_UPDATED
        )
        live_client.display_control.set_lines.assert_awaited_once_with("Second", "Two")

    @pytest.mark.asyncio
    async def test_replaces_the_metadata_of_a_stream_that_is_about_to_play(
        self, live_client: SlimClient
    ) -> None:
        """A stream that buffers starts with the metadata it was given last."""
        await live_client.play_url(url=_TRACK_URL, metadata={"title": "Old"})
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        live_client._process_stat_stmd(b"")  # noqa: SLF001
        await live_client.play_url(
            url="http://127.0.0.1:8080/next.wav",
            metadata={"title": "One"},
            enqueue=True,
        )

        await live_client.update_metadata({"title": "Two"})

        # the stream that still plays keeps its own
        assert live_client.current_media is not None
        assert live_client.current_media.metadata == {"title": "Old"}
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        assert live_client.current_media.url == "http://127.0.0.1:8080/next.wav"
        assert live_client.current_media.metadata == {"title": "Two"}

    @pytest.mark.asyncio
    async def test_the_same_metadata_is_no_update(
        self, live_client: SlimClient
    ) -> None:
        """Metadata that did not change is not reported again."""
        await live_client.play_url(url=_TRACK_URL, metadata={"title": "One"})
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        live_client.callback.reset_mock()
        live_client.extra_data["playlist_timestamp"] = 0

        await live_client.update_metadata({"title": "One"})

        live_client.callback.assert_not_called()
        assert live_client.extra_data["playlist_timestamp"] == 0

    @pytest.mark.asyncio
    async def test_a_player_without_a_stream_takes_no_metadata(
        self, live_client: SlimClient
    ) -> None:
        """Metadata belongs to a stream: without one there is nothing to update."""
        await live_client.update_metadata({"title": "One"})

        assert live_client.current_media is None
        updated = call(live_client, EventType.PLAYER_UPDATED)
        assert updated not in live_client.callback.mock_calls


class TestClearMedia:
    """A stream that is over for the server can be forgotten by the player."""

    @pytest.mark.asyncio
    async def test_forgets_the_media_a_stop_keeps(
        self, live_client: SlimClient
    ) -> None:
        """After a stop the media that played is still reported, until it is cleared."""
        await live_client.play_url(
            url=_TRACK_URL, metadata={"title": "One", "artist": "First"}
        )
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        await live_client.stop()
        assert live_client.current_media is not None
        live_client.callback.reset_mock()
        live_client.display_control.set_lines = AsyncMock()
        live_client.extra_data["playlist_timestamp"] = 0

        await live_client.clear_media()

        assert live_client.current_media is None
        assert live_client.current_url is None
        assert live_client.extra_data["playlist_timestamp"] > 0
        live_client.callback.assert_called_once_with(
            live_client, EventType.PLAYER_UPDATED
        )
        # an idle display: the clock, not the track
        (shown,) = live_client.display_control.set_lines.await_args_list
        assert shown.args == ()
        assert set(shown.kwargs) == {"fullscreen"}

    @pytest.mark.asyncio
    async def test_forgets_a_stream_that_did_not_start(
        self, live_client: SlimClient
    ) -> None:
        """A stream that was requested and never played leaves no media either."""
        await live_client.play_url(url=_TRACK_URL, metadata={"title": "One"})
        _enqueue_next_media(live_client)

        await live_client.clear_media()

        # a late start of that stream brings nothing back
        await live_client._process_stat_stms(b"")  # noqa: SLF001
        assert live_client.current_media is None
        assert live_client.next_media is None

    @pytest.mark.asyncio
    async def test_a_late_redirect_of_a_forgotten_stream_starts_nothing(
        self, live_client: SlimClient
    ) -> None:
        """A redirect that arrives after its stream was forgotten is ignored."""
        await live_client.play_url(url=_TRACK_URL, metadata={"title": "One"})
        live_client._process_stat_stmc(b"")  # noqa: SLF001
        await live_client.stop()
        await live_client.clear_media()
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client._process_resp(  # noqa: SLF001
            b"HTTP/1.0 302 Found\r\nLocation: http://127.0.0.1:8081/track.wav\r\n\r\n"
        )

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.current_media is None

    @pytest.mark.asyncio
    async def test_a_player_without_media_has_nothing_to_forget(
        self, live_client: SlimClient
    ) -> None:
        """Clearing twice reports the change once."""
        live_client.extra_data["playlist_timestamp"] = 0

        await live_client.clear_media()

        updated = call(live_client, EventType.PLAYER_UPDATED)
        assert updated not in live_client.callback.mock_calls
        assert live_client.extra_data["playlist_timestamp"] == 0


class TestOutputUnderrun:
    """A player that ran out of audio (STMo) is resumed."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("autostart", [False, True])
    async def test_resumes_the_player(
        self, live_client: SlimClient, *, autostart: bool
    ) -> None:
        """The player is unpaused, however its stream was started."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        live_client._auto_play = autostart  # noqa: SLF001

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_awaited_once_with(b"u", replay_gain=0)  # noqa: SLF001
        underrun = call(live_client, EventType.PLAYER_OUTPUT_UNDERRUN)
        assert underrun in live_client.callback.mock_calls
        assert live_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_resumes_the_player_during_a_gapless_handoff(
        self, live_client: SlimClient
    ) -> None:
        """An underrun while the next track buffers resumes the player too."""
        await live_client.play_url(url=_TRACK_URL, send_flush=False)
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_awaited_once_with(b"u", replay_gain=0)  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_ignores_the_flushed_stream(self, live_client: SlimClient) -> None:
        """A late underrun of the flushed stream doesn't start the new one early."""
        await live_client.play_url(url=_TRACK_URL, autostart=False, send_flush=True)
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        underrun = call(live_client, EventType.PLAYER_OUTPUT_UNDERRUN)
        assert underrun not in live_client.callback.mock_calls


def _stat(event: bytes) -> bytes:
    """Build a STAT packet for the given event, as the player sends it."""
    return _frame(b"STAT", event + bytes(47))


class TestShortStreamStarts:
    """A stream that ends before the player starts playing it gets started.

    squeezelite starts output only once more than output_threshold (2 seconds by
    default) of audio is buffered. A shorter stream, such as a TTS clip, never
    reaches that, so like LMS we unpause the player when the stream has ended.
    """

    @pytest.fixture
    async def player(self, writer: Mock) -> tuple[SlimClient, asyncio.StreamReader]:
        """Create a client with a live packet reader and a stubbed strm sender."""
        reader = asyncio.StreamReader()
        slim_client = SlimClient(reader, writer, Mock())
        slim_client._send_strm = AsyncMock()  # noqa: SLF001
        slim_client._powered = True  # noqa: SLF001
        return slim_client, reader

    @staticmethod
    async def _receive(reader: asyncio.StreamReader, *packets: bytes) -> None:
        """Let the player send packets and wait until they are handled."""
        reader.feed_data(b"".join(packets))
        for _ in range(10):
            await asyncio.sleep(0)

    @staticmethod
    def _unpaused(slim_client: SlimClient) -> bool:
        """Return whether the client told the player to start playing."""
        return (
            call(b"u", replay_gain=0) in slim_client._send_strm.mock_calls  # noqa: SLF001
        )

    async def _play_and_receive(
        self,
        player: tuple[SlimClient, asyncio.StreamReader],
        *packets: bytes,
        **play_kwargs: Any,
    ) -> SlimClient:
        """Start a url, let the player send packets, and return the client."""
        slim_client, reader = player
        await slim_client.play_url(url=_TRACK_URL, **play_kwargs)
        slim_client._send_strm.reset_mock()  # noqa: SLF001
        await self._receive(reader, *packets)
        return slim_client

    @pytest.mark.asyncio
    async def test_short_stream_is_started(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A stream that ended before playback started is unpaused."""
        slim_client = await self._play_and_receive(
            player, _stat(b"STMc"), _frame(b"DSCO", b"\x00")
        )

        assert self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_short_stream_after_end_of_playback_is_started(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A short track started when the previous one ended (STMu) is unpaused."""
        slim_client, reader = player
        await self._play_and_receive(player, _stat(b"STMc"), _stat(b"STMs"))
        await slim_client.play_url(url=_TRACK_URL, enqueue=True)

        await self._receive(reader, _stat(b"STMu"))
        slim_client._send_strm.reset_mock()  # noqa: SLF001
        await self._receive(reader, _stat(b"STMc"), _frame(b"DSCO", b"\x00"))

        assert self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_short_stream_after_a_stop_is_started(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A short track started without a flush after a stop is unpaused."""
        slim_client, _ = player
        await self._play_and_receive(player, _stat(b"STMc"), _stat(b"STMs"))
        await slim_client.stop()

        await self._play_and_receive(
            player, _stat(b"STMc"), _frame(b"DSCO", b"\x00"), send_flush=False
        )

        assert self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_late_start_after_a_stop_leaves_the_player_stopped(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A start reported after the stop of its stream does not count."""
        slim_client, reader = player
        await self._play_and_receive(player, _stat(b"STMc"))
        await slim_client.stop()

        await self._receive(reader, _stat(b"STMs"))
        assert slim_client.state == PlayerState.STOPPED

        await self._play_and_receive(player, _stat(b"STMc"), _stat(b"STMs"))
        assert slim_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_gapless_stream_that_starts_after_the_end_of_playback_counts(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A track that starts only after the one before it ended (STMu) plays."""
        slim_client, reader = player
        await self._play_and_receive(player, _stat(b"STMc"), _stat(b"STMs"))
        await slim_client.play_url(url=_TRACK_URL, enqueue=True)

        await self._receive(reader, _stat(b"STMd"))
        await self._receive(reader, _stat(b"STMc"), _stat(b"STMu"), _stat(b"STMs"))

        assert slim_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_gapless_stream_is_left_to_play_on(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A track queued behind one that still plays (STMd) needs no unpause."""
        slim_client, reader = player
        await self._play_and_receive(player, _stat(b"STMc"), _stat(b"STMs"))
        await slim_client.play_url(url=_TRACK_URL, enqueue=True)

        await self._receive(reader, _stat(b"STMd"))
        slim_client._send_strm.reset_mock()  # noqa: SLF001
        await self._receive(reader, _stat(b"STMc"), _frame(b"DSCO", b"\x00"))

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_stream_that_already_plays_is_left_alone(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A stream that ends after playback started needs no unpause."""
        slim_client = await self._play_and_receive(
            player, _stat(b"STMc"), _stat(b"STMs"), _frame(b"DSCO", b"\x00")
        )

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_failed_stream_is_not_started(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A stream that broke off (remote disconnect) isn't started."""
        slim_client = await self._play_and_receive(
            player, _stat(b"STMc"), _frame(b"DSCO", b"\x02")
        )

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_stream_without_autostart_waits_for_the_host(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A stream started without autostart (e.g. synced) is left to the host."""
        slim_client = await self._play_and_receive(
            player, _stat(b"STMc"), _frame(b"DSCO", b"\x00"), autostart=False
        )

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stmc_seen", [False, True])
    async def test_end_before_the_streams_stmc_is_ignored(
        self, player: tuple[SlimClient, asyncio.StreamReader], *, stmc_seen: bool
    ) -> None:
        """The end of an earlier stream, before this one's STMc, starts nothing.

        Also for the first stream after a (re)connect, before any STMc was seen.
        """
        slim_client, _ = player
        slim_client._stmc_seen = stmc_seen  # noqa: SLF001
        await self._play_and_receive(player, _frame(b"DSCO", b"\x00"))

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_end_of_a_stream_replaced_before_its_stmc_is_ignored(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """The end of a stream that was replaced before its STMc starts nothing."""
        slim_client, _ = player
        await slim_client.play_url(url=_NEXT_URL)
        await self._play_and_receive(player, _stat(b"STMc"), _frame(b"DSCO", b"\x00"))

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    async def test_end_of_replaced_stream_during_flush_is_ignored(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """The end of a stream that play_url is replacing starts nothing."""
        slim_client, _ = player
        await self._play_and_receive(player, _stat(b"STMc"))

        async def send_strm(command: bytes, **_: Any) -> None:
            if command == b"f":
                await slim_client._process_dsco(b"\x00")  # noqa: SLF001

        slim_client._send_strm.side_effect = send_strm  # noqa: SLF001
        await slim_client.play_url(url=_TRACK_URL)

        assert not self._unpaused(slim_client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["stop", "pause"])
    async def test_stopped_or_paused_player_is_left_alone(
        self, player: tuple[SlimClient, asyncio.StreamReader], *, action: str
    ) -> None:
        """A stream that ends after the host stopped or paused it starts nothing."""
        slim_client, reader = player
        await self._play_and_receive(player, _stat(b"STMc"))
        if action == "stop":
            await slim_client.stop()
        else:
            await slim_client.pause()
        slim_client._send_strm.reset_mock()  # noqa: SLF001

        await self._receive(reader, _frame(b"DSCO", b"\x00"))

        assert not self._unpaused(slim_client)


class TestPausedPlayerStaysPaused:
    """
    A paused player plays on only when resumed or given a new stream.

    squeezelite starts its output again for a stream started with autostart once it
    is buffered, also while paused, and the host answers a buffer ready (STMl) with
    an unpause.
    """

    @pytest.fixture
    async def player(self, writer: Mock) -> tuple[SlimClient, asyncio.StreamReader]:
        """Create a client with a live packet reader and a stubbed strm sender."""
        reader = asyncio.StreamReader()
        slim_client = SlimClient(reader, writer, Mock())
        slim_client._send_strm = AsyncMock()  # noqa: SLF001
        slim_client._powered = True  # noqa: SLF001
        return slim_client, reader

    @staticmethod
    async def _receive(reader: asyncio.StreamReader, *packets: bytes) -> None:
        """Let the player send packets and wait until they are handled."""
        reader.feed_data(b"".join(packets))
        for _ in range(10):
            await asyncio.sleep(0)

    @staticmethod
    def _buffer_ready_sent(slim_client: SlimClient) -> bool:
        """Return whether the host was told the buffer is ready."""
        callback: Mock = slim_client.callback  # type: ignore[assignment]
        return call(slim_client, EventType.PLAYER_BUFFER_READY) in callback.mock_calls

    @staticmethod
    def _stream_autostart(slim_client: SlimClient) -> bytes:
        """Return the autostart mode of the stream that was started last."""
        strm = slim_client._send_strm.call_args.kwargs  # noqa: SLF001
        assert strm["command"] == b"s"
        return cast("bytes", strm["autostart"])

    async def _play(
        self,
        player: tuple[SlimClient, asyncio.StreamReader],
        *,
        enqueue: bool,
        pause: bool,
    ) -> SlimClient:
        """Let a track play, optionally enqueue the next one, and optionally pause."""
        slim_client, reader = player
        await slim_client.play_url(url=_TRACK_URL)
        await self._receive(reader, _stat(b"STMc"), _stat(b"STMs"))
        if enqueue:
            await slim_client.play_url(url=_NEXT_URL, enqueue=True)
        if pause:
            await slim_client.pause()
        slim_client._send_strm.reset_mock()  # noqa: SLF001
        return slim_client

    async def _decoder_ready(
        self,
        player: tuple[SlimClient, asyncio.StreamReader],
        *,
        enqueue_first: bool,
        pause: bool,
    ) -> SlimClient:
        """Let the decoder finish the current track and have the next one enqueued."""
        slim_client, reader = player
        await self._play(player, enqueue=enqueue_first, pause=pause)
        await self._receive(reader, _stat(b"STMd"))
        if not enqueue_first:
            await slim_client.play_url(url=_NEXT_URL, enqueue=True)
        return slim_client

    @pytest.mark.asyncio
    async def test_buffer_ready_while_paused_keeps_it_paused(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """A stream paused while it buffers is not started by its buffer ready."""
        slim_client, reader = player
        await slim_client.play_url(url=_TRACK_URL, autostart=False)
        await self._receive(reader, _stat(b"STMc"))
        await slim_client.pause()
        slim_client._send_strm.reset_mock()  # noqa: SLF001

        await self._receive(reader, _stat(b"STMl"))

        assert slim_client.state == PlayerState.PAUSED
        assert not self._buffer_ready_sent(slim_client)
        slim_client._send_strm.assert_not_called()  # noqa: SLF001
        await slim_client.play()
        slim_client._send_strm.assert_called_once_with(b"u", flags=0)  # noqa: SLF001

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enqueue_first", [True, False])
    async def test_next_track_while_paused_waits_for_resume(
        self, player: tuple[SlimClient, asyncio.StreamReader], *, enqueue_first: bool
    ) -> None:
        """The next track is buffered without autostart and plays once resumed."""
        slim_client, reader = player
        await self._decoder_ready(player, enqueue_first=enqueue_first, pause=True)

        assert self._stream_autostart(slim_client) == b"2"
        await self._receive(reader, _stat(b"STMc"), _stat(b"STMl"))
        assert slim_client.state == PlayerState.PAUSED

        await slim_client.play()
        await self._receive(reader, _stat(b"STMr"), _stat(b"STMs"))

        assert slim_client.state == PlayerState.PLAYING
        assert slim_client.current_media is not None
        assert slim_client.current_media.url == _NEXT_URL
        assert not self._buffer_ready_sent(slim_client)

    @pytest.mark.asyncio
    async def test_resume_before_the_next_tracks_buffer_ready(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """The buffer ready of a held next track is no start once resumed."""
        slim_client, reader = player
        await self._decoder_ready(player, enqueue_first=True, pause=True)
        await self._receive(reader, _stat(b"STMc"))
        await slim_client.play()

        await self._receive(reader, _stat(b"STMr"), _stat(b"STMl"))

        assert slim_client.state == PlayerState.PLAYING
        assert not self._buffer_ready_sent(slim_client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("enqueue_first", [True, False])
    async def test_next_track_while_playing_starts_itself(
        self, player: tuple[SlimClient, asyncio.StreamReader], *, enqueue_first: bool
    ) -> None:
        """A playing player gets the next track with autostart."""
        slim_client = await self._decoder_ready(
            player, enqueue_first=enqueue_first, pause=False
        )

        assert self._stream_autostart(slim_client) == b"3"

    @pytest.mark.asyncio
    async def test_buffer_ready_of_a_stream_without_autostart_is_reported(
        self, player: tuple[SlimClient, asyncio.StreamReader]
    ) -> None:
        """The host still starts a stream it started without autostart."""
        slim_client, reader = player
        await slim_client.play_url(url=_TRACK_URL, autostart=False)

        await self._receive(reader, _stat(b"STMc"), _stat(b"STMl"))

        assert slim_client.state == PlayerState.BUFFER_READY
        assert self._buffer_ready_sent(slim_client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("send_flush", [True, False])
    async def test_new_stream_while_paused_starts(
        self, player: tuple[SlimClient, asyncio.StreamReader], *, send_flush: bool
    ) -> None:
        """A new stream the host starts on a paused player starts as asked."""
        slim_client = await self._play(player, enqueue=False, pause=True)

        await slim_client.play_url(url=_NEXT_URL, send_flush=send_flush)

        assert self._stream_autostart(slim_client) == b"3"


class TestStopAfterUnderrun:
    """A player the host stops after an underrun stays stopped."""

    @staticmethod
    def _react_to_underrun(
        client: SlimClient, reaction: Callable[[], Awaitable[None]]
    ) -> list[asyncio.Task[None]]:
        """Run the reaction as a task on each underrun, as an event subscriber does."""
        tasks: list[asyncio.Task[None]] = []

        def callback(_client: SlimClient, event: EventType, _data: Any = None) -> None:
            if event == EventType.PLAYER_OUTPUT_UNDERRUN:
                tasks.append(asyncio.create_task(reaction()))

        client.callback = Mock(side_effect=callback)
        return tasks

    @pytest.mark.asyncio
    async def test_the_resume_confirmation_does_not_restart_a_stopped_player(
        self, live_client: SlimClient
    ) -> None:
        """The answer to the unpause that went out before the stop changes nothing."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        tasks = self._react_to_underrun(live_client, live_client.stop)

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await asyncio.gather(*tasks)
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        assert live_client._send_strm.await_args_list == [  # noqa: SLF001
            call(b"u", replay_gain=0),
            call(b"q", flags=0),
        ]
        assert live_client.state == PlayerState.STOPPED

    @pytest.mark.asyncio
    async def test_an_underrun_of_a_stopped_player_does_not_unpause_it(
        self, live_client: SlimClient
    ) -> None:
        """An underrun reported after the stop is passed on but not resumed."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        await live_client.stop()
        live_client._send_strm.reset_mock()  # noqa: SLF001

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        underrun = call(live_client, EventType.PLAYER_OUTPUT_UNDERRUN)
        assert underrun in live_client.callback.mock_calls
        assert live_client.state == PlayerState.STOPPED

    @pytest.mark.asyncio
    async def test_powering_off_after_an_underrun_keeps_the_player_stopped(
        self, live_client: SlimClient
    ) -> None:
        """A power off in reaction to the underrun stops the player for good."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        tasks = self._react_to_underrun(
            live_client, lambda: live_client.power(powered=False)
        )

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await asyncio.gather(*tasks)
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        assert not live_client.powered
        assert live_client.state == PlayerState.STOPPED

    @pytest.mark.asyncio
    async def test_a_new_stream_requested_after_an_underrun_starts_normally(
        self, live_client: SlimClient
    ) -> None:
        """Underruns of the flushed stream are not resumed; the new stream plays."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001
        tasks = self._react_to_underrun(
            live_client, lambda: live_client.play_url(url=_TRACK_URL)
        )

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await asyncio.gather(*tasks)
        live_client._send_strm.reset_mock()  # noqa: SLF001
        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await live_client._process_stat(b"STMs" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_not_called()  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING
        assert live_client.current_url == _TRACK_URL

    @pytest.mark.asyncio
    async def test_an_underrun_the_host_ignores_is_resumed(
        self, live_client: SlimClient
    ) -> None:
        """Without a reaction from the host, the player is unpaused and plays on."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001

        await live_client._process_stat(b"STMo" + bytes(47), received=0.0)  # noqa: SLF001
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        live_client._send_strm.assert_awaited_once_with(b"u", replay_gain=0)  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_a_paused_player_is_resumed_by_play(
        self, live_client: SlimClient
    ) -> None:
        """A normal pause and unpause end in the playing state."""
        live_client._state = PlayerState.PLAYING  # noqa: SLF001

        await live_client.pause()
        await live_client._process_stat(_stmp_payload(200_000, 10_000), received=0.0)  # noqa: SLF001
        assert live_client.state == PlayerState.PAUSED
        await live_client.play()
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        assert live_client.state == PlayerState.PLAYING

    @pytest.mark.asyncio
    async def test_a_stream_started_at_buffer_ready_is_playing(
        self, live_client: SlimClient
    ) -> None:
        """The resume of a stream that waited for its buffer marks it playing."""
        await live_client.play_url(url=_TRACK_URL, autostart=False)
        live_client._process_stat_stml(b"")  # noqa: SLF001
        assert live_client.state == PlayerState.BUFFER_READY

        await live_client.unpause_at(0)
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001

        assert live_client.state == PlayerState.PLAYING


def _stmt_payload(jiffies: int, elapsed_ms: int = 0) -> bytes:
    """Build an STMt STAT payload with the given player clock and song position."""
    return b"STMt" + struct.pack(
        "!BBBLLLLHLLLLHLL",
        *(0, 0, 0, 0, 0, 0, 0, 0, jiffies, 0, 0, elapsed_ms // 1000, 0, elapsed_ms, 0),
    )


def _stmp_payload(jiffies: int, elapsed_ms: int) -> bytes:
    """Build an STMp STAT payload with the given player clock and song position."""
    return b"STMp" + struct.pack(
        "!BBBLLLLHLLLLHLL",
        *(0, 0, 0, 0, 0, 0, 0, 0, jiffies, 0, 0, elapsed_ms // 1000, 0, elapsed_ms, 0),
    )


class TestJiffies:
    """jiffies follows the player clock from its last STMt, whatever the stream does."""

    @pytest.fixture
    def now(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        """Freeze the client's clock; bump now[0] to let time pass."""
        clock = [1_000_000.0]
        monkeypatch.setattr("aioslimproto.client.time", Mock(time=lambda: clock[0]))
        return clock

    @pytest.mark.asyncio
    async def test_flush_keeps_player_clock(
        self, live_client: SlimClient, now: list[float]
    ) -> None:
        """A flush (new track or seek) doesn't move the player clock."""
        await live_client._process_stat(_stmt_payload(40_000), received=0.0)  # noqa: SLF001
        now[0] += 0.5
        await live_client.play_url(url=_TRACK_URL, autostart=False, send_flush=True)
        now[0] += 0.25

        assert live_client.jiffies == 40_750

    @pytest.mark.asyncio
    async def test_stream_start_keeps_player_clock(
        self, live_client: SlimClient, now: list[float]
    ) -> None:
        """A stream start (STMs) doesn't move the player clock."""
        await live_client._process_stat(_stmt_payload(40_000), received=0.0)  # noqa: SLF001
        now[0] += 0.8
        await live_client._process_stat(b"STMs" + bytes(47), received=0.0)  # noqa: SLF001
        now[0] += 0.1

        assert live_client.jiffies == 40_900


class TestByeCommand:
    """A BYE! packet must disconnect the client just like reaching EOF does."""

    @pytest.mark.asyncio
    async def test_bye_disconnects_without_eof(self, writer: Mock) -> None:
        """BYE! must end the read loop and disconnect, with no socket EOF."""
        reader = asyncio.StreamReader()
        disconnected = asyncio.Event()

        def callback(_client: SlimClient, event: EventType, *_args: object) -> None:
            if event is EventType.PLAYER_DISCONNECTED:
                disconnected.set()

        slim_client = SlimClient(reader, writer, callback)
        slim_client._connected = True  # noqa: SLF001

        # real players always send a 1-byte reason (0x00 normal, 0x01 upgrade)
        reader.feed_data(_frame(b"BYE!", b"\x00"))

        await asyncio.wait_for(disconnected.wait(), 1)
        await asyncio.wait_for(slim_client._reader_task, 1)  # noqa: SLF001

        assert slim_client.connected is False


class TestSendToLostConnection:
    """A send that finds the socket gone must still report the disconnect."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lost", ["eof", "closing", "fails_on_drain"])
    async def test_send_before_reader_notices_signals_disconnect(
        self, writer: Mock, lost: str
    ) -> None:
        """The player is reported disconnected when a send sees the loss first."""
        reader = asyncio.StreamReader()
        callback = Mock()
        slim_client = SlimClient(reader, writer, callback)
        slim_client._connected = True  # noqa: SLF001
        # the transport hands the loss to the reader before the reader task runs;
        # a failed write reaches it as a broken pipe
        if lost == "eof":
            reader.feed_eof()
        else:
            reader.set_exception(BrokenPipeError())
        if lost == "closing":
            writer.is_closing.return_value = True
        if lost == "fails_on_drain":
            writer.drain.side_effect = BrokenPipeError()

        await slim_client.send_frame(b"vers", b"7.9")
        await asyncio.wait([slim_client._reader_task], timeout=1)  # noqa: SLF001

        assert slim_client.connected is False
        assert call(slim_client, EventType.PLAYER_DISCONNECTED) in callback.mock_calls
        writer.close.assert_called()


class TestRestoreOnHelo:
    """A connecting player gets its volume and power state, even when unchanged."""

    _HELO = bytes([12, 0]) + b"\xaa\xbb\xcc\xdd\xee\xff" + bytes(28)

    async def _connect(self, client: SlimClient, command: bytes) -> list[bytes]:
        """Process a squeezelite HELO; return the payloads sent for command."""
        client.send_frame = AsyncMock()
        await client._process_helo(self._HELO + b"Model=squeezelite,flc")  # noqa: SLF001
        client.disconnect()
        return [
            frame.args[1]
            for frame in client.send_frame.await_args_list
            if frame.args[0] == command
        ]

    @pytest.mark.asyncio
    async def test_helo_sends_default_volume(self, client: SlimClient) -> None:
        """Skipping the unchanged default level must not leave the player silent."""
        audg_payloads = await self._connect(client, b"audg")

        assert len(audg_payloads) == 1
        new_gain = client.volume_control.new_gain()
        assert struct.unpack("!LLBBLL", audg_payloads[0])[4:] == (new_gain, new_gain)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("powered", [True, False])
    async def test_helo_sends_power_state(
        self, client: SlimClient, *, powered: bool
    ) -> None:
        """The player gets the state of initial_power, which power() would skip."""
        client._initial_power = AsyncMock(return_value=powered)  # noqa: SLF001
        aude_payloads = await self._connect(client, b"aude")

        assert aude_payloads == [struct.pack("2B", int(powered), 1)]
        assert client.powered is powered

    @pytest.mark.asyncio
    async def test_helo_asks_initial_power_for_the_player(
        self, client: SlimClient
    ) -> None:
        """initial_power gets the client, with its player_id and model set."""
        seen = []

        async def initial_power(c: SlimClient) -> None:
            seen.append((c.player_id, c.device_model))

        client._initial_power = initial_power  # noqa: SLF001
        await self._connect(client, b"aude")

        assert seen == [("aa:bb:cc:dd:ee:ff", "squeezelite")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("initial_power", [None, AsyncMock(return_value=None)])
    async def test_helo_keeps_the_player_off_without_a_state(
        self, client: SlimClient, initial_power: AsyncMock | None
    ) -> None:
        """Without a state from initial_power the player starts off, as before."""
        client._initial_power = initial_power  # noqa: SLF001
        aude_payloads = await self._connect(client, b"aude")

        assert aude_payloads == [struct.pack("2B", 0, 1)]
        assert client.powered is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("initial", "expected"), [(11, 11), (None, 50)])
    async def test_helo_sends_initial_volume(
        self, writer: Mock, initial: int | None, expected: int
    ) -> None:
        """The first audg carries the consumer's initial volume, else the default."""
        reader = asyncio.StreamReader()
        reader.feed_eof()
        initial_volume = AsyncMock(return_value=initial)
        slim_client = SlimClient(reader, writer, Mock(), initial_volume=initial_volume)

        audg_payloads = await self._connect(slim_client, b"audg")

        initial_volume.assert_awaited_once_with("aa:bb:cc:dd:ee:ff")
        assert slim_client.volume_level == expected
        assert len(audg_payloads) == 1
        new_gain = slim_client.volume_control.new_gain()
        assert struct.unpack("!LLBBLL", audg_payloads[0])[4:] == (new_gain, new_gain)


def _gains(audg_payload: bytes) -> tuple[int, int]:
    """Return the (old, new) left-channel gain of an audg payload."""
    old_gain, _, _, _, new_gain, _ = struct.unpack("!LLBBLL", audg_payload)
    return old_gain, new_gain


class TestMute:
    """Mute sends zero gain, since aude would switch the player's output off."""

    @staticmethod
    def _frames(client: SlimClient, command: bytes) -> list[bytes]:
        """Return the payloads sent for command."""
        send_frame = cast("AsyncMock", client.send_frame)
        return [
            frame.args[1]
            for frame in send_frame.await_args_list
            if frame.args[0] == command
        ]

    @pytest.mark.asyncio
    async def test_mute_sends_zero_gain(self, client: SlimClient) -> None:
        """Muting sends a zero-gain audg and no aude."""
        client.send_frame = AsyncMock()

        await client.mute(True)  # noqa: FBT003

        assert client.muted is True
        assert [_gains(p) for p in self._frames(client, b"audg")] == [(0, 0)]
        assert self._frames(client, b"aude") == []

    @pytest.mark.asyncio
    async def test_unmute_restores_volume(self, client: SlimClient) -> None:
        """Unmuting sends the stored volume's gain again."""
        client.send_frame = AsyncMock()
        await client.mute(True)  # noqa: FBT003

        await client.mute(False)  # noqa: FBT003

        expected = (
            client.volume_control.old_gain(),
            int(client.volume_control.new_gain()),
        )
        assert client.muted is False
        assert _gains(self._frames(client, b"audg")[-1]) == expected

    @pytest.mark.asyncio
    async def test_volume_set_while_muted(self, client: SlimClient) -> None:
        """A volume change while muted stays silent and is applied on unmute."""
        client.send_frame = AsyncMock()
        await client.mute(True)  # noqa: FBT003

        await client.volume_set(20)

        assert client.muted is True
        assert client.volume_level == 20
        assert _gains(self._frames(client, b"audg")[-1]) == (0, 0)

        await client.mute(False)  # noqa: FBT003

        expected = (
            client.volume_control.old_gain(),
            int(client.volume_control.new_gain()),
        )
        assert expected != (0, 0)
        assert _gains(self._frames(client, b"audg")[-1]) == expected


class TestSetdPlayerName:
    """SETD 0 carries the player name, with or without a NUL terminator."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (b"\x00Kitchen\x00", "Kitchen"),  # squeezelite, SqueezeESP32
            (b"\x00Kitchen", "Kitchen"),  # SqueezePlay (Radio/Touch/Controller)
            (b"\x00Kitchen\x00\xff\xff", "Kitchen"),
            (b"\x00K\xfcche\x00", "K�che"),
        ],
    )
    async def test_name_is_parsed(
        self, client: SlimClient, payload: bytes, expected: str
    ) -> None:
        """The name ends at the first NUL, or at the end of the payload."""
        client._process_setd(payload)  # noqa: SLF001

        assert client.name == expected
        client.callback.assert_called_with(
            client, EventType.PLAYER_NAME_RECEIVED, expected
        )

    @pytest.mark.parametrize(
        ("capabilities", "expected"),
        [
            ({"Model": "baby", "ModelName": "Squeezebox Radio"}, "Squeezebox Radio"),
            # no model name to go by: type and id, as before
            ({"Model": "squeezelite"}, "squeezelite: aa:bb:cc:dd:ee:ff"),
        ],
    )
    def test_name_without_setd_is_the_model(
        self, client: SlimClient, capabilities: dict, expected: str
    ) -> None:
        """Without a reported name the player is called by its model, like LMS."""
        client._capabilities = capabilities  # noqa: SLF001
        client._device_type = "squeezelite"  # noqa: SLF001
        client._player_id = "aa:bb:cc:dd:ee:ff"  # noqa: SLF001

        assert client.name == expected


class TestSocketReader:
    """The socket reader handles every complete packet it has buffered."""

    @staticmethod
    async def _read(writer: Mock, data: bytes) -> list[bytes]:
        """Feed data followed by EOF and return the DSCO payloads that were handled."""
        reader = asyncio.StreamReader()
        slim_client = SlimClient(reader, writer, Mock())
        handled: list[bytes] = []
        slim_client._process_dsco = handled.append  # noqa: SLF001
        reader.feed_data(data)
        reader.feed_eof()
        await asyncio.wait_for(slim_client._reader_task, 1)  # noqa: SLF001
        await asyncio.sleep(0)
        return handled

    @pytest.mark.asyncio
    async def test_packets_from_one_read_are_all_handled_in_order(
        self, writer: Mock
    ) -> None:
        """Several packets arriving together are all handled, in arrival order."""
        payloads = [bytes([i]) for i in range(30)]

        handled = await self._read(
            writer, b"".join(_frame(b"DSCO", p) for p in payloads)
        )

        assert handled == payloads

    @pytest.mark.asyncio
    async def test_packet_without_payload_is_handled(self, writer: Mock) -> None:
        """A packet that consists of only its header is handled too."""
        handled = await self._read(writer, _frame(b"DSCO", b""))

        assert handled == [b""]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bye", [_frame(b"BYE!", b""), None])
    async def test_helo_followed_by_disconnect_does_not_connect(
        self, writer: Mock, bye: bytes | None
    ) -> None:
        """A player that is gone right after hello is not reported connected."""
        reader = asyncio.StreamReader()
        callback = Mock()
        slim_client = SlimClient(reader, writer, callback)
        reader.feed_data(_frame(b"HELO", bytes([12, 0]) + bytes(6)))
        if bye:
            reader.feed_data(bye)
        else:
            reader.feed_eof()

        await asyncio.wait_for(slim_client._reader_task, 1)  # noqa: SLF001
        for _ in range(10):
            await asyncio.sleep(0)

        assert not slim_client.connected
        assert call(slim_client, EventType.PLAYER_CONNECTED) not in callback.mock_calls


class TestPositionAcrossPauseAndResume:
    """The position neither steps back at a pause nor jumps forward at a resume."""

    @staticmethod
    def _clock(monkeypatch: pytest.MonkeyPatch, now: float) -> list[float]:
        clock = [now]
        # only the client module sees the fake clock, not the rest of the process
        monkeypatch.setattr(
            "aioslimproto.client.time", SimpleNamespace(time=lambda: clock[0])
        )
        return clock

    @staticmethod
    def _playing(client: SlimClient, *, elapsed_ms: int, reported_at: float) -> None:
        client._state = PlayerState.PLAYING  # noqa: SLF001
        client._elapsed_milliseconds = elapsed_ms  # noqa: SLF001
        client._last_timestamp = reported_at  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_pausing_keeps_the_position_reached_and_it_stays_put(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Seven tenths of a second after the last report, the pause holds it."""
        clock = self._clock(monkeypatch, 100.7)
        self._playing(live_client, elapsed_ms=10_000, reported_at=100.0)
        await live_client.pause()
        assert live_client.state == PlayerState.PAUSED
        assert live_client.elapsed_milliseconds == 10_700
        clock[0] = 105.0
        assert live_client.elapsed_milliseconds == 10_700

    @pytest.mark.asyncio
    async def test_resuming_counts_on_from_the_resume_not_from_before_the_pause(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After a three second pause the position has not moved when play starts."""
        clock = self._clock(monkeypatch, 103.0)
        live_client._state = PlayerState.PAUSED  # noqa: SLF001
        live_client._elapsed_milliseconds = 10_700  # noqa: SLF001
        live_client._last_timestamp = 100.0  # noqa: SLF001
        await live_client.play()
        assert live_client.state == PlayerState.PLAYING
        assert live_client.elapsed_milliseconds == 10_700
        clock[0] = 104.0
        assert live_client.elapsed_milliseconds == 11_700

    @pytest.mark.asyncio
    async def test_a_pause_made_on_the_player_holds_the_position_too(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pause the player started itself holds the position it reports."""
        clock = self._clock(monkeypatch, 100.4)
        self._playing(live_client, elapsed_ms=10_000, reported_at=100.0)
        await live_client._process_stat(_stmp_payload(200_000, 10_350), received=0.0)  # noqa: SLF001
        clock[0] = 108.0
        assert live_client.state == PlayerState.PAUSED
        assert live_client.elapsed_milliseconds == 10_350

    @pytest.mark.asyncio
    async def test_the_pause_confirmation_sets_the_play_point(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The paused position the player reports is the play point's song position."""
        self._clock(monkeypatch, 100.4)
        self._playing(live_client, elapsed_ms=10_000, reported_at=100.0)
        live_client._jiffies_epoch = 0.0  # noqa: SLF001
        live_client.packet_latency = 0.0
        await live_client.pause()
        await live_client._process_stat(_stmp_payload(200_000, 10_350), received=0.0)  # noqa: SLF001
        assert live_client.play_point == pytest.approx((200.0, 189.65, 10.35))

    @pytest.mark.asyncio
    async def test_a_heartbeat_while_paused_keeps_the_paused_position(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A heartbeat during the pause moves the player clock, not the position."""
        self._clock(monkeypatch, 100.4)
        self._playing(live_client, elapsed_ms=10_000, reported_at=100.0)
        live_client._jiffies_epoch = 0.0  # noqa: SLF001
        live_client.packet_latency = 0.0
        await live_client.pause()
        await live_client._process_stat(_stmp_payload(200_000, 10_350), received=0.0)  # noqa: SLF001
        # squeezelite extrapolates its frozen position from a stale status copy
        await live_client._process_stat(_stmt_payload(203_000, 10_440), received=0.0)  # noqa: SLF001
        assert live_client.jiffies == 203_000
        assert live_client.elapsed_milliseconds == 10_350
        assert live_client.play_point is not None
        assert live_client.play_point[2] == pytest.approx(10.35)

    @pytest.mark.asyncio
    async def test_a_heartbeat_after_the_resume_sets_the_position_again(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once the player confirms the resume, its heartbeats report the position."""
        self._clock(monkeypatch, 100.4)
        self._playing(live_client, elapsed_ms=10_000, reported_at=100.0)
        live_client._jiffies_epoch = 0.0  # noqa: SLF001
        live_client.packet_latency = 0.0
        await live_client.pause()
        await live_client._process_stat(_stmp_payload(200_000, 10_350), received=0.0)  # noqa: SLF001
        await live_client._process_stat(b"STMr" + bytes(47), received=0.0)  # noqa: SLF001
        await live_client._process_stat(_stmt_payload(206_000, 11_350), received=0.0)  # noqa: SLF001
        assert live_client.elapsed_milliseconds == 11_350
        assert live_client.play_point is not None
        assert live_client.play_point[2] == pytest.approx(11.35)

    @pytest.mark.asyncio
    async def test_a_pause_during_a_stream_switch_keeps_the_position_at_zero(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pause confirmation still reporting the flushed stream is not shown."""
        self._clock(monkeypatch, 100.4)
        await live_client.play_url(url=_TRACK_URL, autostart=False, send_flush=True)
        await live_client._process_stat(_stmp_payload(200_000, 10_350), received=0.0)  # noqa: SLF001
        assert live_client.elapsed_milliseconds == 0

    @pytest.mark.asyncio
    async def test_a_resume_made_on_the_player_restarts_the_clock(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the player resumed by itself, the position counts on from there."""
        clock = self._clock(monkeypatch, 109.0)
        live_client._state = PlayerState.PAUSED  # noqa: SLF001
        live_client._elapsed_milliseconds = 10_400  # noqa: SLF001
        live_client._last_timestamp = 100.0  # noqa: SLF001
        await live_client._process_stat_stmr(b"")  # noqa: SLF001
        assert live_client.state == PlayerState.PLAYING
        assert live_client.elapsed_milliseconds == 10_400
        clock[0] = 110.0
        assert live_client.elapsed_milliseconds == 11_400

    @pytest.mark.asyncio
    async def test_the_confirmation_of_our_own_resume_does_not_move_the_clock(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """play() already restarted the clock, so the confirmation leaves it alone."""
        clock = self._clock(monkeypatch, 103.0)
        live_client._state = PlayerState.PAUSED  # noqa: SLF001
        live_client._elapsed_milliseconds = 10_700  # noqa: SLF001
        live_client._last_timestamp = 100.0  # noqa: SLF001
        await live_client.play()
        clock[0] = 103.5
        await live_client._process_stat_stmr(b"")  # noqa: SLF001
        assert live_client.elapsed_milliseconds == 11_200

    @pytest.mark.asyncio
    async def test_pausing_while_buffering_leaves_the_reported_position_alone(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing is extrapolated while buffering, so there is nothing to hold."""
        self._clock(monkeypatch, 100.7)
        live_client._state = PlayerState.BUFFERING  # noqa: SLF001
        live_client._elapsed_milliseconds = 4_000  # noqa: SLF001
        await live_client.pause()
        assert live_client.state == PlayerState.PAUSED
        assert live_client.elapsed_milliseconds == 4_000


class TestSqueezePlayVolumeCurve:
    """A player gets the volume curve its own firmware applies."""

    @staticmethod
    def _helo(device_id: int) -> bytes:
        """Build a HELO for a player that reports `device_id`, as a real one does."""
        return bytes([device_id, 0]) + b"\xaa\xbb\xcc\xdd\xee\xff" + bytes(28)

    @staticmethod
    async def _curve(client: SlimClient, device_id: int) -> tuple[int, int, float]:
        """Process a HELO for `device_id`; return the volume parameters it produced."""
        client.send_frame = AsyncMock()
        await client._process_helo(TestSqueezePlayVolumeCurve._helo(device_id))  # noqa: SLF001
        control = client.volume_control
        client.disconnect()
        return control.total_volume_range, control.step_point, control.step_fraction

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("device_id", "what"),
        [
            (9, "SqueezePlay: Radio, Touch, Controller"),
            (10, "Boom"),
            (12, "SqueezePlay software"),
        ],
    )
    async def test_players_whose_firmware_uses_the_boom_table(
        self, client: SlimClient, device_id: int, what: str
    ) -> None:
        """SqueezePlay and Boom firmware map the server's gain via the Boom curve."""
        curve = await self._curve(client, device_id)

        assert curve == (-74, 25, 0.5), what

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("device_id", "what"),
        [
            (100, "SqueezeESP32 with a display"),
            (101, "SqueezeESP32 without a display"),
        ],
    )
    async def test_squeezeesp32_gets_the_curve_lms_drives_it_with(
        self, client: SlimClient, device_id: int, what: str
    ) -> None:
        """SqueezeESP32 gets the SqueezePlay curve, as LMS gives it."""
        curve = await self._curve(client, device_id)

        assert curve == (-74, 25, 0.5), what

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("device_id", "what"),
        [
            (2, "Squeezebox"),
            (4, "Squeezebox2/Classic"),
            (5, "Transporter"),
            (7, "Receiver"),
        ],
    )
    async def test_players_with_the_squeezebox2_curve(
        self, client: SlimClient, device_id: int, what: str
    ) -> None:
        """Pre-SqueezePlay hardware keeps the Squeezebox2 curve."""
        curve = await self._curve(client, device_id)

        assert curve == (-50, -1, 1), what


# far from any real monotonic reading, so the default clock can't pass for it
_SERVER_CLOCK = 5_000_000.0
# every STAT status field distinct; bytes received spans both 32-bit words
_RAW_STATUS = PlayerStatus(
    received=_SERVER_CLOCK,
    jiffies=3_000_000_123,
    elapsed_seconds=42,
    elapsed_milliseconds=42_250,
    bytes_received=5 * 2**32 + 123_456,
    stream_buffer_size=2_097_152,
    stream_buffer_fullness=1_048_000,
    output_buffer_size=3_528_000,
    output_buffer_fullness=1_764_321,
    server_timestamp=0xDEADBEEF,
)


def _full_stmt_payload(status: PlayerStatus) -> bytes:
    """Build an STMt STAT payload that reports every field of status."""
    return b"STMt" + struct.pack(
        "!BBBLLLLHLLLLHLL",
        1,
        2,
        3,
        status.stream_buffer_size,
        status.stream_buffer_fullness,
        status.bytes_received >> 32,
        status.bytes_received & 0xFFFFFFFF,
        77,
        status.jiffies,
        status.output_buffer_size,
        status.output_buffer_fullness,
        status.elapsed_seconds,
        0x1234,
        status.elapsed_milliseconds,
        status.server_timestamp,
    )


class TestStatusRequest:
    """A status request is a strm t whose timestamp the player echoes back."""

    @pytest.mark.asyncio
    async def test_request_status_sends_the_timestamp(
        self, live_client: SlimClient
    ) -> None:
        """The timestamp goes out in the replay gain field of the strm t."""
        await live_client.request_status(0xDEADBEEF)

        live_client._send_strm.assert_awaited_once_with(  # noqa: SLF001
            b"t", autostart=b"0", flags=0, replay_gain=0xDEADBEEF
        )

    @pytest.mark.asyncio
    async def test_heartbeat_requests_the_status_with_its_id(
        self, live_client: SlimClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The periodic heartbeat is a status request stamped with its own id."""
        monkeypatch.setattr("aioslimproto.client.HEARTBEAT_INTERVAL", 0)
        live_client._connected = True  # noqa: SLF001
        live_client._last_heartbeat = 6  # noqa: SLF001
        live_client.display_control.disabled = True
        # one heartbeat, then the player is gone
        live_client._send_strm.side_effect = lambda *_args, **_kwargs: setattr(  # noqa: SLF001
            live_client, "_connected", False
        )

        await asyncio.wait_for(live_client._send_heartbeat(), 1)  # noqa: SLF001

        live_client._send_strm.assert_awaited_once_with(  # noqa: SLF001
            b"t", autostart=b"0", flags=0, replay_gain=7
        )


class TestHeartbeatStatus:
    """The heartbeat event carries the status exactly as the player reported it."""

    @pytest.mark.asyncio
    async def test_status_read_from_the_socket(self, writer: Mock) -> None:
        """Every STAT field arrives unchanged, stamped on the server clock."""
        reader = asyncio.StreamReader()
        handled = asyncio.Event()
        callback = Mock(side_effect=lambda *_args: handled.set())
        slim_client = SlimClient(reader, writer, callback, clock=lambda: _SERVER_CLOCK)

        reader.feed_data(_frame(b"STAT", _full_stmt_payload(_RAW_STATUS)))
        try:
            await asyncio.wait_for(handled.wait(), 1)
        finally:
            slim_client._reader_task.cancel()  # noqa: SLF001

        callback.assert_any_call(slim_client, EventType.PLAYER_HEARTBEAT, _RAW_STATUS)

    @pytest.mark.asyncio
    async def test_status_is_raw_while_awaiting_the_stream_start(
        self, live_client: SlimClient
    ) -> None:
        """A flushed stream's position is reported, but not taken as the position."""
        await live_client.play_url(url=_TRACK_URL, autostart=False, send_flush=True)

        await live_client._process_stat(  # noqa: SLF001
            _full_stmt_payload(_RAW_STATUS), received=_SERVER_CLOCK
        )

        live_client.callback.assert_any_call(
            live_client, EventType.PLAYER_HEARTBEAT, _RAW_STATUS
        )
        assert live_client._elapsed_milliseconds == 0  # noqa: SLF001
        assert live_client._elapsed_seconds == 0  # noqa: SLF001
        assert live_client._jiffies == _RAW_STATUS.jiffies  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_status_is_raw_while_paused(self, live_client: SlimClient) -> None:
        """A paused player's position is reported, but the paused one is kept."""
        live_client._state = PlayerState.PAUSED  # noqa: SLF001
        live_client._elapsed_milliseconds = 10_350  # noqa: SLF001
        live_client._elapsed_seconds = 10  # noqa: SLF001

        await live_client._process_stat(  # noqa: SLF001
            _full_stmt_payload(_RAW_STATUS), received=_SERVER_CLOCK
        )

        live_client.callback.assert_any_call(
            live_client, EventType.PLAYER_HEARTBEAT, _RAW_STATUS
        )
        assert live_client._elapsed_milliseconds == 10_350  # noqa: SLF001
        assert live_client._elapsed_seconds == 10  # noqa: SLF001
        assert live_client._jiffies == _RAW_STATUS.jiffies  # noqa: SLF001


class TestServerClock:
    """Every server time of a client is on the clock it was given."""

    @staticmethod
    def _client(writer: Mock, now: list[float]) -> SlimClient:
        """Create a client on a clock that reads now[0]."""
        reader = asyncio.StreamReader()
        reader.feed_eof()
        slim_client = SlimClient(reader, writer, Mock(), clock=lambda: now[0])
        slim_client.packet_latency = 0.0
        return slim_client

    @pytest.mark.asyncio
    async def test_server_time_follows_the_injected_clock(self, writer: Mock) -> None:
        """server_time() reads the injected clock."""
        now = [_SERVER_CLOCK]
        slim_client = self._client(writer, now)

        assert slim_client.server_time() == _SERVER_CLOCK
        now[0] += 1.5
        assert slim_client.server_time() == _SERVER_CLOCK + 1.5

    @pytest.mark.asyncio
    async def test_server_time_defaults_to_the_monotonic_clock(
        self, writer: Mock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a clock, server time is time.monotonic()."""
        monkeypatch.setattr(
            "aioslimproto.client.time",
            SimpleNamespace(time=lambda: 1.0, monotonic=lambda: 123.25),
        )
        reader = asyncio.StreamReader()
        reader.feed_eof()

        assert SlimClient(reader, writer, Mock()).server_time() == 123.25

    @pytest.mark.asyncio
    async def test_socket_read_maps_the_player_clock_onto_the_injected_clock(
        self, writer: Mock
    ) -> None:
        """A heartbeat read from the socket sets the epoch on the injected clock."""
        reader = asyncio.StreamReader()
        handled = asyncio.Event()
        slim_client = SlimClient(
            reader,
            writer,
            Mock(side_effect=lambda *_args: handled.set()),
            clock=lambda: _SERVER_CLOCK,
        )

        reader.feed_data(_frame(b"STAT", _stmt_payload(40_000)))
        try:
            await asyncio.wait_for(handled.wait(), 1)
        finally:
            slim_client._reader_task.cancel()  # noqa: SLF001

        assert slim_client.jiffies_epoch == _SERVER_CLOCK - 40

    @pytest.mark.asyncio
    async def test_song_position_extrapolates_on_the_injected_clock(
        self, writer: Mock
    ) -> None:
        """A playing player's song position counts on in injected-clock time."""
        now = [_SERVER_CLOCK]
        slim_client = self._client(writer, now)
        slim_client._state = PlayerState.PLAYING  # noqa: SLF001
        slim_client._jiffies_epoch = _SERVER_CLOCK - 10  # noqa: SLF001
        slim_client._jiffies = 10_000  # noqa: SLF001
        slim_client._elapsed_milliseconds = 42_000  # noqa: SLF001
        now[0] += 0.25

        assert slim_client.song_elapsed_seconds == pytest.approx(42.25)


class TestHeadlessSqueezeEsp32:
    """SqueezeESP32 reports device id 101 when it has no display."""

    @pytest.mark.asyncio
    async def test_device_id_101_is_a_squeezeesp32(self, client: SlimClient) -> None:
        """A headless SqueezeESP32 gets its device type and sync deadband."""
        client.send_frame = AsyncMock()

        await client._process_helo(  # noqa: SLF001
            bytes([101, 0]) + b"\xaa\xbb\xcc\xdd\xee\xff" + bytes(28)
        )
        client.disconnect()

        assert client.device_type == "squeezeesp32"
        assert client.min_sync_adjust == 10


class TestPlayerFormats:
    """A player's codecs and max sample rate: as reported, else known for its model."""

    @staticmethod
    async def _connect(
        client: SlimClient, device_id: int, capabilities: bytes = b""
    ) -> None:
        """Process a HELO for `device_id` that ends with `capabilities`."""
        client.send_frame = AsyncMock()
        header = bytes([device_id, 0]) + b"\xaa\xbb\xcc\xdd\xee\xff" + bytes(28)
        await client._process_helo(header + capabilities)  # noqa: SLF001
        client.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("device_id", "what", "codecs", "max_sample_rate"),
        [
            (2, "Squeezebox", ["aif", "pcm", "mp3"], 48000),
            (4, "Squeezebox2/Classic", ["ogg", "flc", "aif", "pcm", "mp3"], 48000),
            (5, "Transporter", ["ogg", "flc", "aif", "pcm", "mp3"], 96000),
            (7, "Receiver", ["ogg", "flc", "aif", "pcm", "mp3"], 48000),
            (10, "Boom", ["ogg", "flc", "aif", "pcm", "mp3"], 48000),
        ],
    )
    async def test_hardware_without_capabilities_gets_the_lms_formats(
        self,
        client: SlimClient,
        device_id: int,
        what: str,
        codecs: list[str],
        max_sample_rate: int,
    ) -> None:
        """Hardware that reports no formats gets those LMS hardcodes for it."""
        await self._connect(client, device_id)

        assert client.supported_codecs == codecs, what
        assert client.max_sample_rate == max_sample_rate, what

    @pytest.mark.asyncio
    async def test_reported_formats_win(self, client: SlimClient) -> None:
        """Codecs and a max sample rate in the HELO replace the known ones."""
        await self._connect(client, 10, b"MaxSampleRate=44100,mp3")

        assert client.supported_codecs == ["mp3"]
        assert int(client.max_sample_rate) == 44100

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("device_id", "capabilities", "codecs", "max_sample_rate"),
        [
            (
                12,
                b"Model=squeezelite,MaxSampleRate=192000,aac,ogg,flc,aif,pcm,mp3",
                ["aac", "ogg", "flc", "aif", "pcm", "mp3"],
                192000,
            ),
            (
                9,
                b"Model=baby,alc,aac,ogg,ogf,flc,aif,pcm,mp3,MaxSampleRate=48000",
                ["alc", "aac", "ogg", "ogf", "flc", "aif", "pcm", "mp3"],
                48000,
            ),
        ],
    )
    async def test_players_with_capabilities_keep_them(
        self,
        client: SlimClient,
        device_id: int,
        capabilities: bytes,
        codecs: list[str],
        max_sample_rate: int,
    ) -> None:
        """Squeezelite and SqueezePlay players get the formats they report."""
        await self._connect(client, device_id, capabilities)

        assert client.supported_codecs == codecs
        assert int(client.max_sample_rate) == max_sample_rate

    @pytest.mark.asyncio
    async def test_unknown_device_gets_the_generic_fallback(
        self, client: SlimClient
    ) -> None:
        """A device type without known formats gets pcm and mp3 up to 96kHz."""
        await self._connect(client, 99)

        assert client.device_type == "unknown device"
        assert client.supported_codecs == ["pcm", "mp3"]
        assert client.max_sample_rate == 96000

    @pytest.mark.asyncio
    async def test_boom_plays_flac_without_a_warning(
        self, live_client: SlimClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The Boom's FLAC support is known, so a FLAC stream raises no warning."""
        await self._connect(live_client, 10)

        with caplog.at_level(logging.WARNING):
            await live_client.play_url(url="http://127.0.0.1:8080/track.flac")

        assert "did not report support" not in caplog.text


def _led_colors(client: SlimClient) -> list[int]:
    """Return the colors of the ledc frames sent, in order."""
    send_frame = cast("AsyncMock", client.send_frame)
    return [
        struct.unpack("!IHHBB", frame.args[1])[0]
        for frame in send_frame.await_args_list
        if frame.args[0] == b"ledc"
    ]


class TestReceiverLed:
    """A Squeezebox Receiver's front LED follows the player state."""

    @pytest.fixture
    def receiver(self, client: SlimClient) -> SlimClient:
        """Return the client as a powered-off Squeezebox Receiver."""
        client._device_type = "receiver"  # noqa: SLF001
        client.send_frame = AsyncMock()
        return client

    @staticmethod
    async def _set(client: SlimClient, state: PlayerState, *, powered: bool) -> None:
        """Change the player state and let the LED update run."""
        client._state = state  # noqa: SLF001
        client._powered = powered  # noqa: SLF001
        client.signal_update()
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_led_follows_state(self, receiver: SlimClient) -> None:
        """Bright white while playing, dim white when on, off when powered off."""
        await self._set(receiver, PlayerState.STOPPED, powered=True)
        await self._set(receiver, PlayerState.PLAYING, powered=True)
        await self._set(receiver, PlayerState.PAUSED, powered=True)
        await self._set(receiver, PlayerState.STOPPED, powered=False)

        assert _led_colors(receiver) == [0x101010, 0xF0F0F0, 0x101010, 0x000000]

    @pytest.mark.asyncio
    async def test_unchanged_color_is_not_resent(self, receiver: SlimClient) -> None:
        """Updates that keep the LED color send no new ledc frame."""
        await self._set(receiver, PlayerState.PLAYING, powered=True)
        await self._set(receiver, PlayerState.BUFFERING, powered=True)
        await self._set(receiver, PlayerState.PLAYING, powered=True)

        assert _led_colors(receiver) == [0xF0F0F0]

    @pytest.mark.asyncio
    async def test_ledc_frame_layout(self, receiver: SlimClient) -> None:
        """The frame is color, on/off time and times (no blinking), transition."""
        await self._set(receiver, PlayerState.PLAYING, powered=True)

        send_frame = cast("AsyncMock", receiver.send_frame)
        send_frame.assert_awaited_once_with(
            b"ledc", b"\x00\xf0\xf0\xf0\x00\x00\x00\x00\x00\x01"
        )

    @pytest.mark.asyncio
    async def test_other_players_get_no_ledc(self, client: SlimClient) -> None:
        """Only the Receiver is sent ledc frames."""
        client._device_type = "squeezelite"  # noqa: SLF001
        client.send_frame = AsyncMock()

        await self._set(client, PlayerState.PLAYING, powered=True)

        assert _led_colors(client) == []

    @pytest.mark.asyncio
    async def test_led_is_set_on_helo(self, client: SlimClient) -> None:
        """A (re)connecting Receiver gets its LED set, even to an unchanged color."""
        client.send_frame = AsyncMock()
        client._led_color = 0x000000  # noqa: SLF001

        await client._process_helo(  # noqa: SLF001
            bytes([7, 0]) + b"\x00\x04\x20\xaa\xbb\xcc" + bytes(28)
        )
        client.disconnect()

        assert client.device_type == "receiver"
        assert _led_colors(client) == [0x000000]
