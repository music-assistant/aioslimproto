"""
Socketclient implementation for SLIMproto client (e.g. Squeezebox).

Large parts of this code are based on code by Doug Winter, all rights reserved.
https://github.com/winjer/squeal/blob/master/src/squeal/net/slimproto.py
"""

from __future__ import annotations

import asyncio
from asyncio import StreamReader, StreamWriter, create_task, timeout
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import datetime
import inspect
import ipaddress
import logging
import socket
import struct
import time
from typing import Any
from urllib.parse import parse_qsl, urlparse

from .const import (
    DEFAULT_MIN_SYNC_ADJUST,
    DEFAULT_PLAY_DELAY,
    DEFAULT_START_DELAY,
    FALLBACK_CODECS,
    FALLBACK_MODEL,
    FALLBACK_SAMPLE_RATE,
    FALLLBACK_FIRMWARE,
    HEARTBEAT_INTERVAL,
    JIFFIES_EPOCH_MAX_ADJUST,
    JIFFIES_EPOCH_MIN_ADJUST,
    JIFFIES_OFFSET_TRACKING_LIST_MIN,
    JIFFIES_OFFSET_TRACKING_LIST_SIZE,
    PACKET_LATENCY,
    RECEIVER_LED_IDLE,
    RECEIVER_LED_OFF,
    RECEIVER_LED_PLAYING,
)
from .display import SlimProtoDisplay
from .errors import UnsupportedContentType
from .models import (
    CODEC_MAPPING,
    DEVICE_TYPE,
    DEVICE_TYPE_CODECS,
    DEVICE_TYPE_MAX_SAMPLE_RATE,
    FORMAT_BYTE,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_SIZE,
    SQUEEZEPLAY_VOLUME_PLAYER_TYPES,
    ButtonCode,
    EventType,
    MediaDetails,
    MediaMetadata,
    PlayerState,
    PlayerStatus,
    Preset,
    RemoteCode,
    TransitionType,
    VisualisationType,
    min_sync_adjust_for,
)
from .util import parse_capabilities, parse_headers, parse_status
from .volume import SlimProtoVolume

# ruff: noqa: ARG002,FBT001,FBT002,RUF006


class SlimClient:
    """SLIMProto socket client."""

    def __init__(
        self,
        reader: StreamReader,
        writer: StreamWriter,
        callback: Callable[[SlimClient, EventType, Any], None],
        clock: Callable[[], float] | None = None,
        initial_volume: Callable[[str], Awaitable[int | None]] | None = None,
        initial_power: Callable[[SlimClient], Awaitable[bool | None]] | None = None,
    ) -> None:
        """
        Initialize the socket client.

        :param reader: The stream reader of the player connection.
        :param writer: The stream writer of the player connection.
        :param callback: Called with this client, the event type and its data.
        :param clock: Returns the current server time in seconds; every server time
            of this client is on this clock. Defaults to ``time.monotonic``.
        :param initial_volume: Returns the volume the player starts at, by player id,
            or None for the default.
        :param initial_power: Returns the power state the player starts in, given this
            client once its player id and device model are known, or None for the
            default (off). An application can restore the last state with it, as LMS
            does (on for a player it does not know).
        """
        self.callback = callback
        self._clock = clock or time.monotonic
        self._initial_volume = initial_volume
        self._initial_power = initial_power
        self.logger = logging.getLogger(__name__)
        self.volume_control = SlimProtoVolume()
        self.display_control = SlimProtoDisplay(self)
        # extra_data is used by the cli to exchange data
        # it will be sent as-is in in the players data
        self.extra_data: dict[str, Any] = {
            "can_seek": 0,
            "digital_volume_control": 1,
            "playlist_timestamp": int(time.time()),
            "playlist repeat": 0,
            "playlist shuffle": 0,
            "playlist mode": "off",
            "rate": 1,
            "seq_no": 0,
            "sleep": 0,
            "will_sleep_in": 0,
            "uuid": None,
        }
        self._reader = reader
        self._writer = writer
        self._player_id: str = ""
        self._device_type: str = ""
        self._capabilities: dict[str, str] = {}
        self._device_name: str = ""
        self._powered: bool = False
        self._muted: bool = False
        # the alarm the player keeps itself; None is sent as "no alarm"
        self._alarm: dict[str, Any] | None = None
        self._state = PlayerState.STOPPED
        # last color sent to a Squeezebox Receiver's front LED
        self._led_color: int | None = None
        self._jiffies: int = 0
        # when _jiffies was reported; kept apart from _last_timestamp, which is
        # also reset when a stream is flushed or started
        self._jiffies_timestamp: float = 0
        self._last_timestamp: float = 0
        self._elapsed_milliseconds: float = 0
        # reported whole-second counter from the same STMt status; kept alongside the
        # millisecond field to replicate LMS (Squeezebox2::playPoint reconciles the two)
        self._elapsed_seconds: float = 0
        # set while a new stream is requested but not yet started (STMs); used to
        # ignore trailing STMt heartbeats of the flushed stream so elapsed_time
        # doesn't keep reporting the previous position (e.g. right after a seek)
        self._awaiting_stream_start: bool = False
        # the streams (strm-s) the player has not answered with an STMc yet; it sends
        # the RESP of a stream only after that stream's STMc, so a RESP that arrives
        # while one is open is stale
        self._unconfirmed_streams: int = 0
        # the stale RESP guard only applies to players known to send STMc
        self._stmc_seen: bool = False
        # set once the current stream's STMc arrived; any end of stream (DSCO)
        # reported before that belongs to an earlier stream
        self._stream_stmc: bool = False
        # set while the player's output plays nothing (after a flush or STMu, until
        # STMs), so a stream that ends before playback started must be unpaused
        self._output_idle: bool = True
        self._current_media: MediaDetails | None = None
        self._buffering_media: MediaDetails | None = None
        self._next_media: MediaDetails | None = None
        # set when STMd arrives with nothing enqueued; a track enqueued afterwards
        # can then start immediately (gapless) instead of waiting for STMu
        self._decoder_ready: bool = False
        self._connected: bool = False
        self._last_heartbeat = 0
        self._auto_play: bool = False
        # set while the current stream was started without autostart behind a paused
        # track: the output plays it once resumed, so its buffer ready is no start
        self._start_held: bool = False
        self._reader_task = create_task(self._socket_reader())
        self._heartbeat_task: asyncio.Task | None = None
        self._presets: list[Preset] = []
        # --- LMS-compatible sync state -----------------------------------
        # mapping between the player's 1kHz jiffies clock and server time
        self._jiffies_epoch: float | None = None
        self._jiffies_offset_list: list[float] = []
        # note: LMS's "weighted" play points for SB1/SliMP3 are not implemented
        # per-player sync tuning (LMS prefs, in milliseconds)
        self.start_delay: int = DEFAULT_START_DELAY
        self.play_delay: int = DEFAULT_PLAY_DELAY
        self.min_sync_adjust: int = DEFAULT_MIN_SYNC_ADJUST
        self.maintain_sync: bool = True
        self.packet_latency: float = PACKET_LATENCY

    def disconnect(self) -> None:
        """Disconnect and/or cleanup socket client."""
        if not self._connected:
            return  # Already disconnected
        self._connected = False
        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
        if self._heartbeat_task and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()

        if self._writer.can_write_eof():
            with suppress(OSError):
                self._writer.write_eof()
        if not self._writer.is_closing():
            self._writer.close()
        # Schedule async cleanup for proper resource release
        asyncio.create_task(self._async_cleanup())

    async def _async_cleanup(self) -> None:
        """Perform async cleanup of resources."""
        # Wait for cancelled tasks to complete
        if self._reader_task and not self._reader_task.done():
            with suppress(asyncio.CancelledError):
                await self._reader_task
        if self._heartbeat_task and not self._heartbeat_task.done():
            with suppress(asyncio.CancelledError):
                await self._heartbeat_task
        # Wait for writer to close properly
        with suppress(Exception):
            await self._writer.wait_closed()

    async def configure_display(
        self,
        width: int | None = None,
        visualisation: VisualisationType | None = None,
        disabled: bool | None = None,
    ) -> None:
        """Configure display settings for this client (optional feature)."""
        if width is not None:
            self.display_control.width = width
        if visualisation is not None:
            self.display_control.visualisation_type = visualisation
        if disabled is not None:
            self.display_control.disabled = disabled
        await self._render_display()

    @property
    def connected(self) -> bool:
        """Return connection state of the socket."""
        return self._connected

    @property
    def player_id(self) -> str:
        """Return mac address of the player (used as player id)."""
        return self._player_id

    @property
    def device_type(self) -> str:
        """Return device type of the player."""
        return self._device_type

    @property
    def device_model(self) -> str:
        """Return device model of the player."""
        return self._capabilities.get(
            "ModelName",
            self._capabilities.get("Model", FALLBACK_MODEL),
        )

    @property
    def max_sample_rate(self) -> int:
        """Return max sample rate supported by the player."""
        return self._capabilities.get(
            "MaxSampleRate",
            DEVICE_TYPE_MAX_SAMPLE_RATE.get(self._device_type, FALLBACK_SAMPLE_RATE),
        )

    @property
    def supported_codecs(self) -> list[str]:
        """Return supported codecs by the player."""
        return self._capabilities.get(
            "SupportedCodecs",
            DEVICE_TYPE_CODECS.get(self._device_type, FALLBACK_CODECS),
        )

    @property
    def firmware(self) -> str:
        """Return firmware version string for the player."""
        return self._capabilities.get("Firmware", FALLLBACK_FIRMWARE)

    @property
    def device_address(self) -> str:
        """Return device IP address of the player."""
        dev_address = self._writer.get_extra_info("peername")
        return dev_address[0] if dev_address else ""

    @property
    def name(self) -> str:
        """Return name of the player."""
        if self._device_name:
            return self._device_name
        # like LMS (_makeDefaultName), a player without a name is called by its model
        if model_name := self._capabilities.get("ModelName"):
            return model_name
        return f"{self.device_type}: {self.player_id}"

    @property
    def volume_level(self) -> int:
        """Return current volume level of player."""
        return self.volume_control.volume

    @property
    def powered(self) -> bool:
        """Return current power state of player."""
        return self._powered

    @property
    def muted(self) -> bool:
        """Return current mute state of player."""
        return self._muted

    @property
    def state(self) -> PlayerState:
        """Return current state of player."""
        return self._state

    @property
    def elapsed_seconds(self) -> float:
        """Return elapsed_time of current playing track in (fractions of) seconds."""
        return self.elapsed_milliseconds / 1000

    @property
    def elapsed_milliseconds(self) -> int:
        """Return (realtime) elapsed time of current playing media in milliseconds."""
        if self.state != PlayerState.PLAYING:
            return self._elapsed_milliseconds
        # if the player is playing we return a very accurate timestamp
        # which in turn can be used by consumers to sync players etc.
        return self._elapsed_milliseconds + int(
            (time.time() - self._last_timestamp) * 1000,
        )

    @property
    def jiffies(self) -> int:
        """Return (realtime) epoch timestamp from player."""
        return self._jiffies + int((time.time() - self._jiffies_timestamp) * 1000)

    # ------------------------------------------------------------------
    # LMS-compatible clock mapping and play points
    # (port of Slim::Player::Player / Slim::Player::Squeezebox2)
    # ------------------------------------------------------------------

    @property
    def tics_per_sec(self) -> int:
        """Return the player's jiffies clock rate (1kHz)."""
        return 1000

    def server_time(self) -> float:
        """Return the current time on the server clock, in seconds."""
        return self._clock()

    @property
    def jiffies_epoch(self) -> float:
        """Return the offset mapping player jiffies to server time (seconds)."""
        return self._jiffies_epoch or 0.0

    def track_jiffies_epoch(self, jiffies: int, timestamp: float) -> None:
        """
        Track the offset between the player jiffies clock and server time.

        Direct port of Slim::Player::Player::trackJiffiesEpoch: it keeps the
        smallest observed offset (least queueing delay) and slowly nudges the
        epoch to follow clock drift.

        :param jiffies: The player clock value reported in a status message.
        :param timestamp: When that message arrived, in server time (seconds).
        """
        jiffies_time = jiffies / self.tics_per_sec
        offset = timestamp - jiffies_time
        epoch = self._jiffies_epoch

        # first sample, better estimate or wrap-around
        if epoch is None or offset < epoch or offset - epoch > 50:
            epoch = offset
            self._jiffies_epoch = epoch

        diff = offset - epoch
        offsets = self._jiffies_offset_list
        offsets.insert(0, diff)
        if len(offsets) > JIFFIES_OFFSET_TRACKING_LIST_SIZE:
            offsets.pop()

        if diff > 0.001 and len(offsets) >= JIFFIES_OFFSET_TRACKING_LIST_MIN:
            min_diff = min(offsets)
            if min_diff > JIFFIES_EPOCH_MIN_ADJUST:
                if (
                    min_diff > JIFFIES_EPOCH_MAX_ADJUST
                    and len(offsets) < JIFFIES_OFFSET_TRACKING_LIST_SIZE
                ):
                    # wait until we have a full list before a larger jump
                    return
                self._jiffies_epoch = epoch + min_diff
                offsets.clear()

    def jiffies_to_timestamp(self, jiffies: int) -> float:
        """Translate a player jiffies value into server time (seconds)."""
        return self.jiffies_epoch + jiffies / self.tics_per_sec - self.packet_latency

    @property
    def play_point(self) -> tuple[float, float, float] | None:
        """
        Return the play point (status time, apparent start, song elapsed).

        Port of Slim::Player::Squeezebox2::playPoint. The apparent stream start
        time normalizes away per-player buffer/decoder differences, so two
        players that are in sync share the same value. The song elapsed time is
        used to align a group resume (see :meth:`SyncGroup.resume`).
        Status time and apparent start are in server time (seconds).
        """
        if self._jiffies_epoch is None or not self._elapsed_milliseconds:
            return None
        status_time = self.jiffies_to_timestamp(self._jiffies)
        elapsed_ms = self._elapsed_milliseconds
        # Replicates LMS Squeezebox2::playPoint: the two independent STMt status
        # fields (elapsed_milliseconds and elapsed_seconds) can transiently disagree,
        # so trust the seconds counter for the whole part and the ms field only for
        # the sub-second fraction.
        song_elapsed = elapsed_ms / 1000
        if song_elapsed < self._elapsed_seconds:
            song_elapsed = self._elapsed_seconds + (elapsed_ms % 1000) / 1000
        return (status_time, status_time - elapsed_ms / 1000, song_elapsed)

    @property
    def song_elapsed_seconds(self) -> float:
        """Return the extrapolated song position in seconds, or 0 while stopped.

        Port of ``Slim::Player::Squeezebox2::songElapsedSeconds``: it reconciles the
        two independent STMt status fields (elapsed_milliseconds and elapsed_seconds)
        and, while the player is playing, extrapolates the reported position to the
        current instant. LMS uses this clock for the resume point (``resumeTime``),
        whereas :attr:`play_point` deliberately stays on the reported value.
        """
        elapsed_ms = self._elapsed_milliseconds
        if self._state == PlayerState.STOPPED or (
            not elapsed_ms and not self._elapsed_seconds
        ):
            return 0.0
        song_elapsed = elapsed_ms / 1000
        if song_elapsed < self._elapsed_seconds:
            song_elapsed = self._elapsed_seconds + (elapsed_ms % 1000) / 1000
        if self._state == PlayerState.PLAYING and self._jiffies_epoch is not None:
            # extrapolate to "now" using the jiffies -> server-time mapping
            time_diff = self._clock() - self.jiffies_to_timestamp(self._jiffies)
            if time_diff > 0:
                song_elapsed += time_diff
        return song_elapsed

    @property
    def can_skip_ahead(self) -> bool:
        """Return if this player supports the strm 'a' (skip ahead) command.

        Always True here; LMS gates this on the player's skipAhead capability
        (SB1/SliMP3 return False), which is not implemented.
        """
        return True

    @property
    def can_pause_for(self) -> bool:
        """Return if this player supports the strm 'p' (pause interval) command.

        Always True here; LMS gates this on the player's pauseForInterval
        capability (SB1 cannot reliably pause), which is not implemented.
        """
        return True

    async def start_at(self, server_time: float) -> None:
        """
        Unpause the player so it starts at the given server time.

        :param server_time: The start instant, in server time (seconds).
        """
        if self._jiffies_epoch is None:
            # No STMt has set the clock epoch yet; a silent no-op would strand the
            # player (it never unpauses). Fall back to a plain unpause (strm u),
            # matching LMS resume() without a start time.
            self.logger.warning(
                "start_at called before the jiffies epoch was known; "
                "falling back to a plain unpause"
            )
            await self.unpause_at(0)
            return
        interval = int((server_time - self._jiffies_epoch) * self.tics_per_sec)
        # jiffies is a 32-bit counter that wraps, so the target wraps with it
        await self.unpause_at(max(0, interval) & 0xFFFFFFFF)

    @property
    def current_url(self) -> str | None:
        """Return currently playing url.

        NOTE: Deprecated, use current_media instead.
        """
        return self.current_media.url if self.current_media else None

    @property
    def current_media(self) -> MediaDetails | None:
        """Return the playing media, or the stream that replaces a flushed one."""
        return self._current_media or self._buffering_media

    @property
    def next_media(self) -> MediaDetails | None:
        """Return the next/enqueued media(details), if any."""
        return self._next_media

    @property
    def presets(self) -> list[Preset]:
        """Get/set the player presets."""
        return self._presets

    @presets.setter
    def presets(self, presets: list[Preset]) -> None:
        """Get/set the player presets."""
        self._presets = presets[:9]
        self.callback(self, EventType.PLAYER_PRESETS_UPDATED)

    async def stop(self) -> None:
        """Send stop command to player."""
        # invalidate any pre-enqueued track so a late STMu can't resume playback
        self._next_media = None
        self._decoder_ready = False
        self._output_idle = True
        if self._state == PlayerState.STOPPED:
            return
        await self._send_strm(b"q", flags=0)
        # some players do not update their state by event so we force it here
        self._state = PlayerState.STOPPED
        self.signal_update()
        await self._render_display("playback_stop")

    async def play(self) -> None:
        """Send play/unpause command to player."""
        if self._state != PlayerState.PAUSED:
            return
        # restart the clock before the send so an STMr arriving meanwhile
        # is not taken for a resume the player made itself
        self._last_timestamp = time.time()
        # some players do not update their state by event so we force it here
        self._state = PlayerState.PLAYING
        try:
            await self._send_strm(b"u", flags=0)
        except BaseException:
            self._state = PlayerState.PAUSED
            raise
        self.signal_update()

    async def pause(self) -> None:
        """Send pause command to player."""
        if self._state not in (PlayerState.PLAYING, PlayerState.BUFFERING):
            return
        await self._send_strm(b"p")
        self._hold_elapsed()
        # some players do not update their state by event so we force it here
        self._state = PlayerState.PAUSED
        self.signal_update()

    async def toggle_pause(self) -> None:
        """Toggle play/pause command."""
        if self.state == PlayerState.PLAYING:
            await self.pause()
        else:
            await self.play()

    async def power(self, powered: bool = True) -> None:
        """Send power command to player."""
        if self.powered == powered:
            return
        if not powered:
            await self.stop()
        await self._send_power(powered)
        self._powered = powered
        self.signal_update()
        await self._render_display()

    async def toggle_power(self) -> None:
        """Toggle power command."""
        await self.power(not self.powered)

    def set_alarm(
        self,
        *,
        next_at: int,
        repeat: bool = True,
        days: str = "1111111",
        snooze_seconds: int = 540,
        timeout_seconds: int = 3600,
    ) -> None:
        """Set the alarm this player keeps for itself.

        A SqueezePlay player (Radio, Touch, Controller, Boom) runs its own alarm: an RTC
        timer it arms itself, snooze, a weekday mask and a fallback tone when no audio
        arrives. All it needs is the next time and the mask, which travel in the player
        status document, see ``alarm_fields()``.

        :param next_at: Unix time of the next alarm, in seconds; must lie in the
            future, a player ignores an alarm in the past.
        :param repeat: Let the player re-arm the next matching day by itself.
        :param days: Seven characters, Sunday first, ``1`` for a day it rings.
        :param snooze_seconds: How long the player snoozes when snooze is pressed.
        :param timeout_seconds: When the player silences an alarm nobody dismissed.
        """
        if len(days) != 7 or set(days) - {"0", "1"}:
            msg = f"days must be seven characters of 0 or 1, got {days!r}"
            raise ValueError(msg)
        if snooze_seconds < 0 or timeout_seconds < 0:
            msg = "snooze_seconds and timeout_seconds must not be negative"
            raise ValueError(msg)
        self._alarm = {
            "alarm_state": "set",
            "alarm_version": 2,
            # both spellings: pre-2 code reads alarm_next, version 2 reads alarm_next2
            "alarm_next": next_at,
            "alarm_next2": next_at,
            "alarm_repeat": int(repeat),
            "alarm_days": days,
            "alarm_snooze_seconds": snooze_seconds,
            "alarm_timeout_seconds": timeout_seconds,
        }
        self.signal_update()

    def clear_alarm(self) -> None:
        """Clear the alarm this player keeps for itself.

        The keys stay in the status document with ``alarm_state`` ``none``: that is what
        disarms a player that is already armed, so the document keeps carrying it.
        """
        self._alarm = None
        self.signal_update()

    @property
    def alarm(self) -> dict[str, Any] | None:
        """Return the alarm this player keeps for itself, None when it has none.

        The alarm outlives the connection that set it (the player keeps it in its own
        RTC), so the server hands it to the client of a reconnecting player, see
        ``restore_alarm``.
        """
        return None if self._alarm is None else dict(self._alarm)

    def restore_alarm(self, alarm: dict[str, Any] | None) -> None:
        """Take over the alarm of a previous connection of this player.

        A client is created per connection, so without this the status document of the
        new connection would carry ``alarm_state`` ``none`` and disarm an alarm the
        player was keeping through a Wi-Fi drop or a server restart.

        :param alarm: The alarm that connection was given, as ``alarm`` reports it.
        """
        self._alarm = None if alarm is None else dict(alarm)

    def alarm_fields(self) -> dict[str, Any]:
        """Return the alarm keys for the player status document.

        :returns: ``alarm_state`` and, with an alarm set, its time, version, repeat and
            weekday mask; snooze and timeout always, as a player reads them together.
        """
        if self._alarm is None:
            return {
                "alarm_state": "none",
                "alarm_snooze_seconds": 540,
                "alarm_timeout_seconds": 3600,
            }
        return dict(self._alarm)

    async def volume_set(self, volume_level: int) -> None:
        """Send new volume level command to player."""
        if volume_level == self.volume_control.volume:
            return
        self.volume_control.volume = volume_level
        await self._send_gain()
        self.signal_update()
        await self._render_display("show_volume")

    async def volume_up(self) -> None:
        """Send volume up command to player."""
        self.volume_control.increment()
        await self._send_gain()
        self.signal_update()
        await self._render_display("show_volume")

    async def volume_down(self) -> None:
        """Send volume down command to player."""
        self.volume_control.decrement()
        await self._send_gain()
        self.signal_update()
        await self._render_display("show_volume")

    async def mute(self, muted: bool = False) -> None:
        """Mute or unmute the player; volume changes while muted apply on unmute."""
        if self._muted == muted:
            return
        self._muted = muted
        await self._send_gain()
        self.signal_update()

    async def next(self) -> None:
        """Play next URL on the player (if a next url is enqueued)."""
        if not self._next_media:
            return
        await self.play_url(
            url=self._next_media.url,
            mime_type=self._next_media.mime_type,
            metadata=self._next_media.metadata,
            enqueue=False,
            autostart=True,
            send_flush=True,
            stream_threshold=self._next_media.stream_threshold,
            output_threshold=self._next_media.output_threshold,
        )

    async def play_url(  # noqa: PLR0915
        self,
        url: str,
        mime_type: str | None = None,
        metadata: MediaMetadata | None = None,
        transition: TransitionType = TransitionType.NONE,
        transition_duration: int = 0,
        enqueue: bool = False,
        autostart: bool = True,
        send_flush: bool = True,
        stream_threshold: int = 200,
        output_threshold: int = 20,
    ) -> None:
        """
        Request player to start playing a single url.

        Parameters:
        - url: the (http) URL to the media that needs to be played.
        - mime_type: optionally provide the mimetype,
          will be derived from url if omitted.
        - metadata: optionally provide metadata of the url that is going to be played.
        - transition: optionally specify a transition, such as fade-in.
        - transition_duration: optionally specify a transition duration.
        - enqueue: enqueue this url to play after the current URL finished.
        - autostart: advanced option to not auto start playback,
          but wait for the buffer to be full.
        - send_flush: advanced option to flush the buffer before playback,
          ignored when enqueuing.
        - stream_threshold: advanced option to set how much stream data (in KB, 0-255)
          the player buffers before it autostarts or reports the buffer ready.
        - output_threshold: advanced option to set how much decoded audio
          (in tenths of a second, 0-255) the player buffers before playback starts.
        """
        self.logger.debug("play url (enqueue: %s): %s", enqueue, url)

        if not url.startswith("http"):
            raise UnsupportedContentType(f"Invalid URL: {url}")  # noqa: TRY003

        send_flush = send_flush and not enqueue
        if not enqueue or self._decoder_ready:
            # a new stream replaces the current one: until its STMc, a reported
            # end of stream is the current one's
            self._stream_stmc = False
        if send_flush:
            self._output_idle = True
            # flush buffers before playback of a new track
            await self._send_strm(b"f", autostart=b"0")
            await self._send_strm(b"q", flags=0)
            # as in LMS, a flushed track is over: the new stream is current
            self._current_media = None
            self._next_media = None
            # the flushed stream's position no longer applies; reset the elapsed
            # baseline and ignore the flushed stream's trailing STMt heartbeats
            # until the new stream starts (STMs), so we don't report the old
            # position (e.g. right after a seek)
            self._elapsed_milliseconds = 0
            self._elapsed_seconds = 0
            self._last_timestamp = time.time()
            self._awaiting_stream_start = True

        media_details = MediaDetails(
            url=url,
            mime_type=mime_type,
            metadata=metadata or {},
            transition=transition,
            transition_duration=transition_duration,
            stream_threshold=stream_threshold,
            output_threshold=output_threshold,
        )
        if enqueue:
            if not self._decoder_ready:
                self._next_media = media_details
                self.extra_data["playlist_timestamp"] = int(time.time())
                self.signal_update()
                return
            # the decoder already reported ready (STMd) before this enqueue arrived;
            # start the track now to keep the handoff gapless instead of waiting
            # for STMu (end of playback), which would leave an audible gap
            self.logger.debug("decoder already ready - starting enqueued url now")
            if self._state == PlayerState.PAUSED:
                # a paused player only plays on when resumed
                autostart = False
        self._decoder_ready = False
        self._buffering_media = media_details
        self.extra_data["playlist_timestamp"] = int(time.time())
        self.signal_update()
        # power on if we're not already powered
        if not self._powered:
            await self.power(powered=True)
        # a gapless handoff queues the stream behind the current track, which keeps
        # playing (or stays paused) until the new stream starts (STMs)
        if send_flush or self._state == PlayerState.STOPPED:
            self._state = PlayerState.BUFFERING

        # extract host and port from uri
        parsed_uri = urlparse(url)
        scheme = parsed_uri.scheme
        host = parsed_uri.hostname
        port = parsed_uri.port
        path = parsed_uri.path
        if parsed_uri.query:
            path += f"?{parsed_uri.query}"

        ipaddr = socket.gethostbyname(host)

        if port is None and scheme == "https":
            port = 443
        elif port is None:
            port = 80

        if scheme == "https" and not self._capabilities.get("CanHTTPS"):
            # most stream urls are available on HTTP too, try to use that instead
            self.logger.warning(
                "HTTPS stream requested but player does not support HTTPS, "
                "trying HTTP instead but playback may fail.",
            )
            self._buffering_media.url = url.replace("https", "http")
            scheme = "http"
            port = 80

        if mime_type is None:
            # try to get the audio format from file extension
            for ext in (url[-3:], url.rsplit(".", maxsplit=1)[-1]):
                mime = f"audio/{ext}"
                if mime in CODEC_MAPPING:
                    mime_type = mime
                    break

        codec_details = self._parse_codc(mime_type) if mime_type else b"?????"

        if port not in (80, 443, "80", "443"):
            host += f":{port}"
        httpreq = (
            b"GET %s HTTP/1.0\r\n"
            b"Host: %s\r\n"
            b"Connection: close\r\n"
            b"Accept: */*\r\n"
            b"Cache-Control: no-cache\r\n"
            b"User-Agent: VLC/3.0.9 LibVLC/3.0.9\r\n"
            b"Range: bytes=0-\r\n"
            b"\r\n" % (path.encode(), host.encode())
        )
        self._auto_play = autostart
        self._start_held = not autostart and self._state == PlayerState.PAUSED
        self._unconfirmed_streams += 1
        self._stream_stmc = False
        await self._send_strm(
            command=b"s",
            codec_details=codec_details,
            # the player holds the body back until our cont, so the codc sent on
            # its RESP lands first (a codc re-opens the decoder, dropping its buffer)
            autostart=b"3" if autostart else b"2",
            server_port=port,
            server_ip=int(ipaddress.ip_address(ipaddr)),
            threshold=stream_threshold,
            output_threshold=output_threshold,
            trans_duration=transition_duration,
            trans_type=transition.value,
            flags=0x20 if scheme == "https" else 0x00,
            httpreq=httpreq,
        )

    async def update_metadata(self, metadata: MediaMetadata) -> None:
        """
        Replace the metadata of the stream that was requested last.

        That is the stream that is about to play, else the one that plays. For a
        stream that plays on while what it carries changes, such as a radio station
        or one stream of several tracks.

        :param metadata: The metadata of what the stream carries from now on.
        """
        media = self._buffering_media or self._current_media
        if media is None or media.metadata == metadata:
            return
        media.metadata = metadata
        self.extra_data["playlist_timestamp"] = int(time.time())
        self.signal_update()
        await self._render_display()

    async def clear_media(self) -> None:
        """
        Forget the media of the player: it shows and reports none from then on.

        For a stream that is over for the server while the player did not report its
        end, such as one that is stopped: a stop alone keeps the media that played.
        """
        if not (self._current_media or self._buffering_media or self._next_media):
            return
        self._current_media = None
        self._buffering_media = None
        self._next_media = None
        self.extra_data["playlist_timestamp"] = int(time.time())
        self.signal_update()
        await self._render_display()

    async def pause_for(self, millis: int) -> None:
        """Handle pause for x amount of time to help with syncing."""
        # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#u.2C_p.2C_a_.26_t_commands_and_replay_gain_field§
        await self._send_strm(b"p", replay_gain=millis)

    async def skip_over(self, millis: int) -> None:
        """Handle skip for x amount of time to help with syncing."""
        # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#u.2C_p.2C_a_.26_t_commands_and_replay_gain_field
        await self._send_strm(b"a", replay_gain=millis)

    async def unpause_at(self, timestamp: int) -> None:
        """Unpause at given timestamp to help with syncing."""
        # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#u.2C_p.2C_a_.26_t_commands_and_replay_gain_field
        await self._send_strm(b"u", replay_gain=timestamp)

    async def request_status(self, timestamp: int = 0) -> None:
        """
        Request the player to report its status (strm t).

        The player answers with a status that is emitted as a ``PLAYER_HEARTBEAT``
        event carrying a :class:`PlayerStatus`.

        :param timestamp: Unsigned 32-bit value the player echoes back in
            :attr:`PlayerStatus.server_timestamp`, to match a reply to its request.
            A status the player sends unasked carries 0 and the periodic heartbeat
            counts up from 1, so use values apart from those to recognise a reply.
        """
        # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#u.2C_p.2C_a_.26_t_commands_and_replay_gain_field
        await self._send_strm(b"t", autostart=b"0", flags=0, replay_gain=timestamp)

    def signal_update(self) -> None:
        """Signal a player updated event to listeners."""
        if (
            self._device_type == "receiver"
            and self._led_color != self._receiver_led_color()
        ):
            asyncio.create_task(self._update_receiver_led())
        self.callback(self, EventType.PLAYER_UPDATED)

    async def send_frame(self, command: bytes, data: bytes) -> None:
        """Send (raw) command to Squeeze player."""
        # the reader signals a lost connection; disconnect() here would cancel it first
        if self._reader.at_eof() or self._writer.is_closing():
            self.logger.debug("Socket is disconnected.")
            return
        packet = struct.pack("!H", len(data) + 4) + command + data
        with suppress(ConnectionError):
            self._writer.write(packet)
            await self._writer.drain()

    def _receiver_led_color(self) -> int:
        """Return the Receiver's front LED color for the current player state."""
        if not self.powered:
            return RECEIVER_LED_OFF
        if self._state in (
            PlayerState.PLAYING,
            PlayerState.BUFFERING,
            PlayerState.BUFFER_READY,
        ):
            return RECEIVER_LED_PLAYING
        return RECEIVER_LED_IDLE

    async def _update_receiver_led(self) -> None:
        """Send the Receiver's front LED color if it changed."""
        color = self._receiver_led_color()
        if color == self._led_color:
            return
        self._led_color = color
        # color, on time, off time (0: no blinking), times, transition
        await self.send_frame(b"ledc", struct.pack("!IHHBB", color, 0, 0, 0, 1))

    async def _render_display(self, action: str | None = None) -> None:
        """Set display based on the current state."""
        if self.display_control.disabled:
            return
        # set display brightness based on power state
        await self.display_control.set_brightness(4 if self.powered else 1)

        # set the visualization on playback start/stop
        if action == "playback_start":
            await self.display_control.set_visualization(True)
        elif action == "playback_stop":
            # clear screen entirely on playback stop
            await self.display_control.clear()
            await self.display_control.set_visualization(False)

        # temporary volume display
        if action == "show_volume":
            volume_str = f"VOLUME {self.volume_level}"
            await self.display_control.set_lines(fullscreen=volume_str)
        # temporary paused state display
        elif self.state == PlayerState.PAUSED:
            await self.display_control.set_lines(fullscreen="PAUSED")
        # metadata while playing
        elif self.powered and self.current_media:
            first_line = self.state.value
            second_line = self.current_media.url
            if artist := self.current_media.metadata.get("artist"):
                first_line = artist
            if title := self.current_media.metadata.get("title"):
                second_line = title
            await self.display_control.set_lines(first_line, second_line)
        # player off/idle: show clock
        else:
            time_str = datetime.now().strftime("%X")  # noqa: DTZ005
            # display clock in local time format without seconds
            if len(time_str.split(":")) > 2:
                time_str = time_str[:-3]
            await self.display_control.set_lines(fullscreen=time_str)

    async def _send_heartbeat(self) -> None:
        """Send periodic heartbeat message to player."""
        while self.connected:
            self._last_heartbeat = heartbeat_id = self._last_heartbeat + 1
            await self.request_status(heartbeat_id)
            # Don't render display on first heartbeat.
            # Prevents IntegerDivideByZero exception when LED-VU
            # enabled on Squeezelite-ESP32 devices without displays
            if self._last_heartbeat > 1:
                await self._render_display()
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    async def _socket_reader(self) -> None:
        """Handle incoming data from socket."""
        buffer = b""
        # keep reading bytes from the socket
        while not (self._reader.at_eof() or self._writer.is_closing()):
            try:
                async with timeout(HEARTBEAT_INTERVAL * 2):
                    data = await self._reader.read(64)
            except (TimeoutError, ConnectionError):
                break
            # taken before any handling, so event-loop delay stays out of the
            # player clock mapping
            received = self._clock()
            # handle incoming data from socket
            buffer = buffer + data
            del data
            bye = False
            # a single read can hold several packets (and a partial one at the end)
            while len(buffer) >= 8:
                operation, length = buffer[:4], buffer[4:8]
                plen = struct.unpack("!I", length)[0] + 8
                if len(buffer) < plen:
                    break
                packet, buffer = buffer[8:plen], buffer[plen:]
                operation = operation.strip(b"!").strip().decode().lower()
                if operation == "bye":
                    bye = True
                    break
                handler = getattr(self, f"_process_{operation}", None)
                if handler is None:
                    self.logger.debug("No handler for %s", operation)
                elif operation == "stat":
                    create_task(handler(packet, received))
                elif inspect.iscoroutinefunction(handler):
                    create_task(handler(packet))
                else:
                    asyncio.get_running_loop().call_soon(handler, packet)
            if bye:
                break
        # EOF reached: socket is disconnected
        self._connected = False
        self.logger.debug(
            "Socket disconnected: %s",
            self._writer.get_extra_info("peername"),
        )
        self.callback(self, EventType.PLAYER_DISCONNECTED)
        self._writer.close()

    async def _send_strm(  # noqa: PLR0913, PLR0917
        self,
        command: bytes = b"q",
        autostart: bytes = b"0",
        codec_details: bytes = b"p1321",
        threshold: int = 0,
        spdif: bytes = b"0",
        trans_duration: int = 0,
        trans_type: bytes = b"0",
        flags: int = 0x20,
        output_threshold: int = 0,
        replay_gain: int = 0,
        server_port: int = 0,
        server_ip: int = 0,
        httpreq: bytes = b"",
    ) -> None:
        """Create stream request message based on given arguments."""
        data = struct.pack(
            "!cc5sBcBcBBBLHL",
            command,
            autostart,
            codec_details,
            threshold,
            spdif,
            trans_duration,
            trans_type,
            flags,
            output_threshold,
            0,
            replay_gain,
            server_port,
            server_ip,
        )
        await self.send_frame(b"strm", data + httpreq)

    async def _process_helo(self, data: bytes) -> None:
        """Process incoming HELO event from player (player connected)."""
        self.logger.debug("HELO received: %s", data)
        # player connected, sends helo info message
        (dev_id, _, mac) = struct.unpack("BB6s", data[:8])
        device_mac = ":".join(f"{x:02x}" for x in mac)
        self._player_id = str(device_mac).lower()
        self._device_type = DEVICE_TYPE.get(dev_id, "unknown device")
        # tune the sync deadband per device class (software 30ms, SB2 hardware 10ms)
        self.min_sync_adjust = min_sync_adjust_for(self._device_type)
        self._capabilities = parse_capabilities(data)
        self.logger.debug("Player connected: %s", self.player_id)
        if self._initial_volume and (
            (volume := await self._initial_volume(self._player_id)) is not None
        ):
            self.volume_control.volume = volume
        # the power state the application keeps for this player (LMS restores it on
        # connect), else off; SqueezePlay players report their own state right after
        if self._initial_power and (
            (powered := await self._initial_power(self)) is not None
        ):
            self._powered = powered
        # Use SqueezePlay volume params for SqueezePlay and Boom players (as LMS does)
        if self._device_type in SQUEEZEPLAY_VOLUME_PLAYER_TYPES:
            current_volume = self.volume_control.volume
            self.volume_control = SlimProtoVolume(
                total_volume_range=-74,
                step_point=25,
                step_fraction=0.5,
            )
            self.volume_control.volume = current_volume
        # Set some startup settings for the player
        await self.send_frame(b"vers", b"7.9")
        # request player to send the player name
        await self.send_frame(b"setd", struct.pack("B", 0xFE))
        await self.send_frame(b"setd", struct.pack("B", 0))
        # send the power state and volume set above;
        # power() and volume_set() skip unchanged values, but the player has none yet
        await self._send_power(self._powered)
        await self._send_gain()
        if self._device_type == "receiver":
            # the player keeps no LED state of its own over a reconnect
            self._led_color = None
            await self._update_receiver_led()
        if (
            self._reader.at_eof()
            or self._writer.is_closing()
            or self._reader_task.done()
        ):
            # the player disconnected while we were setting it up
            return
        self._connected = True
        self._heartbeat_task = asyncio.create_task(self._send_heartbeat())
        self.callback(self, EventType.PLAYER_CONNECTED)

    def _process_butn(self, data: bytes) -> None:
        """Handle 'butn' command from client."""
        timestamp, button = struct.unpack("!LL", data)
        self.logger.debug(
            "butn received - timestamp: %s - button: %s",
            timestamp,
            button,
        )
        # handle common buttons
        if button == ButtonCode.POWER:
            asyncio.create_task(self.toggle_power())
            return
        if button in (ButtonCode.PLAY, ButtonCode.PAUSE) and self._handle_transport_key(
            play=button == ButtonCode.PLAY
        ):
            return
        if button == ButtonCode.VOLUME_DOWN:
            asyncio.create_task(self.volume_down())
            return
        # forward all other
        self.callback(
            self,
            EventType.PLAYER_BTN_EVENT,
            {
                "type": "butn",
                "timestamp": timestamp,
                "button": button,
            },
        )

    def _process_knob(self, data: bytes) -> None:
        """Handle 'knob' command from client."""
        timestamp, position, sync = struct.unpack("!LLB", data)
        self.logger.debug(
            "knob received - position: %s - button: %s - sync: %s",
            timestamp,
            position,
            sync,
        )
        self.callback(
            self,
            EventType.PLAYER_BTN_EVENT,
            {
                "type": "knob",
                "timestamp": timestamp,
                "position": position,
                "sync": sync,
            },
        )

    def _process_ir(self, data: bytes) -> None:
        """Handle 'ir' command from client."""
        # format for IR:
        # [4]   time since startup in ticks (1KHz)
        # [1]	code format
        # [1]	number of bits
        # [4]   the IR code, up to 32 bits
        timestamp, code = struct.unpack("!LxxL", data)
        self.logger.debug("IR received - position: %s - code: %s", timestamp, code)
        # handle common buttons
        if code == RemoteCode.POWER:
            asyncio.create_task(self.toggle_power())
            return
        if code in (RemoteCode.PLAY, RemoteCode.PAUSE) and self._handle_transport_key(
            play=code == RemoteCode.PLAY
        ):
            return
        if code == RemoteCode.VOLUME_DOWN:
            asyncio.create_task(self.volume_down())
            return
        if code == RemoteCode.VOLUME_UP:
            asyncio.create_task(self.volume_up())
            return
        # forward all other
        self.callback(
            self,
            EventType.PLAYER_BTN_EVENT,
            {
                "type": "ir",
                "timestamp": timestamp,
                "code": code,
            },
        )

    def _handle_transport_key(self, *, play: bool) -> bool:
        """
        Pause or resume the player for a play or pause key it can act on itself.

        Pause pauses a playing player, and play or pause resumes a paused one.

        :param play: Whether the key is play, else pause.
        :return: Whether the key was handled, else the host gets it as a button event.
        """
        # decided on the state at the press: the task may run after it changed
        if self._state == PlayerState.PAUSED:
            asyncio.create_task(self.play())
        elif self._state == PlayerState.PLAYING and not play:
            asyncio.create_task(self.pause())
        else:
            return False
        return True

    async def _process_dsco(self, data: bytes) -> None:
        """Process incoming stat DSCO message (data stream disconnected)."""
        self.logger.debug("DSCO received - data stream disconnected.")
        # Some players may send this to indicate they have disconnected
        # from the data stream either because the stream ended, or because
        # they have finished buffering the current file
        if (
            data[:1] == b"\x00"  # the stream ended normally
            and self._stream_stmc  # it is the current stream
            and self._output_idle  # nothing else is playing ahead of it
            and self._auto_play
            and self._state in (PlayerState.BUFFERING, PlayerState.PLAYING)
        ):
            # squeezelite only starts output once output_threshold of audio is
            # buffered, which a stream shorter than that (e.g. a TTS clip) never
            # reaches. Like LMS, start the player now that nothing more will come.
            self.logger.debug("Stream ended before playback started, starting it.")
            await self.unpause_at(0)

    async def _process_stat(self, data: bytes, received: float) -> None:
        """Redirect incoming STAT event from player to correct method."""
        event = data[:4].decode()
        event_data = data[4:]
        if event == "\x00\x00\x00\x00":
            # Presumed informational stat message
            return
        if event == "STMt":
            # the heartbeat maps the player clock, which needs its arrival time
            self._process_stat_stmt(event_data, received)
            return
        event_handler = getattr(self, f"_process_stat_{event.lower()}", None)
        # handled inline, so stat events start in arrival order with other packets
        # (e.g. an STMc before the RESP that follows it)
        if event_handler is None:
            self.logger.debug("Unhandled event: %s - event_data: %s", event, event_data)
        elif inspect.iscoroutinefunction(event_handler):
            await event_handler(data[4:])
        else:
            event_handler(data[4:])

    async def _process_stat_aude(self, data: bytes) -> None:
        """Process incoming stat AUDe message (power level and mute)."""
        self.logger.debug("AUDe received - %s", data)
        # ignore this event (and use optimistic state instead),
        # because it is flaky across players
        await self._render_display()

    def _process_stat_audg(self, data: bytes) -> None:
        """Process incoming stat AUDg message."""
        self.logger.debug("AUDg received - %s", data)
        # Some players may send this as acknowledge of volume change (audg command).

    @property
    def _awaiting_stmc(self) -> bool:
        """Return whether the newest stream still awaits its STMc from the player."""
        return self._stmc_seen and self._unconfirmed_streams > 0

    def _process_stat_stmc(self, data: bytes) -> None:
        """Process incoming stat STMc message (connected)."""
        self.logger.debug("STMc received - connected.")
        # srtm-s command received. Guaranteed to be the first response to an strm-s.
        self._stmc_seen = True
        self._unconfirmed_streams = max(self._unconfirmed_streams - 1, 0)
        # the STMc of a stream that was replaced since leaves the newest one unconfirmed
        self._stream_stmc = self._unconfirmed_streams == 0

    def _process_stat_stmd(self, data: bytes) -> None:
        """Process incoming stat STMd message (decoder ready)."""
        self.logger.debug("STMd received - decoder ready.")
        if self._next_media:
            asyncio.create_task(self._promote_next_media())
            return
        # nothing enqueued yet: remember readiness so a track enqueued later
        # starts immediately instead of waiting for STMu. Not when stopped:
        # a late STMd must not undo a deliberate stop by re-arming readiness.
        if self._state != PlayerState.STOPPED:
            self._decoder_ready = True
        self.callback(self, EventType.PLAYER_DECODER_READY)

    def _process_stat_stmf(self, data: bytes) -> None:
        """Process incoming stat STMf message (connection closed)."""
        self.logger.debug("STMf received - connection closed.")

    async def _process_stat_stmo(self, data: bytes) -> None:
        """
        Process incoming stat STMo message.

        No more decoded (uncompressed) data to play; the stream can't keep up.
        """
        self.logger.debug("STMo received - output underrun.")
        if self._awaiting_stream_start:
            return  # late report of the flushed stream
        self.callback(self, EventType.PLAYER_OUTPUT_UNDERRUN)
        if self._state == PlayerState.STOPPED:
            return  # a stopped player stays stopped
        # SqueezePlay players (e.g. Squeezebox Radio) pause on an underrun until the
        # server resumes them; squeezelite plays on by itself and just confirms (STMr)
        await self.unpause_at(0)

    def _hold_elapsed(self) -> None:
        """Freeze the extrapolated position so it stays put while not playing."""
        if self._state == PlayerState.PLAYING:
            self._elapsed_milliseconds = self.elapsed_milliseconds
            self._last_timestamp = time.time()

    async def _process_stat_stmp(self, data: bytes) -> None:
        """Process incoming stat STMp message: Pause confirmed."""
        self.logger.debug("STMp received - pause confirmed.")
        # the player's own paused position, which a group resume aligns on
        self._store_status(self._parse_status(data, self._clock()))
        self._state = PlayerState.PAUSED
        self.signal_update()
        await self._render_display()

    async def _process_stat_stmr(self, data: bytes) -> None:
        """Process incoming stat STMr message: Resume confirmed."""
        self.logger.debug("STMr received - resume confirmed.")
        if self._state == PlayerState.STOPPED:
            return  # a late answer to an unpause sent before the stop
        if self._state == PlayerState.PAUSED:
            # resumed by the player itself, so the position counts on from now
            self._last_timestamp = time.time()
        self._state = PlayerState.PLAYING
        self.signal_update()
        await self._render_display()

    async def _process_stat_stms(self, data: bytes) -> None:
        """Process incoming stat STMs message: Playback of new track has started."""
        self.logger.debug("STMs received - playback of new track has started")
        self._state = PlayerState.PLAYING
        self._output_idle = False
        # a new track just started at position 0; reset the elapsed baseline and
        # resume honouring STMt heartbeats (they now report the new stream)
        self._elapsed_milliseconds = 0
        self._elapsed_seconds = 0
        self._last_timestamp = time.time()
        self._awaiting_stream_start = False
        if self._buffering_media:
            self._current_media = self._buffering_media
            self._buffering_media = None
            self.extra_data["playlist_timestamp"] = int(time.time())
        self.signal_update()
        await self._render_display("playback_start")

    def _process_stat_stmt(self, data: bytes, received: float) -> None:
        """Process incoming stat STMt message: heartbeat from client."""
        # While paused, squeezelite reports its frozen position extrapolated on wall
        # time from a status copy up to ~100 ms old, so keep the position of the
        # pause confirmation (STMp), which a group resume aligns on.
        status = self._parse_status(data, received)
        self._store_status(status, position=self._state != PlayerState.PAUSED)
        self._last_timestamp = self._jiffies_timestamp
        self.track_jiffies_epoch(self._jiffies, received)
        self.callback(self, EventType.PLAYER_HEARTBEAT, status)

    @staticmethod
    def _parse_status(data: bytes, received: float) -> PlayerStatus:
        """
        Parse the status fields of a STAT message.

        :param data: The STAT message payload.
        :param received: When the message was read, in server time (seconds).
        """
        (
            _num_crlf,
            _mas_initialized,
            _mas_mode,
            stream_buffer_size,
            stream_buffer_fullness,
            bytes_received_h,
            bytes_received_l,
            _signal_strength,
            jiffies,
            output_buffer_size,
            output_buffer_fullness,
            elapsed_seconds,
            _voltage,
            elapsed_milliseconds,
            server_timestamp,
        ) = struct.unpack("!BBBLLLLHLLLLHLL", data[:47])
        return PlayerStatus(
            received=received,
            jiffies=jiffies,
            elapsed_seconds=elapsed_seconds,
            elapsed_milliseconds=elapsed_milliseconds,
            bytes_received=(bytes_received_h << 32) | bytes_received_l,
            stream_buffer_size=stream_buffer_size,
            stream_buffer_fullness=stream_buffer_fullness,
            output_buffer_size=output_buffer_size,
            output_buffer_fullness=output_buffer_fullness,
            server_timestamp=server_timestamp,
        )

    def _store_status(self, status: PlayerStatus, *, position: bool = True) -> None:
        """
        Store the player clock and song position reported in a STAT message.

        :param status: The parsed status of the STAT message.
        :param position: Whether to store the song position too, not just the clock.
        """
        self._jiffies = status.jiffies
        self._jiffies_timestamp = time.time()
        if not position:
            return
        if self._awaiting_stream_start:
            # trailing heartbeat of the flushed stream: keep elapsed at 0 until the
            # new stream starts (STMs), so we don't surface the old position
            self._elapsed_milliseconds = 0
            self._elapsed_seconds = 0
        else:
            self._elapsed_milliseconds = status.elapsed_milliseconds
            self._elapsed_seconds = status.elapsed_seconds

    async def _process_stat_stmu(self, data: bytes) -> None:
        """Process stat STMu message: Buffer underrun: Normal end of playback."""
        self.logger.debug("STMu received - end of playback.")
        if self._awaiting_stmc:
            return  # late end of the previous stream, before the new one's STMc
        self._output_idle = True
        if self._next_media:
            # fallback for a track that was neither promoted by STMd nor started
            # at enqueue time; this is the last chance to start it
            await self._promote_next_media()
            return
        self._state = PlayerState.STOPPED
        # invalidate url/metadata
        self._current_media = None
        self._buffering_media = None
        self._next_media = None
        self.extra_data["playlist_timestamp"] = int(time.time())
        self.signal_update()
        await self._render_display("playback_stop")

    def _process_stat_stml(self, data: bytes) -> None:
        """Process incoming stat STMl message: Buffer threshold reached."""
        self.logger.debug("STMl received - Buffer threshold reached.")
        # only sent for streams started without autostart
        if self._state == PlayerState.PAUSED or self._start_held:
            # not a start: the player plays the stream once resumed, or already does
            return
        # send an event for lib consumers to handle
        self._state = PlayerState.BUFFER_READY
        self.callback(self, EventType.PLAYER_BUFFER_READY)

    def _process_stat_stmn(self, data: bytes) -> None:
        """Process incoming stat STMn message: player couldn't decode stream."""
        self.logger.debug("STMn received - player couldn't decode stream.")
        self.callback(self, EventType.PLAYER_DECODER_ERROR)

    async def _promote_next_media(self) -> None:
        """Start playback of the enqueued next media, if any."""
        # STMd and STMu can arrive in one batch, so only the first caller promotes
        if not self._next_media:
            return
        enqueued_media = self._next_media
        self._next_media = None
        await self.play_url(
            url=enqueued_media.url,
            mime_type=enqueued_media.mime_type,
            metadata=enqueued_media.metadata,
            transition=enqueued_media.transition,
            transition_duration=enqueued_media.transition_duration,
            enqueue=False,
            # a paused player only plays on when resumed
            autostart=self._state != PlayerState.PAUSED,
            send_flush=False,
            stream_threshold=enqueued_media.stream_threshold,
            output_threshold=enqueued_media.output_threshold,
        )

    async def _process_resp(self, data: bytes) -> None:
        """Process incoming RESP message: Response received at player."""
        if self._awaiting_stmc:
            # a RESP before the new stream's STMc is for a stream the player dropped;
            # its codc and cont would otherwise land on the new stream and stall it
            self.logger.debug("Ignoring RESP of a previous stream.")
            return
        self.logger.debug("RESP received - Response received at player.")
        _, status_code, status = parse_status(data)
        headers = parse_headers(data)

        if "location" in headers:
            if (media := self._buffering_media) is None:
                # the stream this redirect is for was given up while it was set up
                self.logger.debug(
                    "Ignoring redirect of a stream that is not wanted anymore."
                )
                return
            # handle redirect
            location = headers["location"]
            self.logger.debug("Received redirect to %s", location)
            # only the stream being set up is replaced: any flush was done when it was
            # requested, and during a gapless handoff the current track must play on
            await self.play_url(
                location,
                media.mime_type,
                media.metadata,
                media.transition,
                media.transition_duration,
                send_flush=False,
                stream_threshold=media.stream_threshold,
                output_threshold=media.output_threshold,
                autostart=self._auto_play,
            )
            return

        if status_code > 300:
            self.logger.error("Server responds with status %s %s", status_code, status)
            self._state = PlayerState.STOPPED
            self._current_media = None
            self._buffering_media = None
            self._next_media = None
            self.signal_update()
            # the player holds the body back until cont, release it to end this stream
            await self._send_cont()
            return

        if "content-type" in headers:
            content_type = headers.get("content-type")
            codc_msg = self._parse_codc(content_type)

            # send the codc message to the player to inform
            # about the codec that needs to be used
            self.logger.debug(
                "send CODC for contenttype %s: %s",
                content_type,
                codc_msg,
            )
            await self.send_frame(b"codc", codc_msg)

        # parse ICY metadata
        if (
            "icy-name" in headers
            and self._buffering_media
            and not self._buffering_media.metadata.get("title")
        ):
            self._buffering_media.metadata["title"] = headers["icy-name"]

        # the player holds the body back until cont, so cont must follow the codc
        await self._send_cont()

    async def _send_cont(self) -> None:
        """Let the player start reading the stream body it holds back until cont."""
        # laid out like LMS: metaint 0 (no ICY metadata in the body), loop 0, no guids
        await self.send_frame(b"cont", struct.pack("!IBH", 0, 0, 0))

    def _process_setd(self, data: bytes) -> None:
        """Process incoming SETD message: Get/set player firmware settings."""
        self.logger.debug("SETD received - %s", data)
        data_id = data[0]
        if data_id == 0:
            # received player name, NUL terminated except on SqueezePlay (Radio/Touch)
            self._device_name = (
                data[1:].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            )
            self.callback(self, EventType.PLAYER_NAME_RECEIVED, self._device_name)
            self.logger = logging.getLogger(__name__).getChild(self._device_name)
        if data_id == 0xFE:
            # received display config (squeezebox2/squeezebox32)
            display_height = 0
            if len(data) == 7:
                display_width, display_height, _led_config = struct.unpack(
                    "!HHH",
                    data[1:],
                )
            elif len(data) == 5:
                display_width, display_height = struct.unpack("!HH", data[1:])
            else:
                display_width = struct.unpack("!H", data[1:])
            if display_width:
                self.display_control.width = display_width
            if display_height:
                self.display_control.height = display_height

            # If player reports a display resolution with a value of 0
            if display_width == 0 or display_height == 0:
                self.display_control.disabled = True
                # Disable the display
            elif self.display_control.width != display_width:
                # If the display resolution reported by the player doesn't match
                # the display resolution we're currently using
                self.display_control.width = display_width
                # Update the display width

            # Trigger an event callback for "PLAYER_DISPLAY_RESOLUTION"
            resolution = f"{display_width} x {display_height}"
            self.callback(self, EventType.PLAYER_DISPLAY_RESOLUTION, resolution)

    def _parse_codc(self, content_type: str) -> bytes:
        """Parse CODEC details from mime/content type string."""
        if "wav" in content_type or "pcm" in content_type:
            # wave header may contain info about sample rate etc
            # https://www.dialogic.com/webhelp/CSP1010/VXML1.1CI/WebHelp/standards_defaults%20-%20MIME%20Type%20Mapping.htm
            params = (
                dict(parse_qsl(content_type.replace(";", "&")))
                if ";" in content_type
                else {}
            )
            sample_rate = int(params.get("rate", 44100))
            sample_size = int(params.get("bitrate", 16))
            channels = int(params.get("channels", 2))
            codc_msg = (
                b"p"
                + PCM_SAMPLE_SIZE[sample_size]
                + PCM_SAMPLE_RATE[sample_rate]
                + str(channels).encode()
                + b"1"  # endianness
            )
            codc_msg = struct.pack(
                "ccccc",
                b"p",
                PCM_SAMPLE_SIZE[sample_size],
                PCM_SAMPLE_RATE[sample_rate],
                str(channels).encode(),
                b"1",
            )
        elif content_type not in CODEC_MAPPING:
            # use m as default/fallback
            self.logger.debug(
                "Unable to parse mime type %s, using mp3 as default codec",
                content_type,
            )
            codc_msg = b"m????"
        else:
            # regular contenttype
            codec = CODEC_MAPPING[content_type]
            if codec not in self.supported_codecs:
                self.logger.warning(
                    "Player did not report support for content_type %s, "
                    "playback might fail",
                    content_type,
                )
            if content_type in ("audio/aac", "audio/aacp"):
                # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#AAC-specific_notes
                codc_msg = b"a2???"
            else:
                codc_msg = FORMAT_BYTE[codec] + b"????"
        return codc_msg

    async def _send_power(self, powered: bool) -> None:
        """Send a power state to the player."""
        await self.send_frame(b"aude", struct.pack("2B", int(powered), 1))

    async def _send_gain(self) -> None:
        """Send the current volume level to the player, or zero gain while muted."""
        # zero gain like LMS: aude would switch the output off (and WiiM pauses on it)
        old_gain: int = 0
        new_gain: float = 0
        if not self._muted:
            old_gain = self.volume_control.old_gain()
            new_gain = self.volume_control.new_gain()
        await self.send_frame(
            b"audg",
            struct.pack("!LLBBLL", old_gain, old_gain, 1, 255, new_gain, new_gain),
        )
