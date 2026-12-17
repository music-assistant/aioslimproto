"""Models used for the JSON-RPC API."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, NotRequired, TypedDict

from .const import DEFAULT_MIN_SYNC_ADJUST, SQUEEZEBOX2_MIN_SYNC_ADJUST


class EventType(Enum):
    """Enum with possible slim proto client events."""

    PLAYER_UPDATED = "player_updated"
    PLAYER_HEARTBEAT = "player_heartbeat"
    PLAYER_CONNECTED = "player_connected"
    PLAYER_DISCONNECTED = "player_disconnected"
    PLAYER_NAME_RECEIVED = "player_name_received"
    PLAYER_DISPLAY_RESOLUTION = "player_display_resolution"
    PLAYER_DECODER_READY = "player_decoder_ready"
    PLAYER_DECODER_ERROR = "player_decoder_error"
    PLAYER_OUTPUT_UNDERRUN = "player_output_underrun"
    PLAYER_BUFFER_READY = "player_buffer_ready"
    PLAYER_CLI_EVENT = "player_cli_event"
    PLAYER_BTN_EVENT = "player_btn_event"
    PLAYER_PRESETS_UPDATED = "player_presets_updated"


@dataclass
class SlimEvent:
    """Representation of an Event emitted by/on behalf of a player."""

    type: EventType
    player_id: str
    data: Any = None


@dataclass(frozen=True, slots=True)
class PlayerStatus:
    """
    The timing and buffer fields of a STAT message, as the player reported them.

    :param received: Server time (seconds, on the server clock) at which the
        message was read from the socket.
    :param jiffies: Player clock in milliseconds (32-bit, wraps).
    :param elapsed_seconds: Elapsed time of the playing song, whole seconds.
    :param elapsed_milliseconds: Elapsed time of the playing song, in milliseconds.
    :param bytes_received: Bytes of the stream the player received.
    :param stream_buffer_size: Size of the stream buffer, in bytes.
    :param stream_buffer_fullness: Bytes in the stream buffer.
    :param output_buffer_size: Size of the output buffer, in bytes.
    :param output_buffer_fullness: Bytes in the output buffer.
    :param server_timestamp: The timestamp of the status request this answers
        (see :meth:`SlimClient.request_status`); 0 when the player sent it unasked.
    """

    received: float
    jiffies: int
    elapsed_seconds: int
    elapsed_milliseconds: int
    bytes_received: int
    stream_buffer_size: int
    stream_buffer_fullness: int
    output_buffer_size: int
    output_buffer_fullness: int
    server_timestamp: int


# from http://wiki.slimdevices.com/index.php/SlimProtoTCPProtocol#HELO
DEVICE_TYPE = {
    2: "squeezebox",
    3: "softsqueeze",
    4: "squeezebox2",
    5: "transporter",
    6: "softsqueeze3",
    7: "receiver",
    8: "squeezeslave",
    9: "controller",
    10: "boom",
    11: "softboom",
    12: "squeezeplay",
    100: "squeezeesp32",
    101: "squeezeesp32",
}

# Player types that use SqueezePlay volume parameters (wider -74dB range with two-slope
# curve) instead of the Squeezebox2 defaults. SqueezePlay firmware (Radio, Touch,
# Controller, software) and the Boom map every gain they receive through this curve.
# SqueezeESP32 applies the gain as sent, and LMS drives it with this curve too: the
# SqueezeESP32 plugin subclasses SqueezePlay, and without the plugin LMS answers the
# unknown device id with DSCO, after which the firmware reconnects as id 12.
SQUEEZEPLAY_VOLUME_PLAYER_TYPES: frozenset[str] = frozenset(
    {
        "squeezeplay",
        "softsqueeze",
        "softsqueeze3",
        "softboom",
        "controller",
        "boom",
        "squeezeesp32",
    }
)

# Player types LMS drives with Slim::Player::Squeezebox2 or a subclass of it
# (Transporter, Receiver, Boom, SoftSqueeze, SqueezePlay; the SqueezeESP32 plugin
# subclasses SqueezePlay), which inherit its tighter minSyncAdjust (10ms). The SB1
# ("squeezebox"), SqueezeSlave and unknown devices keep the Player.pm base (30ms).
# Squeezelite reports dev_id 12 ("squeezeplay"), the Squeezebox Radio/Touch report
# dev_id 9 ("controller").
SQUEEZEBOX2_PLAYER_TYPES: frozenset[str] = frozenset(
    {
        "squeezebox2",
        "transporter",
        "receiver",
        "boom",
        "softsqueeze",
        "softsqueeze3",
        "softboom",
        "controller",
        "squeezeplay",
        "squeezeesp32",
    }
)

# Codecs and max sample rate of the player types whose firmware reports none in its
# HELO, as LMS hardcodes them: formats() of Squeezebox1.pm and Squeezebox2.pm (without
# wma), which Transporter.pm, Receiver.pm and Boom.pm inherit, and
# maxSupportedSamplerate() of Client.pm (48000) and Transporter.pm (96000).
DEVICE_TYPE_CODECS: dict[str, list[str]] = {
    "squeezebox": ["aif", "pcm", "mp3"],
    "squeezebox2": ["ogg", "flc", "aif", "pcm", "mp3"],
    "transporter": ["ogg", "flc", "aif", "pcm", "mp3"],
    "receiver": ["ogg", "flc", "aif", "pcm", "mp3"],
    "boom": ["ogg", "flc", "aif", "pcm", "mp3"],
}
DEVICE_TYPE_MAX_SAMPLE_RATE: dict[str, int] = {
    "squeezebox": 48000,
    "squeezebox2": 48000,
    "transporter": 96000,
    "receiver": 48000,
    "boom": 48000,
}


def min_sync_adjust_for(device_type: str) -> int:
    """
    Return the LMS ``minSyncAdjust`` (ms) for a player device type.

    Mirrors the LMS player class of the device type: Squeezebox2 and its
    subclasses use the tighter Squeezebox2.pm value, all others the Player.pm base.

    :param device_type: The device type name resolved from the HELO ``dev_id``.
    """
    return (
        SQUEEZEBOX2_MIN_SYNC_ADJUST
        if device_type in SQUEEZEBOX2_PLAYER_TYPES
        else DEFAULT_MIN_SYNC_ADJUST
    )


class PlayerState(Enum):
    """Enum with the possible player states."""

    PLAYING = "playing"
    STOPPED = "stopped"
    PAUSED = "paused"
    BUFFERING = "buffering"
    BUFFER_READY = "buffer_ready"


class TransitionType(Enum):
    """Transition type enum."""

    NONE = b"0"
    CROSSFADE = b"1"
    FADE_IN = b"2"
    FADE_OUT = b"3"
    FADE_IN_OUT = b"4"


class VisualisationType(Enum):
    """Visualisation Type enum."""

    NONE = "none"
    SPECTRUM_ANALYZER = "spectrum_analyzer"
    VU_METER_ANALOG = "vu_meter_analog"
    VU_METER_DIGITAL = "vu_meter_digital"
    WAVEFORM = "waveform"


class RemoteCode(IntEnum):
    """Enum with all (known) remote ir codes."""

    SLEEP = 1988737095
    POWER = 1988706495
    REWIND = 1988739135
    PAUSE = 1988698335
    FORWARD = 1988730975
    ADD = 1988714655
    PLAY = 1988694255
    UP = 1988747295
    DOWN = 1988735055
    LEFT = 1988726895
    RIGHT = 1988743215
    VOLUME_UP = 1988722815
    VOLUME_DOWN = 1988690175
    NUM_1 = 1988751375
    NUM_2 = 1988692215
    NUM_3 = 1988724855
    NUM_4 = 1988708535
    NUM_5 = 1988741175
    NUM_6 = 1988700375
    NUM_7 = 1988733015
    NUM_8 = 1988716695
    NUM_9 = 1988749335
    NUM_0 = 1988728935
    FAVORITES = 1988696295
    SEARCH = 1988712615
    BROWSE = 1988718735
    SHUFFLE = 1988745255
    REPEAT = 1988704455
    NOW_PLAYING = 1988720775
    SIZE = 1988753415
    BRIGHTNESS = 1988691195


class ButtonCode(IntEnum):
    """Enum with all (known) button codes."""

    POWER = 65546
    PRESET_1 = 131104
    PRESET_2 = 131105
    PRESET_3 = 131106
    PRESET_4 = 131107
    PRESET_5 = 131108
    PRESET_6 = 131109
    BACK = 131085
    PLAY = 131090
    ADD = 131091
    UP = 131083
    OK = 131086
    REWIND = 131088
    PAUSE = 131095
    FORWARD = 131101
    VOLUME_DOWN = 131081
    POWER_RELEASE = 131082


PCM_SAMPLE_SIZE = {
    # The protocol uses: sample_size_bytes = char_value - '0' + 1
    # '0'=1 byte (8-bit), '1'=2 bytes (16-bit)
    # '2'=3 bytes (24-bit), '3'=4 bytes (32-bit)
    8: b"0",
    16: b"1",
    24: b"2",
    32: b"3",
    0: b"?",
}

PCM_SAMPLE_RATE = {
    # map with sample rates used in slimproto."""
    # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#Command:_.22strm.22
    # See %pcm_sample_rates in slimserver/Slim/Player/Squeezebox2.pm and
    # slimserver/Slim/Player/SqueezePlay.pm for definition of sample rates
    # The protocol page rounds codes 0 and 1 to 11 kHz and 22 kHz: LMS and
    # squeezelite use 11025 and 22050.
    11025: b"0",
    22050: b"1",
    32000: b"2",
    44100: b"3",
    48000: b"4",
    8000: b"5",
    12000: b"6",
    16000: b"7",
    24000: b"8",
    88200: b":",
    96000: b"9",
    176400: b";",
    192000: b"<",
    352800: b"=",
    384000: b">",
    0: b"?",
}

CODEC_MAPPING = {
    # map with common audio mime types to type used in squeezebox players
    "audio/mp3": "mp3",
    "audio/mpeg": "mp3",
    "audio/flac": "flc",
    "audio/x-flac": "flc",
    "audio/wma": "wma",
    "audio/ogg": "ogg",
    "audio/oga": "ogg",
    "audio/aac": "aac",
    "audio/aacp": "aac",
    "audio/alac": "alc",
    "audio/wav": "pcm",
    "audio/x-wav": "pcm",
    "audio/dsf": "dsf",
    "audio/pcm,": "pcm",
}

FORMAT_BYTE = {
    # map with audio formats used in slimproto to formatbyte
    # https://wiki.slimdevices.com/index.php/SlimProto_TCP_protocol.html#Command:_.22strm.22
    "pcm": b"p",
    "mp3": b"m",
    "flc": b"f",
    "wma": b"w",
    "ogg": b"o",
    "aac": b"a",
    "alc": b"l",
    "dsf": b"p",
    "dff": b"p",
    "aif": b"p",
}


PLAYMODE_MAP = {
    PlayerState.STOPPED: "stop",
    PlayerState.PLAYING: "play",
    PlayerState.BUFFER_READY: "play",
    PlayerState.BUFFERING: "play",
    PlayerState.PAUSED: "pause",
}


class MediaMetadata(TypedDict):
    """Optional metadata for playback."""

    item_id: str  # optional
    artist: str  # optional
    album: str  # optional
    title: str  # optional
    image_url: str  # optional
    duration: int  # optional
    type: str  # optional
    bitrate: str  # optional
    samplerate: str  # optional
    samplesize: str  # optional


@dataclass
class MediaDetails:
    """Details of an (media) URL that can be played by a slimproto player."""

    url: str
    mime_type: str | None = None
    metadata: MediaMetadata = field(default_factory=dict)
    transition: TransitionType = TransitionType.NONE
    transition_duration: int = 0
    stream_threshold: int = 200  # KB
    output_threshold: int = 20  # tenths of a second


@dataclass
class Preset:
    """Details of a (media) preset for a (supported) slimproto player."""

    uri: str  # may be url or uri
    text: str
    icon: str


class CommandMessage(TypedDict):
    """Representation of Base JSON RPC Command Message."""

    # https://www.jsonrpc.org/specification

    id: int | str
    method: str
    params: tuple[str, list[str | int | float]]


class CommandResultMessage(CommandMessage):
    """Representation of JSON RPC Result Message."""

    result: Any


class ErrorDetails(TypedDict):
    """Representation of JSON RPC ErrorDetails."""

    code: int
    message: str


class CommandErrorMessage(CommandMessage, TypedDict):
    """Base Representation of JSON RPC Command Message."""

    id: int | str | None
    error: ErrorDetails


class CometDResponse(TypedDict):
    """CometD Response Message."""

    channel: str
    id: str
    data: dict[str, Any]
    ext: NotRequired[dict[str, Any]]


class SlimSubscribeData(CometDResponse):
    """CometD SlimSubscribe Data."""

    response: str  # e.g. '/slim/serverstatus',  the channel all messages should be sent back on  # noqa: E501
    request: tuple[
        str,
        list[str | int],
    ]  # [ '', [ 'serverstatus', 0, 50, 'subscribe:60' ]
    priority: int  # # optional priority value, is passed-through with the response


class SlimSubscribeMessage(CometDResponse):
    """CometD SlimSubscribe Message."""

    channel: str
    id: str
    data: SlimSubscribeData


class PlayerItem(TypedDict):
    """PlayerItem Params TypedDict definition."""

    playerindex: str
    playerid: str
    name: str
    modelname: str
    connected: int
    isplaying: int
    power: int
    model: str
    canpoweroff: int
    firmware: str
    isplayer: int
    displaytype: str
    uuid: str | None
    seq_no: str
    ip: str


class PlayersResponse(TypedDict):
    """PlayerItem Params TypedDict definition."""

    count: int
    players_loop: list[PlayerItem]


PlaylistItem = TypedDict(
    "PlaylistItem",
    {
        "playlist index": int,
        "id": str,
        "title": str,
        "artist": str,
        "remote": int,
        "remote_title": str,
        "artwork_url": str,
        "type": str,
        "bitrate": str,
        "samplerate": str,
        "samplesize": str,
        "duration": str | int | None,
        "coverid": str,
        "params": dict,
    },
)


class MenuItemParams(TypedDict):
    """MenuItems Params TypedDict definition."""

    track_id: str | int
    playlist_index: int


class SlimMenuItem(TypedDict):
    """Representation of a SlimMenuItem."""

    style: str
    track: str
    album: str
    trackType: str
    icon: str
    artist: str
    text: str
    params: MenuItemParams
    type: str
    actions: dict  # optional


PlayerStatusResponse = TypedDict(
    "PlayerStatusResponse",
    {
        "time": int,
        "mode": str,
        "sync_slaves": str,
        "playlist_cur_index": int | None,
        "player_name": str,
        "sync_master": str,
        "player_connected": int,
        "power": int,
        "mixer volume": int,
        "playlist repeat": int,
        "playlist shuffle": int,
        "playlist mode": str,
        "player_ip": str,
        "remoteMeta": dict | None,
        "digital_volume_control": int,
        "playlist_timestamp": float,
        "current_title": str,
        "duration": int,
        "seq_no": int,
        "remote": int,
        "can_seek": int,
        "signalstrength": int,
        "rate": int,
        "uuid": str,
        "playlist_tracks": int,
        "item_loop": list[PlaylistItem],
        "alarm_state": str,
        "alarm_next": NotRequired[int],
        "alarm_next2": NotRequired[int],
        "alarm_version": NotRequired[int],
        "alarm_repeat": NotRequired[int],
        "alarm_days": NotRequired[str],
        "alarm_snooze_seconds": int,
        "alarm_timeout_seconds": int,
    },
)


ServerStatusResponse = TypedDict(
    "ServerStatusMessage",
    {
        "ip": str,
        "httpport": str,
        "version": str,
        "uuid": str,
        "info total genres": int,
        "sn player count": int,
        "lastscan": str,
        "info total duration": int,
        "info total albums": int,
        "info total songs": int,
        "info total artists": int,
        "players_loop": list[PlayerItem],
        "player count": int,
        "other player count": int,
        "other_players_loop": list[PlayerItem],
    },
)
