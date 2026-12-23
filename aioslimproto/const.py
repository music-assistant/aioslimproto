"""Constants for aioslimproto."""

from __future__ import annotations

SLIMPROTO_PORT = 3483
FALLBACK_CODECS = ["pcm", "mp3"]

FALLBACK_MODEL = "Squeezebox"
FALLLBACK_FIRMWARE = "Unknown"
FALLBACK_SAMPLE_RATE = 96000
HEARTBEAT_INTERVAL = 5
# a player that takes up a stream (strm-s) confirms it (STMc) well within this time (s)
STREAM_CONFIRM_TIMEOUT = 5
# Squeezebox Receiver front LED colors (0x00RRGGBB)
RECEIVER_LED_PLAYING = 0x00F0F0F0
RECEIVER_LED_IDLE = 0x00101010
RECEIVER_LED_OFF = 0x00000000

# ---------------------------------------------------------------------------
# Synchronisation constants, ported 1:1 from Lyrion Music Server
# (Slim::Player::StreamingController / Slim::Player::Player; the check-sync
# constants are also defined in Slim::Player::Sync)
# ---------------------------------------------------------------------------

# StreamingController::_CheckSync
CHECK_SYNC_INTERVAL = 0.950  # seconds between sync checks per group
MIN_DEVIATION_ADJUST = 0.010  # only correct deviations larger than this (s)
MAX_DEVIATION_ADJUST = 10.000  # ignore absurd deviations (s)
PLAYPOINT_RECENT_THRESHOLD = 3.0  # play point must be newer than this (s)

# Player::publishPlayPoint - weighted play points. These are only needed for the
# older players (SB1/SliMP3); kept here (unused for now) until that path is implemented.
# PLAY_POINT_LIST_SIZE = 8  # noqa: ERA001
# MAX_STARTTIME_VARIATION = 0.015  # s  # noqa: ERA001

# Player::trackJiffiesEpoch
JIFFIES_OFFSET_TRACKING_LIST_SIZE = 50
JIFFIES_OFFSET_TRACKING_LIST_MIN = 10
JIFFIES_EPOCH_MIN_ADJUST = 0.001
JIFFIES_EPOCH_MAX_ADJUST = 0.005

# per-player pref 'packetLatency' (Player.pm), applied in jiffiesToTimestamp
PACKET_LATENCY = 0.002  # s

# per-player sync defaults. Player.pm base (SB1, SqueezeSlave and unknown
# devices); Squeezebox2.pm sets the tighter value for itself and its subclasses.
DEFAULT_MIN_SYNC_ADJUST = 30  # ms
SQUEEZEBOX2_MIN_SYNC_ADJUST = 10  # ms
DEFAULT_PLAY_DELAY = 0  # ms
DEFAULT_START_DELAY = 0  # ms

# StreamingController::_syncStart
SYNC_START_DELAY = 200  # ms
# Deliberate deviation from _syncStart, which holds off no sync check: gives every
# player time to report a play point from after SYNC_PLAYPOINT_SETTLE
SYNC_START_HOLDOFF = 2.0  # s
# the first sync check after a start or resume skips play points from the first
# second of playback, which can be far off
SYNC_PLAYPOINT_SETTLE = 1.0  # s

# StreamingController::_Resume: nextCheckSyncTime = startAtBase + SYNC_RESUME_HOLDOFF
SYNC_RESUME_HOLDOFF = 2.0  # s
