"""Constants, configuration keys, defaults, and audio format for Album Audiobooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

DOMAIN: Final = "album_audiobooks"
BOOK_ID_SEPARATOR: Final = "~"

PCM_SAMPLE_RATE: Final = 44100
PCM_BIT_DEPTH: Final = 16
PCM_CHANNELS: Final = 2
PCM_BYTES_PER_SECOND: Final = PCM_SAMPLE_RATE * (PCM_BIT_DEPTH // 8) * PCM_CHANNELS
PCM_FORMAT: Final = AudioFormat(
    content_type=ContentType.PCM_S16LE,
    sample_rate=PCM_SAMPLE_RATE,
    bit_depth=PCM_BIT_DEPTH,
    channels=PCM_CHANNELS,
)

CONF_PLAYLIST_NAME: Final = "playlist_name"
CONF_ALBUM_URIS: Final = "album_uris"
CONF_SOURCE_PROVIDER: Final = "source_provider"
CONF_REWIND_MODE: Final = "rewind_mode"
CONF_FIXED_REWIND_SECONDS: Final = "fixed_rewind_seconds"
CONF_ADAPTIVE_SHORT_SECONDS: Final = "adaptive_short_seconds"
CONF_ADAPTIVE_MEDIUM_SECONDS: Final = "adaptive_medium_seconds"
CONF_ADAPTIVE_LONG_SECONDS: Final = "adaptive_long_seconds"
CONF_SNAP_TO_CHAPTER_START: Final = "snap_to_chapter_start"
CONF_CHAPTER_SNAP_WINDOW_SECONDS: Final = "chapter_snap_window_seconds"

SETUP_CONFIG_KEYS: Final[frozenset[str]] = frozenset(
    {
        CONF_PLAYLIST_NAME,
        CONF_ALBUM_URIS,
        CONF_SOURCE_PROVIDER,
    }
)
RUNTIME_CONFIG_KEYS: Final[frozenset[str]] = frozenset(
    {
        CONF_REWIND_MODE,
        CONF_FIXED_REWIND_SECONDS,
        CONF_ADAPTIVE_SHORT_SECONDS,
        CONF_ADAPTIVE_MEDIUM_SECONDS,
        CONF_ADAPTIVE_LONG_SECONDS,
        CONF_SNAP_TO_CHAPTER_START,
        CONF_CHAPTER_SNAP_WINDOW_SECONDS,
    }
)

REWIND_MODE_OFF: Final = "off"
REWIND_MODE_FIXED: Final = "fixed"
REWIND_MODE_ADAPTIVE: Final = "adaptive"
REWIND_MODES: Final[tuple[str, ...]] = (
    REWIND_MODE_OFF,
    REWIND_MODE_FIXED,
    REWIND_MODE_ADAPTIVE,
)

DEFAULT_PLAYLIST_NAME: Final = "Audiobooks"
DEFAULT_ALBUM_URIS: Final = ""
DEFAULT_SOURCE_PROVIDER: Final = ""
DEFAULT_REWIND_MODE: Final = REWIND_MODE_ADAPTIVE
DEFAULT_FIXED_REWIND_SECONDS: Final = 10
DEFAULT_ADAPTIVE_SHORT_SECONDS: Final = 3
DEFAULT_ADAPTIVE_MEDIUM_SECONDS: Final = 10
DEFAULT_ADAPTIVE_LONG_SECONDS: Final = 20
DEFAULT_SNAP_TO_CHAPTER_START: Final = True
DEFAULT_CHAPTER_SNAP_WINDOW_SECONDS: Final = 5
ADAPTIVE_SHORT_THRESHOLD_SECONDS: Final = 120
ADAPTIVE_LONG_THRESHOLD_SECONDS: Final = 3600


@dataclass(frozen=True, slots=True)
class RewindConfig:
    """Resolved runtime rewind and chapter-snap configuration."""

    mode: str = DEFAULT_REWIND_MODE
    fixed_seconds: int = DEFAULT_FIXED_REWIND_SECONDS
    short_seconds: int = DEFAULT_ADAPTIVE_SHORT_SECONDS
    medium_seconds: int = DEFAULT_ADAPTIVE_MEDIUM_SECONDS
    long_seconds: int = DEFAULT_ADAPTIVE_LONG_SECONDS
    snap_to_chapter_start: bool = DEFAULT_SNAP_TO_CHAPTER_START
    chapter_snap_window_seconds: int = DEFAULT_CHAPTER_SNAP_WINDOW_SECONDS
