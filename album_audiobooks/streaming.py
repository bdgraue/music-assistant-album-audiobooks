"""Timeline serialization, seek mapping, multi-track PCM streaming, and byte accounting."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from music_assistant_models.enums import MediaType, StreamType
from music_assistant_models.errors import MediaNotFoundError, ProviderUnavailableError
from music_assistant_models.streamdetails import StreamDetails

from .catalog import (
    SourceUnavailableError,
    TrackPlaybackSpec,
    get_exact_music_provider,
    load_book_timeline,
)
from .constants import DOMAIN, PCM_BYTES_PER_SECOND, PCM_FORMAT
from .state import StateStore, StateStoreClosedError

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

LOGGER: Final = logging.getLogger(__name__)


def _require_non_empty_str(value: object, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _require_non_negative_int(value: object, name: str) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``) at least ``0``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def serialize_stream_tracks(specs: Sequence[TrackPlaybackSpec]) -> list[dict[str, str | int]]:
    """
    Serialize ``TrackPlaybackSpec`` entries for storage in ``StreamDetails.data``.

    :param specs: Ordered track playback specifications for an audiobook timeline.
    :raises TypeError: If a spec field has an invalid type.
    :raises ValueError: If a track ID is empty or duration/start offset is negative.
    """
    return [
        {
            "item_id": _require_non_empty_str(spec.track_id, "track_id"),
            "duration_ms": _require_non_negative_int(spec.duration_ms, "duration_ms"),
            "start_s": _require_non_negative_int(spec.start_s, "start_s"),
        }
        for spec in specs
    ]


def deserialize_stream_tracks(raw: Any) -> list[TrackPlaybackSpec]:
    """
    Deserialize and validate serialized stream track specs from ``StreamDetails.data``.

    :param raw: Raw serialized list of track specification mappings.
    :raises TypeError: If ``raw`` or any entry has an invalid type.
    :raises ValueError: If required keys are missing or numeric values are negative.
    """
    if not isinstance(raw, list | tuple):
        raise TypeError("Stream tracks payload must be a sequence")

    specs: list[TrackPlaybackSpec] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise TypeError("Each stream track entry must be a mapping")
        if "item_id" not in entry or "duration_ms" not in entry or "start_s" not in entry:
            raise ValueError(
                "Stream track entry must include 'item_id', 'duration_ms', and 'start_s'"
            )
        specs.append(
            TrackPlaybackSpec(
                track_id=_require_non_empty_str(entry["item_id"], "item_id"),
                duration_ms=_require_non_negative_int(entry["duration_ms"], "duration_ms"),
                start_s=_require_non_negative_int(entry["start_s"], "start_s"),
            )
        )
    return specs


def map_seek_position(
    tracks: Sequence[TrackPlaybackSpec],
    seek_position_s: int,
) -> tuple[int, int]:
    """
    Map a whole-book seek offset in seconds to ``(track_index, track_offset_s)``.

    Computes ``total_duration_s`` via ``round(sum(t.duration_ms for t in tracks) / 1000)``
    matching ``catalog.build_timeline_from_tracks`` and clamps seeks into
    ``[0, max(0, total_duration_s - 1)]`` so EOF seeks still deliver decoded audio.

    :param tracks: Ordered track playback specifications for the book.
    :param seek_position_s: Requested seek offset in whole seconds.
    :raises TypeError: If ``seek_position_s`` is not an integer.
    :raises ValueError: If ``tracks`` is empty.
    """
    if not tracks:
        raise ValueError("tracks must not be empty")
    if isinstance(seek_position_s, bool) or not isinstance(seek_position_s, int):
        raise TypeError("seek_position_s must be an integer")

    total_duration_s = round(sum(track.duration_ms for track in tracks) / 1000)
    max_seek_s = max(0, total_duration_s - 1)
    clamped_seek_s = max(0, min(seek_position_s, max_seek_s))

    # Prefer exact start_s match first so zero-duration leading or sub-second
    # chapters are never skipped when seeking directly to their chapter boundary.
    for index, spec in enumerate(tracks):
        if spec.start_s == clamped_seek_s:
            return (index, 0)

    selected_index = 0
    for index, spec in enumerate(tracks):
        if spec.start_s <= clamped_seek_s:
            selected_index = index
        else:
            break
    offset_s = max(0, clamped_seek_s - tracks[selected_index].start_s)
    # A start rounded down and the next one rounded up can put a whole-second offset at or
    # past the end of the track. The source then has no audio from there, and MA ends such a
    # stream with "No audio was received"; the next track starts at that second instead.
    if offset_s > 0 and offset_s * 1000 >= tracks[selected_index].duration_ms:
        if selected_index + 1 < len(tracks):
            return (selected_index + 1, 0)
        offset_s = max(0, (tracks[selected_index].duration_ms - 1) // 1000)
    return (selected_index, offset_s)


def bytes_to_measured_ms(yielded_bytes: int) -> int:
    """
    Convert a complete track's PCM byte count into rounded milliseconds.

    :param yielded_bytes: Delivered PCM bytes at ``PCM_FORMAT`` (176,400 bytes/s).
    :raises TypeError: If ``yielded_bytes`` is not an integer.
    :raises ValueError: If ``yielded_bytes`` is negative.
    """
    valid_bytes = _require_non_negative_int(yielded_bytes, "yielded_bytes")
    return round(valid_bytes * 1000 / PCM_BYTES_PER_SECOND)


async def build_stream_details(
    mass: MusicAssistant,
    instance_id: str,
    item_id: str,
    media_type: MediaType,
    state: StateStore,
) -> StreamDetails:
    """
    Build audiobook ``StreamDetails`` from the exact upstream source timeline.

    :param mass: Music Assistant core instance.
    :param instance_id: Instance ID of this ``album_audiobooks`` provider.
    :param item_id: Canonical audiobook identifier ``<source_instance>~<source_album_id>``.
    :param media_type: Requested media type (must be ``MediaType.AUDIOBOOK``).
    :param state: Persisted provider state store supplying measured track durations.
    :raises MediaNotFoundError: If ``media_type`` is unsupported, ID invalid, or duration <= 0.
    :raises ProviderUnavailableError: If the exact upstream source provider is offline.
    """
    valid_instance_id = _require_non_empty_str(instance_id, "instance_id")
    if media_type != MediaType.AUDIOBOOK:
        raise MediaNotFoundError(
            f"Unsupported media type {media_type!r} for {DOMAIN}: expected audiobook"
        )

    try:
        timeline = await load_book_timeline(mass, item_id, state)
    except SourceUnavailableError as err:
        raise ProviderUnavailableError(str(err)) from err

    if not timeline.specs or timeline.total_duration_s <= 0:
        raise MediaNotFoundError(f"Audiobook {item_id!r} has no playable duration")

    return StreamDetails(
        provider=valid_instance_id,
        item_id=item_id,
        # Copy PCM_FORMAT so MA core/ffmpeg probing cannot mutate the shared constant.
        audio_format=replace(PCM_FORMAT),
        media_type=MediaType.AUDIOBOOK,
        stream_type=StreamType.CUSTOM,
        duration=timeline.total_duration_s,
        allow_seek=timeline.can_seek,
        can_seek=timeline.can_seek,
        data={
            "source_instance": timeline.source_instance,
            "tracks": serialize_stream_tracks(timeline.specs),
        },
    )


def _extract_stream_timeline(
    streamdetails: StreamDetails,
) -> tuple[str, str, list[TrackPlaybackSpec]]:
    """Validate ``streamdetails`` and extract ``(book_id, source_instance, tracks)``."""
    if streamdetails.media_type != MediaType.AUDIOBOOK:
        raise MediaNotFoundError(
            f"Unsupported media type {streamdetails.media_type!r} for {DOMAIN}"
        )
    if not streamdetails.item_id:
        raise MediaNotFoundError("StreamDetails is missing item_id")

    raw_data = streamdetails.data
    if not isinstance(raw_data, Mapping):
        raise MediaNotFoundError(
            f"StreamDetails for {streamdetails.item_id!r} is missing timeline data"
        )
    source_instance = raw_data.get("source_instance")
    if not isinstance(source_instance, str) or not source_instance:
        raise MediaNotFoundError(
            f"StreamDetails for {streamdetails.item_id!r} is missing source_instance"
        )

    try:
        tracks = deserialize_stream_tracks(raw_data.get("tracks"))
    except (TypeError, ValueError) as err:
        raise MediaNotFoundError(
            f"StreamDetails for {streamdetails.item_id!r} has invalid tracks payload: {err}"
        ) from err
    if not tracks:
        raise MediaNotFoundError(f"Audiobook {streamdetails.item_id!r} has no tracks to stream")

    return (streamdetails.item_id, source_instance, tracks)


def _is_upstream_track_seekable(track_sd: StreamDetails) -> bool:
    """Return whether MA's ``AudioController.get_media_stream`` will honor ``seek_position``."""
    return bool(
        track_sd.duration is not None
        and track_sd.duration > 0
        and track_sd.allow_seek
        and (track_sd.stream_type != StreamType.CUSTOM or track_sd.can_seek)
    )


async def stream_audiobook_audio(
    mass: MusicAssistant,
    streamdetails: StreamDetails,
    seek_position: int,
    state: StateStore,
) -> AsyncGenerator[bytes]:
    """
    Stream sequential audiobook tracks as uniform PCM while measuring complete tracks.

    :param mass: Music Assistant core instance.
    :param streamdetails: Audiobook ``StreamDetails`` created by ``build_stream_details``.
    :param seek_position: Requested book-level seek offset in whole seconds.
    :param state: Persisted provider state store for recording measured PCM durations.
    :raises MediaNotFoundError: If ``streamdetails`` lacks valid timeline metadata.
    :raises ProviderUnavailableError: If the exact upstream provider is unavailable.
    """
    book_id, source_instance, tracks = _extract_stream_timeline(streamdetails)
    start_index, initial_offset_s = map_seek_position(tracks, seek_position)

    for index in range(start_index, len(tracks)):
        spec = tracks[index]
        offset_s = initial_offset_s if index == start_index else 0

        src_provider = get_exact_music_provider(mass, source_instance)
        if src_provider is None:
            raise ProviderUnavailableError(
                f"Source provider instance {source_instance!r} is unavailable"
            )

        track_sd = await src_provider.get_stream_details(spec.track_id, MediaType.TRACK)

        if offset_s > 0 and _is_upstream_track_seekable(track_sd):
            effective_seek = offset_s
            remaining_discard = 0
        else:
            effective_seek = 0
            remaining_discard = offset_s * PCM_BYTES_PER_SECOND

        yielded_bytes = 0
        pcm_stream = mass.streams.audio.get_media_stream(
            track_sd,
            pcm_format=PCM_FORMAT,
            seek_position=effective_seek,
        )
        async with aclosing(pcm_stream):
            async for chunk in pcm_stream:
                if not chunk:
                    continue
                if remaining_discard > 0:
                    if len(chunk) <= remaining_discard:
                        remaining_discard -= len(chunk)
                        continue
                    out_chunk = chunk[remaining_discard:]
                    remaining_discard = 0
                else:
                    out_chunk = chunk
                yield out_chunk
                yielded_bytes += len(out_chunk)

        # Reached only on normal exhaustion; exceptions and generator close skip it, so partial
        # or seeked byte counts are never persisted.
        if (
            offset_s == 0
            and yielded_bytes > 0
            and (measured_ms := bytes_to_measured_ms(yielded_bytes)) > 0
        ):
            try:
                await state.record_measured_duration(
                    book_id,
                    spec.track_id,
                    measured_ms,
                    source_instance=source_instance,
                )
            except StateStoreClosedError:
                # The instance was reloaded while this stream kept playing; the new instance
                # measures the track the next time it plays to its end.
                LOGGER.debug("Dropping the measurement of %s after an unload", spec.track_id)
