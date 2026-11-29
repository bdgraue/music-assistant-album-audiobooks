"""Unit tests for streaming timeline serialization, seek mapping, PCM concat, and cleanup."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import pytest
from music_assistant_models.enums import ContentType, MediaType, StreamType
from music_assistant_models.errors import AudioError, MediaNotFoundError, ProviderUnavailableError
from music_assistant_models.media_items import Album, AudioFormat, ProviderMapping, Track
from music_assistant_models.streamdetails import StreamDetails

from album_audiobooks.catalog import TrackPlaybackSpec, build_timeline_from_tracks
from album_audiobooks.constants import PCM_BYTES_PER_SECOND, PCM_FORMAT
from album_audiobooks.state import StateStore
from album_audiobooks.streaming import (
    build_stream_details,
    bytes_to_measured_ms,
    deserialize_stream_tracks,
    map_seek_position,
    serialize_stream_tracks,
    stream_audiobook_audio,
)
from tests.fakes import FakeMass, FakeUpstreamProvider


class _TrackablePcmStream:
    """Async generator test double recording whether ``aclose()`` or exit ran."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        error: BaseException | None = None,
        raise_after_chunks: int | None = None,
        pause_after_chunk: asyncio.Event | None = None,
    ) -> None:
        self._chunks = chunks
        self._error = error
        self._raise_after_chunks = raise_after_chunks
        self._pause_after_chunk = pause_after_chunk
        self.closed = False
        self._gen = self._iterate()

    async def _iterate(self) -> AsyncGenerator[bytes]:
        try:
            for index, chunk in enumerate(self._chunks):
                if (
                    self._error is not None
                    and self._raise_after_chunks is not None
                    and index == self._raise_after_chunks
                ):
                    raise self._error
                yield chunk
                if self._pause_after_chunk is not None:
                    self._pause_after_chunk.set()
                    await asyncio.sleep(10)
            if self._error is not None and self._raise_after_chunks is None:
                raise self._error
        finally:
            self.closed = True

    def __aiter__(self) -> AsyncGenerator[bytes]:
        return self._gen

    async def __anext__(self) -> bytes:
        return await anext(self._gen)

    async def aclose(self) -> None:
        await self._gen.aclose()
        self.closed = True


def _make_album(item_id: str, provider: str, name: str = "Test Book") -> Album:
    """Create a test ``Album`` owned by ``provider``."""
    domain = provider.split("--", 1)[0]
    return Album(
        item_id=item_id,
        provider=provider,
        name=name,
        provider_mappings={
            ProviderMapping(
                item_id=item_id,
                provider_domain=domain,
                provider_instance=provider,
                available=True,
            )
        },
    )


def _make_track(
    item_id: str,
    provider: str,
    track_number: int,
    duration: int,
    *,
    disc_number: int = 1,
) -> Track:
    """Create a test ``Track`` owned by ``provider``."""
    domain = provider.split("--", 1)[0]
    return Track(
        item_id=item_id,
        provider=provider,
        name=f"Chapter {track_number}",
        duration=duration,
        disc_number=disc_number,
        track_number=track_number,
        provider_mappings={
            ProviderMapping(
                item_id=item_id,
                provider_domain=domain,
                provider_instance=provider,
                available=True,
            )
        },
    )


async def _setup_provider_with_tracks(
    tmp_path: Path,
    *,
    durations_s: list[int],
    measured_ms: dict[str, int] | None = None,
) -> tuple[FakeMass, FakeUpstreamProvider, StateStore, str]:
    """Set up a fake mass, upstream provider, album tracks, and state store."""
    mass = FakeMass()
    upstream = FakeUpstreamProvider(mass, "tidal--a", "tidal")
    mass.register_provider(upstream)

    album = _make_album("alb1", "tidal--a")
    upstream.albums["alb1"] = album
    tracks = [
        _make_track(f"t{idx}", "tidal--a", idx, dur) for idx, dur in enumerate(durations_s, start=1)
    ]
    upstream.album_tracks["alb1"] = tracks
    for track in tracks:
        upstream.tracks[track.item_id] = track

    state = StateStore(tmp_path / "state.json")
    await state.load()
    book_id = "tidal--a~alb1"
    if measured_ms:
        for track_id, dur_ms in measured_ms.items():
            await state.record_measured_duration(
                book_id,
                track_id,
                dur_ms,
                source_instance="tidal--a",
            )
    return mass, upstream, state, book_id


def _install_trackable_streams(
    mass: FakeMass,
    factories: dict[str, _TrackablePcmStream],
) -> None:
    """Patch ``mass.streams.audio.get_media_stream`` to return pre-built trackable streams."""

    def _fake_get_media_stream(
        sd: StreamDetails,
        pcm_format: AudioFormat,
        seek_position: int = 0,
        *_args: Any,
        **_kwargs: Any,
    ) -> AsyncGenerator[bytes]:
        _ = (pcm_format, seek_position)
        return factories[sd.item_id].__aiter__()

    mass.streams.audio.get_media_stream = _fake_get_media_stream  # type: ignore[assignment]


async def _drain_stream(
    mass: FakeMass,
    streamdetails: StreamDetails,
    seek_position: int,
    state: StateStore,
    on_chunk: Callable[[bytes], Any] | None = None,
) -> list[bytes]:
    """Consume ``stream_audiobook_audio`` under ``aclosing``."""
    collected: list[bytes] = []
    async with contextlib.aclosing(
        stream_audiobook_audio(mass.as_mass(), streamdetails, seek_position, state)
    ) as outer:
        async for chunk in outer:
            if on_chunk is not None:
                on_chunk(chunk)
            collected.append(chunk)
    return collected


def test_map_seek_position_unified_rounding_boundaries_and_eof_clamp() -> None:
    """Seek mapping matches catalog unified rounding, clamps EOF, and respects short tracks."""
    tracks = [
        _make_track("t1", "tidal--a", 1, 10),
        _make_track("t2", "tidal--a", 2, 20),
        _make_track("t3", "tidal--a", 3, 15),
    ]
    timeline = build_timeline_from_tracks(
        "tidal--a",
        "alb1",
        _make_album("alb1", "tidal--a"),
        tracks,
        measured_durations_ms={"t1": 10_400, "t2": 20_200, "t3": 15_000},
    )
    assert timeline.chapter_starts_s == [0, 10, 31]
    assert timeline.total_duration_s == 46

    specs = timeline.specs
    assert map_seek_position(specs, -5) == (0, 0)
    assert map_seek_position(specs, 0) == (0, 0)
    assert map_seek_position(specs, 9) == (0, 9)
    assert map_seek_position(specs, 10) == (1, 0)
    assert map_seek_position(specs, 30) == (1, 20)
    assert map_seek_position(specs, 31) == (2, 0)
    assert map_seek_position(specs, 45) == (2, 14)
    assert map_seek_position(specs, 46) == (2, 14)
    assert map_seek_position(specs, 500) == (2, 14)

    # Leading 0-duration track must not be skipped at position 0.
    leading_zero = [
        TrackPlaybackSpec("t1", 0, 0),
        TrackPlaybackSpec("t2", 10_000, 0),
        TrackPlaybackSpec("t3", 5_000, 10),
    ]
    assert map_seek_position(leading_zero, 0) == (0, 0)

    # Sub-second chapter plays on exact start_s match, while later seeks advance past it.
    short_chapter = [
        TrackPlaybackSpec("t1", 10_000, 0),
        TrackPlaybackSpec("t2", 200, 10),
        TrackPlaybackSpec("t3", 5_000, 10),
    ]
    assert map_seek_position(short_chapter, 10) == (1, 0)
    assert map_seek_position(short_chapter, 12) == (2, 2)

    single_track = [TrackPlaybackSpec("t1", 10_400, 0)]
    assert map_seek_position(single_track, 10) == (0, 9)

    # Rounded starts can leave a whole-second offset at the very end of a track, where the
    # source has no audio left and MA raises "No audio was received".
    track_end = [
        TrackPlaybackSpec("t1", 500, 0),
        TrackPlaybackSpec("t2", 1_000, 0),
        TrackPlaybackSpec("t3", 1_000, 2),
    ]
    assert map_seek_position(track_end, 1) == (2, 0)
    book_end = [TrackPlaybackSpec("t1", 500, 0), TrackPlaybackSpec("t2", 1_000, 0)]
    assert map_seek_position(book_end, 1) == (1, 0)

    with pytest.raises(ValueError, match="empty"):
        map_seek_position([], 0)
    with pytest.raises(TypeError, match="integer"):
        map_seek_position(specs, True)  # noqa: FBT003


def test_stream_tracks_roundtrip_serialization() -> None:
    """Serialized track specs round-trip cleanly and invalid payloads fail hard."""
    specs = [
        TrackPlaybackSpec("trk-1", 10_400, 0),
        TrackPlaybackSpec("trk-2", 20_200, 10),
        TrackPlaybackSpec("trk-3", 0, 31),
    ]
    serialized = serialize_stream_tracks(specs)
    assert serialized == [
        {"item_id": "trk-1", "duration_ms": 10_400, "start_s": 0},
        {"item_id": "trk-2", "duration_ms": 20_200, "start_s": 10},
        {"item_id": "trk-3", "duration_ms": 0, "start_s": 31},
    ]
    assert deserialize_stream_tracks(serialized) == specs
    assert deserialize_stream_tracks(serialize_stream_tracks([])) == []

    for bad_payload in (
        None,
        "not-a-list",
        [123],
        [{"duration_ms": 1000, "start_s": 0}],
        [{"item_id": "", "duration_ms": 1000, "start_s": 0}],
        [{"item_id": "t1", "duration_ms": True, "start_s": 0}],
        [{"item_id": "t1", "duration_ms": -1, "start_s": 0}],
        [{"item_id": "t1", "duration_ms": 1000, "start_s": -1}],
    ):
        with pytest.raises((TypeError, ValueError)):
            deserialize_stream_tracks(bad_payload)


def test_bytes_to_measured_ms() -> None:
    """Byte accounting converts exact PCM byte totals to rounded milliseconds."""
    assert bytes_to_measured_ms(0) == 0
    assert bytes_to_measured_ms(PCM_BYTES_PER_SECOND) == 1000
    assert bytes_to_measured_ms(PCM_BYTES_PER_SECOND // 10) == 100
    assert bytes_to_measured_ms(round(241_380 * PCM_BYTES_PER_SECOND / 1000)) == 241_380

    with pytest.raises(ValueError, match="non-negative"):
        bytes_to_measured_ms(-1)
    with pytest.raises(TypeError, match="integer"):
        bytes_to_measured_ms(True)  # noqa: FBT003


async def test_build_stream_details_validation_and_can_seek(tmp_path: Path) -> None:
    """StreamDetails building validates media type, exact upstream, duration, and can_seek."""
    mass, upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[0, 10, 5],
    )

    with pytest.raises(MediaNotFoundError):
        await build_stream_details(mass.as_mass(), "aa--1", book_id, MediaType.ALBUM, state)

    with pytest.raises(MediaNotFoundError):
        await build_stream_details(
            mass.as_mass(), "aa--1", "bad-book-id", MediaType.AUDIOBOOK, state
        )

    with pytest.raises(MediaNotFoundError):
        await build_stream_details(
            mass.as_mass(), "aa--1", "album_audiobooks--self~alb1", MediaType.AUDIOBOOK, state
        )

    with pytest.raises(ProviderUnavailableError):
        await build_stream_details(
            mass.as_mass(), "aa--1", "tidal--missing~alb1", MediaType.AUDIOBOOK, state
        )

    # Leading 0-duration track disables seeking while preserving playable duration.
    unseekable_sd = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )
    assert unseekable_sd.provider == "aa--1"
    assert unseekable_sd.item_id == book_id
    assert unseekable_sd.media_type == MediaType.AUDIOBOOK
    assert unseekable_sd.stream_type == StreamType.CUSTOM
    assert unseekable_sd.audio_format == PCM_FORMAT
    assert unseekable_sd.audio_format is not PCM_FORMAT
    assert unseekable_sd.duration == 15
    assert unseekable_sd.can_seek is False
    assert unseekable_sd.allow_seek is False
    assert unseekable_sd.data["source_instance"] == "tidal--a"
    assert deserialize_stream_tracks(unseekable_sd.data["tracks"]) == [
        TrackPlaybackSpec("t1", 0, 0),
        TrackPlaybackSpec("t2", 10_000, 0),
        TrackPlaybackSpec("t3", 5_000, 10),
    ]

    # Trailing 0-duration track keeps seeking enabled as long as preceding tracks have duration.
    upstream.album_tracks["alb_trail"] = [
        _make_track("tt1", "tidal--a", 1, 10),
        _make_track("tt2", "tidal--a", 2, 0),
    ]
    upstream.albums["alb_trail"] = _make_album("alb_trail", "tidal--a")
    trailing_sd = await build_stream_details(
        mass.as_mass(), "aa--1", "tidal--a~alb_trail", MediaType.AUDIOBOOK, state
    )
    assert trailing_sd.duration == 10
    assert trailing_sd.can_seek is True
    assert trailing_sd.allow_seek is True

    # Measured duration heals track 1 and enables seeking across the updated timeline.
    await state.record_measured_duration(book_id, "t1", 12_400, source_instance="tidal--a")
    seekable_sd = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )
    assert seekable_sd.duration == 27
    assert seekable_sd.can_seek is True
    assert seekable_sd.allow_seek is True

    # Offline exact instance fails with ProviderUnavailableError even with online sibling account.
    sibling = FakeUpstreamProvider(mass, "tidal--b", "tidal")
    mass.register_provider(sibling)
    upstream.available = False
    with pytest.raises(ProviderUnavailableError):
        await build_stream_details(mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state)

    upstream.available = True
    upstream.album_tracks["alb_empty"] = []
    upstream.albums["alb_empty"] = _make_album("alb_empty", "tidal--a")
    with pytest.raises(MediaNotFoundError):
        await build_stream_details(
            mass.as_mass(), "aa--1", "tidal--a~alb_empty", MediaType.AUDIOBOOK, state
        )

    upstream.album_tracks["alb_zero"] = [_make_track("tz1", "tidal--a", 1, 0)]
    upstream.albums["alb_zero"] = _make_album("alb_zero", "tidal--a")
    with pytest.raises(MediaNotFoundError):
        await build_stream_details(
            mass.as_mass(), "aa--1", "tidal--a~alb_zero", MediaType.AUDIOBOOK, state
        )


async def test_multi_track_concat_jit_resolution_and_measurement_write(tmp_path: Path) -> None:
    """Tracks resolve JIT after prior track finishes and persist measured PCM durations."""
    mass, upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[2, 2],
    )
    t1_c1 = b"\x01" * PCM_BYTES_PER_SECOND
    t1_c2 = b"\x02" * PCM_BYTES_PER_SECOND
    t2_c1 = b"\x03" * (PCM_BYTES_PER_SECOND + PCM_BYTES_PER_SECOND // 2)
    upstream.pcm_streams["t1"] = [t1_c1, b"", t1_c2]
    upstream.pcm_streams["t2"] = [t2_c1]

    call_log: list[tuple[str, str]] = []
    original_get_sd = upstream.get_stream_details

    async def _spy_get_sd(item_id: str, media_type: MediaType = MediaType.TRACK) -> StreamDetails:
        call_log.append(("get_stream_details", item_id))
        return await original_get_sd(item_id, media_type)

    upstream.get_stream_details = _spy_get_sd  # type: ignore[method-assign]

    streamdetails = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )
    gen = stream_audiobook_audio(mass.as_mass(), streamdetails, 0, state)

    first = await anext(gen)
    second = await anext(gen)
    assert first + second == t1_c1 + t1_c2
    # Track 2 stream details must not be requested until track 1 finishes cleanly.
    assert call_log == [("get_stream_details", "t1")]

    third = await anext(gen)
    assert third == t2_c1
    assert call_log == [("get_stream_details", "t1"), ("get_stream_details", "t2")]

    with pytest.raises(StopAsyncIteration):
        await anext(gen)

    assert len(mass.streams.audio.get_media_stream_calls) == 2
    assert [
        (sd.item_id, fmt, seek) for sd, fmt, seek in mass.streams.audio.get_media_stream_calls
    ] == [
        ("t1", PCM_FORMAT, 0),
        ("t2", PCM_FORMAT, 0),
    ]
    assert state.get_measured_durations(book_id) == {"t1": 2000, "t2": 1500}
    persisted = state.get_book(book_id)
    assert persisted is not None
    assert persisted.source_instance == "tidal--a"

    # Seeking into seekable track 1 skips measuring track 1 but still measures full track 2.
    state2 = StateStore(tmp_path / "state2.json")
    await state2.load()
    upstream.stream_details["t1"] = StreamDetails(
        provider="tidal--a",
        item_id="t1",
        audio_format=AudioFormat(content_type=ContentType.FLAC),
        media_type=MediaType.TRACK,
        stream_type=StreamType.HTTP,
        path="http://example.invalid/t1.flac",
        duration=10,
        allow_seek=True,
    )
    upstream.pcm_streams["t1"] = [b"\x04" * PCM_BYTES_PER_SECOND]
    mass.streams.audio.get_media_stream_calls.clear()

    chunks = await _drain_stream(mass, streamdetails, 1, state2)
    assert b"".join(chunks) == (b"\x04" * PCM_BYTES_PER_SECOND) + t2_c1
    assert [(sd.item_id, seek) for sd, _fmt, seek in mass.streams.audio.get_media_stream_calls] == [
        ("t1", 1),
        ("t2", 0),
    ]
    assert state2.get_measured_durations(book_id) == {"t2": 1500}


@pytest.mark.parametrize(
    "track1_sd_kwargs",
    [
        {
            "stream_type": StreamType.HTTP,
            "path": "http://example.invalid/t1",
            "duration": 10,
            "allow_seek": False,
        },
        {
            "stream_type": StreamType.HTTP,
            "path": "http://example.invalid/t1",
            "duration": 0,
            "allow_seek": True,
        },
        {
            "stream_type": StreamType.CUSTOM,
            "duration": 10,
            "allow_seek": True,
            "can_seek": False,
        },
    ],
)
async def test_non_seekable_upstream_track_discards_pcm_bytes(
    tmp_path: Path,
    track1_sd_kwargs: dict[str, Any],
) -> None:
    """Non-seekable tracks decode from 0 and discard exact PCM bytes across chunk splits."""
    mass, upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[5, 2],
    )
    upstream.stream_details["t1"] = StreamDetails(
        provider="tidal--a",
        item_id="t1",
        audio_format=AudioFormat(content_type=ContentType.FLAC),
        media_type=MediaType.TRACK,
        **track1_sd_kwargs,
    )
    # 700_000 bytes split across irregular chunks; 3 * 176_400 = 529_200 falls inside chunk 3.
    full_t1 = bytes((i % 251) + 1 for i in range(700_000))
    upstream.pcm_streams["t1"] = [
        full_t1[0:200_000],
        full_t1[200_000:400_000],
        full_t1[400_000:600_000],
        full_t1[600_000:700_000],
    ]
    t2_bytes = b"\x7a" * PCM_BYTES_PER_SECOND
    upstream.pcm_streams["t2"] = [t2_bytes]

    streamdetails = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )
    output = await _drain_stream(mass, streamdetails, 3, state)

    expected_discard = 3 * PCM_BYTES_PER_SECOND
    assert b"".join(output) == full_t1[expected_discard:] + t2_bytes
    assert [(sd.item_id, seek) for sd, _fmt, seek in mass.streams.audio.get_media_stream_calls] == [
        ("t1", 0),
        ("t2", 0),
    ]
    # Truncated track 1 must never be measured; clean full track 2 is measured.
    assert state.get_measured_durations(book_id) == {"t2": 1000}

    # Exact chunk-aligned boundary also skips cleanly without emitting empty bytes.
    state_aligned = StateStore(tmp_path / "state_aligned.json")
    await state_aligned.load()
    half_discard = expected_discard // 2
    upstream.pcm_streams["t1"] = [
        full_t1[:half_discard],
        full_t1[half_discard:expected_discard],
        full_t1[expected_discard:],
    ]
    aligned_output = await _drain_stream(mass, streamdetails, 3, state_aligned)
    assert all(len(chunk) > 0 for chunk in aligned_output)
    assert b"".join(aligned_output) == full_t1[expected_discard:] + t2_bytes


async def test_early_close_or_cancelled_or_errored_stream_closes_inner_and_never_measures(
    tmp_path: Path,
) -> None:
    """Early close, cancellation, and mid-stream failures close inner streams without measuring."""
    mass, _upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[4, 4],
    )
    streamdetails = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )

    t1_c1 = b"\x11" * PCM_BYTES_PER_SECOND
    t1_c2 = b"\x12" * PCM_BYTES_PER_SECOND
    t2_c1 = b"\x21" * PCM_BYTES_PER_SECOND

    # 1. Early close after chunk 1 closes inner generator and leaves state clean.
    stream_early = _TrackablePcmStream([t1_c1, t1_c2])
    _install_trackable_streams(mass, {"t1": stream_early})
    gen = stream_audiobook_audio(mass.as_mass(), streamdetails, 0, state)
    assert await anext(gen) == t1_c1
    await gen.aclose()
    assert stream_early.closed is True
    assert state.get_measured_durations(book_id) == {}

    # 2. Task cancellation mid-track closes inner generator, avoids partial write, and re-raises.
    paused = asyncio.Event()
    stream_cancel = _TrackablePcmStream([t1_c1, t1_c2], pause_after_chunk=paused)
    _install_trackable_streams(mass, {"t1": stream_cancel})
    consumed: list[bytes] = []
    task = asyncio.create_task(
        _drain_stream(mass, streamdetails, 0, state, on_chunk=consumed.append)
    )
    await paused.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert consumed == [t1_c1]
    assert stream_cancel.closed is True
    assert state.get_measured_durations(book_id) == {}

    # 3. Inner CancelledError propagates cleanly and closes inner generator.
    stream_inner_cancel = _TrackablePcmStream(
        [t1_c1, t1_c2],
        error=asyncio.CancelledError(),
        raise_after_chunks=1,
    )
    _install_trackable_streams(mass, {"t1": stream_inner_cancel})
    with pytest.raises(asyncio.CancelledError):
        await _drain_stream(mass, streamdetails, 0, state)
    assert stream_inner_cancel.closed is True
    assert state.get_measured_durations(book_id) == {}

    # 4. Track 2 mid-stream error preserves clean track 1 measurement, closes track 2, re-raises.
    stream_t1_ok = _TrackablePcmStream([t1_c1, t1_c2])
    stream_t2_fail = _TrackablePcmStream(
        [t2_c1, t2_c1],
        error=AudioError("stream broke on track 2"),
        raise_after_chunks=1,
    )
    _install_trackable_streams(mass, {"t1": stream_t1_ok, "t2": stream_t2_fail})
    received: list[bytes] = []
    with pytest.raises(AudioError, match="stream broke on track 2"):
        await _drain_stream(mass, streamdetails, 0, state, on_chunk=received.append)
    assert received == [t1_c1, t1_c2, t2_c1]
    assert stream_t1_ok.closed is True
    assert stream_t2_fail.closed is True
    assert state.get_measured_durations(book_id) == {"t1": 2000}


async def test_mid_book_provider_offline_raises_without_skipping(tmp_path: Path) -> None:
    """Upstream provider going offline between tracks raises ProviderUnavailableError."""
    mass, upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[4, 4],
    )
    streamdetails = await build_stream_details(
        mass.as_mass(), "aa--1", book_id, MediaType.AUDIOBOOK, state
    )
    t1_c1 = b"\x11" * PCM_BYTES_PER_SECOND
    stream_t1 = _TrackablePcmStream([t1_c1])
    _install_trackable_streams(mass, {"t1": stream_t1})

    gen = stream_audiobook_audio(mass.as_mass(), streamdetails, 0, state)
    assert await anext(gen) == t1_c1
    upstream.available = False
    with pytest.raises(ProviderUnavailableError):
        await anext(gen)
    assert stream_t1.closed is True
    assert state.get_measured_durations(book_id) == {"t1": 1000}


async def test_stream_audiobook_audio_rejects_invalid_streamdetails(tmp_path: Path) -> None:
    """Malformed or non-audiobook StreamDetails payloads fail hard with MediaNotFoundError."""
    mass, _upstream, state, book_id = await _setup_provider_with_tracks(
        tmp_path,
        durations_s=[4],
    )
    valid_tracks = serialize_stream_tracks([TrackPlaybackSpec("t1", 4000, 0)])
    for bad_sd in (
        StreamDetails(
            provider="aa--1",
            item_id=book_id,
            audio_format=PCM_FORMAT,
            media_type=MediaType.TRACK,
            stream_type=StreamType.CUSTOM,
            data={"source_instance": "tidal--a", "tracks": valid_tracks},
        ),
        StreamDetails(
            provider="aa--1",
            item_id="",
            audio_format=PCM_FORMAT,
            media_type=MediaType.AUDIOBOOK,
            stream_type=StreamType.CUSTOM,
            data={"source_instance": "tidal--a", "tracks": valid_tracks},
        ),
        StreamDetails(
            provider="aa--1",
            item_id=book_id,
            audio_format=PCM_FORMAT,
            media_type=MediaType.AUDIOBOOK,
            stream_type=StreamType.CUSTOM,
            data=None,
        ),
        StreamDetails(
            provider="aa--1",
            item_id=book_id,
            audio_format=PCM_FORMAT,
            media_type=MediaType.AUDIOBOOK,
            stream_type=StreamType.CUSTOM,
            data={"source_instance": "", "tracks": valid_tracks},
        ),
        StreamDetails(
            provider="aa--1",
            item_id=book_id,
            audio_format=PCM_FORMAT,
            media_type=MediaType.AUDIOBOOK,
            stream_type=StreamType.CUSTOM,
            data={"source_instance": "tidal--a", "tracks": []},
        ),
    ):
        with pytest.raises(MediaNotFoundError):
            await _drain_stream(mass, bad_sd, 0, state)
