"""Unit tests for album discovery, recursion guards, identity, and timeline building."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest
from music_assistant_models.auth import User, UserRole
from music_assistant_models.enums import ImageType, MediaType
from music_assistant_models.errors import AudioError, MediaNotFoundError
from music_assistant_models.media_items import (
    Album,
    Artist,
    Audiobook,
    ItemMapping,
    MediaItemChapter,
    MediaItemImage,
    MediaItemMetadata,
    Playlist,
    ProviderMapping,
    Track,
    UniqueList,
)

from album_audiobooks.catalog import (
    BookTimeline,
    DiscoveryResult,
    ResolvedSourceAlbum,
    SourceUnavailableError,
    TrackPlaybackSpec,
    build_audiobook,
    build_book_id,
    build_timeline_from_tracks,
    compute_track_durations_ms,
    discover_source_albums,
    get_exact_music_provider,
    iter_playlist_tracks,
    load_book_timeline,
    parse_album_uri_list,
    parse_book_id,
    sort_album_tracks,
    timeline_to_audiobook,
)
from album_audiobooks.constants import DOMAIN, PCM_FORMAT
from album_audiobooks.state import StateStore
from music_assistant.controllers.webserver.helpers.auth_middleware import current_user
from tests.fakes import (
    FakeDevPlaylistsController,
    FakeListPlaylistsController,
    FakeMass,
    FakeUpstreamProvider,
)


def _mapping(
    item_id: str,
    domain: str,
    instance_id: str,
    *,
    available: bool = True,
    in_library: bool | None = None,
) -> ProviderMapping:
    """Create a ``ProviderMapping`` for tests."""
    return ProviderMapping(
        item_id=item_id,
        provider_domain=domain,
        provider_instance=instance_id,
        available=available,
        in_library=in_library,
    )


def _make_album(
    item_id: str,
    provider: str,
    name: str,
    *,
    mappings: set[ProviderMapping] | None = None,
) -> Album:
    """Build a test ``Album``."""
    resolved_domain = provider.split("--", 1)[0]
    return Album(
        item_id=item_id,
        provider=provider,
        name=name,
        provider_mappings=mappings
        if mappings is not None
        else {_mapping(item_id, resolved_domain, provider)},
    )


def _make_track(
    item_id: str,
    provider: str,
    name: str,
    *,
    duration: int = 10,
    album: Album | ItemMapping | None = None,
) -> Track:
    """Build a test ``Track``."""
    resolved_domain = provider.split("--", 1)[0]
    return Track(
        item_id=item_id,
        provider=provider,
        name=name,
        duration=duration,
        disc_number=1,
        track_number=1,
        album=album,
        provider_mappings={_mapping(item_id, resolved_domain, provider)},
    )


def _with_order(track: Track, disc_number: int, track_number: int) -> Track:
    """Assign disc and track numbers to a test ``Track`` and return it."""
    track.disc_number = disc_number
    track.track_number = track_number
    return track


async def test_playlist_discovery_paginates_and_prefers_builtin_mapping() -> None:
    """Discovery paginates across 500-item pages, matches case-insensitively, and prefers builtin."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal = FakeUpstreamProvider(mass, "tidal--1", "tidal", is_streaming_provider=True)
    mass.register_provider(builtin)
    mass.register_provider(tidal)

    album_tidal_pl = _make_album("alb-t", "tidal--1", "Wrong Tidal Playlist Album")
    album_builtin_pl = _make_album("alb-b", "tidal--1", "Correct Builtin Playlist Album")

    tidal_playlist = Playlist(
        item_id="1",
        provider="library",
        name="Hörbücher",
        provider_mappings={_mapping("pl-tidal", "tidal", "tidal--1")},
    )
    filler = [
        Playlist(
            item_id=str(idx),
            provider="library",
            name=f"Filler {idx}",
            provider_mappings={_mapping(f"f-{idx}", "builtin", "builtin")},
        )
        for idx in range(2, 502)
    ]
    builtin_playlist = Playlist(
        item_id="502",
        provider="library",
        name="Hörbücher",
        provider_mappings={_mapping("pl-builtin", "builtin", "builtin")},
    )

    mass.music.playlists.library_playlists = [tidal_playlist, *filler, builtin_playlist]
    mass.music.playlists.playlist_items[("tidal--1", "pl-tidal")] = [
        _make_track("trk-wrong", "tidal--1", "Wrong", album=album_tidal_pl)
    ]
    mass.music.playlists.playlist_items[("builtin", "pl-builtin")] = [
        _make_track("trk-right", "tidal--1", "Right", album=album_builtin_pl)
    ]

    result = await discover_source_albums(
        mass.as_mass(),
        playlist_name="hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )

    assert mass.music.playlists.library_query_pages == [(500, 0), (500, 500)]
    assert mass.music.playlists.library_items_calls == []
    assert result == DiscoveryResult(
        albums=[
            ResolvedSourceAlbum(
                book_id="tidal--1~alb-b",
                source_instance="tidal--1",
                source_album_id="alb-b",
            )
        ],
        playlist_library_uri="library://playlist/502",
        playlist_provider_mappings=(("builtin", "pl-builtin"),),
        deferred_reason=None,
        skipped_items=[],
    )


async def test_mixed_playlist_ignores_non_tracks_and_resolves_missing_album() -> None:
    """Mixed playlist ignores non-Tracks and self-mappings, resolving album=None safely."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal = FakeUpstreamProvider(mass, "tidal--1", "tidal", is_streaming_provider=True)
    self_prov = FakeUpstreamProvider(mass, f"{DOMAIN}--1", DOMAIN, is_streaming_provider=False)
    mass.register_provider(builtin)
    mass.register_provider(tidal)
    mass.register_provider(self_prov)

    album_a = _make_album("alb-a", "tidal--1", "Album A")
    album_b = _make_album(
        "alb-b",
        "library",
        "Album B",
        mappings={
            _mapping("tidal--1~alb-b", DOMAIN, f"{DOMAIN}--1"),
            _mapping("alb-b-prov", "tidal", "tidal--1"),
        },
    )
    album_only_self = _make_album(
        "self-only",
        f"{DOMAIN}--1",
        "Self Only",
        mappings={_mapping("self-only", DOMAIN, f"{DOMAIN}--1")},
    )
    mass.music.albums.library_albums.append(album_b)

    full_track_b = _make_track(
        "trk-b",
        "tidal--1",
        "Track B",
        album=ItemMapping(
            item_id="alb-b", provider="library", name="Album B", media_type=MediaType.ALBUM
        ),
    )
    tidal.tracks["trk-b"] = full_track_b

    playlist = Playlist(
        item_id="10",
        provider="library",
        name="Hörbücher",
        provider_mappings={_mapping("pl-mix", "builtin", "builtin")},
    )
    mass.music.playlists.library_playlists = [playlist]
    mass.music.playlists.playlist_items[("builtin", "pl-mix")] = [
        Audiobook(
            item_id="book-1",
            provider=f"{DOMAIN}--1",
            name="Recursive Book",
            provider_mappings={_mapping("book-1", DOMAIN, f"{DOMAIN}--1")},
        ),
        _make_track("trk-b", "tidal--1", "Track B", album=None),
        _make_track("trk-a", "tidal--1", "Track A", album=album_a),
        _make_track("trk-self", f"{DOMAIN}--1", "Self Track", album=album_only_self),
    ]

    result = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )

    assert result.albums == [
        ResolvedSourceAlbum(
            book_id="tidal--1~alb-b-prov",
            source_instance="tidal--1",
            source_album_id="alb-b-prov",
        ),
        ResolvedSourceAlbum(
            book_id="tidal--1~alb-a",
            source_instance="tidal--1",
            source_album_id="alb-a",
        ),
    ]
    assert result.deferred_reason is None
    assert result.skipped_items == []
    assert mass.music.tracks.get_calls == [("trk-b", "tidal--1", False)]
    assert mass.music.albums.get_calls == [("alb-b", "library", False)]


async def test_playlist_adapter_handles_2_10_and_dev_contracts() -> None:
    """``iter_playlist_tracks`` supports 2.10 async-gen, dev iter_tracks, and list tracks()."""
    track_one = _make_track("t1", "tidal--1", "Chapter 1")
    track_two = _make_track("t2", "tidal--1", "Chapter 2")

    # 1. MA 2.10.14 AsyncGenerator tracks()
    mass_210 = FakeMass()
    builtin_210 = FakeUpstreamProvider(mass_210, "builtin", "builtin", is_streaming_provider=False)
    mass_210.register_provider(builtin_210)
    mass_210.music.playlists.playlist_items[("builtin", "pl-1")] = [track_one, track_two]
    got_210 = [item async for item in iter_playlist_tracks(mass_210.as_mass(), "pl-1", "builtin")]
    assert got_210 == [track_one, track_two]

    # 2. MA dev iter_tracks()
    mass_dev = FakeMass()
    mass_dev.music.playlists = FakeDevPlaylistsController(mass_dev)
    builtin_dev = FakeUpstreamProvider(mass_dev, "builtin", "builtin", is_streaming_provider=False)
    mass_dev.register_provider(builtin_dev)
    mass_dev.music.playlists.playlist_items[("builtin", "pl-1")] = [track_one, track_two]
    got_dev = [item async for item in iter_playlist_tracks(mass_dev.as_mass(), "pl-1", "builtin")]
    assert got_dev == [track_one, track_two]

    # 3. Coroutine list-returning tracks() without iter_tracks
    mass_list = FakeMass()
    mass_list.music.playlists = FakeListPlaylistsController(mass_list)
    builtin_list = FakeUpstreamProvider(
        mass_list, "builtin", "builtin", is_streaming_provider=False
    )
    mass_list.register_provider(builtin_list)
    mass_list.music.playlists.playlist_items[("builtin", "pl-1")] = [track_one, track_two]
    got_list = [item async for item in iter_playlist_tracks(mass_list.as_mass(), "pl-1", "builtin")]
    assert got_list == [track_one, track_two]


def test_get_exact_music_provider_prevents_sibling_fallback() -> None:
    """Exact lookup returns None for offline instance instead of falling back to sibling."""
    mass = FakeMass()
    wife = FakeUpstreamProvider(
        mass, "tidal--wife", "tidal", is_streaming_provider=True, available=False
    )
    husband = FakeUpstreamProvider(
        mass, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    mass.register_provider(wife)
    mass.register_provider(husband)

    # Verify our FakeMass models the real MA sibling-fallback trap first.
    assert mass.get_provider("tidal--wife") is husband

    assert get_exact_music_provider(mass.as_mass(), "tidal--wife") is None
    assert get_exact_music_provider(mass.as_mass(), "tidal") is None
    resolved_husband = get_exact_music_provider(mass.as_mass(), "tidal--husband")
    assert cast("object", resolved_husband) is husband

    # Unloading provider and album_audiobooks self-instance must always be rejected.
    husband.unloading = True
    assert get_exact_music_provider(mass.as_mass(), "tidal--husband") is None
    self_prov = FakeUpstreamProvider(mass, f"{DOMAIN}--1", DOMAIN, is_streaming_provider=False)
    mass.register_provider(self_prov)
    assert get_exact_music_provider(mass.as_mass(), f"{DOMAIN}--1") is None


async def test_discover_verifies_playlist_provider_before_and_after_iteration() -> None:
    """Missing playlist provider before or mid-iteration sets ``deferred_reason``."""
    # A. Offline BEFORE iterating (even though FakePlaylists silently yields [])
    mass_a = FakeMass()
    wife_a = FakeUpstreamProvider(
        mass_a, "tidal--wife", "tidal", is_streaming_provider=True, available=False
    )
    husband_a = FakeUpstreamProvider(
        mass_a, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    mass_a.register_provider(wife_a)
    mass_a.register_provider(husband_a)
    mass_a.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-w", "tidal", "tidal--wife")},
        )
    ]
    res_a = await discover_source_albums(mass_a.as_mass(), "Hörbücher", "", "")
    assert res_a.deferred_reason is not None
    assert res_a.albums == []

    # B. Goes offline MID-iteration (caught by AFTER verification)
    mass_b = FakeMass()
    wife_b = FakeUpstreamProvider(
        mass_b, "tidal--wife", "tidal", is_streaming_provider=True, available=True
    )
    mass_b.register_provider(wife_b)
    alb_b = _make_album("alb-1", "tidal--wife", "Book 1")
    mass_b.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-w", "tidal", "tidal--wife")},
        )
    ]
    mass_b.music.playlists.playlist_items[("tidal--wife", "pl-w")] = [
        _make_track("t1", "tidal--wife", "Ch1", album=alb_b)
    ]
    mass_b.music.playlists.on_yield_track = lambda _idx, _item: setattr(wife_b, "available", False)
    res_b = await discover_source_albums(mass_b.as_mass(), "Hörbücher", "", "")
    assert res_b.deferred_reason is not None


async def test_discover_defers_for_unready_source_filter_known_instances_and_explicit_uri() -> None:
    """Offline configured source, known_source_instances, or explicit URI provider defers."""
    # Configured source_provider unready
    mass_c = FakeMass()
    wife_c = FakeUpstreamProvider(
        mass_c, "tidal--wife", "tidal", is_streaming_provider=True, available=False
    )
    husband_c = FakeUpstreamProvider(
        mass_c, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    mass_c.register_provider(wife_c)
    mass_c.register_provider(husband_c)
    res_c = await discover_source_albums(mass_c.as_mass(), "", "", "tidal--wife")
    assert res_c.deferred_reason is not None

    # Offline known_source_instances: configured, but not loaded
    mass_d = FakeMass()
    mass_d.register_provider(
        FakeUpstreamProvider(
            mass_d, "filesystem_local--nas", "filesystem_local", is_streaming_provider=False
        )
    )
    mass_d.unregister_provider("filesystem_local--nas")
    res_d = await discover_source_albums(
        mass_d.as_mass(), "", "", "", known_source_instances={"filesystem_local--nas"}
    )
    assert res_d.deferred_reason is not None
    # A known source and a configured source whose configuration is gone are not awaited.
    mass_d.config.remove("providers/filesystem_local--nas")
    res_removed = await discover_source_albums(
        mass_d.as_mass(),
        "",
        "",
        "filesystem_local--nas",
        known_source_instances={"filesystem_local--nas"},
    )
    assert res_removed.deferred_reason is None

    # Explicit album_uris points to offline account while sibling is online
    mass_e = FakeMass()
    wife_e = FakeUpstreamProvider(
        mass_e, "tidal--wife", "tidal", is_streaming_provider=True, available=False
    )
    husband_e = FakeUpstreamProvider(
        mass_e, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    husband_e.albums["999"] = _make_album("999", "tidal--husband", "Wrong Account")
    mass_e.register_provider(wife_e)
    mass_e.register_provider(husband_e)
    res_e = await discover_source_albums(mass_e.as_mass(), "", "tidal--wife://album/999", "")
    assert res_e.deferred_reason is not None
    assert res_e.albums == []


async def test_discover_omits_foreign_only_album_when_source_provider_loaded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Album belonging only to another account is omitted with warning when configured source is up."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    wife = FakeUpstreamProvider(
        mass, "tidal--wife", "tidal", is_streaming_provider=True, available=True
    )
    husband = FakeUpstreamProvider(
        mass, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    mass.register_provider(builtin)
    mass.register_provider(wife)
    mass.register_provider(husband)

    husband_album = _make_album("alb-h", "tidal--husband", "Husband Only")
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        )
    ]
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("t-h", "tidal--husband", "Ch1", album=husband_album)
    ]

    with caplog.at_level(logging.WARNING):
        res = await discover_source_albums(
            mass.as_mass(),
            playlist_name="Hörbücher",
            album_uris_raw="",
            source_provider_filter="tidal--wife",
        )

    assert res.albums == []
    assert res.skipped_items == []
    assert res.deferred_reason is None
    assert "tidal--wife" in caplog.text


async def test_discover_deduplicates_deterministically_across_set_orders_and_uris() -> None:
    """Equivalent albums from playlist and explicit URIs resolve deterministically and deduplicate."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    fs = FakeUpstreamProvider(
        mass, "filesystem_local--1", "filesystem_local", is_streaming_provider=False
    )
    tidal = FakeUpstreamProvider(mass, "tidal--1", "tidal", is_streaming_provider=True)
    mass.register_provider(builtin)
    mass.register_provider(fs)
    mass.register_provider(tidal)

    lib_album = _make_album(
        "42",
        "library",
        "Shared Book",
        mappings={
            _mapping("tidal-42", "tidal", "tidal--1", in_library=True),
            _mapping("fs-42", "filesystem_local", "filesystem_local--1", in_library=True),
        },
    )
    mass.music.albums.library_albums.append(lib_album)
    playlist = Playlist(
        item_id="1",
        provider="library",
        name="Hörbücher",
        provider_mappings={_mapping("pl-b", "builtin", "builtin")},
    )
    mass.music.playlists.library_playlists = [playlist]
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("trk-1", "tidal--1", "Part 1", album=lib_album),
        _make_track("trk-2", "filesystem_local--1", "Part 2", album=lib_album),
    ]

    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="library://album/42\ntidal--1://album/tidal-42",
        source_provider_filter="",
    )
    assert res.albums == [
        ResolvedSourceAlbum(
            book_id="filesystem_local--1~fs-42",
            source_instance="filesystem_local--1",
            source_album_id="fs-42",
        )
    ]
    assert res.deferred_reason is None


async def test_timeline_uses_get_album_tracks_unified_rounding_and_can_seek_flag(
    tmp_path: Path,
) -> None:
    """Timeline fetches via ``source_provider.get_album_tracks``, rounds cumulatively, sets can_seek."""
    mass = FakeMass()
    provider = FakeUpstreamProvider(mass, "tidal--wife", "tidal", is_streaming_provider=True)
    mass.register_provider(provider)

    album = _make_album("alb-1", "tidal--wife", "Das Buch")
    provider.albums["alb-1"] = album
    # Deliberately out of order to verify sort_album_tracks by (disc_number, track_number).
    provider.album_tracks["alb-1"] = [
        _with_order(_make_track("trk-3", "tidal--wife", "Kapitel 3", duration=15), 2, 1),
        _with_order(_make_track("trk-1", "tidal--wife", "Kapitel 1", duration=10), 1, 1),
        _with_order(_make_track("trk-2", "tidal--wife", "Kapitel 2", duration=20), 1, 2),
    ]

    state = StateStore(tmp_path / "state.json")
    await state.load()
    book_id = build_book_id("tidal--wife", "alb-1")
    await state.record_measured_duration(book_id, "trk-1", 10_400, source_instance="tidal--wife")
    await state.record_measured_duration(book_id, "trk-2", 20_200, source_instance="tidal--wife")

    timeline = await load_book_timeline(mass.as_mass(), book_id, state)

    assert provider.get_album_tracks_calls == ["alb-1"]
    assert mass.music.albums.tracks_calls == []
    assert mass.music.albums.get_calls == [("alb-1", "tidal--wife", False)]
    assert [t.item_id for t in timeline.tracks] == ["trk-1", "trk-2", "trk-3"]
    assert timeline.chapter_starts_s == [0, 10, 31]
    assert timeline.total_duration_s == 46
    assert timeline.can_seek is True
    assert timeline.specs == [
        TrackPlaybackSpec(track_id="trk-1", duration_ms=10_400, start_s=0),
        TrackPlaybackSpec(track_id="trk-2", duration_ms=20_200, start_s=10),
        TrackPlaybackSpec(track_id="trk-3", duration_ms=15_000, start_s=31),
    ]
    assert timeline.chapters == [
        MediaItemChapter(position=1, name="Kapitel 1", start=0.0, end=10.0),
        MediaItemChapter(position=2, name="Kapitel 2", start=10.0, end=31.0),
        MediaItemChapter(position=3, name="Kapitel 3", start=31.0, end=46.0),
    ]

    # Stable signature matching identical timeline, changing when duration/chapters change.
    timeline_again = await load_book_timeline(mass.as_mass(), book_id, state)
    assert timeline.library_signature == timeline_again.library_signature
    assert len(timeline.library_signature) == 64

    # Intermediate 0 ms track sets can_seek=False while keeping a browsable Audiobook.
    zero_tracks = [
        _with_order(_make_track("z1", "tidal--wife", "Prolog", duration=0), 1, 1),
        _with_order(_make_track("z2", "tidal--wife", "Teil 1", duration=10), 1, 2),
        _with_order(_make_track("z3", "tidal--wife", "Teil 2", duration=5), 1, 3),
    ]
    sorted_zero = sort_album_tracks(zero_tracks)
    assert compute_track_durations_ms(sorted_zero, {}, "tidal--wife") == [0, 10_000, 5_000]
    zero_timeline = build_timeline_from_tracks("tidal--wife", "alb-zero", album, zero_tracks, {})
    assert isinstance(zero_timeline, BookTimeline)
    assert zero_timeline.can_seek is False
    assert zero_timeline.total_duration_s == 15
    assert zero_timeline.library_signature != timeline.library_signature
    browsable = timeline_to_audiobook("aa--1", "tidal--wife~alb-zero", zero_timeline)
    assert isinstance(browsable, Audiobook)
    assert browsable.duration == 15
    assert len(browsable.metadata.chapters or []) == 3

    # Unavailable exact source raises SourceUnavailableError (no sibling fallback).
    sibling = FakeUpstreamProvider(mass, "tidal--husband", "tidal", is_streaming_provider=True)
    sibling.albums["alb-1"] = album
    sibling.album_tracks["alb-1"] = list(provider.album_tracks["alb-1"])
    mass.register_provider(sibling)
    provider.available = False
    with pytest.raises(SourceUnavailableError, match="tidal--wife"):
        await load_book_timeline(mass.as_mass(), book_id, state)


async def test_timeline_can_seek_trailing_and_single_zero_and_recursive_guard(
    tmp_path: Path,
) -> None:
    """Final 0 ms track remains seekable; single 0 ms is unseekable; self-ID fails hard."""
    album = _make_album("alb-edge", "tidal--wife", "Edge Book")

    # Final 0 ms track keeps can_seek=True when preceding tracks and total_duration_s are > 0.
    trailing_zero_tracks = [
        _with_order(_make_track("tz1", "tidal--wife", "Teil 1", duration=10), 1, 1),
        _with_order(_make_track("tz2", "tidal--wife", "Teil 2", duration=5), 1, 2),
        _with_order(_make_track("tz3", "tidal--wife", "Epilog", duration=0), 1, 3),
    ]
    trailing_zero_timeline = build_timeline_from_tracks(
        "tidal--wife", "alb-tz", album, trailing_zero_tracks, {}
    )
    assert trailing_zero_timeline.chapter_starts_s == [0, 10, 15]
    assert trailing_zero_timeline.total_duration_s == 15
    assert trailing_zero_timeline.can_seek is True

    # Single 0 ms track yields can_seek=False.
    single_zero_timeline = build_timeline_from_tracks(
        "tidal--wife",
        "alb-sz",
        album,
        [_with_order(_make_track("sz1", "tidal--wife", "Empty", duration=0), 1, 1)],
        {},
    )
    assert single_zero_timeline.total_duration_s == 0
    assert single_zero_timeline.can_seek is False

    # Removed/unloaded self-instance book_id raises MediaNotFoundError (not SourceUnavailableError).
    mass = FakeMass()
    state = StateStore(tmp_path / "state.json")
    await state.load()
    with pytest.raises(MediaNotFoundError, match="recursive"):
        await load_book_timeline(mass.as_mass(), f"{DOMAIN}--old~1", state)


async def test_build_audiobook_metadata_unique_mapping_and_null_playlog_fields(
    tmp_path: Path,
) -> None:
    """``build_audiobook`` maps metadata cleanly, marks ``is_unique=True``, leaves playlog None."""
    mass = FakeMass()
    provider = FakeUpstreamProvider(mass, "tidal--1", "tidal", is_streaming_provider=True)
    mass.register_provider(provider)

    artists: UniqueList[Artist | ItemMapping] = UniqueList(
        [
            Artist(
                item_id="art-1",
                provider="tidal--1",
                name="Andy Weir",
                provider_mappings={_mapping("art-1", "tidal", "tidal--1")},
            ),
            Artist(
                item_id="art-2",
                provider="tidal--1",
                name="Richard Poe",
                provider_mappings={_mapping("art-2", "tidal", "tidal--1")},
            ),
        ]
    )
    album = Album(
        item_id="alb-99",
        provider="tidal--1",
        name="Der Marsianer",
        artists=artists,
        metadata=MediaItemMetadata(
            description="Stranded on Mars.",
            images=UniqueList(
                [
                    MediaItemImage(
                        type=ImageType.THUMB,
                        path="https://example.invalid/cover.jpg",
                        provider="tidal--1",
                        remotely_accessible=True,
                    )
                ]
            ),
        ),
        provider_mappings={_mapping("alb-99", "tidal", "tidal--1")},
    )
    provider.albums["alb-99"] = album
    provider.album_tracks["alb-99"] = [
        _with_order(_make_track("t1", "tidal--1", "Sol 1", duration=120), 1, 1),
        _with_order(_make_track("t2", "tidal--1", "Sol 6", duration=180), 1, 2),
    ]

    book_id = build_book_id("tidal--1", "alb-99")
    state = StateStore(tmp_path / "state.json")
    await state.load()
    ts = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    await state.record_progress(
        book_id, 95_000, fully_played=False, updated_at=ts, source_instance="tidal--1"
    )
    await state.record_rewind_anchor(book_id, 95_000, 85_000)

    book = await build_audiobook(mass.as_mass(), "album_audiobooks--1", book_id, state)

    assert book.item_id == book_id
    assert book.provider == "album_audiobooks--1"
    assert book.name == "Der Marsianer"
    assert list(book.authors) == ["Andy Weir", "Richard Poe"]
    assert all(isinstance(author, str) for author in book.authors)
    assert book.duration == 300
    assert book.metadata.description == "Stranded on Mars."
    assert book.metadata.images is not None
    assert [img.path for img in book.metadata.images] == ["https://example.invalid/cover.jpg"]
    assert book.metadata.chapters == [
        MediaItemChapter(position=1, name="Sol 1", start=0.0, end=120.0),
        MediaItemChapter(position=2, name="Sol 6", start=120.0, end=300.0),
    ]
    assert book.provider_mappings == {
        ProviderMapping(
            item_id=book_id,
            provider_domain=DOMAIN,
            provider_instance="album_audiobooks--1",
            available=True,
            is_unique=True,
        )
    }
    mapping = next(iter(book.provider_mappings))
    assert mapping.is_unique is True
    assert mapping.available is True
    assert book.fully_played is None
    assert book.resume_position_ms is None


async def test_book_id_and_album_uri_validation(tmp_path: Path) -> None:
    """ID helpers and album URI parser validate inputs strictly."""
    assert build_book_id("tidal--wife", "alb~1") == "tidal--wife~alb~1"
    assert parse_book_id("tidal--wife~alb~1") == ("tidal--wife", "alb~1")

    with pytest.raises(ValueError, match="must not contain"):
        build_book_id("bad~id", "1")
    with pytest.raises(ValueError, match="source_instance"):
        build_book_id("", "1")
    with pytest.raises(ValueError, match="source_album_id"):
        build_book_id("tidal--1", "")

    for bad_book_id in ("bad", "~1", "tidal--1~", ""):
        with pytest.raises(MediaNotFoundError):
            parse_book_id(bad_book_id)

    mass = FakeMass()
    local_file = tmp_path / "audio.mp3"
    local_file.write_bytes(b"ID3")

    parsed = await parse_album_uri_list(
        mass.as_mass(),
        "library://album/42, tidal--1://album/99\nfilesystem_local--1://album/books/hobbit",
    )
    assert parsed == [
        ("library", "42"),
        ("tidal--1", "99"),
        ("filesystem_local--1", "books/hobbit"),
    ]
    assert await parse_album_uri_list(mass.as_mass(), "  \n , ") == []

    for bad_raw in (
        str(local_file),
        "/nonexistent/path.mp3",
        "://album/1",
        "tidal--1://track/1",
        "tidal--1://playlist/1",
        "spotify:album:4aawyAB9vmqN3uQ7FjRGTy",
        "http://example.com/stream.mp3",
        f"{DOMAIN}://album/1",
    ):
        with pytest.raises(ValueError, match="Album URI"):
            await parse_album_uri_list(mass.as_mass(), bad_raw)


async def test_discover_supports_playlist_uri_none_inputs_and_skips_bad_uris(
    tmp_path: Path,
) -> None:
    """Discovery accepts playlist URIs, normalizes None settings, and records bad URIs."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal = FakeUpstreamProvider(mass, "tidal--1", "tidal", is_streaming_provider=True)
    mass.register_provider(builtin)
    mass.register_provider(tidal)

    album = _make_album("alb-uri", "tidal--1", "URI Album")
    playlist = Playlist(
        item_id="7",
        provider="library",
        name="Whatever",
        provider_mappings={_mapping("pl-7", "builtin", "builtin")},
    )
    mass.music.playlists.library_playlists = [playlist]
    mass.music.playlists.playlist_items[("builtin", "pl-7")] = [
        _make_track("trk-7", "tidal--1", "Ch 1", album=album)
    ]

    res_uri = await discover_source_albums(
        mass.as_mass(),
        playlist_name="library://playlist/7",
        album_uris_raw="tidal--1://track/wrong, tidal--1://album/missing",
        source_provider_filter="",
    )
    assert res_uri.albums == [
        ResolvedSourceAlbum(
            book_id="tidal--1~alb-uri",
            source_instance="tidal--1",
            source_album_id="alb-uri",
        )
    ]
    assert res_uri.playlist_library_uri == "library://playlist/7"
    assert len(res_uri.skipped_items) == 2
    assert res_uri.deferred_reason is None

    # Normalize None string settings cleanly without crashing.
    none_str = cast("str", None)
    res_none = await discover_source_albums(mass.as_mass(), none_str, none_str, none_str)
    assert res_none == DiscoveryResult(
        albums=[],
        playlist_library_uri=None,
        playlist_provider_mappings=(),
        deferred_reason=None,
        skipped_items=[],
    )

    # Empty album tracks raises MediaNotFoundError in load_book_timeline.
    tidal.albums["empty-alb"] = _make_album("empty-alb", "tidal--1", "Empty Album")
    tidal.album_tracks["empty-alb"] = []
    state = StateStore(tmp_path / "state.json")
    await state.load()
    with pytest.raises(MediaNotFoundError, match="has no tracks"):
        await load_book_timeline(mass.as_mass(), build_book_id("tidal--1", "empty-alb"), state)


async def test_fakes_config_streams_and_poisoned_albums_tracks() -> None:
    """Shared MA fakes model config encryption, streams.audio, and merged albums.tracks."""
    mass = FakeMass()
    provider = FakeUpstreamProvider(mass, "tidal--1", "tidal")
    mass.register_provider(provider)
    provider.tracks["trk-1"] = _make_track("trk-1", "tidal--1", "Chapter 1")
    provider.pcm_streams["trk-1"] = [b"pcm-a", b"pcm-b"]

    mass.config.set("providers/tidal--1/setup_data/token", mass.config.encrypt_string("secret"))
    mass.config.set_raw_provider_config_value("tidal--1", "playlist_name", "Hörbücher")
    assert mass.config.get_provider_setup_value("tidal--1", "token") == "secret"
    assert mass.config.get_raw_provider_config_value("tidal--1", "playlist_name") == "Hörbücher"

    details = await provider.get_stream_details("trk-1")
    chunks = [chunk async for chunk in mass.streams.audio.get_media_stream(details, PCM_FORMAT)]
    assert chunks == [b"pcm-a", b"pcm-b"]
    provider.pcm_streams["trk-1"] = []
    with pytest.raises(AudioError, match="No audio was received"):
        _ = [chunk async for chunk in mass.streams.audio.get_media_stream(details, PCM_FORMAT)]
    with pytest.raises(MediaNotFoundError, match="Media file not found: 4"):
        await provider.get_stream_details("4")

    merged = await mass.music.albums.tracks("alb-1", "tidal--1")
    assert merged[0].provider == "foreign--account"


async def test_discover_ignores_self_playlist_uri_and_blocks_hydration_sibling_fallback() -> None:
    """Self-playlist URIs are ignored and offline track/album hydration defers without fallback."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    wife = FakeUpstreamProvider(
        mass, "tidal--wife", "tidal", is_streaming_provider=True, available=False
    )
    husband = FakeUpstreamProvider(
        mass, "tidal--husband", "tidal", is_streaming_provider=True, available=True
    )
    husband.tracks["trk-unhydrated"] = _make_track(
        "trk-unhydrated",
        "tidal--husband",
        "Wrong Husband Track",
        album=_make_album("alb-h", "tidal--husband", "Wrong Husband Album"),
    )
    husband.albums["alb-item"] = _make_album("alb-item", "tidal--husband", "Wrong Husband Album")
    mass.register_provider(builtin)
    mass.register_provider(wife)
    mass.register_provider(husband)

    # Self-playlist URI and library playlist solely mapped to DOMAIN must both be ignored cleanly.
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="20",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        ),
        Playlist(
            item_id="99",
            provider="library",
            name="Self Library Playlist",
            provider_mappings={_mapping("pl-s", DOMAIN, f"{DOMAIN}--1")},
        ),
    ]
    for self_pl_uri in (f"{DOMAIN}--1://playlist/pl-self", "library://playlist/99"):
        res_self_pl = await discover_source_albums(
            mass.as_mass(),
            playlist_name=self_pl_uri,
            album_uris_raw="",
            source_provider_filter="",
        )
        assert res_self_pl == DiscoveryResult(
            albums=[],
            playlist_library_uri=None,
            playlist_provider_mappings=(),
            deferred_reason=None,
            skipped_items=[],
        )

    # Builtin playlist with unhydrated Track(album=None, provider="tidal--wife")
    # and Track(album=ItemMapping(provider="tidal--wife")) must defer without falling back.
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("trk-unhydrated", "tidal--wife", "Ch 1", album=None),
        _make_track(
            "trk-mapping",
            "builtin",
            "Ch 2",
            album=ItemMapping(
                item_id="alb-item",
                provider="tidal--wife",
                name="Wife Album",
                media_type=MediaType.ALBUM,
            ),
        ),
    ]

    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )
    assert res.albums == []
    assert res.skipped_items == []
    assert res.deferred_reason is not None
    assert "tidal--wife" in res.deferred_reason
    assert mass.music.tracks.get_calls == []
    assert mass.music.albums.get_calls == []


async def test_discover_preserves_canonical_priority_when_higher_priority_source_offline() -> None:
    """Offline higher-priority mapping defers instead of flipping canonical book_id to fallback."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    fs = FakeUpstreamProvider(
        mass,
        "filesystem_local--1",
        "filesystem_local",
        is_streaming_provider=False,
        available=False,
    )
    tidal = FakeUpstreamProvider(
        mass, "tidal--1", "tidal", is_streaming_provider=True, available=True
    )
    mass.register_provider(builtin)
    mass.register_provider(fs)
    mass.register_provider(tidal)

    lib_album = _make_album(
        "42",
        "library",
        "Dual Source Book",
        mappings={
            _mapping("tidal-42", "tidal", "tidal--1", available=True, in_library=True),
            _mapping("fs-42", "filesystem_local", "filesystem_local--1", available=True),
        },
    )
    mass.music.albums.library_albums.append(lib_album)
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        )
    ]
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("trk-1", "tidal--1", "Part 1", album=lib_album)
    ]

    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )
    assert res.albums == []
    assert res.deferred_reason is not None
    assert "filesystem_local--1" in res.deferred_reason


async def test_timeline_takes_track_ids_of_the_exact_source_from_library_rows(
    tmp_path: Path,
) -> None:
    """Library-shaped album tracks are addressed by their mapping on the source instance."""
    mass = FakeMass()
    fs1 = FakeUpstreamProvider(
        mass, "filesystem_local--fs1", "filesystem_local", is_streaming_provider=False
    )
    mass.register_provider(fs1)
    fs1.albums["Kling/Buch"] = _make_album("Kling/Buch", "filesystem_local--fs1", "Buch")
    fs1.album_tracks["Kling/Buch"] = [
        _with_order(_make_track("Kling/Buch/01.flac", "filesystem_local--fs1", "Eins"), 1, 1),
        _with_order(_make_track("Kling/Buch/02.flac", "filesystem_local--fs1", "Zwei"), 1, 2),
    ]
    rows = fs1.import_album_to_library("Kling/Buch")
    # A sibling instance on the same folder adds its own mapping to the shared library row.
    rows[0].provider_mappings.add(
        _mapping("Kling/Buch/01.flac", "filesystem_local", "filesystem_local--fs2")
    )
    state = StateStore(tmp_path / "state.json")
    await state.load()
    book_id = build_book_id("filesystem_local--fs1", "Kling/Buch")
    await state.record_measured_duration(book_id, "Kling/Buch/01.flac", 10_400)

    timeline = await load_book_timeline(mass.as_mass(), book_id, state)

    assert [track.item_id for track in timeline.tracks] == ["1", "2"]
    assert timeline.specs == [
        TrackPlaybackSpec(track_id="Kling/Buch/01.flac", duration_ms=10_400, start_s=0),
        TrackPlaybackSpec(track_id="Kling/Buch/02.flac", duration_ms=10_000, start_s=10),
    ]

    # A row without a mapping on the source instance has no id the source knows.
    rows[1].provider_mappings = {
        _mapping("Kling/Buch/02.flac", "filesystem_local", "filesystem_local--fs2")
    }
    with pytest.raises(MediaNotFoundError, match="filesystem_local--fs1"):
        build_timeline_from_tracks(
            "filesystem_local--fs1", "Kling/Buch", fs1.albums["Kling/Buch"], rows, {}
        )


def test_tracks_without_disc_number_sort_as_disc_one() -> None:
    """A track without disc number (0) belongs to disc 1 and keeps its place by track number."""
    tracks = [
        _with_order(_make_track("d2", "tidal--1", "Zwei-Eins"), 2, 1),
        _with_order(_make_track("d1t3", "tidal--1", "Eins-Drei"), 1, 3),
        _with_order(_make_track("none2", "tidal--1", "Ohne-Zwei"), 0, 2),
        _with_order(_make_track("d1t1", "tidal--1", "Eins-Eins"), 1, 1),
    ]
    assert [track.item_id for track in sort_album_tracks(tracks)] == [
        "d1t1",
        "none2",
        "d1t3",
        "d2",
    ]


def test_cover_falls_back_to_the_first_track_that_has_an_image() -> None:
    """An album without images takes the cover of its first track that has one."""
    cover = MediaItemImage(type=ImageType.THUMB, path="cover.jpg", provider="tidal--1")
    album = _make_album("alb-1", "tidal--1", "Buch")
    first = _with_order(_make_track("t1", "tidal--1", "Eins"), 1, 1)
    second = _with_order(_make_track("t2", "tidal--1", "Zwei"), 1, 2)
    second.metadata.images = UniqueList([cover])
    timeline = build_timeline_from_tracks("tidal--1", "alb-1", album, [first, second], {})

    book = timeline_to_audiobook("album_audiobooks--1", "tidal--1~alb-1", timeline)
    assert list(book.metadata.images or []) == [cover]


async def test_hydrated_library_track_resolves_its_album_on_the_playlist_tracks_instance() -> None:
    """A playlist track without album that MA serves as a library row keeps its own instance."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal_a = FakeUpstreamProvider(mass, "tidal--a", "tidal")
    tidal_b = FakeUpstreamProvider(mass, "tidal--b", "tidal")
    for provider in (builtin, tidal_a, tidal_b):
        mass.register_provider(provider)
    tidal_b.albums["alb-1"] = _make_album("alb-1", "tidal--b", "Buch")
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        )
    ]
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("trk-1", "tidal--b", "Eins")
    ]
    # tracks.get answers from the library first: a row that both accounts map, whose album
    # reference names the domain only.
    library_row = _make_track(
        "5",
        "library",
        "Eins",
        album=ItemMapping(
            item_id="alb-1", provider="tidal", name="Buch", media_type=MediaType.ALBUM
        ),
    )
    library_row.provider_mappings = {
        _mapping("trk-1", "tidal", "tidal--a"),
        _mapping("trk-1", "tidal", "tidal--b"),
    }
    mass.music.tracks.library_tracks.append(library_row)

    res = await discover_source_albums(
        mass.as_mass(), playlist_name="Hörbücher", album_uris_raw="", source_provider_filter=""
    )
    assert [album.book_id for album in res.albums] == ["tidal--b~alb-1"]
    assert res.skipped_items == []


async def test_discovery_reads_the_same_playlist_and_sources_for_every_session_user() -> None:
    """Neither the playlist mapping read nor a share URI's source depend on the user filter."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal = FakeUpstreamProvider(mass, "tidal--1", "tidal")
    for provider in (builtin, tidal):
        mass.register_provider(provider)
    tidal.albums["alb-u"] = _make_album("alb-u", "tidal--1", "Per URI")
    # A library playlist mapped on two providers; without a user MA reads the builtin one.
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={
                _mapping("pl-b", "builtin", "builtin"),
                _mapping("pl-t", "tidal", "tidal--1"),
            },
        )
    ]
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track("trk-b", "tidal--1", "B", album=_make_album("alb-b", "tidal--1", "Builtin"))
    ]
    mass.music.playlists.playlist_items[("tidal--1", "pl-t")] = [
        _make_track("trk-t", "tidal--1", "T", album=_make_album("alb-t", "tidal--1", "Tidal"))
    ]
    expected = [
        build_book_id("tidal--1", "alb-b"),
        build_book_id("tidal--1", "alb-u"),
    ]

    for user_filter in ([], ["tidal--1"], ["builtin"]):
        token = current_user.set(
            User(user_id="u", username="u", role=UserRole.USER, provider_filter=user_filter)
        )
        try:
            res = await discover_source_albums(
                mass.as_mass(),
                playlist_name="Hörbücher",
                album_uris_raw="tidal://album/alb-u",
                source_provider_filter="",
            )
        finally:
            current_user.reset(token)
        assert [album.book_id for album in res.albums] == expected, user_filter
        assert res.deferred_reason is None
    assert mass.music.playlists.library_items_calls == []


async def test_entries_of_a_removed_source_are_skipped_and_of_an_offline_one_defer() -> None:
    """Playlist entries and URIs of a deleted account are skipped; a configured one defers."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    gone = FakeUpstreamProvider(mass, "tidal--gone", "tidal")
    for provider in (builtin, gone):
        mass.register_provider(provider)
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        )
    ]
    # builtin keeps an entry whose provider is not loaded (providers/builtin
    # _resolve_playlist_item), naming the album by domain only.
    entry = _make_track(
        "trk-1",
        "tidal--gone",
        "Eins",
        album=ItemMapping(
            item_id="alb-1", provider="tidal", name="Buch", media_type=MediaType.ALBUM
        ),
    )
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [entry]
    uri = "tidal--gone://album/alb-2"

    mass.unregister_provider("tidal--gone")
    offline = await discover_source_albums(
        mass.as_mass(), playlist_name="Hörbücher", album_uris_raw=uri, source_provider_filter=""
    )
    assert offline.deferred_reason is not None
    assert offline.skipped_items == []

    mass.config.remove("providers/tidal--gone")
    removed = await discover_source_albums(
        mass.as_mass(), playlist_name="Hörbücher", album_uris_raw=uri, source_provider_filter=""
    )
    assert removed.deferred_reason is None
    assert removed.albums == []
    assert [(ref, type(err)) for ref, err in removed.skipped_items] == [
        (entry.uri, MediaNotFoundError),
        (uri, MediaNotFoundError),
    ]


async def test_playlist_album_reference_by_domain_resolves_on_the_tracks_own_instance() -> None:
    """A domain-only album reference resolves on the playlist track's instance, not a sibling."""
    mass = FakeMass()
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    fs1 = FakeUpstreamProvider(
        mass, "filesystem_local--fs1", "filesystem_local", is_streaming_provider=False
    )
    fs2 = FakeUpstreamProvider(
        mass, "filesystem_local--fs2", "filesystem_local", is_streaming_provider=False
    )
    for provider in (builtin, fs1, fs2):
        mass.register_provider(provider)
    # fs1 imports into the library, fs2 does not: only fs1 maps the library album.
    mass.music.albums.library_albums.append(
        _make_album(
            "7",
            "library",
            "Buch",
            mappings={_mapping("Kling/Buch", "filesystem_local", "filesystem_local--fs1")},
        )
    )
    fs2.albums["Kling/Buch"] = _make_album("Kling/Buch", "filesystem_local--fs2", "Buch")
    mass.music.playlists.library_playlists = [
        Playlist(
            item_id="1",
            provider="library",
            name="Hörbücher",
            provider_mappings={_mapping("pl-b", "builtin", "builtin")},
        )
    ]
    # helpers/playlists.py _construct_track: the track carries its instance, the album
    # reference only the album's provider_domain.
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [
        _make_track(
            "Kling/Buch/02.flac",
            "filesystem_local--fs2",
            "Zwei",
            album=ItemMapping(
                item_id="Kling/Buch",
                provider="filesystem_local",
                name="Buch",
                media_type=MediaType.ALBUM,
            ),
        )
    ]
    fs2_book = ResolvedSourceAlbum(
        book_id="filesystem_local--fs2~Kling/Buch",
        source_instance="filesystem_local--fs2",
        source_album_id="Kling/Buch",
    )

    for source_filter in ("", "filesystem_local--fs2"):
        res = await discover_source_albums(
            mass.as_mass(),
            playlist_name="Hörbücher",
            album_uris_raw="",
            source_provider_filter=source_filter,
        )
        assert res.albums == [fs2_book]
        assert res.deferred_reason is None
        assert res.skipped_items == []
    assert mass.music.albums.get_calls == [
        ("Kling/Buch", "filesystem_local--fs2", False),
        ("Kling/Buch", "filesystem_local--fs2", False),
    ]

    # The track's own instance being offline defers instead of resolving on fs1.
    fs2.available = False
    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )
    assert res.albums == []
    assert res.deferred_reason is not None
    assert "filesystem_local--fs2" in res.deferred_reason
    assert len(mass.music.albums.get_calls) == 2

    # A library track on both instances leaves no single instance to resolve the album on.
    fs2.available = True
    shared = _make_track(
        "3",
        "library",
        "Drei",
        album=ItemMapping(
            item_id="Kling/Buch",
            provider="filesystem_local",
            name="Buch",
            media_type=MediaType.ALBUM,
        ),
    )
    shared.provider_mappings = {
        _mapping("Kling/Buch/03.flac", "filesystem_local", "filesystem_local--fs1"),
        _mapping("Kling/Buch/03.flac", "filesystem_local", "filesystem_local--fs2"),
    }
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [shared]
    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )
    assert res.albums == []
    [(skipped_uri, skipped_err)] = res.skipped_items
    assert skipped_uri == shared.uri
    assert isinstance(skipped_err, MediaNotFoundError)
    assert len(mass.music.albums.get_calls) == 2

    # A domain the track has no instance of would resolve on any instance of it.
    foreign = _make_track(
        "trk-9",
        "tidal--1",
        "Neun",
        album=ItemMapping(
            item_id="Kling/Buch",
            provider="filesystem_local",
            name="Buch",
            media_type=MediaType.ALBUM,
        ),
    )
    mass.music.playlists.playlist_items[("builtin", "pl-b")] = [foreign]
    res = await discover_source_albums(
        mass.as_mass(),
        playlist_name="Hörbücher",
        album_uris_raw="",
        source_provider_filter="",
    )
    assert res.albums == []
    [(skipped_uri, skipped_err)] = res.skipped_items
    assert skipped_uri == foreign.uri
    assert isinstance(skipped_err, MediaNotFoundError)
    assert len(mass.music.albums.get_calls) == 2
