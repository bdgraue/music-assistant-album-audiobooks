"""Integration tests for the Album Audiobooks provider against faithful MA 2.10.14 fakes."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from music_assistant_models.auth import User, UserRole
from music_assistant_models.config_entries import ConfigValueType, ProviderConfig
from music_assistant_models.enums import (
    ConfigEntryType,
    EventType,
    ImageType,
    MediaType,
    ProviderFeature,
    TaskStatus,
)
from music_assistant_models.errors import (
    MediaNotFoundError,
    ProviderUnavailableError,
    ResourceTemporarilyUnavailable,
)
from music_assistant_models.media_items import (
    Album,
    Audiobook,
    AudioFormat,
    ItemMapping,
    MediaItemImage,
    Playlist,
    ProviderMapping,
    Track,
    UniqueList,
)
from music_assistant_models.provider import ProviderManifest

from album_audiobooks import SUPPORTED_FEATURES, AlbumAudiobooksProvider, setup
from album_audiobooks.catalog import SourceUnavailableError
from album_audiobooks.constants import (
    CONF_ADAPTIVE_LONG_SECONDS,
    CONF_ADAPTIVE_MEDIUM_SECONDS,
    CONF_ADAPTIVE_SHORT_SECONDS,
    CONF_CHAPTER_SNAP_WINDOW_SECONDS,
    CONF_FIXED_REWIND_SECONDS,
    CONF_REWIND_MODE,
    CONF_SNAP_TO_CHAPTER_START,
    DOMAIN,
    PCM_BYTES_PER_SECOND,
    REWIND_MODE_ADAPTIVE,
    REWIND_MODE_FIXED,
    REWIND_MODE_OFF,
    REWIND_MODES,
    RUNTIME_CONFIG_KEYS,
    SETUP_CONFIG_KEYS,
)
from music_assistant.constants import CONF_LOG_LEVEL, DEFAULT_PROVIDER_CONFIG_ENTRIES
from music_assistant.controllers.webserver.helpers.auth_middleware import current_user
from tests import REPOSITORY
from tests.fakes import FakeMass, FakeUpstreamProvider, api_serialization

if TYPE_CHECKING:
    from music_assistant_models.streamdetails import StreamDetails

MANIFEST = REPOSITORY / DOMAIN / "manifest.json"
TIDAL = "tidal--a"
AUTHOR = "Marc-Uwe Kling"


def _mapping(item_id: str, domain: str, instance_id: str) -> ProviderMapping:
    return ProviderMapping(item_id=item_id, provider_domain=domain, provider_instance=instance_id)


def _played_item(book_id: str, instance_id: str) -> Audiobook:
    """Return the media item MA passes to ``on_played`` for a book of ``instance_id``."""
    return Audiobook(
        item_id=book_id,
        provider=instance_id,
        name="Die Känguru-Chroniken",
        provider_mappings={_mapping(book_id, DOMAIN, instance_id)},
    )


def _pcm(duration_ms: int) -> bytes:
    """Return silent PCM whose measured length is exactly ``duration_ms``."""
    return bytes(duration_ms * PCM_BYTES_PER_SECOND // 1000)


@dataclass(slots=True)
class World:
    """A fake server with a builtin playlist provider and one Tidal account."""

    mass: FakeMass
    tidal: FakeUpstreamProvider
    builtin: FakeUpstreamProvider
    storage: Path


def _world(tmp_path: Path) -> World:
    mass = FakeMass(storage_path=str(tmp_path))
    builtin = FakeUpstreamProvider(mass, "builtin", "builtin", is_streaming_provider=False)
    tidal = FakeUpstreamProvider(mass, TIDAL, "tidal")
    mass.register_provider(builtin)
    mass.register_provider(tidal)
    return World(mass=mass, tidal=tidal, builtin=builtin, storage=tmp_path)


def _add_playlist(world: World, library_id: str, name: str, builtin_id: str) -> Playlist:
    playlist = Playlist(
        item_id=library_id,
        provider="library",
        name=name,
        is_editable=True,
        provider_mappings={_mapping(builtin_id, "builtin", "builtin")},
    )
    world.mass.music.playlists.library_playlists.append(playlist)
    world.mass.music.playlists.playlist_items.setdefault(("builtin", builtin_id), [])
    return playlist


def _add_album(  # noqa: PLR0913
    world: World,
    album_id: str,
    name: str,
    durations_s: list[int],
    *,
    playlist_builtin_id: str | None = "pl-1",
    source: FakeUpstreamProvider | None = None,
) -> str:
    """Create an upstream album, mark it in a playlist, and return its book id."""
    upstream = source or world.tidal
    instance, domain = upstream.instance_id, upstream.domain
    album = Album(
        item_id=album_id,
        provider=instance,
        name=name,
        artists=UniqueList(
            [
                ItemMapping(
                    media_type=MediaType.ARTIST, item_id="kling", provider=instance, name=AUTHOR
                )
            ]
        ),
        provider_mappings={_mapping(album_id, domain, instance)},
    )
    tracks = [
        Track(
            item_id=f"{album_id}-t{index}",
            provider=instance,
            name=f"Kapitel {index}",
            duration=duration,
            disc_number=1,
            track_number=index,
            album=album,
            provider_mappings={_mapping(f"{album_id}-t{index}", domain, instance)},
        )
        for index, duration in enumerate(durations_s, start=1)
    ]
    upstream.albums[album_id] = album
    upstream.album_tracks[album_id] = tracks
    for track in tracks:
        upstream.tracks[track.item_id] = track
    if playlist_builtin_id is not None:
        world.mass.music.playlists.playlist_items[("builtin", playlist_builtin_id)].append(
            tracks[0]
        )
    return f"{instance}~{album_id}"


async def test_album_menu_adds_only_track_one_to_the_configured_playlist(tmp_path: Path) -> None:
    """Add disc 1 track 1 once on concurrent requests and use the configured playlist URI."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Audiobooks", "pl-1")
    _add_playlist(world, "2", "Hörbücher", "pl-2")
    _add_album(world, "book", "Test Book", [45, 50], playlist_builtin_id=None)
    tracks = world.tidal.album_tracks["book"]
    tracks.reverse()
    provider = await _create_provider(world, playlist_name="library://playlist/2")

    first, second = await asyncio.gather(
        provider.handle_menu_action("add_to_audiobooks", f"{TIDAL}://album/book", None),
        provider.handle_menu_action("add_to_audiobooks", f"{TIDAL}://album/book", None),
    )

    assert first.translation_key == "album_added"
    assert second.translation_key == "album_already_in_playlist"
    assert world.mass.music.playlists.playlist_items[("builtin", "pl-1")] == []
    assert world.mass.music.playlists.playlist_items[("builtin", "pl-2")] == [tracks[1]]


async def test_album_menu_recognizes_an_album_marked_by_track_two(tmp_path: Path) -> None:
    """Treat another track from the same album as its existing marker."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "book", "Test Book", [45, 50], playlist_builtin_id=None)
    track_two = world.tidal.album_tracks["book"][1]
    track_two.album = ItemMapping.from_item(world.tidal.albums["book"])
    playlist_tracks = world.mass.music.playlists.playlist_items[("builtin", "pl-1")]
    playlist_tracks.append(track_two)
    provider = await _create_provider(world)

    result = await provider.handle_menu_action("add_to_audiobooks", f"{TIDAL}://album/book", None)

    assert result.translation_key == "album_already_in_playlist"
    assert playlist_tracks == [track_two]


async def test_album_menu_reports_missing_first_track_without_writing(tmp_path: Path) -> None:
    """Report a missing first track and leave the playlist empty."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "book", "Test Book", [45, 50], playlist_builtin_id=None)
    world.tidal.album_tracks["book"].pop(0)
    provider = await _create_provider(world)

    with pytest.raises(MediaNotFoundError, match="Track 1"):
        await provider.handle_menu_action("add_to_audiobooks", f"{TIDAL}://album/book", None)

    assert world.mass.music.playlists.playlist_items[("builtin", "pl-1")] == []


async def _create_provider(
    world: World,
    instance_id: str = f"{DOMAIN}--max",
    *,
    playlist_name: str = "Hörbücher",
    album_uris: str = "",
    values: dict[str, Any] | None = None,
) -> AlbumAudiobooksProvider:
    """Load the provider through the same steps as ``MusicAssistant._load_provider``."""
    raw = {
        "type": "music",
        "domain": DOMAIN,
        "instance_id": instance_id,
        "values": values or {},
        "setup_data": {
            "playlist_name": playlist_name,
            "album_uris": album_uris,
            "source_provider": "",
        },
    }
    world.mass.config.set(f"providers/{instance_id}", raw)
    manifest = await ProviderManifest.parse(str(MANIFEST))
    config = cast("ProviderConfig", ProviderConfig.parse(DEFAULT_PROVIDER_CONFIG_ENTRIES, raw))
    provider = await setup(world.mass.as_mass(), manifest, config)
    assert isinstance(provider, AlbumAudiobooksProvider)
    await world.mass.config.rehydrate_provider_config(provider)
    provider.config.validate()
    await provider.handle_async_init()
    world.mass.register_provider(provider)
    provider.available = True
    await provider.loaded_in_mass()
    return provider


async def _unload(world: World, provider: AlbumAudiobooksProvider) -> None:
    provider.unloading = True
    await provider.unload()
    world.mass.unregister_provider(provider.instance_id)


def _state_file(world: World, provider: AlbumAudiobooksProvider) -> dict[str, Any]:
    path = world.storage / DOMAIN / f"{provider.instance_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


async def _signal(
    world: World, event: EventType, object_id: str | None = None, data: Any = None
) -> None:
    """Emit an event and let the listeners and the tasks they start finish."""
    world.mass.signal_event(event, object_id, data)
    await world.mass.settle()


async def _providers_updated(world: World) -> None:
    await _signal(world, EventType.PROVIDERS_UPDATED, data=world.mass.get_providers())


def _last_force_refresh(world: World) -> bool:
    """Return the ``force_refresh`` flag of the latest playlist read."""
    return world.mass.music.playlists.tracks_calls[-1][2]


def _only_timer(world: World) -> str:
    assert len(world.mass.timers) == 1, world.mass.timers
    return next(iter(world.mass.timers))


async def _stream(
    provider: AlbumAudiobooksProvider, book_id: str, seek_position: int, chunks: int | None
) -> list[bytes]:
    """
    Read a book stream like a player does.

    Reads ``chunks`` chunks and then closes the stream like a disconnect, or with ``None``
    reads to the end of the book.
    """
    streamdetails = await provider.get_stream_details(book_id, MediaType.AUDIOBOOK)
    stream = provider.get_audio_stream(streamdetails, seek_position)
    if chunks is None:
        return [chunk async for chunk in stream]
    received = [await anext(stream) for _ in range(chunks)]
    await stream.aclose()
    return received


async def _played(  # noqa: PLR0913
    provider: AlbumAudiobooksProvider,
    book_id: str,
    position: int,
    media_item: Audiobook,
    *,
    fully_played: bool = False,
    is_playing: bool = False,
    media_type: MediaType = MediaType.AUDIOBOOK,
) -> None:
    """Report playback like ``MusicController.mark_item_played`` forwards it."""
    await provider.on_played(
        media_type=media_type,
        prov_item_id=book_id,
        fully_played=fully_played,
        position=position,
        media_item=media_item,
        is_playing=is_playing,
    )


async def test_setup_passes_supported_features_non_streaming_and_config_split(
    tmp_path: Path,
) -> None:
    """Setup declares the three features, isolates instances, and exposes only runtime keys."""
    world = _world(tmp_path)
    provider = await _create_provider(world)

    expected_features = {
        ProviderFeature.LIBRARY_AUDIOBOOKS,
        ProviderFeature.BROWSE,
        ProviderFeature.SEARCH,
    }
    assert expected_features == SUPPORTED_FEATURES
    assert provider.supported_features == SUPPORTED_FEATURES
    assert provider.is_streaming_provider is False
    assert provider.max_concurrent_streams is None

    entries = {entry.key: entry for entry in await provider.get_config_entries()}
    assert set(entries) == RUNTIME_CONFIG_KEYS
    assert not set(entries) & SETUP_CONFIG_KEYS

    mode = entries[CONF_REWIND_MODE]
    assert mode.type == ConfigEntryType.STRING
    assert mode.default_value == REWIND_MODE_ADAPTIVE
    assert [option.value for option in mode.options] == list(REWIND_MODES)
    assert entries[CONF_FIXED_REWIND_SECONDS].range == (0, 60)
    assert entries[CONF_FIXED_REWIND_SECONDS].depends_on == CONF_REWIND_MODE
    assert entries[CONF_FIXED_REWIND_SECONDS].depends_on_value == REWIND_MODE_FIXED
    for key, upper in (
        (CONF_ADAPTIVE_SHORT_SECONDS, 30),
        (CONF_ADAPTIVE_MEDIUM_SECONDS, 60),
        (CONF_ADAPTIVE_LONG_SECONDS, 120),
    ):
        assert entries[key].range == (0, upper)
        assert entries[key].depends_on_value == REWIND_MODE_ADAPTIVE
        assert entries[key].advanced is True
    assert entries[CONF_SNAP_TO_CHAPTER_START].type == ConfigEntryType.BOOLEAN
    assert entries[CONF_SNAP_TO_CHAPTER_START].depends_on_value_not == REWIND_MODE_OFF
    assert entries[CONF_CHAPTER_SNAP_WINDOW_SECONDS].range == (0, 30)
    assert entries[CONF_CHAPTER_SNAP_WINDOW_SECONDS].depends_on == CONF_SNAP_TO_CHAPTER_START


@pytest.mark.parametrize("locale", ["en", "de"])
async def test_options_show_the_strings_json_texts_on_2_10_14(tmp_path: Path, locale: str) -> None:
    """The served options carry the English texts although 2.10.14 never loads strings.json."""
    strings = json.loads((REPOSITORY / DOMAIN / "strings.json").read_text(encoding="utf-8"))
    provider = await _create_provider(_world(tmp_path))

    log_level = next(e for e in DEFAULT_PROVIDER_CONFIG_ENTRIES if e.key == CONF_LOG_LEVEL)
    async with api_serialization(locale):
        # config/providers.py _wrap_provider_config_entries stamps the owner before serving.
        served = {
            entry.key: replace(entry, translation_owner=f"provider.{DOMAIN}").to_dict()
            for entry in await provider.get_config_entries()
        }
        served_log_level = replace(log_level, translation_owner=f"provider.{DOMAIN}").to_dict()
    # The server's own entries are localized; ours keep the in-code English text.
    assert served_log_level["label"] == {"en": "Log level", "de": "Log-Level"}[locale]
    for key, entry in served.items():
        texts = strings["config_entries"][key]
        assert (entry["label"], entry["description"]) == (texts["label"], texts["description"])
    assert [
        (option["value"], option["title"]) for option in served[CONF_REWIND_MODE]["options"]
    ] == [
        (mode, strings["config_entries"][CONF_REWIND_MODE]["options"][mode])
        for mode in REWIND_MODES
    ]


async def test_update_config_runtime_keys_does_not_reload_setup_changes_do(
    tmp_path: Path,
) -> None:
    """Rewind, log level and name changes apply in place; any other change reloads."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [400, 400])
    provider = await _create_provider(world)
    reload_timer = f"load_provider_{provider.instance_id}"
    await _played(provider, book_id, 100, _played_item(book_id, provider.instance_id))

    in_place_updates: list[tuple[dict[str, ConfigValueType], int]] = [
        ({CONF_REWIND_MODE: REWIND_MODE_FIXED, CONF_FIXED_REWIND_SECONDS: 30}, 70_500),
        ({CONF_FIXED_REWIND_SECONDS: 99}, 40_500),
        ({CONF_LOG_LEVEL: "DEBUG"}, 40_500),
        ({"name": "Hörbücher Max"}, 40_500),
    ]
    for update, expected in in_place_updates:
        config = copy.deepcopy(provider.config)
        changed = config.update(update)
        assert changed
        world.mass.config.set(f"providers/{provider.instance_id}", config.to_raw())
        await provider.update_config(config, changed)
        assert provider.config is config
        assert reload_timer not in world.mass.timers
        # an out-of-range stored value is clamped to the entry's range (60 s for fixed)
        _, position_ms, _ = await provider.get_resume_position(book_id, MediaType.AUDIOBOOK)
        assert position_ms == expected

    config = copy.deepcopy(provider.config)
    changed = config.update({"library_sync_audiobooks": False})
    assert changed == {"values/library_sync_audiobooks"}
    await provider.update_config(config, changed)
    timer = world.mass.timers[reload_timer]
    assert timer.target == world.mass.load_provider_config
    assert timer.args == (config,)


async def test_get_audiobook_browse_and_cold_search(tmp_path: Path) -> None:
    """Lookups serve only bound books; search and browse never crawl upstream catalogs."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [60, 60])
    unbound_id = _add_album(world, "other", "Qualityland", [60], playlist_builtin_id=None)
    provider = await _create_provider(world)
    audiobooks = world.mass.music.audiobooks

    # Before the first sync the library rows of this instance are the only record of its books.
    stored = audiobooks.add_row(
        Audiobook(
            item_id=book_id,
            provider=provider.instance_id,
            name="Die Känguru-Chroniken",
            authors=UniqueList([AUTHOR]),
            provider_mappings={
                ProviderMapping(
                    item_id=book_id,
                    provider_domain=DOMAIN,
                    provider_instance=provider.instance_id,
                    is_unique=True,
                )
            },
        )
    )
    cold = await provider.search("känguru", [MediaType.AUDIOBOOK])
    assert [book.item_id for book in cold.audiobooks] == [stored.item_id]
    assert audiobooks.library_items_calls[-1]["search"] == "känguru"
    assert audiobooks.library_items_calls[-1]["provider"] == provider.instance_id
    assert world.tidal.get_album_tracks_calls == []
    assert world.mass.music.playlists.tracks_calls == []
    assert (await provider.search("känguru", [MediaType.TRACK])).audiobooks == []

    cold_book = await provider.get_audiobook(book_id)
    assert cold_book.item_id == book_id
    with pytest.raises(MediaNotFoundError):
        await provider.get_audiobook(unbound_id)

    await world.mass.music.run_sync(provider, add_to_library=False)
    tracks_calls_after_sync = len(world.tidal.get_album_tracks_calls)
    library_searches = len(audiobooks.library_items_calls)

    warm = await provider.search("KÄNGURU", [MediaType.AUDIOBOOK])
    assert [book.item_id for book in warm.audiobooks] == [book_id]
    assert warm.audiobooks[0].provider == provider.instance_id
    assert (await provider.search(AUTHOR.lower(), [MediaType.AUDIOBOOK])).audiobooks
    assert (await provider.search("qualityland", [MediaType.AUDIOBOOK])).audiobooks == []
    assert len(audiobooks.library_items_calls) == library_searches
    assert len(world.tidal.get_album_tracks_calls) == tracks_calls_after_sync

    book = await provider.get_audiobook(book_id)
    assert book.duration == 120
    assert [mapping.is_unique for mapping in book.provider_mappings] == [True]
    for invalid in (unbound_id, "not-a-book-id"):
        with pytest.raises(MediaNotFoundError):
            await provider.get_audiobook(invalid)

    # The stored row shadows the catalog in browse once it is in the library.
    browsed = await provider.browse(f"{provider.instance_id}://audiobooks")
    assert [item.item_id for item in browsed] == [stored.item_id]
    audiobooks.remove_row(stored.item_id)
    for path in (f"{provider.instance_id}://audiobooks", f"{provider.instance_id}://"):
        browsed = await provider.browse(path)
        assert [(item.item_id, item.provider) for item in browsed] == [
            (book_id, provider.instance_id)
        ]
    assert len(world.tidal.get_album_tracks_calls) == tracks_calls_after_sync + 1


async def test_get_audio_stream_outer_aclosing_on_early_abort(tmp_path: Path) -> None:
    """Closing the book stream after one chunk closes the upstream track stream at once."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [2, 2])
    provider = await _create_provider(world)
    closed: list[str] = []

    async def _upstream(
        streamdetails: StreamDetails, pcm_format: AudioFormat, seek_position: int
    ) -> AsyncGenerator[bytes]:
        _ = (pcm_format, seek_position)
        try:
            for _ in range(4):
                yield b"\x00" * 4
        finally:
            closed.append(streamdetails.item_id)

    world.mass.streams.audio.custom_handler = _upstream
    streamdetails = await provider.get_stream_details(book_id, MediaType.AUDIOBOOK)

    stream = provider.get_audio_stream(streamdetails, 0)
    assert await anext(stream) == b"\x00" * 4
    await stream.aclose()
    # no await between close and check: the upstream must not wait for garbage collection
    assert closed == ["alb-t1"]

    # MA's StreamDetails.seek_position is a float; whole seconds are used like ffmpeg's -ss.
    stream = provider.get_audio_stream(streamdetails, cast("int", 2.7))
    await anext(stream)
    await stream.aclose()
    calls = world.mass.streams.audio.get_media_stream_calls
    assert (calls[-1][0].item_id, calls[-1][2]) == ("alb-t2", 0)
    assert closed == ["alb-t1", "alb-t2"]

    for invalid in (True, "3", float("nan")):
        stream = provider.get_audio_stream(streamdetails, cast("int", invalid))
        with pytest.raises((TypeError, ValueError)):
            await anext(stream)


async def test_playlist_event_burst_alias_matching_and_mid_sync_resync(tmp_path: Path) -> None:
    """Playlist edits debounce into one forced resync and edits during a run get a follow-up."""
    world = _world(tmp_path)
    playlist = _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    other = _add_playlist(world, "2", "Musik", "pl-2")
    provider = await _create_provider(world)
    mass = world.mass
    music = mass.music
    sync_task_id = f"music_sync_{provider.instance_id}_audiobook"

    await music.run_sync(provider)
    assert _last_force_refresh(world) is False

    book_row = Audiobook(item_id="1", provider="library", name="Hörbücher", provider_mappings=set())
    album_row = Album(item_id="1", provider="library", name="Hörbücher", provider_mappings=set())
    unrelated = [
        (EventType.MEDIA_ITEM_UPDATED, other.uri, other),
        (EventType.MEDIA_ITEM_UPDATED, book_row.uri, book_row),
        (EventType.MEDIA_ITEM_ADDED, album_row.uri, album_row),
    ]
    for event, object_id, data in unrelated:
        await _signal(world, event, object_id, data)
    assert mass.timers == {}

    renamed = copy.deepcopy(playlist)
    renamed.name = "Hörspiele"
    recreated = Playlist(
        item_id="7",
        provider="library",
        name="  hörbücher ",
        provider_mappings={_mapping("pl-7", "builtin", "builtin")},
    )
    same_source = Playlist(
        item_id="9",
        provider="library",
        name="Anders",
        provider_mappings={_mapping("pl-1", "builtin", "builtin")},
    )
    burst = [
        (EventType.MEDIA_ITEM_UPDATED, renamed.uri, renamed),
        (EventType.MEDIA_ITEM_ADDED, same_source.uri, same_source),
        (EventType.MEDIA_ITEM_DELETED, playlist.uri, playlist),
        (EventType.MEDIA_ITEM_ADDED, recreated.uri, recreated),
    ]
    for event, object_id, data in burst:
        await _signal(world, event, object_id, data)
        assert [timer.delay for timer in mass.timers.values()] == [pytest.approx(2.0)]

    assert len(music.start_sync_calls) == 0
    await mass.fire_timer(_only_timer(world))
    assert music.start_sync_calls == [([MediaType.AUDIOBOOK], [provider.instance_id])]
    await music.run_sync(provider)
    assert _last_force_refresh(world) is True
    await mass.settle()
    assert len(music.start_sync_calls) == 1
    await music.run_sync(provider)
    assert _last_force_refresh(world) is False

    # An edit while a run that started before it is RUNNING: start_sync returns that task
    # unchanged, so one more run follows when it is done.
    music.begin_sync(sync_task_id)
    await _signal(world, EventType.MEDIA_ITEM_UPDATED, playlist.uri, playlist)
    await mass.fire_timer(_only_timer(world))
    await mass.settle()
    assert len(music.start_sync_calls) == 2
    assert music.sync_tasks[sync_task_id].status == TaskStatus.RUNNING
    music.begin_sync(sync_task_id)
    await mass.settle()
    assert len(music.start_sync_calls) == 2

    music.finish_sync(sync_task_id)
    await mass.settle()
    assert len(music.start_sync_calls) == 3
    await music.run_sync(provider)
    await mass.settle()
    assert _last_force_refresh(world) is True
    assert len(music.start_sync_calls) == 3


async def test_playlist_edit_runs_exactly_one_sync_with_free_or_busy_task_slots(
    tmp_path: Path,
) -> None:
    """The run start_sync starts itself is not mistaken for a run that predates the edit."""
    world = _world(tmp_path)
    playlist = _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    provider = await _create_provider(world)
    music = world.mass.music
    sync_task_id = f"music_sync_{provider.instance_id}_audiobook"
    await music.run_sync(provider)

    # A free task slot: MA starts the queued run eagerly and returns it already RUNNING.
    await _signal(world, EventType.MEDIA_ITEM_UPDATED, playlist.uri, playlist)
    await world.mass.fire_timer(_only_timer(world))
    assert music.sync_tasks[sync_task_id].status == TaskStatus.RUNNING
    await music.run_sync(provider)
    await world.mass.settle()
    assert _last_force_refresh(world) is True
    assert len(music.start_sync_calls) == 1

    # Both task slots taken: the run waits PENDING and reads the playlist after the edit.
    music.other_running_tasks = music.max_concurrent_tasks
    await _signal(world, EventType.MEDIA_ITEM_UPDATED, playlist.uri, playlist)
    await world.mass.fire_timer(_only_timer(world))
    assert music.sync_tasks[sync_task_id].status == TaskStatus.PENDING
    music.other_running_tasks = 0
    await music.run_sync(provider)
    await world.mass.settle()
    assert _last_force_refresh(world) is True
    assert len(music.start_sync_calls) == 2
    assert world.mass.timers == {}


async def test_boot_unready_source_reports_skipped_and_rearms_providers_updated(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An offline source defers the sync, keeps the catalog, and retries once it is back."""
    world = _world(tmp_path)
    playlist = _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    provider = await _create_provider(world)
    mass = world.mass

    first = await mass.music.run_sync(provider)
    assert [item.item_id for item in first.items] == [book_id]
    assert first.skipped == []
    await _played(provider, book_id, 30, first.items[0])

    world.tidal.available = False
    deferred = await mass.music.run_sync(provider)
    assert deferred.items == []
    [skipped] = deferred.skipped
    assert (skipped.media_type, skipped.item_id) == (MediaType.AUDIOBOOK, None)
    # A MusicAssistantError makes MA log the expected deferral as a warning, not as an
    # "unexpected error".
    assert isinstance(skipped.err, ProviderUnavailableError)
    assert isinstance(skipped.err.__cause__, SourceUnavailableError)
    assert TIDAL in str(skipped.err)
    assert [
        record.levelname for record in caplog.records if "Skipping sync" in record.getMessage()
    ] == ["WARNING"]
    assert deferred.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
    assert [
        book.item_id
        for book in (await provider.search("känguru", [MediaType.AUDIOBOOK])).audiobooks
    ] == [book_id]

    mass.register_provider(FakeUpstreamProvider(mass, "spotify--x", "spotify"))
    await _providers_updated(world)
    assert mass.timers == {}

    world.tidal.available = True
    await _providers_updated(world)
    await mass.fire_timer(_only_timer(world))
    assert mass.music.start_sync_calls == [([MediaType.AUDIOBOOK], [provider.instance_id])]
    recovered = await mass.music.run_sync(provider)
    assert [item.item_id for item in recovered.items] == [book_id]
    assert recovered.skipped == []
    assert recovered.run_state.incomplete_media_types == set()

    mass.register_provider(FakeUpstreamProvider(mass, "qobuz--y", "qobuz"))
    await _providers_updated(world)
    assert mass.timers == {}

    # unload drops the listeners and a resync timer that is still waiting
    await _signal(world, EventType.MEDIA_ITEM_UPDATED, playlist.uri, playlist)
    assert len(mass.timers) == 1
    await _unload(world, provider)
    assert mass.timers == {}
    assert mass.subscriber_count == 0

    # after a restart the readiness check against the persisted source arms the retry at once
    world.tidal.available = False
    restarted = await _create_provider(world)
    await _providers_updated(world)
    assert mass.timers == {}
    world.tidal.available = True
    await _providers_updated(world)
    _only_timer(world)
    await _unload(world, restarted)


async def test_rewind_anchor_prevents_backward_drift_and_reset_works(tmp_path: Path) -> None:
    """Pausing inside the rewind overlap keeps the true position; mark unplayed resets it."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [400, 400])
    provider = await _create_provider(
        world, values={CONF_REWIND_MODE: REWIND_MODE_FIXED, CONF_FIXED_REWIND_SECONDS: 10}
    )
    item = _played_item(book_id, provider.instance_id)

    with pytest.raises(NotImplementedError):
        await provider.get_resume_position(book_id, MediaType.AUDIOBOOK)
    await _played(provider, book_id, 500, item, media_type=MediaType.TRACK)
    with pytest.raises(NotImplementedError):
        await provider.get_resume_position(book_id, MediaType.AUDIOBOOK)

    await _played(provider, book_id, 500, item, is_playing=True)
    fully_played, position_ms, timestamp = await provider.get_resume_position(
        book_id, MediaType.AUDIOBOOK
    )
    book = _state_file(world, provider)["books"][book_id]
    updated_at = datetime.fromisoformat(book["updated_at"])
    assert (fully_played, position_ms) == (False, 490_500)
    assert timestamp is not None
    assert timestamp > updated_at
    assert (book["rewind_anchor_ms"], book["rewind_target_ms"]) == (500_000, 490_000)

    await _played(provider, book_id, 495, item)
    assert _state_file(world, provider)["books"][book_id]["true_position_ms"] == 500_000
    assert (await provider.get_resume_position(book_id, MediaType.AUDIOBOOK))[:2] == (
        False,
        490_500,
    )

    await _played(provider, book_id, 0, item)
    book = _state_file(world, provider)["books"][book_id]
    assert book["true_position_ms"] == 0
    assert (book["rewind_anchor_ms"], book["rewind_target_ms"]) == (None, None)
    fully_played, position_ms, timestamp = await provider.get_resume_position(
        book_id, MediaType.AUDIOBOOK
    )
    assert (fully_played, position_ms) == (False, 0)
    assert timestamp == datetime.fromisoformat(book["updated_at"])

    await _played(provider, book_id, 800, item, fully_played=True)
    assert (await provider.get_resume_position(book_id, MediaType.AUDIOBOOK))[:2] == (True, 0)


def _personalize_row(
    world: World, row: Audiobook, book_id: str
) -> tuple[Audiobook, ProviderMapping]:
    """Edit a library row like a user and a sibling instance would, and return the edit."""
    sibling = ProviderMapping(
        item_id=book_id,
        provider_domain=DOMAIN,
        provider_instance=f"{DOMAIN}--lena",
        is_unique=True,
        in_library=True,
    )
    row.favorite = True
    row.name = "Mein Känguru"
    row.metadata.images = UniqueList(
        [MediaItemImage(type=ImageType.THUMB, path="cover.jpg", provider="tidal")]
    )
    row.provider_mappings.add(sibling)
    world.mass.music.audiobooks.replace_row(row)
    return row, sibling


async def test_durable_timeline_writeback_survives_restart_concurrent_streams_and_subsecond_drift(
    tmp_path: Path,
) -> None:
    """Measured durations reach the library row once they shift it by a whole second."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [2, 2])
    world.tidal.pcm_streams["alb-t1"] = [_pcm(2_450)]
    world.tidal.pcm_streams["alb-t2"] = [_pcm(2_450)]
    provider = await _create_provider(world)
    audiobooks = world.mass.music.audiobooks
    item = _played_item(book_id, provider.instance_id)
    await world.mass.music.run_sync(provider, add_to_library=False)

    # (a) first sub-second measurement: 2.45 s keeps every whole-second boundary
    await _stream(provider, book_id, 0, chunks=2)
    # (e) the book has no library row yet: progress is kept, nothing is written
    await _played(provider, book_id, 1, item)
    assert audiobooks.update_calls == []
    assert _state_file(world, provider)["books"][book_id]["true_position_ms"] == 1_000
    assert _state_file(world, provider)["books"][book_id]["confirmed_library_signature"] is None

    synced = await world.mass.music.run_sync(provider)
    row, sibling = _personalize_row(world, synced.library_rows[0], book_id)
    await _played(provider, book_id, 2, item)
    assert audiobooks.update_calls == []

    # (a) second sub-second measurement shifts the total from 4 s to 5 s (4.9 s rounded)
    await _stream(provider, book_id, 2, chunks=None)
    # (b) restart between measurement and pause
    await _unload(world, provider)
    provider = await _create_provider(world)

    # (c) a stream measures track 1 again while the write-back is in flight
    async def _measure_during_write() -> None:
        audiobooks.before_update = None
        world.tidal.pcm_streams["alb-t1"] = [_pcm(3_000)]
        await _stream(provider, book_id, 0, chunks=2)

    audiobooks.before_update = _measure_during_write
    await _played(provider, book_id, 3, item, is_playing=True)
    assert audiobooks.update_calls == []
    await _played(provider, book_id, 3, item)

    assert len(audiobooks.update_calls) == 1
    db_id, update, overwrite = audiobooks.update_calls[0]
    assert (db_id, overwrite) == (row.item_id, True)
    assert (update.fully_played, update.resume_position_ms) == (None, None)
    written = audiobooks.get_row(row.item_id)
    assert written.duration == 5
    assert [(c.start, c.end) for c in written.metadata.chapters or []] == [(0, 2), (2, 5)]
    # (d) everything else on the row is the user's and stays as it was
    assert written.favorite is True
    assert written.name == "Mein Känguru"
    assert [image.path for image in written.metadata.images or []] == ["cover.jpg"]
    assert sibling in written.provider_mappings
    assert audiobooks.playlog_writes == []

    # Only the written timeline was confirmed, so the in-flight measurement is written next.
    await _played(provider, book_id, 4, item)
    assert len(audiobooks.update_calls) == 2
    written = audiobooks.get_row(row.item_id)
    assert [(c.start, c.end) for c in written.metadata.chapters or []] == [(0, 3), (3, 5)]
    await _played(provider, book_id, 4, item)
    assert len(audiobooks.update_calls) == 2
    assert _state_file(world, provider)["books"][book_id]["true_position_ms"] == 4_000


async def test_multi_instance_distinct_and_shared_album_isolation(tmp_path: Path) -> None:
    """Two household instances keep their own catalogs and progress, also on a shared row."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher Max", "pl-max")
    _add_playlist(world, "2", "Hörbücher Lena", "pl-lena")
    only_max = _add_album(world, "a", "Känguru Max", [60], playlist_builtin_id="pl-max")
    only_lena = _add_album(world, "b", "Känguru Lena", [60], playlist_builtin_id="pl-lena")
    shared = _add_album(world, "c", "Känguru Gemeinsam", [600], playlist_builtin_id="pl-max")
    world.mass.music.playlists.playlist_items[("builtin", "pl-lena")].append(
        world.tidal.album_tracks["c"][0]
    )
    off = {CONF_REWIND_MODE: REWIND_MODE_OFF}
    max_ = await _create_provider(
        world, f"{DOMAIN}--max", playlist_name="Hörbücher Max", values=off
    )
    lena = await _create_provider(
        world, f"{DOMAIN}--lena", playlist_name="Hörbücher Lena", values=off
    )

    max_run = await world.mass.music.run_sync(max_)
    lena_run = await world.mass.music.run_sync(lena)
    assert sorted(item.item_id for item in max_run.items) == sorted([only_max, shared])
    assert sorted(item.item_id for item in lena_run.items) == sorted([only_lena, shared])
    with pytest.raises(MediaNotFoundError):
        await max_.get_audiobook(only_lena)
    assert (await lena.search("Max", [MediaType.AUDIOBOOK])).audiobooks == []

    shared_rows = [
        row
        for row in world.mass.music.audiobooks.rows()
        if any(m.item_id == shared for m in row.provider_mappings)
    ]
    assert len(shared_rows) == 1
    assert {(m.provider_instance, m.is_unique) for m in shared_rows[0].provider_mappings} == {
        (max_.instance_id, True),
        (lena.instance_id, True),
    }

    item = shared_rows[0]
    await _played(max_, shared, 100, item)
    await _played(lena, shared, 300, item)
    assert (await max_.get_resume_position(shared, MediaType.AUDIOBOOK))[:2] == (False, 100_500)
    assert (await lena.get_resume_position(shared, MediaType.AUDIOBOOK))[:2] == (False, 300_500)
    max_books = _state_file(world, max_)["books"]
    lena_books = _state_file(world, lena)["books"]
    assert max_books[shared]["true_position_ms"] == 100_000
    assert lena_books[shared]["true_position_ms"] == 300_000
    assert set(max_books) == {shared}
    assert set(lena_books) == {shared}

    world.tidal.available = False
    with pytest.raises(ProviderUnavailableError):
        await max_.get_resume_position(shared, MediaType.AUDIOBOOK)


async def test_permanent_discovery_failures_do_not_hold_back_deletions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Entries that can never resolve are skipped with a warning; transient ones hold deletions."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    orphan = Track(
        item_id="orphan",
        provider=TIDAL,
        name="Ohne Album",
        duration=60,
        provider_mappings={_mapping("orphan", "tidal", TIDAL)},
    )
    world.tidal.tracks["orphan"] = orphan
    world.mass.music.playlists.playlist_items[("builtin", "pl-1")].append(orphan)
    provider = await _create_provider(
        world, album_uris=f"{TIDAL}://album/removed, not-a-uri, {TIDAL}://album/flaky"
    )
    get_album = world.tidal.get_album

    async def _get_album(prov_album_id: str) -> Album:
        if prov_album_id == "flaky":
            raise ResourceTemporarilyUnavailable("Tidal answered 503")
        return await get_album(prov_album_id)

    monkeypatch.setattr(world.tidal, "get_album", _get_album)
    flaky = await world.mass.music.run_sync(provider)
    assert [item.item_id for item in flaky.items] == [book_id]
    [skipped] = flaky.skipped
    assert (skipped.item_id, type(skipped.err)) == (None, ResourceTemporarilyUnavailable)
    assert flaky.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}

    world.tidal.albums["flaky"] = world.tidal.albums["alb"]
    monkeypatch.setattr(world.tidal, "get_album", get_album)
    caplog.clear()
    healthy = await world.mass.music.run_sync(provider)
    assert [item.item_id for item in healthy.items] == [book_id]
    assert healthy.skipped == []
    assert healthy.run_state.incomplete_media_types == set()
    # The warning is the only trace of why a marked album is missing.
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == provider.logger.name and record.levelname == "WARNING"
    ]
    for source_ref in (orphan.uri, f"{TIDAL}://album/removed", "not-a-uri"):
        assert sum(message.startswith(f"Skipping {source_ref}: ") for message in warnings) == 1, (
            source_ref,
            warnings,
        )


async def test_removed_source_no_longer_holds_back_deletions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A source whose configuration was deleted is gone for good; a configured one is awaited."""
    world = _world(tmp_path)
    mass = world.mass
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    old_book = _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    provider = await _create_provider(world)
    first = await mass.music.run_sync(provider)
    # Progress makes Tidal a known source of the instance.
    await _played(provider, old_book, 30, first.items[0])

    # Deleting and adding the Tidal account again gives it a new instance id. The playlist still
    # holds the entry of the deleted account next to one of the new account.
    mass.remove_provider(TIDAL)
    tidal_b = FakeUpstreamProvider(mass, "tidal--b", "tidal")
    mass.register_provider(tidal_b)
    new_book = _add_album(world, "zwei", "Qualityland", [60], source=tidal_b)

    synced = await mass.music.run_sync(provider)
    assert [item.item_id for item in synced.items] == [new_book]
    assert synced.skipped == []
    assert synced.run_state.incomplete_media_types == set()
    assert any(
        record.levelname == "WARNING" and TIDAL in record.getMessage() for record in caplog.records
    )
    assert _state_file(world, provider)["books"][old_book]["true_position_ms"] == 30_000

    # After a reconfigure the removed source is not waited for, so the sync is planned at once.
    await _unload(world, provider)
    provider = await _create_provider(world, album_uris="tidal--b://album/zwei")
    _only_timer(world)

    # A source that is configured but not loaded, such as a disabled one, is still awaited.
    mass.unregister_provider("tidal--b")
    deferred = await mass.music.run_sync(provider)
    assert deferred.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
    await _unload(world, provider)


async def test_transient_discovery_failure_keeps_the_book_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A book whose URI fails for a moment stays in the catalog, as MA keeps its library row."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    flaky_book = _add_album(world, "zwei", "Qualityland", [60], playlist_builtin_id=None)
    provider = await _create_provider(world, album_uris=f"{TIDAL}://album/zwei")
    healthy = await world.mass.music.run_sync(provider)
    assert flaky_book in {item.item_id for item in healthy.items}
    get_album = world.tidal.get_album

    async def _get_album(prov_album_id: str) -> Album:
        if prov_album_id == "zwei":
            raise ResourceTemporarilyUnavailable("Tidal answered 503")
        return await get_album(prov_album_id)

    monkeypatch.setattr(world.tidal, "get_album", _get_album)
    flaky = await world.mass.music.run_sync(provider)
    assert flaky.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
    found = await provider.search("Qualityland", [MediaType.AUDIOBOOK])
    assert [book.item_id for book in found.audiobooks] == [flaky_book]
    monkeypatch.setattr(world.tidal, "get_album", get_album)
    assert (await provider.get_audiobook(flaky_book)).item_id == flaky_book


async def test_stream_of_an_unloaded_instance_does_not_overwrite_newer_state(
    tmp_path: Path,
) -> None:
    """After a reload the old instance's stream drops its measurement instead of writing."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [2, 2])
    world.tidal.pcm_streams["alb-t1"] = [_pcm(1_000), _pcm(1_400)]
    world.tidal.pcm_streams["alb-t2"] = [_pcm(2_000)]
    old = await _create_provider(world)
    await world.mass.music.run_sync(old, add_to_library=False)
    streamdetails = await old.get_stream_details(book_id, MediaType.AUDIOBOOK)
    old_stream = old.get_audio_stream(streamdetails, 0)
    assert await anext(old_stream) == _pcm(1_000)

    await _unload(world, old)
    new = await _create_provider(world)
    await _played(new, book_id, 1, _played_item(book_id, new.instance_id))
    rest = [chunk async for chunk in old_stream]

    assert rest == [_pcm(1_400), _pcm(2_000)]
    book = _state_file(world, new)["books"][book_id]
    assert book["true_position_ms"] == 1_000
    assert book["measured_durations_ms"] == {}
    await _unload(world, new)


async def test_resume_on_an_unloaded_instance_defers_to_the_playlog(tmp_path: Path) -> None:
    """A resume that outlives a reload reports no provider position instead of failing."""
    world = _world(tmp_path)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [400, 400])
    old = await _create_provider(
        world, values={CONF_REWIND_MODE: REWIND_MODE_FIXED, CONF_FIXED_REWIND_SECONDS: 10}
    )
    await _played(old, book_id, 500, _played_item(book_id, old.instance_id))
    before = _state_file(world, old)["books"][book_id]

    await _unload(world, old)
    with pytest.raises(NotImplementedError):
        await old.get_resume_position(book_id, MediaType.AUDIOBOOK)

    assert _state_file(world, old)["books"][book_id] == before


async def test_binding_change_counts_as_synced_only_after_a_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed or deferred sync leaves a changed binding owed, so the next load syncs again."""
    world = _world(tmp_path)
    mass = world.mass
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    _add_album(world, "zwei", "Qualityland", [60], playlist_builtin_id=None)
    uris = f"{TIDAL}://album/zwei"

    def stored(provider: AlbumAudiobooksProvider) -> object:
        return _state_file(world, provider)["source_bindings_signature"]

    provider = await _create_provider(world)
    first_signature = stored(provider)
    await mass.music.run_sync(provider)
    await _unload(world, provider)
    provider = await _create_provider(world, album_uris=uris)
    await mass.fire_timer(_only_timer(world))

    def _database_locked(**_kwargs: Any) -> AsyncGenerator[Playlist]:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(mass.music.playlists, "iter_library_items", _database_locked)
    with pytest.raises(RuntimeError, match="database is locked"):
        await mass.music.run_sync(provider)
    assert stored(provider) == first_signature
    monkeypatch.undo()

    world.tidal.available = False
    deferred = await mass.music.run_sync(provider)
    assert deferred.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
    assert stored(provider) == first_signature

    await _unload(world, provider)
    world.tidal.available = True
    provider = await _create_provider(world, album_uris=uris)
    _only_timer(world)
    await mass.music.run_sync(provider)
    assert stored(provider) not in (None, first_signature)
    await _unload(world, provider)


@pytest.mark.parametrize("role", [UserRole.ADMIN, UserRole.USER])
async def test_sync_and_retry_ignore_the_provider_filter_of_the_session_user(
    tmp_path: Path, role: UserRole
) -> None:
    """A sync or retry started by a listener whose filter lists only their instance keeps books."""
    world = _world(tmp_path)
    mass = world.mass
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    provider = await _create_provider(world)
    # MA hands the user of the request on to the sync task and to event callbacks.
    token = current_user.set(
        User(user_id="max", username="max", role=role, provider_filter=[provider.instance_id])
    )
    try:
        synced = await mass.music.run_sync(provider)
        assert [item.item_id for item in synced.items] == [book_id]
        assert synced.run_state.incomplete_media_types == set()

        world.tidal.available = False
        deferred = await mass.music.run_sync(provider)
        assert deferred.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
        world.tidal.available = True
        await _providers_updated(world)
        _only_timer(world)
    finally:
        current_user.reset(token)
    await _unload(world, provider)


async def test_source_loaded_during_deferred_sync_triggers_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source that finishes loading while the deferred run still works is not missed."""
    world = _world(tmp_path)
    mass = world.mass
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    spotify = FakeUpstreamProvider(mass, "spotify--x", "spotify")
    mass.register_provider(spotify)
    _add_album(world, "early", "Känguru-Offenbarung", [60], source=spotify)
    _add_album(world, "late", "Die Känguru-Chroniken", [60])
    world.tidal.available = False
    provider = await _create_provider(world)
    assert mass.timers == {}
    get_album_tracks = spotify.get_album_tracks

    async def _tidal_loads_meanwhile(prov_album_id: str) -> list[Track]:
        world.tidal.available = True
        mass.signal_event(EventType.PROVIDERS_UPDATED, data=mass.get_providers())
        await asyncio.sleep(0)
        return await get_album_tracks(prov_album_id)

    monkeypatch.setattr(spotify, "get_album_tracks", _tidal_loads_meanwhile)
    deferred = await mass.music.run_sync(provider)
    await mass.settle()
    assert deferred.run_state.incomplete_media_types == {MediaType.AUDIOBOOK}
    _only_timer(world)


async def test_library_imported_local_album_streams_from_its_own_track_ids(
    tmp_path: Path,
) -> None:
    """An album served as library rows plays and measures with the source's own track ids."""
    world = _world(tmp_path)
    local = FakeUpstreamProvider(
        world.mass, "filesystem_local--fs1", "filesystem_local", is_streaming_provider=False
    )
    world.mass.register_provider(local)
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "Kling/Buch", "Smoke Hörbuch Eins", [2, 3], source=local)
    rows = local.import_album_to_library("Kling/Buch")
    assert [(row.provider, row.item_id) for row in rows] == [("library", "1"), ("library", "2")]
    local.pcm_streams["Kling/Buch-t1"] = [_pcm(2_400)]
    local.pcm_streams["Kling/Buch-t2"] = [_pcm(3_100)]
    provider = await _create_provider(world)

    await world.mass.music.run_sync(provider, add_to_library=False)
    received = await _stream(provider, book_id, 0, chunks=None)

    assert b"".join(received) == _pcm(2_400) + _pcm(3_100)
    calls = world.mass.streams.audio.get_media_stream_calls
    assert [call[0].item_id for call in calls] == ["Kling/Buch-t1", "Kling/Buch-t2"]
    assert _state_file(world, provider)["books"][book_id]["measured_durations_ms"] == {
        "Kling/Buch-t1": 2_400,
        "Kling/Buch-t2": 3_100,
    }


async def test_changed_source_bindings_start_one_sync_when_the_reload_takes_effect(
    tmp_path: Path,
) -> None:
    """A reconfigure reloads with new bindings and gets one sync; a plain restart gets none."""
    world = _world(tmp_path)
    mass = world.mass
    _add_playlist(world, "1", "Hörbücher", "pl-1")
    book_id = _add_album(world, "alb", "Die Känguru-Chroniken", [60])
    second = _add_album(world, "zwei", "Qualityland", [60], playlist_builtin_id=None)

    def stored(provider: AlbumAudiobooksProvider) -> object:
        return _state_file(world, provider)["source_bindings_signature"]

    # MA runs the initial sync of a new instance itself.
    provider = await _create_provider(world)
    first_signature = stored(provider)
    assert isinstance(first_signature, str)
    assert mass.timers == {}
    await mass.music.run_sync(provider)
    # Progress makes Tidal a source the instance waits for after a restart.
    await _played(provider, book_id, 30, _played_item(book_id, provider.instance_id))

    await _unload(world, provider)
    provider = await _create_provider(world)
    assert mass.timers == {}

    # After a reconfigure MA plans the next sync 12 h after the last one.
    await _unload(world, provider)
    provider = await _create_provider(world, album_uris=f"{TIDAL}://album/zwei")
    assert stored(provider) == first_signature
    await mass.fire_timer(_only_timer(world))
    assert mass.music.start_sync_calls == [([MediaType.AUDIOBOOK], [provider.instance_id])]
    synced = await mass.music.run_sync(provider)
    await mass.settle()
    assert second in {item.item_id for item in synced.items}
    second_signature = stored(provider)
    assert second_signature not in (None, first_signature)
    assert len(mass.music.start_sync_calls) == 1
    assert mass.timers == {}

    await _unload(world, provider)
    provider = await _create_provider(world, album_uris=f"{TIDAL}://album/zwei")
    assert mass.timers == {}

    # With the source still loading, the retry that waits for it runs the sync.
    await _unload(world, provider)
    world.tidal.available = False
    provider = await _create_provider(world, playlist_name="Hörspiele")
    assert mass.timers == {}
    world.tidal.available = True
    await _providers_updated(world)
    await mass.fire_timer(_only_timer(world))
    assert len(mass.music.start_sync_calls) == 2
    assert stored(provider) == second_signature
    await mass.music.run_sync(provider)
    await mass.settle()
    assert stored(provider) not in (None, first_signature, second_signature)
    assert len(mass.music.start_sync_calls) == 2
    await _unload(world, provider)
