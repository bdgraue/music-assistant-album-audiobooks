"""Faithful Music Assistant 2.10.14 test fakes shared across provider unit tests."""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Sequence
from contextlib import aclosing, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

from music_assistant_models.auth import Scope
from music_assistant_models.background_task import BackgroundTask
from music_assistant_models.config_entries import ConfigValueType, ProviderConfig
from music_assistant_models.enums import (
    ContentType,
    EventType,
    MediaType,
    ProviderFeature,
    ProviderType,
    StreamType,
    TaskStatus,
)
from music_assistant_models.errors import (
    AudioError,
    MediaNotFoundError,
    ProviderUnavailableError,
)
from music_assistant_models.event import MassEvent
from music_assistant_models.media_items import (
    Album,
    Audiobook,
    AudioFormat,
    Playlist,
    ProviderMapping,
    Track,
)
from music_assistant_models.provider import ProviderManifest
from music_assistant_models.streamdetails import StreamDetails
from music_assistant_models.translations import TRANSLATION_RESOLVER

from music_assistant.constants import (
    CONF_CORE,
    CONF_ENTRY_LIBRARY_SYNC_AUDIOBOOKS,
    CONF_PROVIDERS,
    DEFAULT_PROVIDER_CONFIG_ENTRIES,
    PlaylistPlayableItem,
)
from music_assistant.controllers.streams.constants import STREAM_SLOT_WAIT_TIMEOUT
from music_assistant.controllers.translations import TranslationController
from music_assistant.controllers.webserver.helpers.auth_middleware import (
    get_current_user,
    has_scope,
)
from music_assistant.helpers.uri import parse_uri
from music_assistant.models.music_provider import SYNC_RUN_STATE, MusicProvider, SyncRunState

if TYPE_CHECKING:
    from music_assistant_models.config_entries import CoreConfig

    from music_assistant.mass import MusicAssistant
    from music_assistant.models.provider import Provider

_ENC_PREFIX = "fake_enc:"


class FakeCache:
    """Minimal in-memory cache supporting provider initialization and refresh guards."""

    def __init__(self) -> None:
        """Initialize an empty in-memory cache."""
        self._store: dict[tuple[str, int, str], Any] = {}

    async def get(
        self,
        key: str,
        provider: str = "core",
        category: int = 0,
        default: Any = None,
    ) -> Any:
        """Return cached value or ``default`` when absent."""
        return self._store.get((provider, category, key), default)

    async def set(
        self,
        key: str,
        data: Any,
        expiration: int = 0,
        provider: str = "core",
        category: int = 0,
    ) -> None:
        """Store a value in the fake cache."""
        _ = expiration
        self._store[(provider, category, key)] = data

    async def delete(
        self,
        key: str,
        provider: str = "core",
        category: int = 0,
    ) -> None:
        """Remove a cached value if present."""
        self._store.pop((provider, category, key), None)

    @asynccontextmanager
    async def handle_refresh(self, force_refresh: bool = False) -> AsyncGenerator[None]:  # noqa: FBT001, FBT002
        """Async context manager mirroring ``CacheController.handle_refresh``."""
        _ = force_refresh
        yield


class FakeConfigController:
    """In-memory mirror of MA ``ConfigController`` storage and provider helpers."""

    def __init__(self) -> None:
        """Initialize empty provider configuration storage."""
        self._data: dict[str, Any] = {CONF_PROVIDERS: {}}
        self.initialized = True
        self.mass: FakeMass | None = None

    def get(self, key: str, default: Any = None) -> Any:
        """Return value at slash-separated ``key`` or ``default`` when missing or None."""
        parent: Any = self._data
        subkeys = key.split("/")
        for index, subkey in enumerate(subkeys):
            if not isinstance(parent, dict):
                return default
            if index == len(subkeys) - 1:
                value = parent.get(subkey, default)
                return default if value is None else value
            if subkey not in parent:
                return default
            parent = parent[subkey]
        return default

    def set(self, key: str, value: Any, immediate: bool = False) -> None:  # noqa: FBT001, FBT002
        """Persist value at slash-separated ``key``."""
        _ = immediate
        parent: dict[str, Any] = self._data
        subkeys = key.split("/")
        for index, subkey in enumerate(subkeys):
            if index == len(subkeys) - 1:
                parent[subkey] = value
            else:
                parent = parent.setdefault(subkey, {})

    def remove(self, key: str) -> None:
        """Remove slash-separated ``key`` if present."""
        parent: Any = self._data
        subkeys = key.split("/")
        for index, subkey in enumerate(subkeys):
            if not isinstance(parent, dict) or subkey not in parent:
                return
            if index == len(subkeys) - 1:
                parent.pop(subkey, None)
            else:
                parent = parent[subkey]

    def encrypt_string(self, str_value: str) -> str:
        """Encrypt a string for ``setup_data`` or ``SECURE_STRING`` storage."""
        if str_value.startswith(_ENC_PREFIX):
            return str_value
        return f"{_ENC_PREFIX}{str_value}"

    def decrypt_string(self, encrypted_str: str) -> str:
        """Decrypt a string stored by ``encrypt_string``."""
        if not encrypted_str:
            return encrypted_str
        return encrypted_str.removeprefix(_ENC_PREFIX)

    def get_raw_core_config_value(
        self, core_module: str, key: str, default: ConfigValueType = None
    ) -> ConfigValueType:
        """Return raw core config value matching ``CoreConfigMixin``."""
        return cast(
            "ConfigValueType",
            self.get(
                f"{CONF_CORE}/{core_module}/values/{key}",
                self.get(f"{CONF_CORE}/{core_module}/{key}", default),
            ),
        )

    def get_raw_provider_config_value(
        self,
        provider_instance: str,
        key: str,
        default: ConfigValueType = None,
    ) -> ConfigValueType:
        """Return raw config entry value matching ``ProviderConfigMixin``."""
        return cast(
            "ConfigValueType",
            self.get(
                f"{CONF_PROVIDERS}/{provider_instance}/values/{key}",
                self.get(f"{CONF_PROVIDERS}/{provider_instance}/{key}", default),
            ),
        )

    def set_raw_provider_config_value(
        self,
        provider_instance: str,
        key: str,
        value: ConfigValueType,
        encrypted: bool = False,  # noqa: FBT001, FBT002
        immediate: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        """Set raw config entry value for ``provider_instance`` like ``ProviderConfigMixin``."""
        if not self.get(f"{CONF_PROVIDERS}/{provider_instance}"):
            raise KeyError(f"Invalid provider_instance: {provider_instance}")
        stored = self.encrypt_string(value) if encrypted and isinstance(value, str) else value
        self.set(f"{CONF_PROVIDERS}/{provider_instance}/values/{key}", stored, immediate=immediate)
        if self.mass is not None and (
            (provider := self.mass.get_provider(provider_instance, return_unavailable=True))
            and (entry := provider.config.values.get(key))
        ):
            entry.value = stored

    async def rehydrate_provider_config(self, provider: Provider) -> None:
        """Re-parse ``provider.config`` against its full entry set like the real controller."""
        raw_conf = self.get(f"{CONF_PROVIDERS}/{provider.instance_id}")
        if not raw_conf:
            return
        entries = [
            *DEFAULT_PROVIDER_CONFIG_ENTRIES,
            CONF_ENTRY_LIBRARY_SYNC_AUDIOBOOKS,
            *await provider.get_config_entries(),
        ]
        provider.config = cast("ProviderConfig", ProviderConfig.parse(entries, raw_conf))

    def get_provider_setup_value(
        self,
        instance_id: str,
        key: str,
        default: ConfigValueType = None,
    ) -> ConfigValueType:
        """Return decrypted value from ``providers/<instance_id>/setup_data``."""
        setup_data = self.get(f"{CONF_PROVIDERS}/{instance_id}/setup_data") or {}
        if key not in setup_data:
            return default
        value = cast("ConfigValueType", setup_data[key])
        if isinstance(value, str):
            return self.decrypt_string(value)
        return value

    def register_provider_config(self, config: ProviderConfig) -> None:
        """Store raw ``ProviderConfig`` under ``providers/<instance_id>``."""
        self.set(f"{CONF_PROVIDERS}/{config.instance_id}", config.to_raw(), immediate=True)


class FakeUpstreamProvider:
    """Configurable fake upstream ``MusicProvider`` implementing MA 2.10.14 contracts."""

    def __init__(  # noqa: PLR0913
        self,
        mass: FakeMass,
        instance_id: str,
        domain: str,
        *,
        is_streaming_provider: bool = True,
        available: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize a fake upstream music provider instance."""
        self.mass = mass.as_mass()
        self._library_tracks = mass.music.tracks
        self._is_streaming = is_streaming_provider
        self.manifest = ProviderManifest(
            type=ProviderType.MUSIC,
            domain=domain,
            name=name or domain.title(),
            description=f"Fake {domain} provider",
            codeowners=["@test"],
            multi_instance=True,
        )
        self.config = ProviderConfig(
            type=ProviderType.MUSIC,
            domain=domain,
            instance_id=instance_id,
            name=name or instance_id,
            values={},
        )
        self._supported_features: set[ProviderFeature] = {
            ProviderFeature.LIBRARY_ALBUMS,
            ProviderFeature.LIBRARY_TRACKS,
            ProviderFeature.LIBRARY_PLAYLISTS,
        }
        self.cache = mass.cache
        self.available = available
        self.unloading = False
        self.initialized = asyncio.Event()
        self.albums: dict[str, Album] = {}
        self.album_tracks: dict[str, list[Track]] = {}
        self.library_album_tracks: dict[str, list[Track]] = {}
        self.tracks: dict[str, Track] = {}
        self.playlists: dict[str, Playlist] = {}
        self.playlist_tracks: dict[str, list[PlaylistPlayableItem]] = {}
        self.stream_details: dict[str, StreamDetails] = {}
        self.pcm_streams: dict[str, list[bytes]] = {}
        self.get_album_tracks_calls: list[str] = []
        self.get_album_calls: list[str] = []
        self.get_track_calls: list[str] = []

    @property
    def type(self) -> ProviderType:
        """Return provider type matching ``Provider.type``."""
        return self.manifest.type

    @property
    def domain(self) -> str:
        """Return provider domain matching ``Provider.domain``."""
        return self.manifest.domain

    @property
    def instance_id(self) -> str:
        """Return provider instance ID matching ``Provider.instance_id``."""
        return self.config.instance_id

    @property
    def name(self) -> str:
        """Return friendly provider name matching ``Provider.name``."""
        return self.config.name or self.manifest.name

    @property
    def supported_features(self) -> set[ProviderFeature]:
        """Return supported features matching ``Provider.supported_features``."""
        return self._supported_features

    @property
    def is_streaming_provider(self) -> bool:
        """Return whether this fake provider acts as a multi-account streaming provider."""
        return self._is_streaming

    @asynccontextmanager
    async def acquire_stream_slot(self, wait_timeout: float | None = None) -> AsyncGenerator[None]:
        """Mirror ``MusicProvider.acquire_stream_slot`` context manager."""
        _ = wait_timeout
        async with nullcontext():
            yield

    async def get_album(self, prov_album_id: str) -> Album:
        """Return album metadata for ``prov_album_id``."""
        self.get_album_calls.append(prov_album_id)
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if prov_album_id not in self.albums:
            raise MediaNotFoundError(f"Album {prov_album_id} not found on {self.instance_id}")
        return self.albums[prov_album_id]

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        """Return raw tracks directly from this upstream account."""
        self.get_album_tracks_calls.append(prov_album_id)
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if prov_album_id in self.library_album_tracks:
            # filesystem_local._iter_album_tracks serves an album that is in the library from
            # the library rows that carry a mapping on this instance.
            return [
                track
                for track in self.library_album_tracks[prov_album_id]
                if any(m.provider_instance == self.instance_id for m in track.provider_mappings)
            ]
        if prov_album_id not in self.album_tracks:
            raise MediaNotFoundError(
                f"Album tracks for {prov_album_id} not found on {self.instance_id}"
            )
        return list(self.album_tracks[prov_album_id])

    def import_album_to_library(self, prov_album_id: str) -> list[Track]:
        """
        Add the album's tracks to the fake library like a library sync of this provider.

        From then on ``get_album_tracks`` returns them as filesystem_local does for an album in
        the library: ``provider="library"``, the library database id as ``item_id`` and this
        provider's own track id only on the mapping of this instance.
        """
        rows: list[Track] = []
        for track in self.album_tracks[prov_album_id]:
            row = copy.deepcopy(track)
            row.item_id = str(len(self._library_tracks.library_tracks) + 1)
            row.provider = "library"
            for mapping in row.provider_mappings:
                mapping.in_library = True
            self._library_tracks.library_tracks.append(row)
            rows.append(row)
        self.library_album_tracks[prov_album_id] = rows
        return rows

    async def get_track(self, prov_track_id: str) -> Track:
        """Return track metadata for ``prov_track_id``."""
        self.get_track_calls.append(prov_track_id)
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if prov_track_id not in self.tracks:
            raise MediaNotFoundError(f"Track {prov_track_id} not found on {self.instance_id}")
        return self.tracks[prov_track_id]

    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        """Return playlist metadata for ``prov_playlist_id``."""
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if prov_playlist_id not in self.playlists:
            raise MediaNotFoundError(f"Playlist {prov_playlist_id} not found on {self.instance_id}")
        return self.playlists[prov_playlist_id]

    async def get_playlist_tracks(
        self, prov_playlist_id: str, page: int = 0
    ) -> Sequence[PlaylistPlayableItem]:
        """Return playlist tracks on page 0 and empty sequence on subsequent pages."""
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if page > 0:
            return []
        return list(self.playlist_tracks.get(prov_playlist_id, []))

    async def get_stream_details(
        self, item_id: str, media_type: MediaType = MediaType.TRACK
    ) -> StreamDetails:
        """Return ``StreamDetails`` for ``item_id`` on this provider."""
        if not self.available:
            raise ProviderUnavailableError(f"Provider {self.instance_id} is unavailable")
        if item_id in self.stream_details:
            return self.stream_details[item_id]
        if item_id not in self.tracks:
            # filesystem_local.get_stream_details raises this for an id it has no file for,
            # such as a library database id.
            raise MediaNotFoundError(f"Media file not found: {item_id}")
        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=AudioFormat(content_type=ContentType.FLAC),
            media_type=media_type,
            stream_type=StreamType.CUSTOM,
            duration=self.tracks[item_id].duration,
        )


def _session_provider_filter() -> list[str] | None:
    """Return the provider filter of the session user, as ``get_current_user`` resolves it."""
    user = get_current_user()
    return user.provider_filter if user and user.provider_filter else None


def _select_mapping_id(mass: FakeMass, playlist: Playlist) -> tuple[str, str]:
    """Mirror ``MediaControllerBase._select_provider_id`` including the session user's filter."""
    if not playlist.provider_mappings:
        raise MediaNotFoundError(f"Playlist {playlist.item_id} has no provider mappings")
    ordered = sorted(
        playlist.provider_mappings,
        key=lambda m: (not m.available, -m.priority, m.provider_instance, m.item_id),
    )
    if user_filter := _session_provider_filter():
        for wanted_type in (ProviderType.MUSIC, ProviderType.PLUGIN):
            for mapping in ordered:
                provider = mass.get_provider(mapping.provider_instance)
                if provider is None or provider.type != wanted_type:
                    continue
                if wanted_type == ProviderType.PLUGIN or mapping.provider_instance in user_filter:
                    return (mapping.provider_instance, mapping.item_id)
        for mapping in ordered:
            if mapping.provider_instance in user_filter:
                return (mapping.provider_instance, mapping.item_id)
    chosen = ordered[0]
    return (chosen.provider_instance, chosen.item_id)


class _FakePlaylistsBase:
    """Shared library/metadata behavior for MA 2.10.14 and dev playlist controller fakes."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize playlist storage and call logs."""
        self.mass = mass
        self.library_playlists: list[Playlist] = []
        self.playlist_items: dict[tuple[str, str], list[PlaylistPlayableItem]] = {}
        self.library_items_calls: list[tuple[int, int]] = []
        self.library_query_pages: list[tuple[int, int]] = []
        self.get_calls: list[tuple[str, str, bool]] = []
        self.tracks_calls: list[tuple[str, str, bool]] = []
        self.on_yield_track: Callable[[int, PlaylistPlayableItem], None] | None = None

    async def add_playlist_track(self, db_playlist_id: int | str, track_uri: str) -> None:
        """Append a track through the library playlist and its provider mapping."""
        playlist = await self.get(str(db_playlist_id), "library", allow_update_metadata=False)
        media_type, provider, item_id = await parse_uri(track_uri)
        assert media_type == MediaType.TRACK
        track = await self.mass.music.tracks.get(item_id, provider)
        self.playlist_items[_select_mapping_id(self.mass, playlist)].append(track)

    async def library_items(
        self,
        limit: int = 500,
        offset: int = 0,
        **kwargs: Any,
    ) -> list[Playlist]:
        """
        Return a paginated slice of library playlists the session user may see.

        ``library_items`` applies ``_ensure_provider_filter`` for every user with a provider
        filter, administrators included: the user's instances plus every non-music provider.
        """
        _ = kwargs
        self.library_items_calls.append((limit, offset))
        playlists = self.library_playlists
        if user_filter := _session_provider_filter():
            allowed = {
                *user_filter,
                *(p.instance_id for p in self.mass.providers if p.type != ProviderType.MUSIC),
            }
            playlists = [
                playlist
                for playlist in playlists
                if any(m.provider_instance in allowed for m in playlist.provider_mappings)
            ]
        return list(playlists[offset : offset + limit])

    async def iter_library_items(self, **kwargs: Any) -> AsyncGenerator[Playlist]:
        """Yield full library playlists without any user filter, 500 per database page."""
        assert not kwargs
        limit, offset = 500, 0
        while True:
            self.library_query_pages.append((limit, offset))
            page = self.library_playlists[offset : offset + limit]
            for playlist in page:
                yield playlist
            if len(page) < limit:
                break
            offset += limit

    async def get(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        allow_update_metadata: bool = True,  # noqa: FBT001, FBT002
    ) -> Playlist:
        """Return a playlist from the fake library or its provider."""
        self.get_calls.append((item_id, provider_instance_id_or_domain, allow_update_metadata))
        if provider_instance_id_or_domain == "library":
            for playlist in self.library_playlists:
                if playlist.item_id == item_id:
                    return playlist
            raise MediaNotFoundError(f"Playlist {item_id} not found in library")
        for playlist in self.library_playlists:
            for mapping in playlist.provider_mappings:
                if mapping.item_id == item_id and provider_instance_id_or_domain in (
                    mapping.provider_instance,
                    mapping.provider_domain,
                ):
                    return playlist
        provider = self.mass.get_provider(provider_instance_id_or_domain)
        if provider is None or provider.type != ProviderType.MUSIC:
            raise ProviderUnavailableError(f"{provider_instance_id_or_domain} is not available")
        return await cast("FakeUpstreamProvider", provider).get_playlist(item_id)

    async def _resolve_items(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        force_refresh: bool = False,  # noqa: FBT001, FBT002
    ) -> list[PlaylistPlayableItem]:
        """Resolve items faithfully matching MA ``_get_provider_playlist_tracks``."""
        if not isinstance(force_refresh, bool):
            raise TypeError(f"force_refresh must be a bool, got {force_refresh!r}")
        self.tracks_calls.append((item_id, provider_instance_id_or_domain, force_refresh))
        prov_id = provider_instance_id_or_domain
        prov_item_id = item_id
        if prov_id == "library":
            playlist = await self.get(item_id, "library", allow_update_metadata=False)
            prov_id, prov_item_id = _select_mapping_id(self.mass, playlist)

        # MA 2.10.14 playlists.py:500 looks up provider WITHOUT return_unavailable=True
        # and silently returns [] if provider is unavailable.
        provider = self.mass.get_provider(prov_id)
        if provider is None or provider.type != ProviderType.MUSIC:
            return []
        if (prov_id, prov_item_id) in self.playlist_items:
            return list(self.playlist_items[(prov_id, prov_item_id)])
        return list(
            await cast("FakeUpstreamProvider", provider).get_playlist_tracks(prov_item_id, page=0)
        )


class FakePlaylistsController(_FakePlaylistsBase):
    """MA 2.10.14 ``PlaylistController`` where ``tracks()`` is an async generator."""

    async def tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        force_refresh: bool = False,  # noqa: FBT001, FBT002
        allow_dynamic_tracks: bool = False,  # noqa: FBT001, FBT002
    ) -> AsyncGenerator[PlaylistPlayableItem]:
        """Yield playlist items as an async generator (MA 2.10.14 contract)."""
        _ = allow_dynamic_tracks
        items = await self._resolve_items(item_id, provider_instance_id_or_domain, force_refresh)
        for index, item in enumerate(items):
            if self.on_yield_track is not None:
                self.on_yield_track(index, item)
            yield item


class FakeDevPlaylistsController(_FakePlaylistsBase):
    """MA dev ``PlaylistController`` exposing ``iter_tracks()`` and list ``tracks()``."""

    async def iter_tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        force_refresh: bool = False,  # noqa: FBT001, FBT002
        allow_dynamic_tracks: bool = False,  # noqa: FBT001, FBT002
        strict_provider_instance: bool = False,  # noqa: FBT001, FBT002
    ) -> AsyncGenerator[PlaylistPlayableItem]:
        """Yield playlist items via ``iter_tracks`` (MA dev contract)."""
        _ = (allow_dynamic_tracks, strict_provider_instance)
        items = await self._resolve_items(item_id, provider_instance_id_or_domain, force_refresh)
        for index, item in enumerate(items):
            if self.on_yield_track is not None:
                self.on_yield_track(index, item)
            yield item

    async def tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        force_refresh: bool = False,  # noqa: FBT001, FBT002
        allow_dynamic_tracks: bool = False,  # noqa: FBT001, FBT002
        strict_provider_instance: bool = False,  # noqa: FBT001, FBT002
    ) -> list[PlaylistPlayableItem]:
        """Return playlist items as a materialized list (MA dev ``tracks`` contract)."""
        _ = (allow_dynamic_tracks, strict_provider_instance)
        return await self._resolve_items(item_id, provider_instance_id_or_domain, force_refresh)


class FakeListPlaylistsController(_FakePlaylistsBase):
    """Playlist controller mock whose ``tracks()`` coroutine returns a ``list`` directly."""

    async def tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        force_refresh: bool = False,  # noqa: FBT001, FBT002
    ) -> list[PlaylistPlayableItem]:
        """Return playlist items directly as a list coroutine."""
        return await self._resolve_items(item_id, provider_instance_id_or_domain, force_refresh)


class FakeAlbumsController:
    """Fake ``AlbumsController`` tracking ``allow_update_metadata`` and poisoning ``tracks()``."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize fake album storage and call logs."""
        self.mass = mass
        self.library_albums: list[Album] = []
        self.get_calls: list[tuple[str, str, bool]] = []
        self.tracks_calls: list[tuple[str, str]] = []

    async def get(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        allow_update_metadata: bool = True,  # noqa: FBT001, FBT002
        recursive: bool = True,  # noqa: FBT001, FBT002
    ) -> Album:
        """Return album from library or exact/resolved provider."""
        _ = recursive
        self.get_calls.append((item_id, provider_instance_id_or_domain, allow_update_metadata))
        if provider_instance_id_or_domain == "library":
            for album in self.library_albums:
                if album.item_id == item_id:
                    return album
            raise MediaNotFoundError(f"Album {item_id} not found in library")

        for album in self.library_albums:
            for mapping in album.provider_mappings:
                if mapping.item_id == item_id and provider_instance_id_or_domain in (
                    mapping.provider_instance,
                    mapping.provider_domain,
                ):
                    return album

        provider = self.mass.get_provider(provider_instance_id_or_domain)
        if provider is None or provider.type != ProviderType.MUSIC:
            raise ProviderUnavailableError(f"{provider_instance_id_or_domain} is not available")
        return await cast("FakeUpstreamProvider", provider).get_album(item_id)

    async def tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        in_library_only: bool = False,  # noqa: FBT001, FBT002
    ) -> list[Track]:
        """Deliberately return multi-account merged/corrupt IDs to trap improper calls."""
        _ = in_library_only
        self.tracks_calls.append((item_id, provider_instance_id_or_domain))
        return [
            Track(
                item_id=f"merged-foreign-{item_id}-1",
                provider="foreign--account",
                name="Merged Wrong Track",
                duration=999,
                track_number=1,
                disc_number=1,
                provider_mappings={
                    ProviderMapping(
                        item_id=f"merged-foreign-{item_id}-1",
                        provider_domain="foreign",
                        provider_instance="foreign--account",
                    )
                },
            )
        ]


class FakeTracksController:
    """Fake ``TracksController`` tracking ``allow_update_metadata`` usage."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize fake track storage and call logs."""
        self.mass = mass
        self.library_tracks: list[Track] = []
        self.get_calls: list[tuple[str, str, bool]] = []

    async def get(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        allow_update_metadata: bool = True,  # noqa: FBT001, FBT002
        recursive: bool = True,  # noqa: FBT001, FBT002
        album_uri: str | None = None,
    ) -> Track:
        """Return track from library or provider."""
        _ = (recursive, album_uri)
        self.get_calls.append((item_id, provider_instance_id_or_domain, allow_update_metadata))
        if provider_instance_id_or_domain == "library":
            for track in self.library_tracks:
                if track.item_id == item_id:
                    return track
            raise MediaNotFoundError(f"Track {item_id} not found in library")

        for track in self.library_tracks:
            for mapping in track.provider_mappings:
                if mapping.item_id == item_id and provider_instance_id_or_domain in (
                    mapping.provider_instance,
                    mapping.provider_domain,
                ):
                    return track

        provider = self.mass.get_provider(provider_instance_id_or_domain)
        if provider is None or provider.type != ProviderType.MUSIC:
            raise ProviderUnavailableError(f"{provider_instance_id_or_domain} is not available")
        return await cast("FakeUpstreamProvider", provider).get_track(item_id)


@dataclass(frozen=True, slots=True)
class PlaylogWrite:
    """A library playlog row written by ``AudiobooksController._set_playlog``."""

    db_id: str
    fully_played: bool | None
    resume_position_ms: int | None


def _copy_audiobook(item: Audiobook) -> Audiobook:
    """Return an isolated copy so callers never alias the fake database rows."""
    return copy.deepcopy(item)


class FakeAudiobooksController:
    """Fake ``AudiobooksController`` holding library rows and their library playlog."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize empty library storage and call logs."""
        self.mass = mass
        self._rows: dict[str, Audiobook] = {}
        self._next_id = 1
        self.library_items_calls: list[dict[str, Any]] = []
        self.update_calls: list[tuple[str, Audiobook, bool]] = []
        self.playlog_writes: list[PlaylogWrite] = []
        self.before_update: Callable[[], Awaitable[None]] | None = None

    def add_row(self, item: Audiobook) -> Audiobook:
        """Insert ``item`` as a new library row and return the stored copy."""
        db_id = str(self._next_id)
        self._next_id += 1
        row = _copy_audiobook(item)
        row.item_id = db_id
        row.provider = "library"
        for mapping in row.provider_mappings:
            mapping.in_library = True
        self._rows[db_id] = row
        return _copy_audiobook(row)

    def replace_row(self, item: Audiobook) -> None:
        """Store ``item`` over its existing row, as edits through the UI would."""
        assert item.item_id in self._rows
        self._rows[item.item_id] = _copy_audiobook(item)

    def remove_row(self, db_id: str) -> None:
        """Delete a row from the library."""
        del self._rows[db_id]

    def get_row(self, db_id: str) -> Audiobook:
        """Return a copy of the stored row for ``db_id``."""
        return _copy_audiobook(self._rows[db_id])

    def rows(self) -> list[Audiobook]:
        """Return copies of all stored rows."""
        return [_copy_audiobook(row) for row in self._rows.values()]

    def add_or_merge(self, item: Audiobook) -> Audiobook:
        """
        Add a synced provider item, merging it into a row with the same name and authors.

        Mirrors ``add_item_to_library``: ``compare_audiobook`` matches sibling instances that
        expose the same album onto one row that then holds both provider mappings.
        """
        if existing := self._find_by_prov_mappings(item.provider_mappings):
            return existing
        for row in self._rows.values():
            if row.name.casefold() == item.name.casefold() and list(row.authors) == list(
                item.authors
            ):
                for mapping in item.provider_mappings:
                    merged = copy.deepcopy(mapping)
                    merged.in_library = True
                    row.provider_mappings.add(merged)
                return _copy_audiobook(row)
        return self.add_row(item)

    def _find_by_prov_mappings(self, mappings: set[ProviderMapping]) -> Audiobook | None:
        for mapping in mappings:
            if found := self._find_by_prov_id(mapping.item_id, mapping.provider_instance):
                return found
        return None

    def _find_by_prov_id(
        self, item_id: str, provider_instance_id_or_domain: str
    ) -> Audiobook | None:
        for row in self._rows.values():
            for mapping in row.provider_mappings:
                if mapping.item_id == item_id and provider_instance_id_or_domain in (
                    mapping.provider_instance,
                    mapping.provider_domain,
                ):
                    return _copy_audiobook(row)
        return None

    async def library_items(  # noqa: PLR0913, PLR0917
        self,
        favorite: bool | None = None,  # noqa: FBT001
        search: str | None = None,
        limit: int = 500,
        offset: int = 0,
        order_by: str = "sort_name",
        provider: str | list[str] | None = None,
        **kwargs: Any,
    ) -> list[Audiobook]:
        """Return in-library rows filtered like ``get_library_items_by_query``."""
        self.library_items_calls.append(
            {"search": search, "limit": limit, "offset": offset, "provider": provider, **kwargs}
        )
        _ = (favorite, order_by)
        providers = [provider] if isinstance(provider, str) else provider
        matches = [
            row
            for row in self._rows.values()
            if (
                providers is None
                or any(
                    m.provider_instance in providers and m.in_library for m in row.provider_mappings
                )
            )
            and (search is None or search.casefold() in row.name.casefold())
        ]
        return [_copy_audiobook(row) for row in matches[offset : offset + limit]]

    async def get_library_item_by_prov_id(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
    ) -> Audiobook | None:
        """Return the library row mapped to the given provider item, if present."""
        assert item_id
        assert provider_instance_id_or_domain
        return self._find_by_prov_id(item_id, provider_instance_id_or_domain)

    async def update_item_in_library(
        self,
        item_id: str | int,
        update: Audiobook,
        overwrite: bool = False,  # noqa: FBT001, FBT002
    ) -> Audiobook:
        """Update a row like ``AudiobooksController._update_library_item`` and ``_set_playlog``."""
        db_id = str(item_id)
        self.update_calls.append((db_id, _copy_audiobook(update), overwrite))
        if self.before_update is not None:
            await self.before_update()
        cur = self._rows[db_id]
        new = copy.deepcopy(update)
        if overwrite:
            cur.metadata = new.metadata
            cur.name = new.name
            cur.sort_name = new.sort_name
            cur.version = new.version
            cur.authors = new.authors
            cur.narrators = new.narrators
            cur.duration = new.duration
            cur.provider_mappings = new.provider_mappings
        else:
            cur.metadata = cur.metadata.update(new.metadata)
            cur.version = cur.version or new.version
            cur.authors = cur.authors or new.authors
            cur.narrators = cur.narrators or new.narrators
            cur.duration = cur.duration or new.duration
            cur.provider_mappings = {*new.provider_mappings, *cur.provider_mappings}
        cur.publisher = cur.publisher or new.publisher
        # _set_playlog returns before touching library playlog rows when both are None.
        if new.fully_played is not None or new.resume_position_ms is not None:
            self.playlog_writes.append(
                PlaylogWrite(
                    db_id=db_id,
                    fully_played=new.fully_played,
                    resume_position_ms=new.resume_position_ms,
                )
            )
            cur.fully_played = new.fully_played
            cur.resume_position_ms = new.resume_position_ms
        library_item = _copy_audiobook(cur)
        self.mass.signal_event(EventType.MEDIA_ITEM_UPDATED, library_item.uri, library_item)
        return library_item


@dataclass(frozen=True, slots=True)
class SkippedSyncItem:
    """One ``MusicProvider.report_skipped_sync_item`` call."""

    media_type: MediaType
    item_id: str | None
    err: Exception


@dataclass(slots=True)
class SyncRun:
    """Outcome of one fake library sync run."""

    items: list[Audiobook]
    skipped: list[SkippedSyncItem]
    run_state: SyncRunState
    library_rows: list[Audiobook] = field(default_factory=list)


class FakeMusicController:
    """Container for media controllers plus the managed library sync tasks."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize child media controllers."""
        self.mass = mass
        self.playlists: _FakePlaylistsBase = FakePlaylistsController(mass)
        self.albums = FakeAlbumsController(mass)
        self.tracks = FakeTracksController(mass)
        self.audiobooks = FakeAudiobooksController(mass)
        self.sync_tasks: dict[str, BackgroundTask] = {}
        # TasksController default (controllers/tasks/constants.py: DEFAULT_MAX_CONCURRENT_TASKS)
        self.max_concurrent_tasks = 2
        self.other_running_tasks = 0
        self.start_sync_calls: list[tuple[list[MediaType] | None, list[str] | None]] = []

    @property
    def providers(self) -> list[Provider | FakeUpstreamProvider]:
        """Return the music sources visible to the caller."""
        allowed = _session_provider_filter()
        return [
            provider
            for provider in self.mass.providers
            if provider.type == ProviderType.MUSIC
            and (allowed is None or provider.instance_id in allowed)
        ]

    async def start_sync(
        self,
        media_types: list[MediaType] | None = None,
        providers: list[str] | None = None,
    ) -> list[BackgroundTask]:
        """
        Queue provider sync tasks and return them like ``MusicController.start_sync``.

        ``TasksController._queue_task`` leaves a RUNNING task untouched, so a call during a run
        returns that task still RUNNING instead of queueing a second run. A newly queued task
        starts at once while fewer than ``max_concurrent_tasks`` tasks run: ``_start_pending_tasks``
        creates its task eagerly and ``_run_task`` marks it RUNNING before its first await, so
        ``run_task`` already returns it RUNNING.
        """
        self.start_sync_calls.append((media_types, providers))
        assert media_types is not None
        assert providers is not None
        tasks: list[BackgroundTask] = []
        for media_type in media_types:
            for instance_id in providers:
                task_id = f"music_sync_{instance_id}_{media_type.value}"
                task = self.sync_tasks.setdefault(
                    task_id, BackgroundTask(name=task_id, id=task_id, status=TaskStatus.IDLE)
                )
                if task.status != TaskStatus.RUNNING:
                    task.status = TaskStatus.PENDING
                    task.started_at = None
                    if self._running_tasks_count() < self.max_concurrent_tasks:
                        self._mark_running(task)
                tasks.append(task)
        self._signal_tasks_updated()
        return tasks

    def _running_tasks_count(self) -> int:
        running = sum(1 for task in self.sync_tasks.values() if task.status == TaskStatus.RUNNING)
        return running + self.other_running_tasks

    @staticmethod
    def _mark_running(task: BackgroundTask) -> None:
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(UTC)

    def begin_sync(self, task_id: str) -> None:
        """Mark a queued sync task RUNNING and announce it via ``TASKS_UPDATED``."""
        self._mark_running(self.sync_tasks[task_id])
        self._signal_tasks_updated()

    def finish_sync(self, task_id: str, status: TaskStatus = TaskStatus.SUCCESS) -> None:
        """Mark a running sync task finished and announce it via ``TASKS_UPDATED``."""
        self.sync_tasks[task_id].status = status
        self._signal_tasks_updated()

    async def run_sync(self, provider: MusicProvider, *, add_to_library: bool = True) -> SyncRun:
        """
        Run the audiobook library sync of ``provider`` the way ``_sync_library_audiobooks`` does.

        Records ``report_skipped_sync_item`` calls while still running the real method, so the
        sync run state carries the skipped ids and incomplete media types MA would act on.
        """
        task_id = f"music_sync_{provider.instance_id}_{MediaType.AUDIOBOOK.value}"
        task = self.sync_tasks.setdefault(
            task_id, BackgroundTask(name=task_id, id=task_id, status=TaskStatus.PENDING)
        )
        if task.status != TaskStatus.RUNNING:
            self.begin_sync(task_id)
        skipped: list[SkippedSyncItem] = []
        original = provider.report_skipped_sync_item

        def _record(media_type: MediaType, item_id: str | None, err: Exception) -> None:
            skipped.append(SkippedSyncItem(media_type, item_id, err))
            original(media_type, item_id, err)

        run_state = SyncRunState()
        token = SYNC_RUN_STATE.set(run_state)
        try:
            with patch.object(provider, "report_skipped_sync_item", side_effect=_record):
                items = [item async for item in provider.get_library_audiobooks()]
        finally:
            SYNC_RUN_STATE.reset(token)
        rows = [self.audiobooks.add_or_merge(item) for item in items] if add_to_library else []
        self.finish_sync(task_id)
        return SyncRun(items=items, skipped=skipped, run_state=run_state, library_rows=rows)

    def _signal_tasks_updated(self) -> None:
        self.mass.signal_event(EventType.TASKS_UPDATED, data=list(self.sync_tasks.values()))


class FakeStreamsAudio:
    """Fake ``StreamsAudio`` matching ``controllers/streams/audio.py:668``."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize stream audio handler."""
        self.mass = mass
        self.get_media_stream_calls: list[tuple[StreamDetails, AudioFormat, int]] = []
        self.custom_handler: (
            Callable[[StreamDetails, AudioFormat, int], AsyncGenerator[bytes]] | None
        ) = None

    async def get_media_stream(  # noqa: PLR0913, PLR0917
        self,
        streamdetails: StreamDetails,
        pcm_format: AudioFormat,
        seek_position: int = 0,
        filter_params: list[str] | None = None,
        chunk_seconds: float = 1.0,
        source_wait_timeout: float | None = STREAM_SLOT_WAIT_TIMEOUT,
    ) -> AsyncGenerator[bytes]:
        """Yield raw PCM bytes for ``streamdetails`` matching MA 2.10.14 signature."""
        _ = (filter_params, chunk_seconds, source_wait_timeout)
        self.get_media_stream_calls.append((streamdetails, pcm_format, seek_position))
        bytes_sent = 0
        if self.custom_handler is not None:
            # The real stream closes its ffmpeg process when closed; aclosing forwards the close
            # to the handler at once instead of leaving it to garbage collection.
            async with aclosing(
                self.custom_handler(streamdetails, pcm_format, seek_position)
            ) as handler_stream:
                async for chunk in handler_stream:
                    yield chunk
                    bytes_sent += len(chunk)
        else:
            provider = self.mass.get_provider(streamdetails.provider, return_unavailable=True)
            if isinstance(provider, FakeUpstreamProvider):
                for chunk in provider.pcm_streams.get(streamdetails.item_id, []):
                    yield chunk
                    bytes_sent += len(chunk)
        if bytes_sent == 0:
            # _get_media_stream ends a stream that delivered nothing with this error.
            raise AudioError("No audio was received")


class FakeStreamsController:
    """Fake ``StreamsController`` exposing ``audio``."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize child stream audio helper."""
        self.audio = FakeStreamsAudio(mass)


@dataclass(slots=True)
class FakeTimer:
    """A pending ``MusicAssistant.call_later`` timer."""

    delay: float
    target: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class FakeMass:
    """Faithful in-memory ``MusicAssistant`` test double."""

    def __init__(self, storage_path: str = "") -> None:
        """Initialize fake controllers, provider registry, and event log."""
        self.storage_path = storage_path
        self.cache = FakeCache()
        self.config = FakeConfigController()
        self.config.mass = self
        self.music = FakeMusicController(self)
        self.streams = FakeStreamsController(self)
        self._providers: dict[str, Provider | FakeUpstreamProvider] = {}
        self.events: list[tuple[EventType, str | None, Any]] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._tracked_tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: list[
            tuple[Callable[[MassEvent], Any], tuple[EventType, ...] | None]
        ] = []
        self.timers: dict[str, FakeTimer] = {}
        self.load_provider_config_calls: list[ProviderConfig] = []

    def as_mass(self) -> MusicAssistant:
        """Return ``self`` typed as ``MusicAssistant`` for strict mypy checks."""
        return cast("MusicAssistant", self)

    def register_provider(self, provider: Provider | FakeUpstreamProvider) -> None:
        """Register ``provider`` by instance ID and record its config."""
        self._providers[provider.instance_id] = provider
        self.config.register_provider_config(provider.config)

    def unregister_provider(self, instance_id: str) -> None:
        """Drop a provider from the registry like ``unload_provider`` does at its end."""
        self._providers.pop(instance_id)

    def remove_provider(self, instance_id: str) -> None:
        """Delete a provider like ``ConfigController.remove_provider_config``: config, then load."""
        self.config.remove(f"{CONF_PROVIDERS}/{instance_id}")
        self.unregister_provider(instance_id)

    def get_provider(
        self,
        provider_instance_or_domain: str,
        return_unavailable: bool = False,  # noqa: FBT001, FBT002
        provider_type: type[Any] | None = None,
    ) -> Provider | FakeUpstreamProvider | None:
        """Mirror ``MusicAssistant.get_provider`` including streaming sibling fallback."""
        _ = provider_type
        if prov := self._providers.get(provider_instance_or_domain):
            if return_unavailable or prov.available:
                return prov
            if not getattr(prov, "is_streaming_provider", None):
                return None
            provider_instance_or_domain = prov.domain
        for prov in list(self._providers.values()):
            if prov.domain != provider_instance_or_domain:
                continue
            if return_unavailable or prov.available:
                return prov
        return None

    def get_providers(self) -> list[Provider | FakeUpstreamProvider]:
        """Return the providers, hiding music providers outside a non-admin user's filter."""
        user = get_current_user()
        user_filter = user.provider_filter if user and not has_scope(user, Scope.ALL) else None
        return [
            prov
            for prov in self._providers.values()
            if not user_filter or prov.instance_id in user_filter or prov.type != ProviderType.MUSIC
        ]

    @property
    def providers(self) -> list[Provider | FakeUpstreamProvider]:
        """Return all registered provider instances without any user filter."""
        return list(self._providers.values())

    def subscribe(
        self,
        cb_func: Callable[[MassEvent], Any],
        event_filter: EventType | tuple[EventType, ...] | None = None,
        id_filter: str | tuple[str, ...] | None = None,
    ) -> Callable[[], None]:
        """Add an event listener and return its remover like ``MusicAssistant.subscribe``."""
        assert id_filter is None
        if isinstance(event_filter, EventType):
            event_filter = (event_filter,)
        listener = (cb_func, event_filter)
        self._subscribers.append(listener)

        def remove_listener() -> None:
            self._subscribers.remove(listener)

        return remove_listener

    @property
    def subscriber_count(self) -> int:
        """Return the number of registered event listeners."""
        return len(self._subscribers)

    def signal_event(
        self,
        event: EventType,
        object_id: str | None = None,
        data: Any = None,
    ) -> None:
        """Record an event and dispatch it like ``MusicAssistant.signal_event``."""
        self.events.append((event, object_id, data))
        event_obj = MassEvent(event=event, object_id=object_id, data=data)
        for cb_func, event_filter in list(self._subscribers):
            if event_filter is not None and event not in event_filter:
                continue
            if inspect.iscoroutinefunction(cb_func):
                self.create_task(cb_func, event_obj)
            else:
                asyncio.get_running_loop().call_soon(cb_func, event_obj)

    def create_task(
        self,
        target: Callable[..., Coroutine[Any, Any, Any]] | Coroutine[Any, Any, Any],
        *args: Any,
        task_id: str | None = None,
        abort_existing: bool = False,
        eager_start: bool = True,
        log_exceptions: bool = True,
        **kwargs: Any,
    ) -> asyncio.Task[Any]:
        """Schedule an asyncio task like ``MusicAssistant.create_task`` including task_id dedupe."""
        _ = (eager_start, log_exceptions)
        if task_id and (existing := self._tracked_tasks.get(task_id)) and not existing.done():
            if abort_existing:
                existing.cancel()
            else:
                if inspect.iscoroutine(target):
                    target.close()
                return existing
        if inspect.iscoroutinefunction(target):
            coro = target(*args, **kwargs)
        elif inspect.iscoroutine(target):
            coro = target
        else:
            raise RuntimeError("Function is not a coroutine or coroutine function")
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if task_id:
            self._tracked_tasks[task_id] = task
        return task

    def call_later(
        self,
        delay: float,
        target: Callable[..., Any],
        *args: Any,
        task_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a debounced timer; a timer with the same ``task_id`` replaces the old one."""
        assert task_id, "every call_later in the provider must be debounced by task_id"
        self.timers[task_id] = FakeTimer(delay=delay, target=target, args=args, kwargs=kwargs)

    async def fire_timer(self, task_id: str) -> None:
        """Run a pending timer now, the way the event loop would once its delay expired."""
        timer = self.timers.pop(task_id)
        if inspect.iscoroutinefunction(timer.target):
            await self.create_task(
                timer.target, *timer.args, task_id=task_id, abort_existing=True, **timer.kwargs
            )
            return
        timer.target(*timer.args, **timer.kwargs)

    def cancel_timer(self, task_id: str) -> None:
        """Cancel a pending timer like ``MusicAssistant.cancel_timer``."""
        self.timers.pop(task_id, None)

    def cancel_task(self, task_id: str) -> None:
        """Cancel a tracked task like ``MusicAssistant.cancel_task``."""
        if existing := self._tracked_tasks.pop(task_id, None):
            existing.cancel()

    async def load_provider_config(self, prov_conf: ProviderConfig) -> None:
        """Record a provider (re)load requested by ``Provider.update_config``."""
        self.load_provider_config_calls.append(prov_conf)

    async def settle(self) -> None:
        """Let scheduled callbacks and tasks run until nothing is left to do."""
        for _ in range(20):
            await asyncio.sleep(0)
            if pending := [task for task in self._tasks if not task.done()]:
                await asyncio.gather(*pending)


@asynccontextmanager
async def api_serialization(locale: str) -> AsyncGenerator[None]:
    """
    Serialize like an API message to a client with ``locale`` (webserver/websocket_client.py).

    Binds the real ``TranslationController`` of the installed server, which loads only the
    server's compiled ``translations/*.json``, as the resolver the models localize with.
    """
    translations = TranslationController(FakeMass().as_mass())
    # setup() only stores the config before it loads the translation files.
    await translations.setup(cast("CoreConfig", None))
    await translations.ensure_locale_loaded(locale)
    token = TRANSLATION_RESOLVER.set(partial(translations.get_translation, locale=locale))
    try:
        yield
    finally:
        TRANSLATION_RESOLVER.reset(token)
