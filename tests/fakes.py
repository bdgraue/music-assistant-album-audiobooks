"""Faithful Music Assistant 2.10.14 test fakes shared across provider unit tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

from music_assistant_models.config_entries import ConfigValueType, ProviderConfig
from music_assistant_models.enums import (
    ContentType,
    EventType,
    MediaType,
    ProviderFeature,
    ProviderType,
    StreamType,
)
from music_assistant_models.errors import MediaNotFoundError, ProviderUnavailableError
from music_assistant_models.media_items import (
    Album,
    AudioFormat,
    Playlist,
    ProviderMapping,
    Track,
)
from music_assistant_models.provider import ProviderManifest
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.constants import CONF_PROVIDERS, PlaylistPlayableItem

if TYPE_CHECKING:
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
        """Set raw config entry value for ``provider_instance``."""
        stored = self.encrypt_string(value) if encrypted and isinstance(value, str) else value
        self.set(f"{CONF_PROVIDERS}/{provider_instance}/values/{key}", stored, immediate=immediate)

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
        if prov_album_id not in self.album_tracks:
            raise MediaNotFoundError(
                f"Album tracks for {prov_album_id} not found on {self.instance_id}"
            )
        return list(self.album_tracks[prov_album_id])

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
        track = self.tracks.get(item_id)
        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=AudioFormat(content_type=ContentType.FLAC),
            media_type=media_type,
            stream_type=StreamType.CUSTOM,
            duration=track.duration if track is not None else None,
        )


def _select_mapping_id(playlist: Playlist) -> tuple[str, str]:
    """Mirror ``MediaControllerBase._select_provider_id`` deterministic ranking."""
    if not playlist.provider_mappings:
        raise MediaNotFoundError(f"Playlist {playlist.item_id} has no provider mappings")
    ordered = sorted(
        playlist.provider_mappings,
        key=lambda m: (not m.available, -m.priority, m.provider_instance, m.item_id),
    )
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
        self.get_calls: list[tuple[str, str, bool]] = []
        self.on_yield_track: Callable[[int, PlaylistPlayableItem], None] | None = None

    async def library_items(
        self,
        limit: int = 500,
        offset: int = 0,
        **kwargs: Any,
    ) -> list[Playlist]:
        """Return a paginated slice of library playlists."""
        _ = kwargs
        self.library_items_calls.append((limit, offset))
        return list(self.library_playlists[offset : offset + limit])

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
        _ = force_refresh
        prov_id = provider_instance_id_or_domain
        prov_item_id = item_id
        if prov_id == "library":
            playlist = await self.get(item_id, "library", allow_update_metadata=False)
            prov_id, prov_item_id = _select_mapping_id(playlist)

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


class FakeMusicController:
    """Container for playlist, album, and track fake controllers."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize child media controllers."""
        self.playlists: _FakePlaylistsBase = FakePlaylistsController(mass)
        self.albums = FakeAlbumsController(mass)
        self.tracks = FakeTracksController(mass)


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
        source_wait_timeout: float | None = 60.0,
    ) -> AsyncGenerator[bytes]:
        """Yield raw PCM bytes for ``streamdetails`` matching MA 2.10.14 signature."""
        _ = (filter_params, chunk_seconds, source_wait_timeout)
        self.get_media_stream_calls.append((streamdetails, pcm_format, seek_position))
        if self.custom_handler is not None:
            async for chunk in self.custom_handler(streamdetails, pcm_format, seek_position):
                yield chunk
            return

        provider = self.mass.get_provider(streamdetails.provider, return_unavailable=True)
        if isinstance(provider, FakeUpstreamProvider):
            for chunk in provider.pcm_streams.get(streamdetails.item_id, []):
                yield chunk


class FakeStreamsController:
    """Fake ``StreamsController`` exposing ``audio``."""

    def __init__(self, mass: FakeMass) -> None:
        """Initialize child stream audio helper."""
        self.audio = FakeStreamsAudio(mass)


class FakeMass:
    """Faithful in-memory ``MusicAssistant`` test double."""

    def __init__(self, storage_path: str = "") -> None:
        """Initialize fake controllers, provider registry, and event log."""
        self.storage_path = storage_path
        self.cache = FakeCache()
        self.config = FakeConfigController()
        self.music = FakeMusicController(self)
        self.streams = FakeStreamsController(self)
        self._providers: dict[str, Provider | FakeUpstreamProvider] = {}
        self.events: list[tuple[EventType, str | None, Any]] = []
        self._tasks: set[asyncio.Task[Any]] = set()

    def as_mass(self) -> MusicAssistant:
        """Return ``self`` typed as ``MusicAssistant`` for strict mypy checks."""
        return cast("MusicAssistant", self)

    def register_provider(self, provider: Provider | FakeUpstreamProvider) -> None:
        """Register ``provider`` by instance ID and record its config."""
        self._providers[provider.instance_id] = provider
        self.config.register_provider_config(provider.config)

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
        """Return all registered provider instances."""
        return list(self._providers.values())

    def signal_event(
        self,
        event: EventType,
        object_id: str | None = None,
        data: Any = None,
    ) -> None:
        """Record an emitted Music Assistant event."""
        self.events.append((event, object_id, data))

    def create_task(
        self,
        target: Any,
        *args: Any,
        task_id: str | None = None,
        **kwargs: Any,
    ) -> asyncio.Task[Any]:
        """Schedule an asyncio task like ``MusicAssistant.create_task``."""
        _ = task_id
        coro = target(*args, **kwargs) if callable(target) else target
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task
