"""Album discovery, recursion guard, canonical identity, and timeline building."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeVar, cast

from music_assistant_models.enums import MediaType, ProviderType
from music_assistant_models.errors import (
    InvalidDataError,
    MediaNotFoundError,
    MusicAssistantError,
    ProviderUnavailableError,
)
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

from music_assistant.constants import CONF_PROVIDERS, PlaylistPlayableItem
from music_assistant.helpers.uri import create_uri, parse_uri

from .constants import BOOK_ID_SEPARATOR, DOMAIN
from .state import StateStore

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant
    from music_assistant.models.music_provider import MusicProvider

LOGGER: Final = logging.getLogger(__name__)
_ItemT_co = TypeVar("_ItemT_co", covariant=True)


class _MediaItemGetter(Protocol[_ItemT_co]):
    """Protocol for MA controller ``get(..., allow_update_metadata=...)`` methods."""

    def __call__(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        *,
        allow_update_metadata: bool = ...,
    ) -> Awaitable[_ItemT_co]:
        """Fetch an item by provider/library ID."""


@dataclass(slots=True)
class _DiscoveryContext:
    """Mutable accumulator shared across playlist and URI discovery helpers."""

    mass: MusicAssistant
    deferred_reasons: list[str]
    skipped_items: list[tuple[str | None, Exception]]


class SourceUnavailableError(Exception):
    """Raised when an exact upstream source provider instance is unavailable."""


@dataclass(frozen=True, slots=True)
class TrackPlaybackSpec:
    """Playback specification for a single track on a book's unified timeline."""

    track_id: str
    duration_ms: int
    start_s: int


@dataclass(frozen=True, slots=True)
class BookTimeline:
    """Resolved tracklist, chapter offsets, durations, and seekability for an audiobook."""

    source_instance: str
    source_album_id: str
    album: Album
    tracks: list[Track]
    specs: list[TrackPlaybackSpec]
    chapters: list[MediaItemChapter]
    chapter_starts_s: list[int]
    total_duration_s: int
    can_seek: bool
    library_signature: str


@dataclass(frozen=True, slots=True)
class ResolvedSourceAlbum:
    """Canonical identity of a discovered source album mapped to an audiobook item ID."""

    book_id: str
    source_instance: str
    source_album_id: str


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Outcome of discovering configured playlist and explicit album URI sources."""

    albums: list[ResolvedSourceAlbum]
    playlist_library_uri: str | None
    playlist_provider_mappings: tuple[tuple[str, str], ...]
    deferred_reason: str | None
    skipped_items: list[tuple[str | None, Exception]]


def build_book_id(source_instance: str, source_album_id: str) -> str:
    """
    Build the canonical audiobook ``item_id`` from upstream source instance and album IDs.

    :param source_instance: Exact upstream music provider instance ID.
    :param source_album_id: Provider-native album ID on ``source_instance``.
    :raises ValueError: If either identifier is empty or ``source_instance`` contains ``~``.
    """
    if not source_instance or not source_instance.strip():
        raise ValueError("source_instance must not be empty")
    if BOOK_ID_SEPARATOR in source_instance:
        raise ValueError(f"source_instance must not contain {BOOK_ID_SEPARATOR!r}")
    if not source_album_id or not source_album_id.strip():
        raise ValueError("source_album_id must not be empty")
    return f"{source_instance}{BOOK_ID_SEPARATOR}{source_album_id}"


def parse_book_id(book_id: str) -> tuple[str, str]:
    """
    Parse a canonical audiobook ID into ``(source_instance, source_album_id)``.

    :param book_id: Audiobook ``item_id`` formatted as ``<source_instance>~<source_album_id>``.
    :raises MediaNotFoundError: If ``book_id`` is missing or malformed.
    """
    if not isinstance(book_id, str) or BOOK_ID_SEPARATOR not in book_id:
        raise MediaNotFoundError(f"Invalid audiobook identifier: {book_id!r}")
    source_instance, source_album_id = book_id.split(BOOK_ID_SEPARATOR, 1)
    if not source_instance or not source_album_id:
        raise MediaNotFoundError(f"Invalid audiobook identifier: {book_id!r}")
    return (source_instance, source_album_id)


def _is_self_provider(mass: MusicAssistant, instance_or_domain: str) -> bool:
    """Return whether ``instance_or_domain`` refers to this provider domain."""
    if instance_or_domain == DOMAIN or instance_or_domain.startswith(f"{DOMAIN}--"):
        return True
    provider = mass.get_provider(instance_or_domain, return_unavailable=True)
    return (
        provider is not None
        and provider.instance_id == instance_or_domain
        and provider.domain == DOMAIN
    )


def _split_uri_tokens(raw: str) -> list[str]:
    """Split comma- and newline-separated URI configuration strings into trimmed entries."""
    return [
        part.strip()
        for line in str(raw or "").splitlines()
        for part in line.split(",")
        if part.strip()
    ]


async def parse_album_uri_list(mass: MusicAssistant, raw: str) -> list[tuple[str, str]]:
    """
    Parse comma- and newline-separated album URIs into ``(provider_or_domain, item_id)`` tuples.

    Requires an explicit non-empty ``://`` scheme on every entry so bare local filesystem paths
    are rejected before Music Assistant's builtin file-URI heuristic can run.

    :param mass: Music Assistant core instance used to check provider recursion guards.
    :param raw: Raw configuration string containing zero or more album URIs.
    :raises ValueError: If any non-empty entry lacks a scheme, is invalid, or is not an album URI.
    """
    parsed: list[tuple[str, str]] = []
    for entry in _split_uri_tokens(raw):
        scheme, sep, rest = entry.partition("://")
        if not sep or not scheme.strip() or not rest.strip():
            raise ValueError(f"Album URI must include a non-empty '://' scheme: {entry!r}")
        try:
            media_type, provider_id, item_id = await parse_uri(entry)
        except MusicAssistantError as err:
            raise ValueError(f"Invalid album URI {entry!r}: {err}") from err
        if media_type != MediaType.ALBUM:
            raise ValueError(
                f"Album URI must refer to an album (got {media_type.value}): {entry!r}"
            )
        if not provider_id or not item_id:
            raise ValueError(f"Album URI missing provider or item ID: {entry!r}")
        if _is_self_provider(mass, provider_id):
            raise ValueError(f"Album URI cannot reference {DOMAIN}: {entry!r}")
        parsed.append((provider_id, item_id))
    return parsed


def is_removed_provider(mass: MusicAssistant, instance_or_domain: str) -> bool:
    """
    Return whether no provider configuration exists for an instance ID or domain any more.

    ``ConfigController.remove_provider_config`` deletes ``providers/<instance_id>`` before it
    unloads the provider, so a deleted source never comes back. A disabled, failed or still
    loading provider keeps its configuration and only counts as offline.

    :param mass: Music Assistant core instance.
    :param instance_or_domain: Exact provider instance ID, or a domain from a share URI.
    """
    configs = mass.config.get(CONF_PROVIDERS, {})
    return instance_or_domain not in configs and not any(
        config["domain"] == instance_or_domain for config in configs.values()
    )


def get_exact_music_provider(mass: MusicAssistant, instance_id: str) -> MusicProvider | None:
    """
    Return the exact available ``MusicProvider`` for ``instance_id`` without sibling fallback.

    :param mass: Music Assistant core instance.
    :param instance_id: Exact provider instance identifier.
    """
    if not instance_id or _is_self_provider(mass, instance_id):
        return None
    # return_unavailable=True prevents MusicAssistant.get_provider() from silently falling back
    # to another streaming account when the requested instance is offline.
    provider = mass.get_provider(instance_id, return_unavailable=True)
    if (
        provider is None
        or provider.type != ProviderType.MUSIC
        or provider.domain == DOMAIN
        or provider.instance_id != instance_id
        or not provider.available
        or provider.unloading
    ):
        return None
    return cast("MusicProvider", provider)


async def _yield_playlist_stream(
    stream: object,
) -> AsyncGenerator[PlaylistPlayableItem]:
    """Yield items from either an awaitable, async iterable/generator, or sync sequence."""
    resolved = await stream if inspect.isawaitable(stream) else stream
    if isinstance(resolved, AsyncIterable):
        if hasattr(resolved, "aclose"):
            async with aclosing(cast("AsyncGenerator[PlaylistPlayableItem]", resolved)):
                async for item in resolved:
                    yield item
        else:
            async for item in resolved:
                yield item
        return
    for item in cast("Sequence[PlaylistPlayableItem]", resolved):
        yield item


async def iter_playlist_tracks(
    mass: MusicAssistant,
    item_id: str,
    provider_instance_or_domain: str,
    *,
    force_refresh: bool = False,
) -> AsyncGenerator[PlaylistPlayableItem]:
    """
    Iterate playlist items across MA 2.10.14 ``tracks()`` and dev ``iter_tracks()`` contracts.

    :param mass: Music Assistant core instance.
    :param item_id: Playlist item ID (library or provider).
    :param provider_instance_or_domain: Owning playlist provider or ``"library"``.
    :param force_refresh: Whether to bypass cached playlist listings.
    """
    playlists = mass.music.playlists
    iter_tracks = getattr(playlists, "iter_tracks", None)
    if callable(iter_tracks):
        kwargs: dict[str, object] = {"force_refresh": force_refresh}
        if (
            provider_instance_or_domain != "library"
            and "strict_provider_instance" in inspect.signature(iter_tracks).parameters
        ):
            kwargs["strict_provider_instance"] = True
        raw_stream = iter_tracks(item_id, provider_instance_or_domain, **kwargs)
    else:
        raw_stream = playlists.tracks(
            item_id,
            provider_instance_or_domain,
            force_refresh=force_refresh,
        )
    async for item in _yield_playlist_stream(raw_stream):
        yield item


def sort_album_tracks(tracks: Sequence[Track]) -> list[Track]:
    """
    Return ``tracks`` sorted stably by ``(disc_number, track_number)``.

    A track without disc number belongs to disc 1.

    :param tracks: Album track sequence returned by an upstream music provider.
    """
    return sorted(tracks, key=lambda track: (track.disc_number or 1, track.track_number or 0))


def source_track_id(track: Track, source_instance: str) -> str:
    """
    Return the id of ``track`` on the exact ``source_instance``.

    :param track: Album track as returned by the source's ``get_album_tracks``.
    :param source_instance: Exact upstream music provider instance ID.
    :raises MediaNotFoundError: If ``track`` has no single id on ``source_instance``.
    """
    if track.provider == source_instance:
        return track.item_id
    # filesystem_local serves an album that is in the library as library rows: provider
    # "library" and the library database id, which the source itself cannot stream.
    item_ids = {
        mapping.item_id
        for mapping in track.provider_mappings
        if mapping.provider_instance == source_instance
    }
    if len(item_ids) != 1:
        raise MediaNotFoundError(
            f"Track {track.uri!r} has {len(item_ids)} ids on source provider "
            f"{source_instance!r}, expected exactly one"
        )
    return item_ids.pop()


def compute_track_durations_ms(
    tracks: Sequence[Track],
    measured_durations_ms: Mapping[str, int],
    source_instance: str,
) -> list[int]:
    """
    Compute per-track durations in milliseconds, preferring measured PCM durations.

    :param tracks: Ordered sequence of album tracks.
    :param measured_durations_ms: Previously measured track durations keyed by the track id
        on ``source_instance``.
    :param source_instance: Exact upstream music provider instance ID.
    """
    durations: list[int] = []
    for track in tracks:
        measured = measured_durations_ms.get(source_track_id(track, source_instance))
        if measured is not None and measured > 0:
            durations.append(measured)
        else:
            durations.append(max(0, int(track.duration or 0)) * 1000)
    return durations


def _compute_library_signature(
    total_duration_s: int,
    chapters: Sequence[MediaItemChapter],
) -> str:
    """Build a deterministic SHA-256 hex digest of timeline duration and chapter boundaries."""
    payload = json.dumps(
        {
            "total_duration_s": total_duration_s,
            "chapters": [[chapter.position, chapter.start, chapter.end] for chapter in chapters],
        },
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_timeline_from_tracks(
    source_instance: str,
    source_album_id: str,
    album: Album,
    tracks: Sequence[Track],
    measured_durations_ms: Mapping[str, int],
) -> BookTimeline:
    """
    Build a unified integer-second ``BookTimeline`` from album tracks and measured durations.

    Uses a single cumulative millisecond sum rounded via ``round(cumulative_ms / 1000)`` so
    chapter starts, chapter ends, track playback offsets, and ``total_duration_s`` never drift.

    :param source_instance: Exact upstream music provider instance ID.
    :param source_album_id: Provider-native album ID on ``source_instance``.
    :param album: Resolved source album metadata.
    :param tracks: Raw tracks belonging to the album.
    :param measured_durations_ms: Measured track durations in milliseconds keyed by the track
        id on ``source_instance``.
    :raises MediaNotFoundError: If a track has no single id on ``source_instance``.
    """
    sorted_tracks = sort_album_tracks(tracks)
    durations_ms = compute_track_durations_ms(sorted_tracks, measured_durations_ms, source_instance)

    cumulative_ms = 0
    specs: list[TrackPlaybackSpec] = []
    chapters: list[MediaItemChapter] = []
    chapter_starts_s: list[int] = []
    for position, (track, duration_ms) in enumerate(
        zip(sorted_tracks, durations_ms, strict=True), start=1
    ):
        start_s = round(cumulative_ms / 1000)
        cumulative_ms += duration_ms
        end_s = round(cumulative_ms / 1000)
        specs.append(
            TrackPlaybackSpec(
                track_id=source_track_id(track, source_instance),
                duration_ms=duration_ms,
                start_s=start_s,
            )
        )
        chapter_name = (
            track.name.strip() if track.name and track.name.strip() else f"Chapter {position}"
        )
        chapters.append(
            MediaItemChapter(
                position=position,
                name=chapter_name,
                start=float(start_s),
                end=float(end_s) if duration_ms > 0 else None,
            )
        )
        chapter_starts_s.append(start_s)

    total_duration_s = round(cumulative_ms / 1000)
    # Only preceding tracks need known durations for all chapter start offsets to be valid;
    # the final track's end falls at total_duration_s even when its catalog duration is 0.
    can_seek = (
        len(sorted_tracks) > 0
        and all(duration_ms > 0 for duration_ms in durations_ms[:-1])
        and total_duration_s > 0
    )
    library_signature = _compute_library_signature(total_duration_s, chapters)
    return BookTimeline(
        source_instance=source_instance,
        source_album_id=source_album_id,
        album=album,
        tracks=sorted_tracks,
        specs=specs,
        chapters=chapters,
        chapter_starts_s=chapter_starts_s,
        total_duration_s=total_duration_s,
        can_seek=can_seek,
        library_signature=library_signature,
    )


async def load_book_timeline(
    mass: MusicAssistant,
    book_id: str,
    state: StateStore,
) -> BookTimeline:
    """
    Load an audiobook timeline strictly from its exact upstream ``MusicProvider``.

    :param mass: Music Assistant core instance.
    :param book_id: Canonical audiobook identifier ``<source_instance>~<source_album_id>``.
    :param state: Persisted provider state store supplying measured PCM durations.
    :raises MediaNotFoundError: If ``book_id`` is invalid, self-referential, or has no tracks.
    :raises SourceUnavailableError: If the exact upstream source provider is unavailable.
    """
    source_instance, source_album_id = parse_book_id(book_id)
    if _is_self_provider(mass, source_instance):
        raise MediaNotFoundError(f"Cannot resolve recursive audiobook {book_id!r}")

    source_provider = get_exact_music_provider(mass, source_instance)
    if source_provider is None:
        raise SourceUnavailableError(f"Source provider instance {source_instance!r} is unavailable")

    try:
        album = await mass.music.albums.get(
            source_album_id,
            source_instance,
            allow_update_metadata=False,
        )
        # Fetch tracks straight from the exact owning provider instance because
        # mass.music.albums.tracks() merges tracks across sibling accounts.
        raw_tracks = await source_provider.get_album_tracks(source_album_id)
    except ProviderUnavailableError as err:
        raise SourceUnavailableError(str(err)) from err

    if not raw_tracks:
        raise MediaNotFoundError(
            f"Album {source_album_id!r} on provider {source_instance!r} has no tracks"
        )

    measured_durations_ms = state.get_measured_durations(book_id)
    return build_timeline_from_tracks(
        source_instance=source_instance,
        source_album_id=source_album_id,
        album=album,
        tracks=raw_tracks,
        measured_durations_ms=measured_durations_ms,
    )


def timeline_to_audiobook(
    instance_id: str,
    book_id: str,
    timeline: BookTimeline,
) -> Audiobook:
    """
    Map a ``BookTimeline`` to a Music Assistant ``Audiobook`` item.

    Leaves ``fully_played`` and ``resume_position_ms`` as ``None`` so MA fetches live
    resume overlap state via ``get_resume_position()`` without overwriting library playlogs.

    :param instance_id: Instance ID of this ``album_audiobooks`` provider.
    :param book_id: Canonical audiobook identifier.
    :param timeline: Built timeline for the source album.
    """
    album = timeline.album
    src_meta = album.metadata
    images: UniqueList[MediaItemImage] | None = None
    if src_meta is not None and src_meta.images:
        images = UniqueList(src_meta.images)
    elif track_image := next(
        (track.image for track in timeline.tracks if track.image is not None), None
    ):
        images = UniqueList([track_image])

    # MusicProvider.supported_artist_types defaults to {ArtistType.SINGER}, so MA sync
    # requires Audiobook.authors to contain plain strings rather than Artist objects.
    authors: UniqueList[Artist | ItemMapping | str] = UniqueList(
        artist.name for artist in album.artists if artist.name
    )
    metadata = MediaItemMetadata(
        description=src_meta.description if src_meta is not None else None,
        description_language=src_meta.description_language if src_meta is not None else None,
        images=images,
        genres=set(src_meta.genres) if src_meta is not None and src_meta.genres else None,
        languages=(
            UniqueList(src_meta.languages) if src_meta is not None and src_meta.languages else None
        ),
        release_date=src_meta.release_date if src_meta is not None else None,
        explicit=src_meta.explicit if src_meta is not None else None,
        label=src_meta.label if src_meta is not None else None,
        copyright=src_meta.copyright if src_meta is not None else None,
        chapters=list(timeline.chapters),
    )

    return Audiobook(
        item_id=book_id,
        provider=instance_id,
        name=album.name,
        sort_name=album.sort_name,
        version=album.version,
        publisher=src_meta.label if src_meta is not None else None,
        authors=authors,
        duration=timeline.total_duration_s,
        fully_played=None,
        resume_position_ms=None,
        metadata=metadata,
        provider_mappings={
            ProviderMapping(
                item_id=book_id,
                provider_domain=DOMAIN,
                provider_instance=instance_id,
                available=True,
                is_unique=True,
            )
        },
    )


async def build_audiobook(
    mass: MusicAssistant,
    instance_id: str,
    book_id: str,
    state: StateStore,
) -> Audiobook:
    """
    Load an album timeline and map it to an ``Audiobook`` model.

    :param mass: Music Assistant core instance.
    :param instance_id: Instance ID of this ``album_audiobooks`` provider.
    :param book_id: Canonical audiobook identifier.
    :param state: Persisted provider state store.
    """
    timeline = await load_book_timeline(mass, book_id, state)
    return timeline_to_audiobook(instance_id, book_id, timeline)


def _is_provider_available(mass: MusicAssistant, instance_or_domain: str) -> bool:
    """Check whether an exact instance ID (or MusicProvider domain for share URIs) is available."""
    if not instance_or_domain or _is_self_provider(mass, instance_or_domain):
        return False
    provider = mass.get_provider(instance_or_domain, return_unavailable=True)
    if provider is None:
        return False
    if provider.instance_id == instance_or_domain:
        return get_exact_music_provider(mass, instance_or_domain) is not None
    # mass.providers, not get_providers(): that hides the music providers outside the
    # provider filter of the session user (mass.py), which a sync started by that user inherits.
    return any(
        prov.type == ProviderType.MUSIC
        and prov.domain == instance_or_domain
        and prov.domain != DOMAIN
        and prov.available
        and not prov.unloading
        for prov in mass.providers
    )


def _is_self_only_playlist(mass: MusicAssistant, playlist: Playlist) -> bool:
    """Return whether all provider mappings on ``playlist`` belong to ``album_audiobooks``."""
    return bool(playlist.provider_mappings) and all(
        m.provider_domain == DOMAIN or _is_self_provider(mass, m.provider_instance)
        for m in playlist.provider_mappings
    )


async def _get_item_guarded[ItemT](
    ctx: _DiscoveryContext,
    getter: _MediaItemGetter[ItemT],
    item_id: str,
    provider_id: str,
    *,
    error_uri: str | None,
) -> ItemT | None:
    """Fetch a media item with ``allow_update_metadata=False`` and exact provider checks."""
    if _is_self_provider(ctx.mass, provider_id):
        return None
    if provider_id != "library" and not _is_provider_available(ctx.mass, provider_id):
        if is_removed_provider(ctx.mass, provider_id):
            ctx.skipped_items.append(
                (error_uri, MediaNotFoundError(f"source provider {provider_id!r} was removed"))
            )
        else:
            ctx.deferred_reasons.append(f"source provider {provider_id!r} is unavailable")
        return None
    try:
        return await getter(item_id, provider_id, allow_update_metadata=False)
    except ProviderUnavailableError as err:
        ctx.deferred_reasons.append(str(err))
    except MusicAssistantError as err:
        ctx.skipped_items.append((error_uri, err))
    return None


def _select_playlist_source(playlist: Playlist) -> tuple[str, str] | None:
    """Select the ``(provider_instance, item_id)`` to read ``playlist`` from by MA ranking."""
    if playlist.provider != "library":
        return (playlist.provider, playlist.item_id)
    if not playlist.provider_mappings:
        return None
    # The ranking of _select_provider_id without its preference for the session user's
    # provider filter, which playlists.tracks(..., "library") would apply.
    ordered = sorted(
        playlist.provider_mappings,
        key=lambda m: (not m.available, -m.priority, m.provider_instance, m.item_id),
    )
    return (ordered[0].provider_instance, ordered[0].item_id)


def _playlist_rank(
    playlist: Playlist,
) -> tuple[bool, bool, bool, tuple[tuple[str, str], ...], str]:
    """Rank name-matched playlists preferring available builtin library playlists."""
    has_available_builtin = any(
        m.provider_domain == "builtin" and m.available for m in playlist.provider_mappings
    )
    has_builtin = any(m.provider_domain == "builtin" for m in playlist.provider_mappings)
    mappings_key = tuple(
        sorted((m.provider_instance, m.item_id) for m in playlist.provider_mappings)
    )
    return (
        not has_available_builtin,
        not has_builtin,
        playlist.provider != "library",
        mappings_key,
        playlist.item_id,
    )


async def _find_playlist_by_uri(ctx: _DiscoveryContext, playlist_uri: str) -> Playlist | None:
    """Resolve an explicit playlist URI without refreshing metadata."""
    try:
        media_type, provider_id, item_id = await parse_uri(playlist_uri)
    except MusicAssistantError as err:
        ctx.skipped_items.append((playlist_uri, err))
        return None
    if media_type != MediaType.PLAYLIST:
        ctx.skipped_items.append(
            (
                playlist_uri,
                ValueError(f"Expected playlist URI, got {media_type.value}: {playlist_uri!r}"),
            )
        )
        return None
    if _is_self_provider(ctx.mass, provider_id):
        return None
    playlist = await _get_item_guarded(
        ctx,
        ctx.mass.music.playlists.get,
        item_id,
        provider_id,
        error_uri=playlist_uri,
    )
    if playlist is not None and _is_self_only_playlist(ctx.mass, playlist):
        return None
    return playlist


async def _find_playlist_by_name(mass: MusicAssistant, playlist_name: str) -> Playlist | None:
    """Search all library playlists and select the best case-insensitive match."""
    target_fold = playlist_name.casefold()
    matches: list[Playlist] = []
    # library_items applies the provider filter of the session user, which MA hands on to a
    # sync started by that user; iter_library_items reads every library playlist, unfiltered
    # and as full Playlist objects (2.10.14 controllers/music/media/base.py).
    async for playlist in mass.music.playlists.iter_library_items():
        if playlist.name.strip().casefold() != target_fold:
            continue
        if _is_self_only_playlist(mass, playlist):
            continue
        matches.append(playlist)

    return min(matches, key=_playlist_rank) if matches else None


async def _find_target_playlist(ctx: _DiscoveryContext, playlist_name: str) -> Playlist | None:
    """Resolve the configured audiobook playlist by URI or case-insensitive library name."""
    if not playlist_name:
        return None
    if "://" in playlist_name:
        return await _find_playlist_by_uri(ctx, playlist_name)
    return await _find_playlist_by_name(ctx.mass, playlist_name)


async def _editable_target_playlist(ctx: _DiscoveryContext, playlist_name: str) -> Playlist:
    """Resolve the target and check that the caller can see the editable library playlist."""
    playlist = await _find_target_playlist(ctx, playlist_name)
    if ctx.deferred_reasons:
        raise ProviderUnavailableError(ctx.deferred_reasons[0])
    if playlist is None or playlist.provider != "library":
        raise MediaNotFoundError(
            "Set an existing Music Assistant library playlist under Audiobook playlist."
        )
    playlist = await ctx.mass.music.playlists.get(
        playlist.item_id, "library", allow_update_metadata=False
    )
    if not playlist.is_editable or playlist.is_dynamic:
        raise InvalidDataError(f"Playlist {playlist.name!r} is not editable.")
    return playlist


async def add_album_to_playlist(
    mass: MusicAssistant, playlist_name: str, album_uri: str, source_filter: str
) -> tuple[str, str, bool]:
    """Mark one album on the configured playlist and return its name, playlist and add status."""
    ctx = _DiscoveryContext(mass=mass, deferred_reasons=[], skipped_items=[])
    playlist = await _editable_target_playlist(ctx, playlist_name)
    media_type, provider_id, item_id = await parse_uri(album_uri)
    if media_type != MediaType.ALBUM:
        raise InvalidDataError("Choose this action from the album menu.")
    album = await mass.music.albums.get(item_id, provider_id, allow_update_metadata=False)
    canonical = _resolve_album_canonical_source(mass, album, source_filter, ctx.deferred_reasons)
    if ctx.deferred_reasons:
        raise ProviderUnavailableError(ctx.deferred_reasons[0])
    if canonical is None:
        raise MediaNotFoundError(f"{album.name!r} is not available on the configured source.")
    source_instance, source_album_id = canonical
    if not any(provider.instance_id == source_instance for provider in mass.music.providers):
        raise ProviderUnavailableError("The album is not available on your music sources.")
    if await _playlist_has_album(ctx, playlist, canonical, source_filter):
        return album.name, playlist.name, False

    source = get_exact_music_provider(mass, source_instance)
    if source is None:
        raise ProviderUnavailableError(f"Source provider {source_instance!r} is unavailable.")
    tracks = await source.get_album_tracks(source_album_id)
    first = next((t for t in tracks if t.track_number == 1 and t.disc_number in (0, 1)), None)
    if first is None:
        raise MediaNotFoundError(f"Track 1 of {album.name!r} is unavailable.")
    track_uri = create_uri(
        MediaType.TRACK, source_instance, source_track_id(first, source_instance)
    )
    await mass.music.playlists.add_playlist_track(playlist.item_id, track_uri)
    if not await _playlist_has_album(ctx, playlist, canonical, source_filter):
        raise MediaNotFoundError(f"Track 1 of {album.name!r} was not saved to {playlist.name!r}.")
    return album.name, playlist.name, True


async def _playlist_has_album(
    ctx: _DiscoveryContext, playlist: Playlist, canonical: tuple[str, str], source_filter: str
) -> bool:
    """Check the current playlist with Music Assistant's caller access rules in force."""
    async with aclosing(
        iter_playlist_tracks(ctx.mass, playlist.item_id, "library", force_refresh=True)
    ) as tracks:
        async for track in tracks:
            if not isinstance(track, Track):
                continue
            album = await _resolve_playlist_track_album(ctx, track)
            if album is not None and canonical == _resolve_album_canonical_source(
                ctx.mass, album, source_filter, ctx.deferred_reasons
            ):
                return True
    if ctx.deferred_reasons:
        raise ProviderUnavailableError(ctx.deferred_reasons[0])
    return False


async def _hydrate_playlist_track(ctx: _DiscoveryContext, track: Track) -> Track | None:
    """Fetch full ``Track`` metadata when a playlist item omitted its ``album`` field."""
    if track.album is not None:
        return track
    return await _get_item_guarded(
        ctx,
        ctx.mass.music.tracks.get,
        track.item_id,
        track.provider,
        error_uri=track.uri,
    )


async def _resolve_playlist_track_album(ctx: _DiscoveryContext, track: Track) -> Album | None:
    """Resolve a playlist track to its full ``Album`` without refreshing metadata."""
    resolved_track = await _hydrate_playlist_track(ctx, track)
    if resolved_track is None:
        return None

    album_ref = resolved_track.album
    if album_ref is None:
        ctx.skipped_items.append(
            (track.uri, MediaNotFoundError(f"Track {track.uri!r} has no associated album"))
        )
        return None
    if _is_self_provider(ctx.mass, album_ref.provider):
        return None
    if isinstance(album_ref, Album) and album_ref.provider_mappings:
        return album_ref

    try:
        album_provider = _track_album_provider(
            ctx.mass, resolved_track, album_ref.provider, own_instance=track.provider
        )
    except MediaNotFoundError as err:
        ctx.skipped_items.append((track.uri, err))
        return None
    return await _get_item_guarded(
        ctx,
        ctx.mass.music.albums.get,
        album_ref.item_id,
        album_provider,
        error_uri=track.uri,
    )


def _track_album_provider(
    mass: MusicAssistant, track: Track, album_provider: str, *, own_instance: str
) -> str:
    """
    Return the exact instance to fetch the album of ``track`` from.

    A builtin playlist entry names its album by provider domain only (2.10.14
    ``helpers/playlists.py`` ``_construct_track``), which MA resolves to whichever instance of
    that domain maps the album in the library. The track's own instance is the one meant.

    :param mass: Music Assistant core instance.
    :param track: Playlist track whose album is referenced, possibly as hydrated by MA.
    :param album_provider: ``provider`` of the track's album reference.
    :param own_instance: ``provider`` of the playlist entry; hydration through
        ``tracks.get`` answers from the library first, with ``provider`` ``"library"``.
    :raises MediaNotFoundError: If the reference names a domain of loaded providers and the
        track has no instance of it, or several, none of them the track's own.
    """
    domain_instances = {
        mapping.provider_instance
        for mapping in track.provider_mappings
        if mapping.provider_domain == album_provider and mapping.provider_instance != album_provider
    }
    if not domain_instances:
        named = mass.get_provider(album_provider, return_unavailable=True)
        if named is not None and named.instance_id != album_provider:
            raise MediaNotFoundError(
                f"Track {track.uri!r} names album provider {album_provider!r} and has no "
                "instance of it"
            )
        return album_provider
    if own_instance in domain_instances:
        return own_instance
    if len(domain_instances) == 1:
        return domain_instances.pop()
    raise MediaNotFoundError(
        f"Track {track.uri!r} names album provider {album_provider!r} and has several "
        f"instances of it: {sorted(domain_instances)}"
    )


def _resolve_album_canonical_source(
    mass: MusicAssistant,
    album: Album,
    source_provider_filter: str,
    deferred_reasons: list[str],
) -> tuple[str, str] | None:
    """Select canonical ``(source_instance, source_album_id)`` deterministically for ``album``."""
    candidates = [
        mapping
        for mapping in album.provider_mappings
        if mapping.provider_domain != DOMAIN
        and not _is_self_provider(mass, mapping.provider_instance)
    ]
    if not candidates and album.provider not in ("library", DOMAIN):
        prov = mass.get_provider(album.provider, return_unavailable=True)
        if prov is not None and prov.domain != DOMAIN:
            candidates = [
                ProviderMapping(
                    item_id=album.item_id,
                    provider_domain=prov.domain,
                    provider_instance=prov.instance_id,
                    available=prov.available,
                )
            ]

    if not candidates:
        return None
    # A library album can still carry the mapping of a deleted account until MA's cleanup of
    # that provider has run.
    candidates = [m for m in candidates if not is_removed_provider(mass, m.provider_instance)]
    if not candidates:
        LOGGER.warning(
            "Omitting album %r (%s): its source provider was removed", album.name, album.uri
        )
        return None

    if source_provider_filter:
        filtered = [m for m in candidates if m.provider_instance == source_provider_filter]
        if not filtered:
            if get_exact_music_provider(
                mass, source_provider_filter
            ) is not None or is_removed_provider(mass, source_provider_filter):
                LOGGER.warning(
                    "Omitting album %r (%s): no provider mapping on configured source %s",
                    album.name,
                    album.uri,
                    source_provider_filter,
                )
            else:
                deferred_reasons.append(
                    f"source provider {source_provider_filter!r} is unavailable"
                )
            return None
        candidates = filtered

    # Rank by static mapping metadata before checking runtime provider availability so a
    # higher-priority source temporarily offline at startup cannot flip canonical book_id.
    ordered = sorted(
        candidates,
        key=lambda mapping: (
            0 if mapping.available else 1,
            -mapping.priority,
            mapping.provider_instance,
            mapping.item_id,
        ),
    )
    chosen = ordered[0]
    if get_exact_music_provider(mass, chosen.provider_instance) is None:
        deferred_reasons.append(f"source provider {chosen.provider_instance!r} is unavailable")
        return None
    return (chosen.provider_instance, chosen.item_id)


def _check_expected_providers(
    mass: MusicAssistant,
    known_source_instances: AbstractSet[str],
    source_filter: str,
    deferred_reasons: list[str],
) -> None:
    """Verify previously persisted and configured upstream provider instances are available."""
    # A removed source is not waited for: its books lapse through this sync like any book
    # that left the playlist.
    deferred_reasons.extend(
        f"known source provider {known_instance!r} is unavailable"
        for known_instance in sorted(known_source_instances)
        if known_instance
        and not _is_self_provider(mass, known_instance)
        and get_exact_music_provider(mass, known_instance) is None
        and not is_removed_provider(mass, known_instance)
    )

    if (
        source_filter
        and not _is_self_provider(mass, source_filter)
        and get_exact_music_provider(mass, source_filter) is None
        and not is_removed_provider(mass, source_filter)
    ):
        deferred_reasons.append(f"configured source provider {source_filter!r} is unavailable")


async def _collect_playlist_albums(
    ctx: _DiscoveryContext,
    playlist: Playlist,
    *,
    force_refresh: bool,
) -> list[Album]:
    """Iterate ``playlist`` tracks while verifying its owning provider before and after."""
    source = _select_playlist_source(playlist)
    if source is None or get_exact_music_provider(ctx.mass, source[0]) is None:
        ctx.deferred_reasons.append(
            f"playlist provider {source[0] if source else playlist.provider!r} is unavailable"
        )
        return []
    playlist_provider_id, playlist_item_id = source

    albums: list[Album] = []
    try:
        async for item in iter_playlist_tracks(
            ctx.mass,
            playlist_item_id,
            playlist_provider_id,
            force_refresh=force_refresh,
        ):
            if not isinstance(item, Track) or item.media_type != MediaType.TRACK:
                continue
            album = await _resolve_playlist_track_album(ctx, item)
            if album is not None:
                albums.append(album)
    except ProviderUnavailableError as err:
        ctx.deferred_reasons.append(str(err))
    finally:
        # Re-check after iteration because MA silently stops yielding on mid-stream outages.
        if get_exact_music_provider(ctx.mass, playlist_provider_id) is None:
            ctx.deferred_reasons.append(
                f"playlist provider {playlist_provider_id!r} became unavailable"
            )
    return albums


async def _collect_explicit_uri_albums(
    ctx: _DiscoveryContext,
    album_uris_raw: str,
) -> list[Album]:
    """Parse and resolve explicit album URIs without refreshing metadata."""
    albums: list[Album] = []
    for token in _split_uri_tokens(album_uris_raw):
        try:
            parsed_entries = await parse_album_uri_list(ctx.mass, token)
        except ValueError as err:
            ctx.skipped_items.append((token, err))
            continue
        for uri_provider, uri_album_id in parsed_entries:
            album = await _get_item_guarded(
                ctx,
                ctx.mass.music.albums.get,
                uri_album_id,
                uri_provider,
                error_uri=token,
            )
            if album is not None:
                albums.append(album)
    return albums


async def discover_source_albums(  # noqa: PLR0913
    mass: MusicAssistant,
    playlist_name: str,
    album_uris_raw: str,
    source_provider_filter: str,
    known_source_instances: AbstractSet[str] = frozenset(),
    *,
    force_refresh_playlist: bool = False,
) -> DiscoveryResult:
    """
    Discover, verify, and deduplicate source albums from a playlist and explicit album URIs.

    :param mass: Music Assistant core instance.
    :param playlist_name: Configured playlist name or URI (empty disables playlist lookup).
    :param album_uris_raw: Comma- or newline-separated explicit album URIs.
    :param source_provider_filter: Optional exact provider instance ID filter.
    :param known_source_instances: Previously persisted source instances that must be online
        before any missing-book cleanup is trusted.
    :param force_refresh_playlist: Bypass MA playlist cache when reading tracks.
    """
    normalized_playlist = str(playlist_name or "").strip()
    normalized_album_uris = str(album_uris_raw or "").strip()
    normalized_source_filter = str(source_provider_filter or "").strip()

    ctx = _DiscoveryContext(mass=mass, deferred_reasons=[], skipped_items=[])
    discovered_albums: list[Album] = []
    playlist_library_uri: str | None = None
    playlist_provider_mappings: tuple[tuple[str, str], ...] = ()

    _check_expected_providers(
        mass, known_source_instances, normalized_source_filter, ctx.deferred_reasons
    )

    playlist = await _find_target_playlist(ctx, normalized_playlist)
    if playlist is not None:
        if playlist.provider == "library":
            playlist_library_uri = playlist.uri
        playlist_provider_mappings = tuple(
            sorted((m.provider_instance, m.item_id) for m in playlist.provider_mappings)
        ) or ((playlist.provider, playlist.item_id),)
        discovered_albums.extend(
            await _collect_playlist_albums(
                ctx,
                playlist,
                force_refresh=force_refresh_playlist,
            )
        )

    if normalized_album_uris:
        discovered_albums.extend(await _collect_explicit_uri_albums(ctx, normalized_album_uris))

    resolved: list[ResolvedSourceAlbum] = []
    seen_keys: set[tuple[str, str]] = set()
    for album in discovered_albums:
        canonical = _resolve_album_canonical_source(
            mass,
            album,
            normalized_source_filter,
            ctx.deferred_reasons,
        )
        if canonical is None or canonical in seen_keys:
            continue
        seen_keys.add(canonical)
        source_instance, source_album_id = canonical
        resolved.append(
            ResolvedSourceAlbum(
                book_id=build_book_id(source_instance, source_album_id),
                source_instance=source_instance,
                source_album_id=source_album_id,
            )
        )

    deferred_reason = (
        "; ".join(dict.fromkeys(ctx.deferred_reasons)) if ctx.deferred_reasons else None
    )
    return DiscoveryResult(
        albums=resolved,
        playlist_library_uri=playlist_library_uri,
        playlist_provider_mappings=playlist_provider_mappings,
        deferred_reason=deferred_reason,
        skipped_items=ctx.skipped_items,
    )
