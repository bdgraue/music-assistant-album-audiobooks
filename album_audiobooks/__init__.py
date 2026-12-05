"""Album Audiobooks provider: playlist-marked or URI-listed albums as native audiobooks."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, override

from music_assistant_models.background_task import BackgroundTask
from music_assistant_models.config_entries import ConfigActionResult, ConfigEntry, ConfigValueOption
from music_assistant_models.enums import (
    ConfigEntryType,
    EventType,
    MediaType,
    ProviderFeature,
    ProviderType,
    TaskStatus,
)
from music_assistant_models.errors import (
    InvalidDataError,
    InvalidProviderID,
    InvalidProviderURI,
    MediaNotFoundError,
    MusicAssistantError,
    ProviderUnavailableError,
)
from music_assistant_models.media_items import (
    Artist,
    Audiobook,
    BrowseFolder,
    ItemMapping,
    MediaItemChapter,
    MediaItemType,
    Playlist,
    SearchResults,
)

from music_assistant.constants import CONF_LOG_LEVEL
from music_assistant.models.music_provider import MusicProvider

from .catalog import (
    BookTimeline,
    DiscoveryResult,
    SourceUnavailableError,
    add_album_to_playlist,
    discover_source_albums,
    get_exact_music_provider,
    is_removed_provider,
    load_book_timeline,
    parse_book_id,
    timeline_to_audiobook,
)
from .constants import (
    CONF_ADAPTIVE_LONG_SECONDS,
    CONF_ADAPTIVE_MEDIUM_SECONDS,
    CONF_ADAPTIVE_SHORT_SECONDS,
    CONF_ALBUM_URIS,
    CONF_CHAPTER_SNAP_WINDOW_SECONDS,
    CONF_FIXED_REWIND_SECONDS,
    CONF_PLAYLIST_NAME,
    CONF_REWIND_MODE,
    CONF_SNAP_TO_CHAPTER_START,
    CONF_SOURCE_PROVIDER,
    DEFAULT_ADAPTIVE_LONG_SECONDS,
    DEFAULT_ADAPTIVE_MEDIUM_SECONDS,
    DEFAULT_ADAPTIVE_SHORT_SECONDS,
    DEFAULT_CHAPTER_SNAP_WINDOW_SECONDS,
    DEFAULT_FIXED_REWIND_SECONDS,
    DEFAULT_REWIND_MODE,
    DEFAULT_SNAP_TO_CHAPTER_START,
    DOMAIN,
    REWIND_MODE_ADAPTIVE,
    REWIND_MODE_FIXED,
    REWIND_MODE_OFF,
    REWIND_MODES,
    RUNTIME_CONFIG_KEYS,
    RewindConfig,
)
from .rewind import compute_resume_position
from .state import StateStore, StateStoreClosedError
from .streaming import build_stream_details, stream_audiobook_audio
from .texts import with_texts

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.provider import ProviderManifest
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType

SUPPORTED_FEATURES: Final[set[ProviderFeature]] = {
    ProviderFeature.LIBRARY_AUDIOBOOKS,
    ProviderFeature.BROWSE,
    ProviderFeature.SEARCH,
}
RESYNC_DEBOUNCE_SECONDS: Final = 2.0
SECONDS_RANGES: Final[dict[str, tuple[int, int]]] = {
    CONF_FIXED_REWIND_SECONDS: (0, 60),
    CONF_ADAPTIVE_SHORT_SECONDS: (0, 30),
    CONF_ADAPTIVE_MEDIUM_SECONDS: (0, 60),
    CONF_ADAPTIVE_LONG_SECONDS: (0, 120),
    CONF_CHAPTER_SNAP_WINDOW_SECONDS: (0, 30),
}
_IN_PLACE_CONFIG_CHANGES: Final[frozenset[str]] = frozenset(
    {f"values/{key}" for key in (*RUNTIME_CONFIG_KEYS, CONF_LOG_LEVEL)} | {"name"}
)
_ACTIVE_TASK_STATES: Final = frozenset({TaskStatus.PENDING, TaskStatus.RUNNING})
# Discovery failures that repeat on every sync: an album or track the source no longer has,
# a track without an album, or an entry that is not a valid URI.
_PERMANENT_DISCOVERY_ERRORS: Final = (
    MediaNotFoundError,
    InvalidProviderURI,
    InvalidProviderID,
    ValueError,
)
_PLAYLIST_EVENTS: Final = (
    EventType.MEDIA_ITEM_ADDED,
    EventType.MEDIA_ITEM_UPDATED,
    EventType.MEDIA_ITEM_DELETED,
)


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize the provider instance for the given configuration."""
    return AlbumAudiobooksProvider(mass, manifest, config, set(SUPPORTED_FEATURES))


def _seconds_entry(
    key: str,
    default_value: int,
    *,
    depends_on: str,
    depends_on_value: str | None = None,
    advanced: bool = False,
) -> ConfigEntry:
    return ConfigEntry(
        key=key,
        type=ConfigEntryType.INTEGER,
        default_value=default_value,
        range=SECONDS_RANGES[key],
        depends_on=depends_on,
        depends_on_value=depends_on_value,
        advanced=advanced,
    )


def _runtime_config_entries() -> tuple[ConfigEntry, ...]:
    """Return the options entries without their texts."""
    return (
        ConfigEntry(
            key=CONF_REWIND_MODE,
            type=ConfigEntryType.STRING,
            default_value=DEFAULT_REWIND_MODE,
            options=[ConfigValueOption(mode) for mode in REWIND_MODES],
        ),
        _seconds_entry(
            CONF_FIXED_REWIND_SECONDS,
            DEFAULT_FIXED_REWIND_SECONDS,
            depends_on=CONF_REWIND_MODE,
            depends_on_value=REWIND_MODE_FIXED,
        ),
        _seconds_entry(
            CONF_ADAPTIVE_SHORT_SECONDS,
            DEFAULT_ADAPTIVE_SHORT_SECONDS,
            depends_on=CONF_REWIND_MODE,
            depends_on_value=REWIND_MODE_ADAPTIVE,
            advanced=True,
        ),
        _seconds_entry(
            CONF_ADAPTIVE_MEDIUM_SECONDS,
            DEFAULT_ADAPTIVE_MEDIUM_SECONDS,
            depends_on=CONF_REWIND_MODE,
            depends_on_value=REWIND_MODE_ADAPTIVE,
            advanced=True,
        ),
        _seconds_entry(
            CONF_ADAPTIVE_LONG_SECONDS,
            DEFAULT_ADAPTIVE_LONG_SECONDS,
            depends_on=CONF_REWIND_MODE,
            depends_on_value=REWIND_MODE_ADAPTIVE,
            advanced=True,
        ),
        ConfigEntry(
            key=CONF_SNAP_TO_CHAPTER_START,
            type=ConfigEntryType.BOOLEAN,
            default_value=DEFAULT_SNAP_TO_CHAPTER_START,
            depends_on=CONF_REWIND_MODE,
            depends_on_value_not=REWIND_MODE_OFF,
        ),
        _seconds_entry(
            CONF_CHAPTER_SNAP_WINDOW_SECONDS,
            DEFAULT_CHAPTER_SNAP_WINDOW_SECONDS,
            depends_on=CONF_SNAP_TO_CHAPTER_START,
            advanced=True,
        ),
    )


# Built at import so a text missing in strings.json fails the import. MA copies served entries
# before it stamps or fills them (config/helpers.py _with_translation_owner, Config.parse).
RUNTIME_CONFIG_ENTRIES: Final[tuple[ConfigEntry, ...]] = tuple(
    with_texts(entry) for entry in _runtime_config_entries()
)


def _whole_seconds(seek_position: object) -> int:
    """Return a seek position in whole seconds, truncated like MA's own ffmpeg ``-ss``."""
    # 2.10.14 hands the custom stream an int (audio_buffer.py: seek_position_ms // 1000), but
    # StreamDetails.seek_position is a float, so a float position is accepted as well.
    if isinstance(seek_position, bool) or not isinstance(seek_position, int | float):
        raise TypeError(f"seek_position must be a number of seconds, got {seek_position!r}")
    if not math.isfinite(seek_position):
        raise ValueError(f"seek_position must be finite, got {seek_position!r}")
    return int(seek_position)


def _seconds_apart(stored: float | None, current: float | None) -> bool:
    """Return whether two optional second offsets differ by at least one second."""
    if stored is None or current is None:
        return stored is not current
    return abs(stored - current) >= 1


def _library_row_is_off(row: Audiobook, timeline: BookTimeline) -> bool:
    """Return whether a library row's duration or chapters are a whole second off."""
    if _seconds_apart(row.duration, timeline.total_duration_s):
        return True
    stored: list[MediaItemChapter] = list(row.metadata.chapters or [])
    if [chapter.position for chapter in stored] != [c.position for c in timeline.chapters]:
        return True
    return any(
        _seconds_apart(old.start, new.start) or _seconds_apart(old.end, new.end)
        for old, new in zip(stored, timeline.chapters, strict=True)
    )


def _as_provider_unavailable(cause: SourceUnavailableError) -> ProviderUnavailableError:
    """Wrap a source outage in the MA error type that sync reporting logs as a warning."""
    # _handle_sync_item_failure logs anything that is not a MusicAssistantError as an
    # "unexpected error", which an offline source at startup is not.
    err = ProviderUnavailableError(str(cause))
    err.__cause__ = cause
    return err


def _started_before(task: BackgroundTask, moment: datetime) -> bool:
    """Return whether ``task`` is a RUNNING run that started before ``moment``."""
    if task.status != TaskStatus.RUNNING:
        return False
    if task.started_at is None:
        raise ValueError(f"Running task {task.id} has no start time")
    return task.started_at < moment


def _author_names(book: Audiobook) -> list[str]:
    return [
        author.name if isinstance(author, Artist | ItemMapping) else author
        for author in book.authors
    ]


class AlbumAudiobooksProvider(MusicProvider):
    """Expose the albums marked for this instance as audiobooks with track chapters."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature] | None = None,
    ) -> None:
        """Initialize the provider; state is read from disk in ``handle_async_init``."""
        super().__init__(mass, manifest, config, supported_features)
        self._state = StateStore(Path(mass.storage_path) / DOMAIN / f"{self.instance_id}.json")
        self._catalog: dict[str, Audiobook] = {}
        # False until a sync completed without deferral; until then the catalog is incomplete.
        self._catalog_complete = False
        self._playlist_library_uri: str | None = None
        self._playlist_mappings: frozenset[tuple[str, str]] = frozenset()
        self._force_refresh_playlist = False
        self._add_album_lock = asyncio.Lock()
        self._pending_resync = False
        self._awaited_sync_task_ids: frozenset[str] = frozenset()
        self._retry_armed = False
        self._retry_baseline: frozenset[str] = frozenset()
        # Set while the current source bindings differ from those of the last complete sync.
        self._unsynced_bindings_signature: str | None = None
        self._unsubscribers: list[Callable[[], None]] = []
        self._resync_task_id = f"{DOMAIN}_resync_{self.instance_id}"

    @property
    @override
    def is_streaming_provider(self) -> bool:
        """
        Return False so each instance keeps its own catalog.

        For a non-streaming provider MA neither falls back to a sibling instance of the same
        domain in ``get_provider`` nor expects every sibling instance on a library item's
        provider mappings.
        """
        return False

    @override
    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return the runtime rewind options; source bindings belong to the setup flow."""
        return RUNTIME_CONFIG_ENTRIES

    async def handle_menu_action(
        self, action_id: str, uri: str, player_id: str | None
    ) -> ConfigActionResult:
        """Add the selected album to this instance's configured playlist."""
        if action_id != "add_to_audiobooks":
            raise InvalidDataError(f"Unknown Album Audiobooks menu action: {action_id}")
        async with self._add_album_lock:
            album, playlist, added = await add_album_to_playlist(
                self.mass,
                self._source_binding(CONF_PLAYLIST_NAME),
                uri,
                self._source_binding(CONF_SOURCE_PROVIDER),
            )
        return ConfigActionResult(
            message=(
                f"Added {album} to {playlist}." if added else f"{album} is already in {playlist}."
            ),
            translation_key="album_added" if added else "album_already_in_playlist",
            translation_args=[album, playlist],
        )

    @override
    async def update_config(self, config: ProviderConfig, changed_keys: set[str]) -> None:
        """Apply rewind, log level and name changes in place; reload for anything else."""
        if not changed_keys <= _IN_PLACE_CONFIG_CHANGES:
            await super().update_config(config, changed_keys)
            return
        # Rewind values are read on every resume calculation, so a reload is not needed.
        self.config = config
        if f"values/{CONF_LOG_LEVEL}" in changed_keys or "name" in changed_keys:
            self._set_log_level_from_config(config)

    @override
    async def handle_async_init(self) -> None:
        """Load the persisted progress and timeline state of this instance."""
        await self._state.load()

    @override
    async def loaded_in_mass(self) -> None:
        """Subscribe to playlist, provider and task events and check the sources once."""
        await super().loaded_in_mass()
        self._unsubscribers = [
            self.mass.subscribe(self._on_media_item_event, _PLAYLIST_EVENTS),
            self.mass.subscribe(self._on_providers_updated, EventType.PROVIDERS_UPDATED),
            self.mass.subscribe(self._on_tasks_updated, EventType.TASKS_UPDATED),
        ]
        await self._check_source_bindings()
        if not self._expected_sources_ready():
            self.logger.info("Source providers are not ready yet; waiting for them to load")
            self._arm_retry(self._available_music_instances())
        elif self._unsynced_bindings_signature is not None:
            self._schedule_resync()

    @override
    async def unload(self, is_removed: bool = False) -> None:
        """Remove event listeners, cancel a pending resync and close the state store."""
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers = []
        self.mass.cancel_timer(self._resync_task_id)
        self.mass.cancel_task(self._resync_task_id)
        await self._state.close()
        await super().unload(is_removed)

    @override
    async def get_library_audiobooks(self) -> AsyncGenerator[Audiobook]:
        """Yield the bound books; an unready source keeps the catalog and holds back deletions."""
        force_refresh = self._force_refresh_playlist
        self._force_refresh_playlist = False
        # Taken before discovery: a source that loads while this run works must still count
        # as gained for the retry, although its PROVIDERS_UPDATED arrives before it is armed.
        available_at_start = self._available_music_instances()
        playlist_name = self._source_binding(CONF_PLAYLIST_NAME)
        result = await discover_source_albums(
            self.mass,
            playlist_name,
            self._source_binding(CONF_ALBUM_URIS),
            self._source_binding(CONF_SOURCE_PROVIDER),
            known_source_instances=self._state.known_source_instances(),
            force_refresh_playlist=force_refresh,
        )
        self._remember_playlist(result)
        deferred = self._report_discovery(result, playlist_name)

        catalog: dict[str, Audiobook] = {}
        for album in result.albums:
            try:
                timeline = await load_book_timeline(self.mass, album.book_id, self._state)
            except SourceUnavailableError as err:
                deferred = True
                if cached := self._catalog.get(album.book_id):
                    catalog[album.book_id] = cached
                self.report_skipped_sync_item(
                    MediaType.AUDIOBOOK, album.book_id, _as_provider_unavailable(err)
                )
                continue
            except MusicAssistantError as err:
                if cached := self._catalog.get(album.book_id):
                    catalog[album.book_id] = cached
                self.report_skipped_sync_item(MediaType.AUDIOBOOK, album.book_id, err)
                continue
            audiobook = timeline_to_audiobook(self.instance_id, album.book_id, timeline)
            catalog[album.book_id] = audiobook
            yield audiobook

        if deferred:
            self._catalog.update(catalog)
            self._arm_retry(available_at_start)
            self._retry_if_source_gained()
            return
        self._catalog = catalog
        self._catalog_complete = True
        self._retry_armed = False
        # Only a run that got this far applied the bindings: after a failed, cancelled or
        # deferred run the change stays owed until a later run of this instance completes or,
        # failing that, until the next load compares the signatures again.
        if (signature := self._unsynced_bindings_signature) is not None:
            await self._state.record_source_bindings_signature(signature)
            self._unsynced_bindings_signature = None

    @override
    async def get_audiobook(self, prov_audiobook_id: str) -> Audiobook:
        """Return a book bound to this instance, freshly resolved from its source."""
        parse_book_id(prov_audiobook_id)
        if not await self._is_bound(prov_audiobook_id):
            raise MediaNotFoundError(
                f"Audiobook {prov_audiobook_id!r} is not part of {self.instance_id}"
            )
        timeline = await self._load_timeline(prov_audiobook_id)
        audiobook = timeline_to_audiobook(self.instance_id, prov_audiobook_id, timeline)
        self._catalog[prov_audiobook_id] = audiobook
        return audiobook

    @override
    async def search(
        self,
        search_query: str,
        media_types: list[MediaType],
        limit: int = 5,
    ) -> SearchResults:
        """Search this instance's books by title or author without querying any source."""
        if MediaType.AUDIOBOOK not in media_types:
            return SearchResults()
        if not self._catalog_complete:
            # Before the first complete sync the library rows of this instance are searched.
            library = await self.mass.music.audiobooks.library_items(
                search=search_query, limit=limit, provider=self.instance_id, summary=False
            )
            return SearchResults(audiobooks=library)
        needle = search_query.strip().casefold()
        matches = [
            book
            for book in self._catalog.values()
            if needle in book.name.casefold()
            or any(needle in name.casefold() for name in _author_names(book))
        ]
        return SearchResults(audiobooks=matches[:limit])

    @override
    async def browse(self, path: str) -> Sequence[MediaItemType | ItemMapping | BrowseFolder]:
        """Browse this instance's books from the library or, before it holds them, the catalog."""
        _, _, subpath = path.partition("://")
        if subpath.split("/", 1)[0] != "audiobooks":
            return await super().browse(path)
        if library := await self.mass.music.audiobooks.library_items(
            provider=self.instance_id, summary=False
        ):
            return library
        # The base implementation would fall back to get_library_audiobooks(), which resolves
        # every album at its source.
        return list(self._catalog.values())

    @override
    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Return PCM stream details carrying the frozen track timeline of the book."""
        return await build_stream_details(
            self.mass, self.instance_id, item_id, media_type, self._state
        )

    @override
    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        """Stream the book's tracks as one PCM stream from ``seek_position``."""
        seek_s = _whole_seconds(seek_position)
        # aclosing releases the ffmpeg process and source stream slot as soon as the player
        # closes this stream, instead of when the generator is garbage collected.
        async with aclosing(
            stream_audiobook_audio(self.mass, streamdetails, seek_s, self._state)
        ) as audio:
            async for chunk in audio:
                yield chunk

    @override
    async def on_played(
        self,
        media_type: MediaType,
        prov_item_id: str,
        fully_played: bool,
        position: int,
        media_item: MediaItemType,
        is_playing: bool = False,
    ) -> None:
        """Persist progress and, on pause or stop, write measured timelines to the library."""
        if media_type != MediaType.AUDIOBOOK:
            return
        source_instance, _ = parse_book_id(prov_item_id)
        now = datetime.now(UTC)
        # MA reports "mark as unplayed" as not fully played at position 0 while not playing.
        if fully_played is False and position == 0 and not is_playing:
            await self._state.mark_unplayed(prov_item_id, now)
        else:
            await self._state.record_progress(
                prov_item_id,
                max(0, int(position)) * 1000,
                fully_played,
                now,
                source_instance=source_instance,
            )
        if not is_playing:
            await self._write_back_timeline(prov_item_id)

    @override
    async def get_resume_position(
        self, item_id: str, media_type: MediaType
    ) -> tuple[bool, int, datetime | None]:
        """Return the rewound resume point and record the overlap it skips back over."""
        if media_type != MediaType.AUDIOBOOK:
            raise NotImplementedError
        book = self._state.get_book(item_id)
        if book is None or book.true_position_ms is None or book.updated_at is None:
            # MA treats NotImplementedError as "no provider position" and uses its playlog.
            raise NotImplementedError
        timeline = await self._load_timeline(item_id)
        calc = compute_resume_position(
            book.true_position_ms,
            book.fully_played,
            book.updated_at,
            datetime.now(UTC),
            timeline.chapter_starts_s,
            timeline.total_duration_s,
            self._read_rewind_config(),
        )
        if calc.rewound_target_ms is not None:
            try:
                await self._state.record_rewind_anchor(
                    item_id, book.true_position_ms, calc.rewound_target_ms
                )
            except StateStoreClosedError as err:
                # A reload replaced this instance while the timeline was loading. Without a
                # recorded anchor the rewound position would drift on the next pause, so MA
                # resumes from its playlog instead.
                raise NotImplementedError from err
        return (calc.fully_played, calc.resume_position_ms, calc.timestamp)

    def _source_binding(self, key: str) -> str:
        """Return a source binding from setup_data; a field cleared in the flow is unused."""
        value = self.get_setup_value(key)
        if value is None:
            return ""
        if not isinstance(value, str):
            raise TypeError(f"Setup value {key} must be a string, got {value!r}")
        return value.strip()

    def _source_bindings_signature(self) -> str:
        bindings = [
            self._source_binding(key)
            for key in (CONF_PLAYLIST_NAME, CONF_ALBUM_URIS, CONF_SOURCE_PROVIDER)
        ]
        return hashlib.sha256(json.dumps(bindings).encode("utf-8")).hexdigest()

    async def _check_source_bindings(self) -> None:
        """Remember source bindings that changed since the last complete sync."""
        # After a reconfigure MA reloads the provider and plans the next sync 12 h after the
        # last one (controllers/tasks/helpers.py get_task_schedule_delay), so a changed binding
        # would otherwise wait that long.
        signature = self._source_bindings_signature()
        stored = self._state.get_source_bindings_signature()
        if stored is None:
            # Nothing to compare against; a new instance gets MA's initial sync anyway.
            await self._state.record_source_bindings_signature(signature)
        elif stored != signature:
            self._unsynced_bindings_signature = signature

    def _read_rewind_config(self) -> RewindConfig:
        """Return the current rewind options, clamping stored seconds to their ranges."""
        mode = self.get_config_value(CONF_REWIND_MODE)
        if not isinstance(mode, str) or mode not in REWIND_MODES:
            raise ValueError(f"Unsupported rewind mode: {mode!r}")
        snap = self.get_config_value(CONF_SNAP_TO_CHAPTER_START)
        if not isinstance(snap, bool):
            raise TypeError(f"{CONF_SNAP_TO_CHAPTER_START} must be a boolean, got {snap!r}")
        return RewindConfig(
            mode=mode,
            fixed_seconds=self._read_seconds(CONF_FIXED_REWIND_SECONDS),
            short_seconds=self._read_seconds(CONF_ADAPTIVE_SHORT_SECONDS),
            medium_seconds=self._read_seconds(CONF_ADAPTIVE_MEDIUM_SECONDS),
            long_seconds=self._read_seconds(CONF_ADAPTIVE_LONG_SECONDS),
            snap_to_chapter_start=snap,
            chapter_snap_window_seconds=self._read_seconds(CONF_CHAPTER_SNAP_WINDOW_SECONDS),
        )

    def _read_seconds(self, key: str) -> int:
        value = self.get_config_value(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{key} must be a number of seconds, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite, got {value!r}")
        # MA only type-coerces stored values; a value saved through the API skips the range.
        low, high = SECONDS_RANGES[key]
        return min(high, max(low, int(value)))

    async def _load_timeline(self, book_id: str) -> BookTimeline:
        try:
            return await load_book_timeline(self.mass, book_id, self._state)
        except SourceUnavailableError as err:
            raise ProviderUnavailableError(str(err)) from err

    async def _is_bound(self, book_id: str) -> bool:
        if book_id in self._catalog:
            return True
        if self._catalog_complete:
            return False
        # Before the first complete sync the library rows mapped to this instance record
        # which books it bound in an earlier run.
        row = await self.mass.music.audiobooks.get_library_item_by_prov_id(
            book_id, self.instance_id
        )
        return row is not None

    async def _write_back_timeline(self, book_id: str) -> None:
        """Write a measured timeline to the library row once it is a whole second off."""
        timeline = await self._load_timeline(book_id)
        if timeline.library_signature == self._state.get_confirmed_library_signature(book_id):
            return
        row = await self.mass.music.audiobooks.get_library_item_by_prov_id(
            book_id, self.instance_id
        )
        if row is None:
            self.logger.debug(
                "Audiobook %s is not in the library yet; the next sync adds it", book_id
            )
            return
        if not _library_row_is_off(row, timeline):
            return
        written_signature = timeline.library_signature
        updated = copy.deepcopy(row)
        updated.duration = timeline.total_duration_s
        updated.metadata.chapters = copy.deepcopy(timeline.chapters)
        # With both None, _set_playlog returns before it rewrites the library playlog rows.
        updated.fully_played = None
        updated.resume_position_ms = None
        # A plain update keeps a non-zero stored duration and merges chapter lists, so only
        # overwrite replaces them; the deep copy keeps every other field of the row as it is.
        await self.mass.music.audiobooks.update_item_in_library(
            row.item_id, updated, overwrite=True
        )
        # Only the timeline that was written is confirmed; a measurement taken meanwhile is
        # written on the next pause.
        await self._state.record_confirmed_timeline(
            book_id, written_signature, source_instance=timeline.source_instance
        )

    def _report_discovery(self, result: DiscoveryResult, playlist_name: str) -> bool:
        """Report deferral and transient discovery failures; return whether sync is deferred."""
        if result.deferred_reason is not None:
            self.logger.warning(
                "Keeping the current audiobooks until all sources are ready: %s",
                result.deferred_reason,
            )
            # item_id None makes MA skip the whole deletion pass of this sync run.
            self.report_skipped_sync_item(
                MediaType.AUDIOBOOK,
                None,
                _as_provider_unavailable(SourceUnavailableError(result.deferred_reason)),
            )
        deferred = result.deferred_reason is not None
        for source_ref, err in result.skipped_items:
            if isinstance(err, _PERMANENT_DISCOVERY_ERRORS):
                # Reported with item_id None it would hold back deletions on every later sync,
                # because the entry fails again each time.
                self.logger.warning("Skipping %s: %s", source_ref, err)
                continue
            # A failed playlist entry or album URI cannot be tied to a book id. MA then keeps
            # every library row of this run, so the catalog keeps its books as well.
            self.report_skipped_sync_item(MediaType.AUDIOBOOK, None, err)
            deferred = True
        if playlist_name and not result.playlist_provider_mappings and not deferred:
            self.logger.warning(
                "Playlist %r not found; it contributes no audiobooks", playlist_name
            )
        return deferred

    def _remember_playlist(self, result: DiscoveryResult) -> None:
        if result.playlist_provider_mappings:
            self._playlist_library_uri = result.playlist_library_uri
            self._playlist_mappings = frozenset(result.playlist_provider_mappings)
        elif result.deferred_reason is None:
            self._playlist_library_uri = None
            self._playlist_mappings = frozenset()

    def _is_watched_playlist(self, object_id: str | None, item: Playlist) -> bool:
        """Match a playlist event by library URI, provider mapping, or configured name/URI."""
        if self._playlist_library_uri is not None and object_id == self._playlist_library_uri:
            return True
        if any(
            (mapping.provider_instance, mapping.item_id) in self._playlist_mappings
            for mapping in item.provider_mappings
        ):
            return True
        configured = self._source_binding(CONF_PLAYLIST_NAME)
        if not configured:
            return False
        if "://" in configured:
            return configured in {
                object_id,
                item.uri,
                *(f"{m.provider_instance}://playlist/{m.item_id}" for m in item.provider_mappings),
                *(f"{m.provider_domain}://playlist/{m.item_id}" for m in item.provider_mappings),
            }
        return item.name.strip().casefold() == configured.casefold()

    def _on_media_item_event(self, event: MassEvent) -> None:
        if isinstance(event.data, Playlist) and self._is_watched_playlist(
            event.object_id, event.data
        ):
            self._force_refresh_playlist = True
            self._schedule_resync()

    def _schedule_resync(self) -> None:
        # The fixed task_id debounces bursts of events into a single sync request.
        self.mass.call_later(
            RESYNC_DEBOUNCE_SECONDS, self._start_resync, task_id=self._resync_task_id
        )

    async def _start_resync(self) -> None:
        requested_at = datetime.now(UTC)
        tasks = await self.mass.music.start_sync(
            media_types=[MediaType.AUDIOBOOK], providers=[self.instance_id]
        )
        if not tasks:
            self.logger.warning("Audiobook library sync is disabled; changes are not synced")
            return
        # start_sync leaves a run that is already RUNNING as it is, and that run may have read
        # the playlist before the change: wait for it to finish and then sync once more. A run
        # this call queued into a free task slot comes back RUNNING as well (the task starts
        # eagerly), so only a run that started before the call counts.
        self._awaited_sync_task_ids = frozenset(
            task.id for task in tasks if _started_before(task, requested_at)
        )
        self._pending_resync = bool(self._awaited_sync_task_ids)

    def _on_tasks_updated(self, event: MassEvent) -> None:
        if not self._pending_resync:
            return
        if any(
            isinstance(task, BackgroundTask)
            and task.id in self._awaited_sync_task_ids
            and task.status in _ACTIVE_TASK_STATES
            for task in event.data
        ):
            return
        self._pending_resync = False
        self._awaited_sync_task_ids = frozenset()
        self._force_refresh_playlist = True
        self.mass.create_task(self._start_resync, task_id=self._resync_task_id)

    def _available_music_instances(self) -> frozenset[str]:
        # mass.providers: get_providers() applies the provider filter of the session user,
        # which an event callback inherits from the request that caused the event.
        return frozenset(
            provider.instance_id
            for provider in self.mass.providers
            if provider.type == ProviderType.MUSIC
            and provider.domain != DOMAIN
            and provider.available
        )

    def _expected_sources_ready(self) -> bool:
        """Return whether the persisted and configured source instances are available or removed."""
        expected = set(self._state.known_source_instances())
        if source_provider := self._source_binding(CONF_SOURCE_PROVIDER):
            expected.add(source_provider)
        return all(
            get_exact_music_provider(self.mass, inst) is not None
            or is_removed_provider(self.mass, inst)
            for inst in expected
        )

    def _arm_retry(self, baseline: frozenset[str]) -> None:
        if not self._retry_armed:
            self._retry_armed = True
            self._retry_baseline = baseline

    def _on_providers_updated(self, event: MassEvent) -> None:
        if self._retry_armed:
            self._retry_if_source_gained()

    def _retry_if_source_gained(self) -> None:
        """Retry a deferred sync once a music provider became available."""
        available = self._available_music_instances()
        gained = available - self._retry_baseline
        self._retry_baseline = available
        if gained and self._expected_sources_ready():
            self._schedule_resync()
