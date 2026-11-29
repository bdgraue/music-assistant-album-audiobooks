"""Versioned, cancellation-safe atomic JSON persistence for Album Audiobooks."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from uuid import uuid4

SCHEMA_VERSION: Final = 1
LOGGER: Final = logging.getLogger(__name__)


@dataclass(slots=True)
class BookState:
    """Persisted listening progress, rewind anchor, and timeline metadata for one book."""

    true_position_ms: int | None = None
    fully_played: bool = False
    updated_at: datetime | None = None
    rewind_anchor_ms: int | None = None
    rewind_target_ms: int | None = None
    source_instance: str | None = None
    confirmed_library_signature: str | None = None
    measured_durations_ms: dict[str, int] = field(default_factory=dict)

    @property
    def has_progress(self) -> bool:
        """Return whether this book has recorded playback progress."""
        return self.true_position_ms is not None and self.updated_at is not None


def _require_non_empty_str(value: object, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _require_optional_non_empty_str(value: object, name: str) -> str | None:
    """Validate that ``value`` is ``None`` or a non-empty string."""
    if value is None:
        return None
    return _require_non_empty_str(value, name)


def _require_strict_int(value: object, name: str, *, minimum: int = 0) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``) at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_optional_strict_int(value: object, name: str, *, minimum: int = 0) -> int | None:
    """Validate that ``value`` is ``None`` or an integer at least ``minimum``."""
    if value is None:
        return None
    return _require_strict_int(value, name, minimum=minimum)


def _require_utc_datetime(value: datetime, name: str) -> datetime:
    """Validate that ``value`` is timezone-aware and normalize it to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _parse_optional_utc_datetime(value: object, name: str) -> datetime | None:
    """Parse ``value`` as ``None`` or a timezone-aware ISO-8601 timestamp in UTC."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be an ISO-8601 string")
    parsed = datetime.fromisoformat(value)
    return _require_utc_datetime(parsed, name)


def _book_from_dict(raw: object) -> BookState:
    """Deserialize and validate a single persisted book state dictionary."""
    if not isinstance(raw, dict):
        raise TypeError("Book entry must be a JSON object")

    true_position_ms = _require_optional_strict_int(
        raw.get("true_position_ms"),
        "true_position_ms",
        minimum=0,
    )
    raw_fully_played = raw.get("fully_played", False)
    if not isinstance(raw_fully_played, bool):
        raise TypeError("fully_played must be a boolean")
    updated_at = _parse_optional_utc_datetime(raw.get("updated_at"), "updated_at")
    rewind_anchor_ms = _require_optional_strict_int(
        raw.get("rewind_anchor_ms"),
        "rewind_anchor_ms",
        minimum=0,
    )
    rewind_target_ms = _require_optional_strict_int(
        raw.get("rewind_target_ms"),
        "rewind_target_ms",
        minimum=0,
    )
    source_instance = _require_optional_non_empty_str(
        raw.get("source_instance"),
        "source_instance",
    )
    confirmed_library_signature = _require_optional_non_empty_str(
        raw.get("confirmed_library_signature"),
        "confirmed_library_signature",
    )

    raw_durations = raw.get("measured_durations_ms", {})
    if not isinstance(raw_durations, dict):
        raise TypeError("measured_durations_ms must be a JSON object")
    measured_durations_ms = {
        _require_non_empty_str(track_id, "track_id"): _require_strict_int(
            duration_ms,
            "duration_ms",
            minimum=1,
        )
        for track_id, duration_ms in raw_durations.items()
    }

    if (true_position_ms is None) != (updated_at is None):
        raise ValueError("true_position_ms and updated_at must both be set or both be null")
    if (rewind_anchor_ms is None) != (rewind_target_ms is None):
        raise ValueError("rewind_anchor_ms and rewind_target_ms must both be set or both be null")
    if rewind_anchor_ms is not None and true_position_ms is None:
        raise ValueError("rewind_anchor_ms requires true_position_ms")
    if (
        rewind_anchor_ms is not None
        and rewind_target_ms is not None
        and rewind_target_ms > rewind_anchor_ms
    ):
        raise ValueError("rewind_target_ms cannot exceed rewind_anchor_ms")

    return BookState(
        true_position_ms=true_position_ms,
        fully_played=raw_fully_played,
        updated_at=updated_at,
        rewind_anchor_ms=rewind_anchor_ms,
        rewind_target_ms=rewind_target_ms,
        source_instance=source_instance,
        confirmed_library_signature=confirmed_library_signature,
        measured_durations_ms=measured_durations_ms,
    )


def _book_to_dict(book: BookState) -> dict[str, object]:
    """Serialize a ``BookState`` into a JSON-compatible dictionary."""
    return {
        "true_position_ms": book.true_position_ms,
        "fully_played": book.fully_played,
        "updated_at": book.updated_at.astimezone(UTC).isoformat() if book.updated_at else None,
        "rewind_anchor_ms": book.rewind_anchor_ms,
        "rewind_target_ms": book.rewind_target_ms,
        "source_instance": book.source_instance,
        "confirmed_library_signature": book.confirmed_library_signature,
        "measured_durations_ms": dict(book.measured_durations_ms),
    }


def _parse_state_payload(raw_text: str) -> tuple[dict[str, BookState], str | None]:
    """Parse and validate a full state JSON document into its books and bindings signature."""
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise TypeError("State root must be a JSON object")
    version = data.get("schema_version")
    # type() rather than isinstance(): bool is an int, and 1.0 == 1 would pass the comparison.
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {version!r}")
    raw_books = data.get("books")
    if not isinstance(raw_books, dict):
        raise TypeError("State 'books' field must be a JSON object")

    books = {
        _require_non_empty_str(book_id, "book_id"): _book_from_dict(raw_book)
        for book_id, raw_book in raw_books.items()
    }
    # Optional within schema version 1: files written before it existed lack the field.
    signature = _require_optional_non_empty_str(
        data.get("source_bindings_signature"), "source_bindings_signature"
    )
    return (books, signature)


def _serialize_state_payload(books: dict[str, BookState], signature: str | None) -> str:
    """Serialize the versioned state document to formatted JSON."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "books": {book_id: _book_to_dict(book) for book_id, book in books.items()},
        "source_bindings_signature": signature,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _atomic_write_sync(path: Path, payload: str) -> None:
    """Write ``payload`` to a sibling temp file, fsync it, and atomically replace ``path``."""
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _clone_book(book: BookState) -> BookState:
    """Return a defensive copy of a ``BookState`` with an isolated durations dict."""
    return replace(book, measured_durations_ms=dict(book.measured_durations_ms))


def _clone_books(books: dict[str, BookState]) -> dict[str, BookState]:
    """Return a deep defensive copy of a book-state mapping."""
    return {book_id: _clone_book(book) for book_id, book in books.items()}


class StateStoreClosedError(RuntimeError):
    """Raised when a closed ``StateStore`` is asked to change its file."""


class StateStore:
    """Cancellation-safe, versioned atomic JSON store for audiobook provider state."""

    def __init__(self, path: Path) -> None:
        """
        Initialize a state store backed by ``path``.

        :param path: Filesystem path to the instance's JSON state file.
        """
        self._path = path
        self._books: dict[str, BookState] = {}
        self._persisted_books: dict[str, BookState] = {}
        self._signature: str | None = None
        self._persisted_signature: str | None = None
        self._lock = asyncio.Lock()
        self._inflight_write: asyncio.Task[None] | None = None
        self._closed = False

    async def close(self) -> None:
        """
        Finish a pending write and refuse every later change.

        After a reload the new instance owns the file; a write from the old instance would
        replace it with an older snapshot.
        """
        async with self._lock:
            await self._drain_inflight_write_unlocked()
            self._closed = True

    def _raise_if_closed_unlocked(self) -> None:
        if self._closed:
            raise StateStoreClosedError(f"State store {self._path} is closed")

    async def load(self) -> None:
        """
        Load state from disk, backing up corrupt schemas and propagating real OS errors.

        :raises OSError: If reading or renaming the state file fails with a non-missing error.
        """
        async with self._lock:
            await self._drain_inflight_write_unlocked()
            try:
                raw_text = await asyncio.to_thread(self._path.read_text, "utf-8")
                self._books, self._signature = _parse_state_payload(raw_text)
            except FileNotFoundError:
                self._books = {}
                self._persisted_books = {}
                self._signature = None
                self._persisted_signature = None
                return
            except ValueError, TypeError:
                backup_name = f"{self._path.name}.corrupt-{int(time.time())}-{uuid4().hex[:6]}"
                backup_path = self._path.with_name(backup_name)
                LOGGER.exception(
                    "State file %s is corrupt or has invalid schema; moving to %s",
                    self._path,
                    backup_path,
                )
                await asyncio.to_thread(self._path.rename, backup_path)
                self._books = {}
                self._signature = None

            self._persisted_books = _clone_books(self._books)
            self._persisted_signature = self._signature

    def get_book(self, book_id: str) -> BookState | None:
        """
        Return a defensive copy of persisted state for ``book_id``, or ``None`` if absent.

        :param book_id: Audiobook item identifier.
        """
        book = self._books.get(book_id)
        if book is None:
            return None
        return _clone_book(book)

    def get_measured_durations(self, book_id: str) -> dict[str, int]:
        """
        Return a copy of measured track durations in milliseconds for ``book_id``.

        :param book_id: Audiobook item identifier.
        """
        book = self._books.get(book_id)
        if book is None:
            return {}
        return dict(book.measured_durations_ms)

    def known_source_instances(self) -> set[str]:
        """Return all non-empty source provider instance IDs seen across stored books."""
        return {
            book.source_instance
            for book in self._books.values()
            if book.source_instance is not None
        }

    def get_source_bindings_signature(self) -> str | None:
        """Return the signature of the source bindings of the last complete sync, if recorded."""
        return self._signature

    def get_confirmed_library_signature(self, book_id: str) -> str | None:
        """
        Return the confirmed library timeline signature for ``book_id``, if any.

        :param book_id: Audiobook item identifier.
        """
        book = self._books.get(book_id)
        if book is None:
            return None
        return book.confirmed_library_signature

    async def record_progress(
        self,
        book_id: str,
        position_ms: int,
        fully_played: bool,  # noqa: FBT001
        updated_at: datetime,
        *,
        source_instance: str | None = None,
    ) -> None:
        """
        Persist listening progress while protecting active rewind anchors inside the overlap window.

        :param book_id: Audiobook item identifier.
        :param position_ms: Reported playback position in milliseconds.
        :param fully_played: Whether playback reached completion.
        :param updated_at: Timezone-aware timestamp of this progress update.
        :param source_instance: Optional source provider instance identifier.
        :raises ValueError: If ``position_ms`` is negative or ``updated_at`` is naive.
        :raises TypeError: If ``position_ms`` is not an integer or ``fully_played`` not a bool.
        """
        valid_book_id = _require_non_empty_str(book_id, "book_id")
        valid_position_ms = _require_strict_int(position_ms, "position_ms", minimum=0)
        if not isinstance(fully_played, bool):
            raise TypeError("fully_played must be a boolean")
        valid_updated_at = _require_utc_datetime(updated_at, "updated_at")
        valid_source = _require_optional_non_empty_str(source_instance, "source_instance")

        def _mutate(book: BookState) -> bool:
            if valid_source is not None:
                book.source_instance = valid_source
            book.updated_at = valid_updated_at
            book.fully_played = fully_played

            if (
                not fully_played
                and book.rewind_anchor_ms is not None
                and book.rewind_target_ms is not None
                and book.rewind_target_ms <= valid_position_ms < book.rewind_anchor_ms
            ):
                # Pausing inside the rewind overlap retains the higher pre-rewind true position,
                # which an anchor always has (record_rewind_anchor requires progress).
                return True

            book.true_position_ms = valid_position_ms
            book.rewind_anchor_ms = None
            book.rewind_target_ms = None
            return True

        await self._mutate_and_persist(valid_book_id, _mutate)

    async def record_rewind_anchor(self, book_id: str, anchor_ms: int, target_ms: int) -> None:
        """
        Record an active resume rewind window ``[target_ms, anchor_ms)`` for ``book_id``.

        :param book_id: Audiobook item identifier.
        :param anchor_ms: Pre-rewind true position in milliseconds.
        :param target_ms: Rewound resume position in milliseconds.
        :raises ValueError: If bounds are invalid or ``book_id`` has no recorded progress.
        """
        valid_book_id = _require_non_empty_str(book_id, "book_id")
        valid_anchor_ms = _require_strict_int(anchor_ms, "anchor_ms", minimum=0)
        valid_target_ms = _require_strict_int(target_ms, "target_ms", minimum=0)
        if valid_target_ms > valid_anchor_ms:
            raise ValueError("target_ms cannot exceed anchor_ms")

        def _mutate(book: BookState) -> bool:
            if not book.has_progress:
                raise ValueError(
                    f"Cannot record rewind anchor without prior progress for {valid_book_id!r}"
                )
            book.rewind_anchor_ms = valid_anchor_ms
            book.rewind_target_ms = valid_target_ms
            return True

        await self._mutate_and_persist(valid_book_id, _mutate)

    async def mark_unplayed(self, book_id: str, updated_at: datetime) -> None:
        """
        Reset playback progress to 0 and clear any rewind anchor while keeping timeline metadata.

        :param book_id: Audiobook item identifier.
        :param updated_at: Timezone-aware timestamp when the reset occurred.
        :raises ValueError: If ``updated_at`` is naive or ``book_id`` is empty.
        """
        valid_book_id = _require_non_empty_str(book_id, "book_id")
        valid_updated_at = _require_utc_datetime(updated_at, "updated_at")

        def _mutate(book: BookState) -> bool:
            book.true_position_ms = 0
            book.fully_played = False
            book.updated_at = valid_updated_at
            book.rewind_anchor_ms = None
            book.rewind_target_ms = None
            return True

        await self._mutate_and_persist(valid_book_id, _mutate)

    async def record_measured_duration(
        self,
        book_id: str,
        track_id: str,
        duration_ms: int,
        *,
        source_instance: str | None = None,
    ) -> bool:
        """
        Persist a measured PCM duration for ``track_id`` and return whether the duration changed.

        :param book_id: Audiobook item identifier.
        :param track_id: Track item identifier within the audiobook.
        :param duration_ms: Measured track duration in milliseconds (must be > 0).
        :param source_instance: Optional source provider instance identifier.
        :raises ValueError: If ``duration_ms`` is not positive or identifiers are empty.
        """
        valid_book_id = _require_non_empty_str(book_id, "book_id")
        valid_track_id = _require_non_empty_str(track_id, "track_id")
        valid_duration_ms = _require_strict_int(duration_ms, "duration_ms", minimum=1)
        valid_source = _require_optional_non_empty_str(source_instance, "source_instance")
        duration_changed = False

        def _mutate(book: BookState) -> bool:
            nonlocal duration_changed
            duration_changed = book.measured_durations_ms.get(valid_track_id) != valid_duration_ms
            source_changed = valid_source is not None and book.source_instance != valid_source
            if not duration_changed and not source_changed:
                return False
            if duration_changed:
                book.measured_durations_ms[valid_track_id] = valid_duration_ms
            if valid_source is not None:
                book.source_instance = valid_source
            return True

        await self._mutate_and_persist(valid_book_id, _mutate)
        return duration_changed

    async def record_confirmed_timeline(
        self,
        book_id: str,
        signature: str,
        *,
        source_instance: str | None = None,
    ) -> None:
        """
        Persist the confirmed library timeline signature for ``book_id``.

        :param book_id: Audiobook item identifier.
        :param signature: Deterministic digest representing the book's library timeline.
        :param source_instance: Optional source provider instance identifier.
        :raises ValueError: If ``book_id`` or ``signature`` is empty.
        """
        valid_book_id = _require_non_empty_str(book_id, "book_id")
        valid_signature = _require_non_empty_str(signature, "signature")
        valid_source = _require_optional_non_empty_str(source_instance, "source_instance")

        def _mutate(book: BookState) -> bool:
            sig_changed = book.confirmed_library_signature != valid_signature
            source_changed = valid_source is not None and book.source_instance != valid_source
            if not sig_changed and not source_changed:
                return False
            book.confirmed_library_signature = valid_signature
            if valid_source is not None:
                book.source_instance = valid_source
            return True

        await self._mutate_and_persist(valid_book_id, _mutate)

    async def record_source_bindings_signature(self, signature: str) -> None:
        """
        Persist the signature of the source bindings the library is synced with.

        :param signature: Deterministic digest of the instance's source bindings.
        :raises ValueError: If ``signature`` is empty.
        """
        valid_signature = _require_non_empty_str(signature, "signature")
        async with self._lock:
            await self._drain_inflight_write_unlocked()
            self._raise_if_closed_unlocked()
            if self._signature == valid_signature:
                return
            await asyncio.to_thread(self._path.parent.mkdir, parents=True, exist_ok=True)
            snapshot_books = _clone_books(self._books)
            payload = _serialize_state_payload(snapshot_books, valid_signature)
            self._signature = valid_signature
            await self._write_unlocked(snapshot_books, valid_signature, payload)

    async def _mutate_and_persist(
        self,
        book_id: str,
        mutator: Callable[[BookState], bool],
    ) -> None:
        """Apply ``mutator`` to ``book_id`` under lock and flush atomically if modified."""
        async with self._lock:
            # Drain any in-flight write from a cancelled caller before mutating state so the
            # snapshot serialized next always supersedes what is currently being swapped on disk.
            await self._drain_inflight_write_unlocked()
            self._raise_if_closed_unlocked()
            previous = self._books.get(book_id)
            candidate = _clone_book(previous) if previous is not None else BookState()
            if not mutator(candidate):
                return

            # Ensure parent directory exists before mutating in-memory state so cancellation
            # or OS errors during mkdir never leave unpersisted changes in ``self._books``.
            await asyncio.to_thread(self._path.parent.mkdir, parents=True, exist_ok=True)
            snapshot_books = _clone_books(self._books)
            snapshot_books[book_id] = candidate
            snapshot_signature = self._signature
            payload = _serialize_state_payload(snapshot_books, snapshot_signature)
            self._books[book_id] = _clone_book(candidate)
            await self._write_unlocked(snapshot_books, snapshot_signature, payload)

    async def _drain_inflight_write_unlocked(self) -> None:
        """Await any backgrounded shielded write from a previously cancelled caller."""
        while self._inflight_write is not None:
            inflight = self._inflight_write
            try:
                await asyncio.shield(inflight)
            except OSError:
                if not inflight.done():
                    raise
                self._rollback_to_persisted()
            finally:
                if inflight.done() and self._inflight_write is inflight:
                    self._inflight_write = None

    def _rollback_to_persisted(self) -> None:
        self._books = _clone_books(self._persisted_books)
        self._signature = self._persisted_signature

    async def _write_unlocked(
        self,
        snapshot_books: dict[str, BookState],
        snapshot_signature: str | None,
        payload: str,
    ) -> None:
        """Persist the snapshot via a single-flight shielded thread write."""
        caller_awaiting = True
        write_task = asyncio.create_task(asyncio.to_thread(_atomic_write_sync, self._path, payload))

        def _on_write_done(task: asyncio.Task[None]) -> None:
            if self._inflight_write is task:
                self._inflight_write = None
            if task.cancelled():
                self._rollback_to_persisted()
                return
            exc = task.exception()
            if exc is None:
                self._persisted_books = snapshot_books
                self._persisted_signature = snapshot_signature
                return
            self._rollback_to_persisted()
            if not caller_awaiting:
                LOGGER.error(
                    "Background state write to %s failed after caller cancellation: %s",
                    self._path,
                    exc,
                )

        write_task.add_done_callback(_on_write_done)
        self._inflight_write = write_task
        try:
            await asyncio.shield(write_task)
        except BaseException:
            caller_awaiting = False
            raise
        finally:
            if write_task.done() and self._inflight_write is write_task:
                self._inflight_write = None
