"""Unit tests for the versioned atomic JSON state store."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from album_audiobooks.state import SCHEMA_VERSION, BookState, StateStore


async def test_load_missing_file_starts_empty(tmp_path: Path) -> None:
    """Missing state file initializes an empty store without creating a file."""
    path = tmp_path / "inst.json"
    store = StateStore(path)
    await store.load()

    assert store.get_book("a~1") is None
    assert store.get_measured_durations("a~1") == {}
    assert store.known_source_instances() == set()
    assert store.get_confirmed_library_signature("a~1") is None
    assert not path.exists()


async def test_atomic_roundtrip_progress_mark_unplayed_and_anchor(tmp_path: Path) -> None:
    """Progress, rewind anchors, seeking, and mark_unplayed persist atomically."""
    path = tmp_path / "nested" / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(minutes=5)
    ts3 = ts2 + timedelta(minutes=5)
    ts4 = ts3 + timedelta(minutes=5)
    ts5 = ts4 + timedelta(minutes=5)

    store = StateStore(path)
    await store.load()
    await store.record_measured_duration("t~1", "trk1", 241_380, source_instance="tidal--a")
    await store.record_confirmed_timeline("t~1", "sig1")
    await store.record_progress("t~1", 500_000, False, ts1, source_instance="tidal--a")  # noqa: FBT003
    await store.record_rewind_anchor("t~1", 500_000, 490_000)

    reloaded = StateStore(path)
    await reloaded.load()
    assert reloaded.get_book("t~1") == BookState(
        true_position_ms=500_000,
        fully_played=False,
        updated_at=ts1,
        rewind_anchor_ms=500_000,
        rewind_target_ms=490_000,
        source_instance="tidal--a",
        confirmed_library_signature="sig1",
        measured_durations_ms={"trk1": 241_380},
    )

    # Pausing inside the rewind overlap window preserves true position and anchor.
    await store.record_progress("t~1", 495_000, fully_played=False, updated_at=ts2)
    paused = store.get_book("t~1")
    assert paused is not None
    assert (paused.true_position_ms, paused.rewind_anchor_ms) == (500_000, 500_000)

    # Advancing past the anchor updates true position and clears the anchor.
    await store.record_progress("t~1", 502_000, fully_played=False, updated_at=ts3)
    advanced = store.get_book("t~1")
    assert advanced is not None
    assert (advanced.true_position_ms, advanced.rewind_anchor_ms, advanced.rewind_target_ms) == (
        502_000,
        None,
        None,
    )

    # Seeking earlier than the rewind target clears the anchor and updates position.
    await store.record_rewind_anchor("t~1", 502_000, 492_000)
    await store.record_progress("t~1", 450_000, fully_played=False, updated_at=ts4)
    rewound_manual = store.get_book("t~1")
    assert rewound_manual is not None
    assert (rewound_manual.true_position_ms, rewound_manual.rewind_anchor_ms) == (450_000, None)

    # Marking unplayed resets position to 0, clears anchor, and preserves timeline/durations.
    await store.record_rewind_anchor("t~1", 450_000, 440_000)
    await store.mark_unplayed("t~1", ts5)

    after_unplayed = StateStore(path)
    await after_unplayed.load()
    assert after_unplayed.get_book("t~1") == BookState(
        true_position_ms=0,
        fully_played=False,
        updated_at=ts5,
        rewind_anchor_ms=None,
        rewind_target_ms=None,
        source_instance="tidal--a",
        confirmed_library_signature="sig1",
        measured_durations_ms={"trk1": 241_380},
    )


async def test_rewind_anchor_boundaries_and_fully_played_clear(tmp_path: Path) -> None:
    """Exact target boundary preserves anchor while completion clears it."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(seconds=10)
    ts3 = ts2 + timedelta(seconds=10)

    store = StateStore(path)
    await store.load()
    await store.record_progress("t~1", 500_000, fully_played=False, updated_at=ts1)
    await store.record_rewind_anchor("t~1", 500_000, 490_000)

    # Exact rewind target is inside [target, anchor) so anchor stays active.
    await store.record_progress("t~1", 490_000, fully_played=False, updated_at=ts2)
    at_target = store.get_book("t~1")
    assert at_target is not None
    assert at_target.true_position_ms == 500_000
    assert at_target.rewind_anchor_ms == 500_000

    # Completion clears any active rewind anchor even if reported inside the window.
    await store.record_progress("t~1", 495_000, fully_played=True, updated_at=ts3)
    finished = store.get_book("t~1")
    assert finished is not None
    assert finished.fully_played is True
    assert finished.true_position_ms == 495_000
    assert finished.rewind_anchor_ms is None
    assert finished.rewind_target_ms is None


async def test_measured_duration_without_progress_keeps_has_progress_false(
    tmp_path: Path,
) -> None:
    """Recording measured durations alone does not mark a book as having progress."""
    path = tmp_path / "inst.json"
    store = StateStore(path)
    await store.load()

    first = await store.record_measured_duration(
        "t~1",
        "trk1",
        241_380,
        source_instance="tidal--a",
    )
    second = await store.record_measured_duration(
        "t~1",
        "trk1",
        241_380,
        source_instance="tidal--a",
    )
    assert first is True
    assert second is False

    book = store.get_book("t~1")
    assert book is not None
    assert book.has_progress is False
    assert book.true_position_ms is None
    assert book.updated_at is None
    assert store.get_measured_durations("t~1") == {"trk1": 241_380}
    assert store.known_source_instances() == {"tidal--a"}

    reloaded = StateStore(path)
    await reloaded.load()
    reloaded_book = reloaded.get_book("t~1")
    assert reloaded_book is not None
    assert reloaded_book.has_progress is False
    assert reloaded.get_measured_durations("t~1") == {"trk1": 241_380}
    assert reloaded.known_source_instances() == {"tidal--a"}


async def test_confirmed_library_signature_roundtrip(tmp_path: Path) -> None:
    """Confirmed library timeline signatures persist across reloads."""
    path = tmp_path / "inst.json"
    store = StateStore(path)
    await store.load()
    await store.record_confirmed_timeline("t~1", "sig1", source_instance="tidal--a")

    reloaded = StateStore(path)
    await reloaded.load()
    assert reloaded.get_confirmed_library_signature("t~1") == "sig1"
    assert reloaded.known_source_instances() == {"tidal--a"}


@pytest.mark.parametrize(
    "payload_text",
    [
        "{not valid json",
        json.dumps({"schema_version": 99, "books": {}}),
        json.dumps({"schema_version": True, "books": {}}),
        json.dumps({"schema_version": 1.0, "books": {}}),
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "books": {
                    "t~1": {
                        "true_position_ms": 1_000,
                        "fully_played": False,
                        "updated_at": "2026-11-29T12:00:00",
                    }
                },
            }
        ),
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "books": {
                    "t~1": {
                        "true_position_ms": True,
                        "fully_played": False,
                        "updated_at": "2026-11-29T12:00:00+00:00",
                    }
                },
            }
        ),
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "books": {
                    "t~1": {
                        "true_position_ms": 1_000,
                        "fully_played": False,
                        "updated_at": None,
                    }
                },
            }
        ),
        *(
            json.dumps({"schema_version": SCHEMA_VERSION, "books": {"t~1": book}})
            for book in (
                # an anchor without its target
                {
                    "true_position_ms": 1_000,
                    "updated_at": "2026-11-29T12:00:00+00:00",
                    "rewind_anchor_ms": 1_000,
                },
                # an anchor without a true position
                {"rewind_anchor_ms": 1_000, "rewind_target_ms": 500},
                # a target behind its anchor
                {
                    "true_position_ms": 1_000,
                    "updated_at": "2026-11-29T12:00:00+00:00",
                    "rewind_anchor_ms": 1_000,
                    "rewind_target_ms": 1_500,
                },
            )
        ),
        json.dumps(
            {"schema_version": SCHEMA_VERSION, "books": {}, "source_bindings_signature": ""}
        ),
        json.dumps({"schema_version": SCHEMA_VERSION, "books": {}, "source_bindings_signature": 5}),
    ],
)
async def test_corrupt_nested_schema_naive_timestamp_and_collision_free_backup(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    payload_text: str,
) -> None:
    """Corrupt JSON/schema files are backed up without collisions and start empty."""
    path = tmp_path / "inst.json"
    caplog.set_level(logging.ERROR)

    path.write_text(payload_text, encoding="utf-8")
    store1 = StateStore(path)
    await store1.load()
    assert store1.get_book("t~1") is None
    assert not path.exists()

    # Second corrupt file inside the same second must not overwrite the first backup.
    path.write_text(payload_text, encoding="utf-8")
    store2 = StateStore(path)
    await store2.load()
    assert store2.get_book("t~1") is None
    assert not path.exists()

    backups = sorted(tmp_path.glob("inst.json.corrupt-*"))
    assert len(backups) == 2
    assert backups[0] != backups[1]
    assert any(rec.levelno >= logging.ERROR for rec in caplog.records)


async def test_source_bindings_signature_roundtrip_and_file_without_it(tmp_path: Path) -> None:
    """A state file written before the bindings signature existed loads; the signature persists."""
    path = tmp_path / "inst.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "books": {"t~1": {"true_position_ms": None, "source_instance": "tidal--a"}},
            }
        ),
        encoding="utf-8",
    )
    store = StateStore(path)
    await store.load()
    assert store.get_source_bindings_signature() is None
    assert store.known_source_instances() == {"tidal--a"}

    await store.record_source_bindings_signature("bindings-1")
    await store.record_measured_duration("t~1", "trk1", 1_000)
    assert store.get_source_bindings_signature() == "bindings-1"

    reloaded = StateStore(path)
    await reloaded.load()
    assert reloaded.get_source_bindings_signature() == "bindings-1"
    assert reloaded.get_measured_durations("t~1") == {"trk1": 1_000}
    assert reloaded.known_source_instances() == {"tidal--a"}

    with pytest.raises(ValueError, match="signature"):
        await reloaded.record_source_bindings_signature("")
    assert reloaded.get_source_bindings_signature() == "bindings-1"


async def test_failed_source_bindings_write_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bindings signature that did not reach the disk is not reported as stored."""
    path = tmp_path / "inst.json"
    store = StateStore(path)
    await store.load()
    await store.record_source_bindings_signature("bindings-1")

    def failing_replace(_self: Path, _target: Path) -> Path:
        raise PermissionError("disk read-only")

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(PermissionError, match="disk read-only"):
        await store.record_source_bindings_signature("bindings-2")
    assert store.get_source_bindings_signature() == "bindings-1"


async def test_non_missing_os_error_propagates(tmp_path: Path) -> None:
    """Non-FileNotFoundError OS failures raise instead of resetting to empty state."""
    path = tmp_path / "inst.json"
    path.mkdir()

    store = StateStore(path)
    with pytest.raises(IsADirectoryError):
        await store.load()


async def test_cancelled_writer_wait_does_not_allow_stale_snapshot_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling an awaiting writer never allows its in-flight swap to overwrite a newer write."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(seconds=10)

    loop = asyncio.get_running_loop()
    first_entered = asyncio.Event()
    release_first = threading.Event()
    real_replace = Path.replace
    call_count = 0

    def slow_first_replace(self: Path, target: Path) -> Path:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            loop.call_soon_threadsafe(first_entered.set)
            release_first.wait(timeout=5)
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", slow_first_replace)

    store = StateStore(path)
    await store.load()

    task1 = asyncio.create_task(
        store.record_progress("t~1", 100_000, fully_played=False, updated_at=ts1)
    )
    await first_entered.wait()

    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    task2 = asyncio.create_task(
        store.record_progress("t~1", 200_000, fully_played=False, updated_at=ts2)
    )
    await asyncio.sleep(0.02)
    assert not task2.done()

    release_first.set()
    await task2

    reloaded = StateStore(path)
    await reloaded.load()
    book = reloaded.get_book("t~1")
    assert book is not None
    assert book.true_position_ms == 200_000
    assert book.updated_at == ts2
    assert [p.name for p in tmp_path.iterdir()] == ["inst.json"]


async def test_failed_write_rolls_back_in_memory_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed disk swap leaves in-memory state consistent and removes temp files."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    store = StateStore(path)
    await store.load()

    def failing_replace(_self: Path, _target: Path) -> Path:
        raise PermissionError("disk read-only")

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(PermissionError, match="disk read-only"):
        await store.record_progress("t~1", 100_000, fully_played=False, updated_at=ts1)

    assert store.get_book("t~1") is None
    assert list(tmp_path.iterdir()) == []


async def test_invalid_mutator_inputs_fail_hard(tmp_path: Path) -> None:
    """Naive timestamps, invalid durations, and inconsistent anchors raise ValueError."""
    path = tmp_path / "inst.json"
    naive_ts = datetime(2026, 11, 29, 12, 0)  # noqa: DTZ001
    utc_ts = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)

    store = StateStore(path)
    await store.load()

    with pytest.raises(ValueError, match="timezone-aware"):
        await store.record_progress("t~1", 100, fully_played=False, updated_at=naive_ts)
    with pytest.raises(ValueError, match="timezone-aware"):
        await store.mark_unplayed("t~1", naive_ts)
    with pytest.raises(TypeError, match="fully_played"):
        await store.record_progress("t~1", 100, fully_played=1, updated_at=utc_ts)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        await store.record_measured_duration("t~1", "trk1", 0)
    with pytest.raises(ValueError, match=">= 1"):
        await store.record_measured_duration("t~1", "trk1", -5)
    with pytest.raises(ValueError, match="without prior progress"):
        await store.record_rewind_anchor("t~1", 500, 400)

    await store.record_progress("t~1", 500, fully_played=False, updated_at=utc_ts)
    with pytest.raises(ValueError, match="cannot exceed"):
        await store.record_rewind_anchor("t~1", 500, 600)


async def test_corrupt_non_utf8_bytes_triggers_backup_and_empty_reset(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid UTF-8 bytes in state file are backed up as corrupt and reset store to empty."""
    path = tmp_path / "inst.json"
    bad_bytes = b"\xff\xfe\x00\x80"
    path.write_bytes(bad_bytes)
    caplog.set_level(logging.ERROR)

    store = StateStore(path)
    await store.load()

    assert store.get_book("t~1") is None
    assert not path.exists()
    backups = list(tmp_path.glob("inst.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == bad_bytes
    assert any(rec.levelno >= logging.ERROR for rec in caplog.records)


async def test_cancelled_during_mkdir_rolls_back_in_memory_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a mutator while creating parent directories leaves no phantom memory state."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(seconds=10)

    store = StateStore(path)
    await store.load()
    await store.record_progress("t~1", 100_000, fully_played=False, updated_at=ts1)

    loop = asyncio.get_running_loop()
    mkdir_entered = asyncio.Event()
    release_mkdir = threading.Event()
    real_mkdir = Path.mkdir

    def slow_mkdir(
        self: Path,
        mode: int = 0o777,
        *,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        if self == path.parent:
            loop.call_soon_threadsafe(mkdir_entered.set)
            release_mkdir.wait(timeout=5)
        real_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", slow_mkdir)

    task = asyncio.create_task(
        store.record_progress("t~2", 200_000, fully_played=False, updated_at=ts2)
    )
    await mkdir_entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release_mkdir.set()

    assert store.get_book("t~2") is None
    t1 = store.get_book("t~1")
    assert t1 is not None
    assert t1.true_position_ms == 100_000


async def test_cancelled_writer_background_os_error_rolls_back_and_allows_next_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Background OSError after caller cancellation rolls back memory and logs error."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(seconds=10)
    ts3 = ts2 + timedelta(seconds=10)

    store = StateStore(path)
    await store.load()
    await store.record_progress("t~1", 100_000, fully_played=False, updated_at=ts1)

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    real_replace = Path.replace
    fail_next = True

    def fail_once_replace(self: Path, target: Path) -> Path:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            loop.call_soon_threadsafe(entered.set)
            release.wait(timeout=5)
            raise OSError("delayed disk failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_once_replace)
    caplog.set_level(logging.ERROR)
    # The write's done callback rolls back and then logs the failure; waiting for the log
    # record waits for the rollback without depending on the runner's speed.
    write_failed = asyncio.Event()

    class _SetOnError(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.ERROR:
                write_failed.set()

    state_logger = logging.getLogger(StateStore.__module__)
    handler = _SetOnError()
    state_logger.addHandler(handler)

    task1 = asyncio.create_task(
        store.record_progress("t~1", 200_000, fully_played=False, updated_at=ts2)
    )
    await entered.wait()
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    release.set()
    try:
        await asyncio.wait_for(write_failed.wait(), timeout=5)
    finally:
        state_logger.removeHandler(handler)

    rolled_back = store.get_book("t~1")
    assert rolled_back is not None
    assert rolled_back.true_position_ms == 100_000
    assert any(rec.levelno >= logging.ERROR for rec in caplog.records)

    await store.record_progress("t~1", 300_000, fully_played=False, updated_at=ts3)
    reloaded = StateStore(path)
    await reloaded.load()
    persisted = reloaded.get_book("t~1")
    assert persisted is not None
    assert persisted.true_position_ms == 300_000


async def test_drain_clears_inflight_write_on_non_os_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-OSError in a backgrounded write never permanently wedges subsequent writes."""
    path = tmp_path / "inst.json"
    ts1 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    ts2 = ts1 + timedelta(seconds=10)
    ts3 = ts2 + timedelta(seconds=10)

    store = StateStore(path)
    await store.load()
    await store.record_progress("t~1", 100_000, fully_played=False, updated_at=ts1)

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    real_replace = Path.replace
    crash_next = True

    def crash_once_replace(self: Path, target: Path) -> Path:
        nonlocal crash_next
        if crash_next:
            crash_next = False
            loop.call_soon_threadsafe(entered.set)
            release.wait(timeout=5)
            raise RuntimeError("unexpected replace bug")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", crash_once_replace)

    task1 = asyncio.create_task(
        store.record_progress("t~1", 200_000, fully_played=False, updated_at=ts2)
    )
    await entered.wait()
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    task2 = asyncio.create_task(
        store.record_progress("t~1", 300_000, fully_played=False, updated_at=ts3)
    )
    await asyncio.sleep(0.02)
    release.set()
    with pytest.raises(RuntimeError, match="unexpected replace bug"):
        await task2

    # StateStore must remain unwedged and preserve persisted 100_000 before task3 succeeds.
    rolled_back = store.get_book("t~1")
    assert rolled_back is not None
    assert rolled_back.true_position_ms == 100_000

    await store.record_progress("t~1", 300_000, fully_played=False, updated_at=ts3)
    final = store.get_book("t~1")
    assert final is not None
    assert final.true_position_ms == 300_000
