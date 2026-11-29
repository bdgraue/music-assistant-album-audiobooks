"""Unit tests for the pure audiobook resume rewind and chapter-snap engine."""

from datetime import UTC, datetime, timedelta

import pytest

from album_audiobooks.constants import RewindConfig
from album_audiobooks.rewind import (
    ResumeCalculation,
    apply_chapter_snap,
    compute_resume_position,
    select_rewind_seconds,
)


@pytest.fixture
def t0() -> datetime:
    """Return a fixed UTC reference timestamp for resume calculations."""
    return datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _cfg(  # noqa: PLR0913
    *,
    mode: str = "adaptive",
    fixed: int = 10,
    short: int = 3,
    medium: int = 10,
    long: int = 20,
    snap: bool = True,
    window: int = 5,
) -> RewindConfig:
    """Build a RewindConfig for tests."""
    return RewindConfig(
        mode=mode,
        fixed_seconds=fixed,
        short_seconds=short,
        medium_seconds=medium,
        long_seconds=long,
        snap_to_chapter_start=snap,
        chapter_snap_window_seconds=window,
    )


def test_fully_played_returns_zero_and_updated_at(t0: datetime) -> None:
    """Completed books reset to position 0 without rewind and preserve updated_at."""
    res = compute_resume_position(
        1_800_000,
        fully_played=True,
        updated_at=t0,
        now=t0 + timedelta(hours=2),
        chapter_starts_s=[0, 600],
        total_duration_s=2000,
        config=_cfg(),
    )
    assert res == ResumeCalculation(
        fully_played=True,
        resume_position_ms=0,
        timestamp=t0,
        rewound_target_ms=None,
    )


def test_rewind_off_skips_snap_and_preserves_true_position(t0: datetime) -> None:
    """Mode 'off' skips chapter snapping, preserves updated_at, and sets no rewind target."""
    res = compute_resume_position(
        603_000,
        fully_played=False,
        updated_at=t0,
        now=t0 + timedelta(minutes=5),
        chapter_starts_s=[0, 600],
        total_duration_s=2000,
        config=_cfg(mode="off", snap=True, window=10),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=603_500,
        timestamp=t0,
        rewound_target_ms=None,
    )


def test_fixed_rewind_and_strict_timestamp_bump(t0: datetime) -> None:
    """Fixed rewind subtracts configured seconds and returns the current timestamp."""
    now = t0 + timedelta(seconds=60)
    res = compute_resume_position(
        500_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0],
        total_duration_s=1000,
        config=_cfg(mode="fixed", fixed=10),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=490_500,
        timestamp=now,
        rewound_target_ms=490_000,
    )


def test_clock_skew_still_produces_strictly_newer_timestamp_when_rewound(t0: datetime) -> None:
    """Backward clock skew still emits a timestamp strictly newer than updated_at on rewind."""
    now = t0 - timedelta(seconds=5)
    res = compute_resume_position(
        500_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0],
        total_duration_s=1000,
        config=_cfg(mode="fixed", fixed=10),
    )
    assert res.timestamp == t0 + timedelta(seconds=1)
    assert res.timestamp is not None
    assert res.timestamp > t0
    assert res.rewound_target_ms == 490_000
    assert res.resume_position_ms == 490_500


@pytest.mark.parametrize(
    ("pause_age_s", "expected_s"),
    [
        (0.0, 3),
        (119.9, 3),
        (120.0, 10),
        (3599.9, 10),
        (3600.0, 20),
        (-5.0, 3),
    ],
)
def test_adaptive_pause_buckets(pause_age_s: float, expected_s: int) -> None:
    """Adaptive rewind maps pause age buckets and clamps negative clock skew to zero."""
    assert select_rewind_seconds(pause_age_s, _cfg()) == expected_s


def test_chapter_snap_crossing_backward_out_of_true_chapter_window(t0: datetime) -> None:
    """Rewinding across a chapter boundary shortly after entering snaps to that chapter start."""
    now = t0 + timedelta(seconds=300)
    res = compute_resume_position(
        603_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0, 600, 1200],
        total_duration_s=2000,
        config=_cfg(mode="fixed", fixed=10, window=5),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=600_500,
        timestamp=now,
        rewound_target_ms=600_000,
    )


def test_chapter_snap_landing_near_target_chapter_start(t0: datetime) -> None:
    """Rewinding to shortly after a chapter start snaps cleanly to that chapter start."""
    now = t0 + timedelta(minutes=5)
    res = compute_resume_position(
        614_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0, 600, 1200],
        total_duration_s=2000,
        config=_cfg(mode="fixed", fixed=10, window=5),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=600_500,
        timestamp=now,
        rewound_target_ms=600_000,
    )


def test_chapter_snap_disabled_does_not_snap(t0: datetime) -> None:
    """Disabling chapter snapping preserves the raw rewound target across chapter boundaries."""
    now = t0 + timedelta(minutes=5)
    res = compute_resume_position(
        603_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0, 600, 1200],
        total_duration_s=2000,
        config=_cfg(mode="fixed", fixed=10, snap=False, window=5),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=593_500,
        timestamp=now,
        rewound_target_ms=593_000,
    )


def test_start_of_book_clamps_to_zero_without_plus_500(t0: datetime) -> None:
    """Rewinding past the beginning clamps to 0 ms without adding the 500 ms queue_loader offset."""
    now = t0 + timedelta(minutes=5)
    res = compute_resume_position(
        2_000,
        fully_played=False,
        updated_at=t0,
        now=now,
        chapter_starts_s=[0, 600],
        total_duration_s=2000,
        config=_cfg(mode="fixed", fixed=10),
    )
    assert res == ResumeCalculation(
        fully_played=False,
        resume_position_ms=0,
        timestamp=now,
        rewound_target_ms=0,
    )


def test_end_of_book_clamps_target_seconds_before_plus_500(t0: datetime) -> None:
    """Target seconds clamp below total_duration_s before adding 500 ms so EOF seeks never hit zero bytes."""
    res_long = compute_resume_position(
        100_000,
        fully_played=False,
        updated_at=t0,
        now=t0 + timedelta(minutes=5),
        chapter_starts_s=[0],
        total_duration_s=100,
        config=_cfg(mode="off"),
    )
    assert res_long == ResumeCalculation(
        fully_played=False,
        resume_position_ms=99_500,
        timestamp=t0,
        rewound_target_ms=None,
    )

    res_one = compute_resume_position(
        1_000,
        fully_played=False,
        updated_at=t0,
        now=t0 + timedelta(minutes=5),
        chapter_starts_s=[0],
        total_duration_s=1,
        config=_cfg(mode="off"),
    )
    assert res_one == ResumeCalculation(
        fully_played=False,
        resume_position_ms=0,
        timestamp=t0,
        rewound_target_ms=None,
    )


def test_apply_chapter_snap_noop_outside_window_or_empty() -> None:
    """Chapter snap leaves targets untouched when chapters are absent, window is 0, or target is far."""
    assert apply_chapter_snap(630_000, 620_000, [0, 600_000], 5_000) == 620_000
    assert apply_chapter_snap(603_000, 593_000, [], 5_000) == 593_000
    assert apply_chapter_snap(603_000, 593_000, [0, 600_000], 0) == 593_000


def test_rewind_rejects_invalid_inputs(t0: datetime) -> None:
    """Invalid rewind mode, negative bounds, or naive datetimes fail explicitly."""
    with pytest.raises(ValueError, match="rewind mode"):
        select_rewind_seconds(10.0, _cfg(mode="invalid"))

    with pytest.raises(ValueError, match="true_position_ms"):
        compute_resume_position(
            -1,
            fully_played=False,
            updated_at=t0,
            now=t0,
            chapter_starts_s=[0],
            total_duration_s=100,
            config=_cfg(),
        )

    with pytest.raises(ValueError, match="total_duration_s"):
        compute_resume_position(
            0,
            fully_played=False,
            updated_at=t0,
            now=t0,
            chapter_starts_s=[0],
            total_duration_s=-1,
            config=_cfg(),
        )

    naive = datetime(2026, 11, 29, 12, 0)  # noqa: DTZ001 - intentional naive test input
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_resume_position(
            0,
            fully_played=False,
            updated_at=naive,
            now=t0,
            chapter_starts_s=[0],
            total_duration_s=100,
            config=_cfg(),
        )


def test_rewind_rejects_negative_seconds_and_window_and_a_naive_now(t0: datetime) -> None:
    """Negative rewind seconds, a negative snap window, and a naive ``now`` fail explicitly."""
    with pytest.raises(ValueError, match="fixed_seconds"):
        select_rewind_seconds(10.0, _cfg(mode="fixed", fixed=-1))
    for adaptive in (_cfg(short=-1), _cfg(medium=-1), _cfg(long=-1)):
        with pytest.raises(ValueError, match="adaptive rewind seconds"):
            select_rewind_seconds(10.0, adaptive)

    with pytest.raises(ValueError, match="window_ms"):
        apply_chapter_snap(603_000, 593_000, [0, 600_000], -1)
    with pytest.raises(ValueError, match="chapter_snap_window_seconds"):
        compute_resume_position(
            0,
            fully_played=False,
            updated_at=t0,
            now=t0,
            chapter_starts_s=[0],
            total_duration_s=100,
            config=_cfg(window=-1),
        )

    naive_now = datetime(2026, 11, 29, 12, 0)  # noqa: DTZ001 - intentional naive test input
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_resume_position(
            0,
            fully_played=False,
            updated_at=t0,
            now=naive_now,
            chapter_starts_s=[0],
            total_duration_s=100,
            config=_cfg(),
        )
