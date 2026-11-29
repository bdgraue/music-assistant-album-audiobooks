"""Pure resume rewind and chapter-snap math for Album Audiobooks."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from album_audiobooks.constants import (
    ADAPTIVE_LONG_THRESHOLD_SECONDS,
    ADAPTIVE_SHORT_THRESHOLD_SECONDS,
    REWIND_MODE_ADAPTIVE,
    REWIND_MODE_FIXED,
    REWIND_MODE_OFF,
    RewindConfig,
)


@dataclass(frozen=True, slots=True)
class ResumeCalculation:
    """Computed Music Assistant resume state and optional rewind anchor target."""

    fully_played: bool
    resume_position_ms: int
    timestamp: datetime | None
    rewound_target_ms: int | None


def select_rewind_seconds(pause_age_s: float, config: RewindConfig) -> int:
    """
    Return the rewind duration in seconds for the given pause age and config.

    :param pause_age_s: Elapsed seconds since playback was last recorded.
    :param config: Active rewind settings for the provider instance.
    :raises ValueError: If ``config.mode`` is unknown or a rewind duration is negative.
    """
    if config.mode == REWIND_MODE_OFF:
        return 0
    if config.mode == REWIND_MODE_FIXED:
        if config.fixed_seconds < 0:
            raise ValueError("fixed_seconds must be non-negative")
        return config.fixed_seconds
    if config.mode == REWIND_MODE_ADAPTIVE:
        if config.short_seconds < 0 or config.medium_seconds < 0 or config.long_seconds < 0:
            raise ValueError("adaptive rewind seconds must be non-negative")
        clamped_age_s = max(0.0, pause_age_s)
        if clamped_age_s < ADAPTIVE_SHORT_THRESHOLD_SECONDS:
            return config.short_seconds
        if clamped_age_s < ADAPTIVE_LONG_THRESHOLD_SECONDS:
            return config.medium_seconds
        return config.long_seconds
    raise ValueError(f"Unsupported rewind mode: {config.mode!r}")


def apply_chapter_snap(
    true_position_ms: int,
    target_ms: int,
    chapter_starts_ms: Sequence[int],
    window_ms: int,
) -> int:
    """
    Snap ``target_ms`` to a chapter start when rewinding across or near a chapter boundary.

    :param true_position_ms: True last playback position in milliseconds.
    :param target_ms: Unsnapped rewound target position in milliseconds.
    :param chapter_starts_ms: Chapter start offsets in milliseconds.
    :param window_ms: Snap tolerance window after a chapter start in milliseconds.
    :raises ValueError: If ``window_ms`` is negative.
    """
    if window_ms < 0:
        raise ValueError("window_ms must be non-negative")
    if not chapter_starts_ms or window_ms == 0:
        return target_ms

    starts = sorted(chapter_starts_ms)

    true_idx = bisect_right(starts, true_position_ms) - 1
    if true_idx >= 0:
        true_chapter_start = starts[true_idx]
        if (
            0 <= true_position_ms - true_chapter_start <= window_ms
            and target_ms < true_chapter_start
        ):
            return true_chapter_start

    target_idx = bisect_right(starts, target_ms) - 1
    if target_idx >= 0:
        target_chapter_start = starts[target_idx]
        if 0 <= target_ms - target_chapter_start <= window_ms:
            return target_chapter_start

    return target_ms


def compute_resume_position(  # noqa: PLR0913, PLR0917
    true_position_ms: int,
    fully_played: bool,  # noqa: FBT001
    updated_at: datetime,
    now: datetime,
    chapter_starts_s: Sequence[int],
    total_duration_s: int,
    config: RewindConfig,
) -> ResumeCalculation:
    """
    Compute Music Assistant's ``get_resume_position`` tuple and rewind anchor target.

    Encodes non-zero targets as ``target_s * 1000 + 500`` because MA Core's queue loader
    computes ``int((resume_position_ms - 500) / 1000)``, and bumps ``timestamp`` strictly
    past ``updated_at`` whenever rewound so MA prefers the rewound position over its playlog.

    :param true_position_ms: True last playback position in milliseconds.
    :param fully_played: Whether the audiobook has finished playing.
    :param updated_at: Timezone-aware UTC timestamp when ``true_position_ms`` was recorded.
    :param now: Current timezone-aware UTC timestamp.
    :param chapter_starts_s: Chapter start offsets in whole seconds.
    :param total_duration_s: Total audiobook duration in seconds.
    :param config: Active rewind and chapter-snap configuration.
    :raises ValueError: If positions/durations/window are negative or datetimes are naive.
    """
    if true_position_ms < 0:
        raise ValueError("true_position_ms must be non-negative")
    if total_duration_s < 0:
        raise ValueError("total_duration_s must be non-negative")
    if updated_at.tzinfo is None or now.tzinfo is None:
        raise ValueError("updated_at and now must be timezone-aware datetimes")
    if config.chapter_snap_window_seconds < 0:
        raise ValueError("chapter_snap_window_seconds must be non-negative")

    if fully_played:
        return ResumeCalculation(
            fully_played=True,
            resume_position_ms=0,
            timestamp=updated_at,
            rewound_target_ms=None,
        )

    pause_age_s = max(0.0, (now - updated_at).total_seconds())
    rewind_s = select_rewind_seconds(pause_age_s, config)
    target_ms = max(0, true_position_ms - rewind_s * 1000)
    if rewind_s > 0 and config.snap_to_chapter_start:
        chapter_starts_ms = [start_s * 1000 for start_s in chapter_starts_s]
        target_ms = apply_chapter_snap(
            true_position_ms,
            target_ms,
            chapter_starts_ms,
            config.chapter_snap_window_seconds * 1000,
        )

    rewound = target_ms < true_position_ms
    max_seek_s = max(0, total_duration_s - 1) if total_duration_s > 0 else target_ms // 1000
    target_s = min(max_seek_s, target_ms // 1000)
    resume_position_ms = 0 if target_s == 0 else target_s * 1000 + 500
    timestamp = max(now, updated_at + timedelta(seconds=1)) if rewound else updated_at
    rewound_target_ms = target_ms if rewound else None

    return ResumeCalculation(
        fully_played=False,
        resume_position_ms=resume_position_ms,
        timestamp=timestamp,
        rewound_target_ms=rewound_target_ms,
    )
