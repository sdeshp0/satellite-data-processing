"""
Default date windows for the app's date pickers.

The defaults are worked out from today's date, not fixed years, so the
pickers keep opening on recent imagery instead of drifting further into
the past every year.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional, Tuple

# First Sentinel-2 imagery (Sentinel-2A launched 23 June 2015). Searching
# earlier than this can never return a scene, so the pickers stop here.
SENTINEL2_FIRST_DATE = date(2015, 6, 23)


def _today(today: Optional[date]) -> date:
    return today or date.today()


def _add_months(d: date, months: int) -> date:
    """First day of the month `months` away from d's month."""
    index = d.year * 12 + (d.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def recent_year_window(today: Optional[date] = None) -> Tuple[date, date]:
    """The last twelve months, ending today."""
    end = _today(today)
    return end - timedelta(days=365), end


def recent_before_after_windows(
    today: Optional[date] = None, months: int = 3
) -> Tuple[Tuple[date, date], Tuple[date, date]]:
    """
    Season-matched before/after windows for change detection.

    After is the last `months` full calendar months; before is the same
    months one year earlier, so the default pair compares like seasons
    (the comparability checks warn when it doesn't).
    """
    first_of_this_month = _add_months(_today(today), 0)
    after_start = _add_months(first_of_this_month, -months)
    after_end = first_of_this_month - timedelta(days=1)
    before_start = date(after_start.year - 1, after_start.month, 1)
    before_end = _add_months(before_start, months) - timedelta(days=1)
    return (before_start, before_end), (after_start, after_end)
