from datetime import date

from core.dates import recent_before_after_windows, recent_year_window


def test_recent_year_window_ends_today():
    assert recent_year_window(date(2026, 12, 18)) == (date(2025, 12, 18), date(2026, 12, 18))


def test_before_after_windows_are_last_full_months_a_year_apart():
    before, after = recent_before_after_windows(date(2026, 12, 18))
    assert after == (date(2026, 9, 1), date(2026, 11, 30))
    assert before == (date(2025, 9, 1), date(2025, 11, 30))


def test_before_after_windows_cross_new_year_and_leap_day():
    before, after = recent_before_after_windows(date(2025, 3, 2))
    assert after == (date(2024, 12, 1), date(2025, 2, 28))
    assert before == (date(2023, 12, 1), date(2024, 2, 29))
