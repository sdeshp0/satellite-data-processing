from datetime import date

import numpy as np
import pytest

from core import change
from tests.conftest import make_da, make_item


def test_day_of_year_distance_wraps_year_end():
    assert change.day_of_year_distance(date(2020, 12, 30), date(2021, 1, 2)) <= 5
    assert change.day_of_year_distance(date(2020, 6, 1), date(2023, 6, 1)) <= 1


def test_compute_delta_direction():
    before, after = np.array([0.5]), np.array([0.2])
    assert change.compute_delta(before, after)[0] == pytest.approx(-0.3)
    assert change.compute_delta(before, after, "pre_minus_post")[0] == pytest.approx(0.3)


@pytest.mark.parametrize("dnbr, code", [(-0.5, 0), (-0.2, 1), (0.0, 2), (0.2, 3), (0.3, 4), (0.5, 5), (0.9, 6)])
def test_classify_dnbr_bins(dnbr, code):
    assert change.classify_dnbr(np.array([0.6]), np.array([0.6 - dnbr]))[0] == code


def test_classify_water_change():
    before = np.array([-0.2, 0.3, -0.2, 0.3, np.nan])
    after = np.array([-0.2, 0.3, 0.3, -0.2, 0.3])
    assert change.classify_water_change(before, after).tolist() == [0, 1, 2, 3, -1]


def test_classify_vegetation_loss():
    before = np.array([0.1, 0.6, 0.6, 0.1])
    after = np.array([0.1, 0.6, 0.1, 0.6])
    assert change.classify_vegetation_loss(before, after).tolist() == [0, 1, 2, 3]


def test_classify_statistical_flags_outliers():
    after = np.zeros(100)
    after[0], after[1] = 5.0, -5.0
    codes = change.classify_statistical(np.zeros(100), after)
    assert codes[0] == 1 and codes[1] == 2
    assert (codes[2:] == 0).all()


def test_coverage_overlap_four_way():
    before = make_da(np.array([[4, 4], [0, 9]], dtype="uint8"))
    after = make_da(np.array([[4, 0], [4, 8]], dtype="uint8"))
    codes, pct = change.coverage_overlap(before, after)
    assert codes.tolist() == [
        [change.COVERAGE_BOTH_CODE, change.COVERAGE_BEFORE_ONLY_CODE],
        [change.COVERAGE_AFTER_ONLY_CODE, change.COVERAGE_NEITHER_CODE],
    ]
    assert pct == {"both": 25.0, "before_only": 25.0, "after_only": 25.0, "neither": 25.0}


def test_select_best_pair_prefers_clear_pair_over_season_match():
    cloudy_same_season = make_item("b1", "2020-07-01", cloud=60)
    clear_off_season = make_item("b2", "2020-04-01", cloud=5)
    after = make_item("a1", "2021-07-01", cloud=5)
    assert change.select_best_pair([cloudy_same_season, clear_off_season], [after]) == (clear_off_season, after)


def test_select_best_pair_prefers_season_among_clear_pairs():
    near = make_item("b1", "2020-07-05", cloud=10)
    far = make_item("b2", "2020-01-05", cloud=2)
    after = make_item("a1", "2021-07-01", cloud=10)
    assert change.select_best_pair([far, near], [after]) == (near, after)


def test_select_best_pair_respects_coverage_but_never_returns_nothing():
    low_cov = make_item("b1", "2020-07-01", nodata_pct=80)
    full_cov = make_item("b2", "2020-07-10", nodata_pct=0, cloud=25)
    after = make_item("a1", "2021-07-01")
    assert change.select_best_pair([low_cov, full_cov], [after])[0] is full_cov
    assert change.select_best_pair([low_cov], [after])[0] is low_cov
    assert change.select_best_pair([], [after]) is None


def test_pixel_area_ha_from_transform():
    assert change.pixel_area_ha(make_da(np.zeros((2, 2)), res=10.0)) == pytest.approx(0.01)
    assert change.pixel_area_ha(make_da(np.zeros((2, 2)), res=20.0)) == pytest.approx(0.04)


@pytest.mark.parametrize("ha, text", [(0.25, "0.2 ha"), (4120.4, "4,120 ha"), (25_000, "250 km²")])
def test_format_area(ha, text):
    assert change.format_area(ha) == text


def test_class_breakdown_adds_area_column():
    codes = np.array([0, 0, 1, 2, -1])
    df = change.class_breakdown(codes, change.STAT_LABELS, pixel_area_ha=0.4)
    assert list(df.columns) == ["Class", "Pixels", "Area (ha)", "Percent"]
    assert df["Area (ha)"].tolist() == pytest.approx([0.8, 0.4, 0.4])
    assert "Area (ha)" not in change.class_breakdown(codes, change.STAT_LABELS).columns


def test_change_area_summary_excludes_masked_pixels():
    codes = np.array([[0, 1, 2, -1], [1, 1, -1, -1]])
    area = change.change_area_summary(codes, baseline_codes=[0, 1], pixel_area_ha=0.04)
    assert area.window_ha == pytest.approx(0.32)
    assert area.analysed_ha == pytest.approx(0.20)
    assert area.changed_ha == pytest.approx(0.04)
    assert area.changed_pct == 20.0
    assert area.analysed_pct == 62.5


def test_change_area_summary_all_masked():
    area = change.change_area_summary(np.full((2, 2), -1), [0], 0.01)
    assert area.analysed_ha == 0 and area.changed_ha == 0 and area.changed_pct == 0.0


# --- AOI footprint coverage (swath-edge scenes) ------------------------------

from shapely.geometry import box, mapping  # noqa: E402

AOI = box(0.0, 0.0, 1.0, 1.0)
FULL = mapping(box(-1.0, -1.0, 2.0, 2.0))
LEFT_THIRD = mapping(box(-1.0, -1.0, 0.3, 2.0))   # swath edge: 30% of the AOI
RIGHT_PART = mapping(box(0.3, -1.0, 2.0, 2.0))


def test_aoi_footprint_coverage_pct():
    assert change.aoi_footprint_coverage_pct(make_item("a", "2025-08-12", geometry=FULL), AOI) == pytest.approx(100.0)
    assert change.aoi_footprint_coverage_pct(make_item("b", "2025-08-12", geometry=LEFT_THIRD), AOI) == pytest.approx(30.0)
    assert change.aoi_footprint_coverage_pct(make_item("c", "2025-08-12"), AOI) is None
    assert change.aoi_footprint_coverage_pct(make_item("d", "2025-08-12", geometry=FULL), None) is None


def test_aoi_footprint_coverage_counts_same_pass_tiles_only():
    left = make_item("l", "2025-08-12", geometry=LEFT_THIRD, platform="Sentinel-2A")
    right_same = make_item("r1", "2025-08-12", geometry=RIGHT_PART, platform="Sentinel-2A")
    right_other_day = make_item("r2", "2025-08-14", geometry=RIGHT_PART, platform="Sentinel-2A")
    assert change.aoi_footprint_coverage_pct(left, AOI, [left, right_same]) == pytest.approx(100.0)
    assert change.aoi_footprint_coverage_pct(left, AOI, [left, right_other_day]) == pytest.approx(30.0)


def test_select_best_pair_skips_clear_swath_edge_scene():
    # The Aude case: a ~0%-cloud scene covering 30% of the AOI used to win
    # on cloud alone over a full-coverage scene with some cloud.
    before = make_item("b", "2025-07-15", cloud=2, geometry=FULL)
    edge = make_item("a_edge", "2025-08-12", cloud=0, nodata_pct=41, geometry=LEFT_THIRD)
    full = make_item("a_full", "2025-08-25", cloud=12, geometry=FULL)
    assert change.select_best_pair([before], [edge, full]) == (before, edge)  # no AOI: old behaviour
    assert change.select_best_pair([before], [edge, full], aoi=AOI) == (before, full)


def test_select_best_pair_aoi_coverage_falls_back_to_best_available():
    before = make_item("b", "2025-07-15", geometry=FULL)
    third = make_item("a1", "2025-08-17", cloud=0, geometry=LEFT_THIRD)
    most = make_item("a2", "2025-08-20", cloud=20, geometry=mapping(box(-1.0, -1.0, 0.7, 2.0)))
    assert change.select_best_pair([before], [third, most], aoi=AOI) == (before, most)
    assert change.select_best_pair([before], [third], aoi=AOI) == (before, third)


def test_select_best_pair_prefers_tile_covering_aoi_alone():
    # Two tiles from one pass: together they cover the AOI, but only one
    # does on its own -- picking it avoids a mosaic.
    before = make_item("b", "2024-12-18", geometry=FULL, tile="11SKT")
    sliver = make_item("a_sliver", "2025-02-21", cloud=0, tile="11SMT", geometry=LEFT_THIRD, platform="Sentinel-2C")
    whole = make_item("a_whole", "2025-02-21", cloud=0, tile="11SLT", geometry=FULL, platform="Sentinel-2C")
    assert change.select_best_pair([before], [sliver, whole], aoi=AOI) == (before, whole)
    assert change.select_best_pair([before], [whole, sliver], aoi=AOI) == (before, whole)
