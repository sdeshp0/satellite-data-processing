import pytest
from rasterio.windows import Window

import core.load as load
from tests.conftest import make_item


def test_fresh_signed_href_drops_existing_token(monkeypatch):
    seen = []
    monkeypatch.setattr(load.pc, "sign", lambda href: seen.append(href) or href + "?st=new")
    stale = "https://acct.blob.core.windows.net/c/B04.tif?st=old&se=old&sp=r&sig=x"
    assert load._fresh_signed_href(stale) == "https://acct.blob.core.windows.net/c/B04.tif?st=new"
    assert seen == ["https://acct.blob.core.windows.net/c/B04.tif"]


def test_fresh_signed_href_unsigned_href():
    # A non-blob URL is returned unchanged by pc.sign, so no network call.
    assert load._fresh_signed_href("https://example.com/a.tif") == "https://example.com/a.tif"


def test_boa_offset_by_processing_baseline():
    assert load._boa_offset_for_item(make_item("a", "2023-06-01", **{"s2:processing_baseline": "05.09"})) == -1000.0
    assert load._boa_offset_for_item(make_item("b", "2020-06-01", **{"s2:processing_baseline": "02.14"})) == 0.0
    assert load._boa_offset_for_item(make_item("c", "2020-06-01")) == 0.0
    assert load._boa_offset_for_item(make_item("d", "2020-06-01", **{"s2:processing_baseline": "n/a"})) == 0.0


def test_geometric_validity_mask_partial_overlap():
    # Window hangs 50% off the left edge of the source.
    window = Window(-10, 0, 20, 10)
    overlap = Window(0, 0, 10, 10)
    mask = load._geometric_validity_mask(window, overlap, (5, 10))
    assert mask.shape == (5, 10)
    assert not mask[:, :5].any()
    assert mask[:, 5:].all()


def test_geometric_validity_mask_no_overlap():
    mask = load._geometric_validity_mask(Window(0, 0, 10, 10), Window(0, 0, 0, 0), (4, 4))
    assert not mask.any()


def test_mosaic_fill_from_neighbouring_utm_zone_stays_in_range():
    # A companion tile in the next UTM zone sits rotated against the
    # primary's grid; pixels it doesn't cover must not be filled with the
    # reprojection's integer nodata (e.g. -2147483648).
    import numpy as np
    from pyproj import Transformer
    from rasterio.enums import Resampling

    from tests.conftest import make_da

    x16, y16 = Transformer.from_crs(4326, 32616, always_xy=True).transform(-90.15, 30.0)
    x15, y15 = Transformer.from_crs(4326, 32615, always_xy=True).transform(-90.15, 30.0)
    primary_valid = np.zeros((200, 200), bool)
    primary_valid[:, 100:] = True
    for dtype in ("int32", "uint16"):
        primary = make_da(np.full((200, 200), 500, dtype=dtype), res=100.0,
                          origin=(x16 - 10000, y16 + 10000), crs="EPSG:32616")
        companion = make_da(np.full((200, 200), 700, dtype=dtype), res=100.0,
                            origin=(x15 - 10000, y15 + 10000), crs="EPSG:32615")
        merged, valid = load._mosaic_fill(primary, primary_valid, companion, np.ones((200, 200), bool),
                                          Resampling.bilinear)
        assert merged.dtype == primary.dtype
        assert set(np.unique(merged.values[valid])) <= {500, 700}
        assert valid[:, :100].mean() > 0.9


def test_read_band_counts_swath_edge_nodata_as_uncovered(tmp_path, monkeypatch):
    # A tile whose left 60% is Sentinel-2's DN-0 no-data fill (outside the
    # swath) must report ~40% coverage, not 100% from its extent alone.
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import box

    data = np.full((100, 100), 1500, dtype="uint16")
    data[:, :60] = 0
    path = tmp_path / "B04.tif"
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100, count=1, dtype="uint16",
                       crs="EPSG:32631", transform=from_origin(500_000, 4_800_000, 10, 10)) as dst:
        dst.write(data, 1)

    monkeypatch.setattr(load, "_fresh_signed_href", lambda href: href)
    to_ll = Transformer.from_crs(32631, 4326, always_xy=True).transform
    (x0, y0), (x1, y1) = to_ll(500_050, 4_799_050), to_ll(500_950, 4_799_950)
    _, da, fraction, valid = load._read_band("red", str(path), box(x0, y0, x1, y1), None, offset=-1000.0)

    assert 0.3 < fraction < 0.5
    assert fraction == pytest.approx(valid.mean())
    assert not valid[:, :40].any() and valid[:, -30:].all()
