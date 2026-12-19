"""
Curated "sample analyses" for the Change Detection page: real, well-known
before/after events with AOI + date ranges pre-configured, so a visitor can
see a dramatic result in one click without first understanding AOI
selection, date ranges, or event presets.

Scene selection within each sample's date range is automatic -- asking a
first-time visitor to also pick a scene manually would defeat the point of
a "one click" sample. The pair is chosen jointly (see
core.change.select_best_pair, shared with the manual Change Detection
page's automatic pre-selection) to favor a season-matched
before/after pair, using combined cloud cover only as a tiebreaker --
picking each side's lowest-cloud scene independently (the original
approach) could pair a summer "before" with a winter "after" purely
because each happened to be the clearest scene in its own search window,
which is exactly the kind of mismatch core.change.comparability_checks
now warns about on the comparison page.

The picker lists recent (2024-2025) events first, then the earlier ones.

Coverage note: the wildfire/flood/deforestation samples in coastal,
deltaic, or storm-driven settings in the "Earlier events" group are the
most likely to hit swath-edge nodata gaps or heavy cloud cover -- see the
"Added for more reliable coverage" section below for inland, dry-climate
(or otherwise less cloud-prone) alternatives, including several flood
samples added specifically for this reason after the original
Ganges-Brahmaputra Delta monsoon-flood sample was removed for its own
unreliable coverage.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple
import math

import streamlit as st
from shapely.geometry import box, Polygon

# Reusing the existing cached STAC search rather than duplicating a second
# cache for the same underlying query.
from app.components.scene_selector import _search_sentinel2_cached
from core.change import select_best_pair


# Progressive relaxation steps tried in order until a search returns
# results. Tried first at the original date window, then -- if still
# nothing -- retried at a widened window. Event-driven searches (a flood's
# "after" date, in particular) are disproportionately likely to hit cloudy
# weather right when you most want a clear scene, so failing after a
# single strict search wastes what's often a recoverable situation.
CLOUD_COVER_STEPS = (40, 60, 80, 100)
DATE_WINDOW_EXPANSIONS_DAYS = (0, 30)


def _search_with_fallback(
    aoi_wkt: str, start: date, end: date
) -> Tuple[List[Any], Optional[int], Optional[int]]:
    """
    Search with progressively relaxed cloud-cover thresholds; if still
    empty, widen the date window symmetrically and retry the same
    relaxation sequence.

    Returns
    -------
    tuple(list, int or None, int or None)
        (items, cloud_cover_used, expansion_days_used). The latter two are
        None only when items is empty (nothing found at any relaxation
        level tried).
    """
    for expand_days in DATE_WINDOW_EXPANSIONS_DAYS:
        window_start = start - timedelta(days=expand_days)
        window_end = end + timedelta(days=expand_days)

        for cloud_pct in CLOUD_COVER_STEPS:
            items = _search_sentinel2_cached(aoi_wkt, window_start, window_end, cloud_pct)
            if items:
                return items, cloud_pct, expand_days

    return [], None, None


SAMPLE_ANALYSES: Dict[str, Dict[str, Any]] = {
    # --- Recent events (2024-2025), listed first so the picker opens on them ---
    # All four checked with scripts/check_sample_coverage.py (Dec 2026):
    # LA 98%, Aude 91%, Jasper 84%, Rio Grande do Sul 99.6% usable in both.
    "la_fires_2025": {
        "label": "Palisades & Eaton Fires — Los Angeles, CA (Jan 2025)",
        "preset": "wildfire",
        "lat": 34.12, "lon": -118.35, "width_km": 50, "height_km": 25,
        "before_range": (date(2024, 11, 15), date(2024, 12, 31)),
        "after_range": (date(2025, 2, 10), date(2025, 3, 31)),
        "description": (
            "Driven by Santa Ana winds, the Palisades and Eaton fires "
            "broke out on January 7, 2025 and together destroyed more "
            "than 16,000 structures in Pacific Palisades, Malibu and "
            "Altadena -- among the most destructive wildfires in "
            "California history. The AOI spans both burn scars, about "
            "40 km apart, with downtown Los Angeles between them. "
            "Southern California winters are mostly dry, so clear scenes "
            "on both sides are likely. The after-window starts a month "
            "after the fires: an earlier window picked a 1 February scene "
            "that was only ~71% usable alongside the before scene, while "
            "late February reaches ~98%. Also a good starting point for "
            "the recovery view."
        ),
    },
    "aude_fire_2025": {
        "label": "Aude Wildfire — Corbières, France (Aug 2025)",
        "preset": "wildfire",
        "lat": 43.05, "lon": 2.70, "width_km": 25, "height_km": 25,
        "before_range": (date(2025, 6, 1), date(2025, 7, 31)),
        "after_range": (date(2025, 8, 9), date(2025, 8, 11)),
        "description": (
            "Starting on August 5, 2025 near Ribaute, a wind-driven fire "
            "burned roughly 16,000 hectares of the Corbières hills in "
            "southern France within two days -- the country's largest "
            "wildfire in decades, during a summer of record fires across "
            "Spain and France. Mediterranean dry summer on both sides of "
            "the event. The after-window is deliberately narrow: this AOI "
            "sits on the edge of one Sentinel-2 orbit (relative orbit 51), "
            "whose scenes cover only ~30% of it but report near-zero cloud "
            "and so win the pair selection, leaving ~27% usable in both "
            "dates. Pinning the window to 11 August picks a full-coverage "
            "orbit-8 scene instead (~91% usable in both)."
        ),
    },
    "jasper_fire_2024": {
        "label": "Jasper Wildfire — Alberta, Canada (Jul 2024)",
        "preset": "wildfire",
        "lat": 52.80, "lon": -118.00, "width_km": 40, "height_km": 40,
        "before_range": (date(2024, 6, 15), date(2024, 7, 20)),
        "after_range": (date(2024, 8, 20), date(2024, 9, 30)),
        "description": (
            "The Jasper wildfire, sparked by lightning in July 2024, ran "
            "into the town of Jasper on July 24 and destroyed about a "
            "third of its buildings before burning roughly 32,000 "
            "hectares of Jasper National Park -- the park's largest fire "
            "in a century. Inland Rocky Mountain valleys; the after-window "
            "starts a month later to let the smoke clear and ends before "
            "the first lasting snow."
        ),
    },
    "rio_grande_do_sul_flood_2024": {
        "label": "Rio Grande do Sul Flooding — Porto Alegre, Brazil (May 2024)",
        "preset": "flood",
        "lat": -29.95, "lon": -51.30, "width_km": 40, "height_km": 40,
        "before_range": (date(2024, 3, 1), date(2024, 4, 25)),
        "after_range": (date(2024, 5, 5), date(2024, 5, 31)),
        "description": (
            "Weeks of extreme rain from late April 2024 sent the Jacuí "
            "and Guaíba rivers to record levels, flooding Porto Alegre, "
            "Canoas and Eldorado do Sul and displacing more than half a "
            "million people -- Brazil's worst flood disaster in decades. "
            "The water stayed for weeks over flat farmland and city "
            "alike, and a cloud-free pass on 6 May caught the flood near "
            "its peak."
        ),
    },

    # --- Earlier events ---
    "camp_fire_2018": {
        "label": "Camp Fire — Paradise, CA (Nov 2018 \u2192 Oct 2019)",
        "preset": "wildfire",
        "lat": 39.7596, "lon": -121.6219, "width_km": 25, "height_km": 25,
        "before_range": (date(2018, 9, 1), date(2018, 10, 31)),
        "after_range": (date(2019, 9, 1), date(2019, 10, 31)),
        "description": (
            "The Camp Fire ignited on November 8, 2018 and destroyed the "
            "town of Paradise, California within hours -- at the time, the "
            "deadliest and most destructive wildfire in California history. "
            "After-window moved a full year out (Sep-Oct 2019) rather than "
            "the immediate post-fire weeks. Two winter after-windows were "
            "tried first and both failed for what looks like the same "
            "underlying reason, confirmed by a third: this AOI sits in the "
            "Sierra Nevada foothills, a Mediterranean climate where "
            "Nov-Mar is the wet season -- a Jan-Feb 2019 attempt landed "
            "only 16% usable-both with genuinely high reported cloud "
            "(37%/18%), and the original Dec 2018 pick (~44% usable-both "
            "despite a low reported 0%/12%) is consistent with the same "
            "wet-season cloud sitting locally over this specific AOI even "
            "when the wider scene reports look clear -- plain seasonal "
            "weather is enough to explain both, no sensor-classification "
            "artifact needs to be invoked. Matching the after-date to the "
            "before-date's dry-season window instead (same calendar range, "
            "one year later) resolved it completely: 98.7% usable-both, "
            "0% cloud on both sides. The tradeoff is a burn scar roughly "
            "11 months old rather than a few weeks -- still clearly "
            "visible for California's most destructive wildfire on "
            "record, and the same multi-year/same-season pattern already "
            "used by the rondonia_deforestation and gran_chaco_paraguay "
            "samples below."
        ),
    },
    "kangaroo_island_2020": {
        "label": "Kangaroo Island Bushfires, Australia (Jan 2020)",
        "preset": "wildfire",
        "lat": -35.7751, "lon": 137.2131, "width_km": 60, "height_km": 60,
        "before_range": (date(2019, 11, 1), date(2019, 11, 30)),
        "after_range": (date(2020, 2, 1), date(2020, 2, 29)),
        "description": (
            "Bushfires during Australia's 2019-2020 \"Black Summer\" burned "
            "roughly half of Kangaroo Island, including large portions of "
            "Flinders Chase National Park."
        ),
    },
    "sindh_flood_2022": {
        "label": "Monsoon Flooding — Sindh, Pakistan (Jun \u2192 Sep 2022)",
        "preset": "flood",
        "lat": 26.60, "lon": 67.75, "width_km": 40, "height_km": 40,
        "before_range": (date(2022, 5, 1), date(2022, 6, 30)),
        "after_range": (date(2022, 9, 1), date(2022, 9, 30)),
        # Sentinel-1 passes on one descending track: pre-monsoon baseline
        # and 30 August, near the flood's peak extent.
        "radar_dates": (date(2022, 6, 19), date(2022, 8, 30)),
        "description": (
            "Record monsoon rain in summer 2022 put roughly a third of "
            "Pakistan under water. Around Dadu and Manchar Lake in Sindh, "
            "the Indus floodplain stayed flooded for weeks as water spread "
            "across flat farmland. Monsoon cloud often hides the peak from "
            "optical satellites, so this sample leans on the Sentinel-1 "
            "radar map, opened at the 30 August pass. Open water over "
            "fields is radar's best case, unlike urban flooding such as "
            "Hurricane Harvey's in Houston, which this sample replaced."
        ),
    },
    "rondonia_deforestation": {
        "label": "Amazon Deforestation — Rondônia, Brazil (2019-2025)",
        "preset": "logging",
        "lat": -10.83, "lon": -62.90, "width_km": 40, "height_km": 40,
        "before_range": (date(2019, 6, 1), date(2019, 7, 31)),
        "after_range": (date(2025, 6, 1), date(2025, 7, 31)),
        "description": (
            "Rondônia sits on Brazil's \"arc of deforestation\" -- one of "
            "the most actively cleared regions of the Amazon, driven "
            "largely by cattle ranching and agricultural expansion. "
            "Comparing dry-season imagery six years apart makes gradual "
            "clearing visible in a way a single before/after pair usually "
            "can't. After-window moved from 2023 to 2025 for a longer, "
            "more current span."
        ),
    },

    # --- Added for more reliable coverage ---
    # The four earlier-event samples above are all coastal, deltaic, or storm-driven --
    # exactly the geography/weather combinations most likely to hit swath-
    # edge nodata gaps or heavy cloud cover. The seven below are
    # deliberately inland and dry-climate (or otherwise less cloud-prone)
    # instead -- Mediterranean, semi-arid, desert, or continental --
    # where fully-covered, cloud-free Sentinel-2 scenes are much easier to
    # come by. This includes three flood samples added specifically to
    # replace the original Ganges-Brahmaputra Delta monsoon-flood sample,
    # which was removed after its actual coverage (checked pixel-by-pixel
    # via core.change.coverage_overlap once loaded) turned out to be far
    # too low for a usable comparison -- exactly the coastal/deltaic/
    # monsoon risk this section exists to avoid.
    "dixie_fire_2021": {
        "label": "Dixie Fire — Plumas County, CA (Jul-Oct 2021)",
        "preset": "wildfire",
        "lat": 40.1401, "lon": -120.9438, "width_km": 45, "height_km": 45,
        "before_range": (date(2021, 5, 1), date(2021, 6, 30)),
        "after_range": (date(2021, 10, 1), date(2021, 11, 15)),
        "description": (
            "The Dixie Fire burned nearly 1,000,000 acres across Northern "
            "California's interior Sierra Nevada foothills between July and "
            "October 2021, destroying the town of Greenville -- at the "
            "time, the second-largest single wildfire in California "
            "history. Inland forested mountains with a dry Mediterranean "
            "summer climate, so both dates should have clear, well-covered "
            "scenes."
        ),
    },
    "mati_greece_2018": {
        "label": "Mati Wildfire, Greece (Jul 2018)",
        "preset": "wildfire",
        "lat": 38.0000, "lon": 24.0000, "width_km": 20, "height_km": 20,
        "before_range": (date(2018, 5, 1), date(2018, 6, 30)),
        "after_range": (date(2018, 8, 1), date(2018, 9, 15)),
        "description": (
            "A fast-moving wildfire struck the coastal town of Mati, near "
            "Athens, on July 23, 2018 -- one of the deadliest wildfires in "
            "modern Greek history. Mediterranean dry-summer climate makes "
            "clear scenes easy to find on both sides of the event."
        ),
    },
    "lake_mead_drought": {
        "label": "Lake Mead Water Level Decline, USA (2018-2022)",
        "preset": "flood",
        "lat": 36.0000, "lon": -114.7000, "width_km": 45, "height_km": 45,
        "before_range": (date(2018, 6, 1), date(2018, 7, 31)),
        "after_range": (date(2022, 6, 1), date(2022, 7, 31)),
        "description": (
            "A prolonged Southwest US drought pushed Lake Mead -- the "
            "country's largest reservoir by volume -- to its lowest water "
            "levels since it was first filled, exposing a dramatic "
            "\"bathtub ring\" around the shoreline. Uses the flood preset's "
            "\"Water Loss (Recession)\" class rather than new water. Desert "
            "climate: this is about as reliably cloud-free as Sentinel-2 "
            "imagery gets."
        ),
    },
    "gran_chaco_paraguay": {
        "label": "Gran Chaco Deforestation, Paraguay (2018-2025)",
        "preset": "logging",
        "lat": -22.3000, "lon": -60.3000, "width_km": 45, "height_km": 45,
        "before_range": (date(2018, 6, 1), date(2018, 8, 31)),
        "after_range": (date(2025, 6, 1), date(2025, 8, 31)),
        "description": (
            "Paraguay's Gran Chaco is one of the fastest-deforesting regions "
            "in the world, cleared largely for cattle ranching. Unlike "
            "humid Amazon rainforest, the Chaco is semi-arid tropical dry "
            "forest, with markedly less persistent cloud cover -- a better "
            "bet for consistently clean scenes than the Rondônia sample "
            "above. After-window moved from 2022 to 2025 to show the "
            "clearing up to the present."
        ),
    },
    "missouri_river_flood_2019": {
        "label": "Missouri River Flooding — Nebraska/Iowa, USA (Mar 2019)",
        "preset": "flood",
        "lat": 40.6708, "lon": -95.8608, "width_km": 45, "height_km": 45,
        "before_range": (date(2018, 9, 1), date(2018, 10, 31)),
        "after_range": (date(2019, 3, 15), date(2019, 4, 15)),
        # Sentinel-1 passes nearest the fall baseline and the 18 March peak.
        "radar_dates": (date(2018, 10, 1), date(2019, 3, 18)),
        "description": (
            "A mid-March 2019 \"bomb cyclone\" dropped heavy rain onto "
            "already-frozen, snow-covered ground across Nebraska and Iowa, "
            "triggering catastrophic, fast-moving flooding along the "
            "Missouri River -- among the costliest U.S. flood events on "
            "record at the time. Before-window moved to fall 2018 (post-"
            "harvest, pre-snow) rather than Jan-Feb 2019 -- an earlier "
            "coverage check found the original before-window was itself "
            "snow-covered, which Sentinel-2's own classification correctly "
            "flags as unusable (same as cloud), not a bug, but it meant "
            "almost the entire AOI was excluded on the before side. The "
            "wider seasonal gap to the after-window is a deliberate "
            "tradeoff to get a real, snow-free baseline."
        ),
    },
    "murray_darling_flood_2022": {
        "label": "Murray-Darling Basin Flooding — Central West NSW, Australia (Nov 2022)",
        "preset": "flood",
        "lat": -33.3833, "lon": 148.0000, "width_km": 45, "height_km": 45,
        "before_range": (date(2022, 3, 1), date(2022, 5, 31)),
        "after_range": (date(2022, 11, 1), date(2022, 11, 30)),
        "description": (
            "Repeated La Ni\u00f1a-driven rainfall through 2022 pushed the "
            "Lachlan and wider Murray-Darling river system to record "
            "levels, flooding towns across central west New South Wales "
            "in November 2022. KNOWN COVERAGE LIMITATION: this AOI "
            "position appears to sit somewhere multiple Sentinel-2 tiles' "
            "edges meet. core.load.load_scene's multi-tile mosaicking "
            "fixes the tiling gap for every other sample in this file, "
            "but here it plateaus around ~59% before-side coverage even "
            "after using the same-date companion tiles it finds -- a "
            "genuine data-availability ceiling at this specific location "
            "on the dates tried, not a cloud or date-selection problem "
            "(the after side does reach full coverage; the mismatch is "
            "specifically the before side's tile geometry). Widening the "
            "before-window (already tried, Mar-May) didn't change this, "
            "since the limitation is geometric, not seasonal. Worth "
            "trying check_sample_coverage.py's --before-start/--before-"
            "end override flags to hunt for a date where more/different "
            "companion tiles happen to be available, or recentering the "
            "AOI slightly to sit further from whatever tile junction this "
            "is -- neither attempted yet."
        ),
    },
    "pantanal_flood_pulse": {
        "label": "Pantanal Seasonal Flood Pulse, Brazil (Dry \u2192 Wet Season)",
        "preset": "flood",
        "lat": -17.7000, "lon": -57.6000, "width_km": 45, "height_km": 45,
        "before_range": (date(2021, 8, 1), date(2021, 9, 30)),
        "after_range": (date(2022, 1, 15), date(2022, 4, 15)),
        "description": (
            "The Pantanal, the world's largest tropical wetland, floods "
            "predictably every year as its rivers overflow during the wet "
            "season -- a natural, recurring \"flood pulse\" rather than a "
            "single disaster event, similar in spirit to the Bangladesh "
            "sample that was removed but in a tropical-savanna climate "
            "rather than a full monsoon delta, which keeps cloud cover "
            "considerably more manageable. After-window widened to three "
            "months (was six weeks) -- an earlier coverage check found "
            "real wet-season cloud over roughly a third of the AOI in the "
            "narrower window; wet season is inherently the harder half of "
            "this comparison to keep clear, so the wider window trades a "
            "looser seasonal match for more candidate dates to find one."
        ),
    },
}



def _build_aoi(lat: float, lon: float, width_km: float, height_km: float) -> Polygon:
    dlat = (height_km / 2) / 111.0
    dlon = (width_km / 2) / (111.0 * abs(math.cos(math.radians(lat))))
    return box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _run_sample_analysis(key: str) -> None:
    """
    Populate session_state for a sample analysis: AOI, event preset,
    before/after date ranges, and an automatically-selected scene pair
    (see core.change.select_best_pair) for each date range.

    Caller is responsible for calling st.rerun() immediately afterward, so
    that the date_input / selectbox widgets on the page -- which read their
    initial value from session_state[key] if already present -- pick up
    these new values on the next run instead of their hardcoded defaults.
    """
    sample = SAMPLE_ANALYSES[key]

    aoi = _build_aoi(sample["lat"], sample["lon"], sample["width_km"], sample["height_km"])
    st.session_state["aoi"] = aoi
    st.session_state["aoi_label"] = sample["label"]
    st.session_state["change_preset"] = sample["preset"]

    before_start, before_end = sample["before_range"]
    after_start, after_end = sample["after_range"]
    st.session_state["before_start_date"] = before_start
    st.session_state["before_end_date"] = before_end
    st.session_state["after_start_date"] = after_start
    st.session_state["after_end_date"] = after_end

    with st.spinner("Finding before/after scenes for this sample..."):
        before_items, before_cloud, before_expand = _search_with_fallback(
            aoi.wkt, before_start, before_end
        )
        after_items, after_cloud, after_expand = _search_with_fallback(
            aoi.wkt, after_start, after_end
        )

    st.session_state["before_stac_items"] = before_items
    st.session_state["after_stac_items"] = after_items

    if not before_items or not after_items:
        missing = []
        if not before_items:
            missing.append("before")
        if not after_items:
            missing.append("after")
        st.session_state["sample_analysis_error"] = (
            f"Couldn't find any scenes for the {', '.join(missing)} window(s), "
            "even after relaxing the cloud-cover filter and widening the date "
            "range. Try picking scenes manually below with a looser cloud "
            "cover slider, or run the sample again later."
        )
        st.session_state.pop("before_stac_item", None)
        st.session_state.pop("after_stac_item", None)
        return

    best_before, best_after = select_best_pair(before_items, after_items)
    st.session_state["before_stac_item"] = best_before
    st.session_state["after_stac_item"] = best_after
    st.session_state["sample_analysis_error"] = None
    # Flood samples can open the radar map at the flood peak, which cloud
    # often keeps the optical scenes away from. Tied to this pair only.
    st.session_state["sample_radar_dates"] = (
        {"pair": f"{best_before.id}_{best_after.id}", "dates": sample["radar_dates"]}
        if "radar_dates" in sample else None
    )

    # Let the user know if either side needed relaxed cloud cover or a
    # widened window -- worth knowing, since a heavily relaxed cloud filter
    # can mean a noticeably cloudier scene than the default 40% would give.
    # Note this reflects what the SEARCH needed to return any results at
    # all, not the cloud cover of the specific pair ultimately chosen --
    # any comparability concerns about the chosen pair itself (seasonal
    # distance, UTM/tile/platform) surface separately via
    # core.change.comparability_checks on the comparison page below.
    notes = []
    if before_cloud > 40 or before_expand > 0:
        notes.append(
            f"Before: used cloud cover < {before_cloud}%"
            + (f", widened by {before_expand} days" if before_expand else "")
        )
    if after_cloud > 40 or after_expand > 0:
        notes.append(
            f"After: used cloud cover < {after_cloud}%"
            + (f", widened by {after_expand} days" if after_expand else "")
        )
    st.session_state["sample_analysis_relaxation_note"] = "; ".join(notes) if notes else None


def sample_analysis_picker() -> None:
    """
    Render the "Try a Sample Analysis" section: a picker plus a button that
    runs _run_sample_analysis and reruns the page so every downstream
    widget (event type, date ranges, scene pickers, comparison) reflects
    the choice immediately.
    """
    st.subheader("Try a Sample Analysis")
    st.caption(
        "Real, well-documented before/after events, pre-configured end to "
        "end -- AOI, dates, and event type all set automatically. The "
        "before/after scene pair is chosen to be seasonally matched, "
        "not just individually low-cloud."
    )

    options = ["-- Select a sample --"] + list(SAMPLE_ANALYSES.keys())
    choice = st.selectbox(
        "Sample event",
        options=options,
        format_func=lambda k: SAMPLE_ANALYSES[k]["label"] if k in SAMPLE_ANALYSES else k,
        key="sample_analysis_choice",
    )

    if choice in SAMPLE_ANALYSES:
        st.caption(SAMPLE_ANALYSES[choice]["description"])
        if st.button("Run this analysis", key="run_sample_analysis"):
            _run_sample_analysis(choice)
            st.rerun()

    error = st.session_state.get("sample_analysis_error")
    if error:
        st.warning(error)

    note = st.session_state.get("sample_analysis_relaxation_note")
    if note:
        st.info(f"Note: the strict search was empty, so this used a fallback. {note}")
