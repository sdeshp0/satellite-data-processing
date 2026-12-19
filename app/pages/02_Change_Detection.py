"""
Change Detection page.

Workflow:
1. AOI comes from the home page (session_state["aoi"]).
2. Sidebar: choose an event type (auto-configures index + methodology),
   then search for a "before" and "after" scene independently.
3. Main: pick one scene from each set, then view the before/after
   comparison -- RGB pair, delta map, classification map, and stats.
"""

from __future__ import annotations

import os
import sys
from datetime import date
import streamlit as st

# --- Ensure project root is on sys.path ---
# Home.py does this too, but a visitor can land directly on this
# page's URL (bookmark, shared link, fresh tab) without Home.py
# having run first in that process -- without this, that hits
# "ModuleNotFoundError: No module named 'app'".
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from core.dates import SENTINEL2_FIRST_DATE, recent_before_after_windows
from app.components.aoi_selector import render_aoi_preview
from app.components.scene_selector import scene_selector, scene_picker
from app.components.change_display import change_display, ALL_INDEX_NAMES
from app.components.sample_analyses import sample_analysis_picker
from core.change import EVENT_PRESETS, select_best_pair

st.title("Change Detection")

# --- Sample analyses: works even without a prior AOI selection, since it
# sets its own AOI/dates/preset and reruns the page once done. Placed
# before the "AOI required" check below so this is a true one-click entry
# point, not something gated behind first visiting the home page. ---
sample_analysis_picker()
st.divider()

# --- Require AOI (either just set by a sample analysis, or from the home page) ---
if "aoi" not in st.session_state:
    st.info("Select a sample analysis above, or choose an AOI on the home page.")
    st.stop()

aoi = st.session_state["aoi"]
aoi_label = st.session_state.get("aoi_label", "Unknown location")

# --- Sidebar: event type + before/after search controls ---
with st.sidebar:
    st.subheader("Event Type")
    preset_key = st.selectbox(
        "What kind of change are you looking for?",
        options=list(EVENT_PRESETS.keys()),
        format_func=lambda k: EVENT_PRESETS[k]["label"],
        key="change_preset",
    )
    st.caption(EVENT_PRESETS[preset_key]["methodology"])

    # Only relevant for the Custom preset (every other preset has its own
    # fixed index) -- placed right here, next to the choice that makes it
    # relevant, rather than in the main body below where change_display
    # used to render it. change_display reads this value back via
    # session_state (key "change_custom_index") instead of rendering the
    # widget itself.
    if EVENT_PRESETS[preset_key]["index"] is None:
        st.selectbox(
            "Index to compare",
            options=ALL_INDEX_NAMES,
            index=0,
            key="change_custom_index",
            help="Which of the 8 spectral indices to difference for the Custom preset.",
        )

    default_before, default_after = recent_before_after_windows()

    st.divider()
    st.subheader("Before")
    st.caption(f"AOI: {aoi_label}")
    before_start = st.date_input(
        "Start date", value=default_before[0], key="before_start_date",
        min_value=SENTINEL2_FIRST_DATE, max_value=date.today(),
    )
    before_end = st.date_input(
        "End date", value=default_before[1], key="before_end_date",
        min_value=SENTINEL2_FIRST_DATE, max_value=date.today(),
    )
    if before_start > before_end:
        st.error("Before: start date must be before end date.")
        st.stop()
    scene_selector(aoi, before_start, before_end, key_prefix="before")

    st.divider()
    st.subheader("After")
    after_start = st.date_input(
        "Start date", value=default_after[0], key="after_start_date",
        min_value=SENTINEL2_FIRST_DATE, max_value=date.today(),
    )
    after_end = st.date_input(
        "End date", value=default_after[1], key="after_end_date",
        min_value=SENTINEL2_FIRST_DATE, max_value=date.today(),
    )
    if after_start > after_end:
        st.error("After: start date must be before end date.")
        st.stop()
    scene_selector(aoi, after_start, after_end, key_prefix="after")

# --- AOI reference, tucked away so it doesn't dominate the page ---


with st.expander(f"AOI preview — {aoi_label}"):
    _, preview_col, _ = st.columns([1, 2, 1])
    with preview_col:
        render_aoi_preview(aoi, height=420, zoom=12)

# --- Automatic best-pair selection ---
# As soon as both before/after searches have results, automatically
# pre-select the pair with the best comparability score (see
# core.change.select_best_pair) -- season-matched, with
# combined cloud cover only as a tiebreaker -- rather than leaving both
# tables unselected and requiring a manual cross-reference before the
# comparison can even run.
#
# The auto-pick is only (re-)applied when the underlying search results OR
# either coverage-slider value actually change (tracked via a signature
# below), not on every rerun -- otherwise it would silently overwrite a
# manual selection on every subsequent interaction with the page. A fresh
# search (new items on either side), or moving either "Minimum coverage"
# slider in the sidebar, does reset to a fresh auto-pick, matching the
# mental model: new inputs, new starting point, still overridable.
#
# The coverage values are read from session_state under the SAME widget
# keys the sidebar's "Minimum coverage" sliders use (see scene_selector,
# f"{key_prefix}_min_coverage"). Those sliders render in the sidebar block
# above this one runs earlier in the script, so by the time this code runs
# the current slider position is always already in session_state -- no
# stale-default edge case to reason about here, unlike when this slider
# used to live in scene_picker's table (main body, rendered AFTER this
# block). The .get(..., 50) fallback only matters if this code is ever
# reached without the sidebar having rendered at all.
before_items_all = st.session_state.get("before_stac_items", [])
after_items_all = st.session_state.get("after_stac_items", [])

if before_items_all and after_items_all:
    before_min_coverage = st.session_state.get("before_min_coverage", 50)
    after_min_coverage = st.session_state.get("after_min_coverage", 50)

    items_signature = (
        tuple(item.id for item in before_items_all),
        tuple(item.id for item in after_items_all),
        before_min_coverage,
        after_min_coverage,
        aoi.wkt if aoi is not None else None,
    )
    if st.session_state.get("auto_pair_signature") != items_signature:
        st.session_state["auto_pair"] = select_best_pair(
            before_items_all,
            after_items_all,
            min_coverage_before=before_min_coverage,
            min_coverage_after=after_min_coverage,
            aoi=aoi,
        )
        st.session_state["auto_pair_signature"] = items_signature
        auto_pair = st.session_state["auto_pair"]
        if auto_pair is not None:
            st.session_state["before_stac_item"], st.session_state["after_stac_item"] = auto_pair

    auto_pair = st.session_state.get("auto_pair")
    current_before = st.session_state.get("before_stac_item")
    current_after = st.session_state.get("after_stac_item")

    if current_before is not None and current_after is not None:
        # Only call it "automatic" while the live selection still matches
        # the computed auto-pick -- otherwise (a manual override happened
        # in the pickers below) this would keep claiming to be automatic
        # about a pair the user actually chose themselves.
        is_auto_pick = (
            auto_pair is not None
            and current_before.id == auto_pair[0].id
            and current_after.id == auto_pair[1].id
        )
        if is_auto_pick:
            st.info(
                "Automatically selected the best-matching pair: "
                f"**Before** {current_before.datetime.date()} "
                f"(cloud {current_before.properties.get('eo:cloud_cover', 0):.0f}%) / "
                f"**After** {current_after.datetime.date()} "
                f"(cloud {current_after.properties.get('eo:cloud_cover', 0):.0f}%) "
                "-- ranked by seasonal match and cloud cover. Pick a different "
                "row in the tables below to use a different scene instead."
            )
        else:
            revert_note = ""
            if auto_pair is not None:
                revert_note = (
                    f" (automatic best match was before {auto_pair[0].datetime.date()} "
                    f"/ after {auto_pair[1].datetime.date()}, if you'd like to revert)"
                )
            st.caption(
                f"Manually comparing before {current_before.datetime.date()} / "
                f"after {current_after.datetime.date()}.{revert_note}"
            )

# --- Scene selection: before/after side by side ---
# Each picker is passed the scene currently selected on the OTHER side (if
# any) as compare_item, so its table shows Δ Day-of-Year relative to
# that scene -- a seasonal mismatch is visible
# while still choosing, not just as a warning after the fact. On first
# load, before either side has a selection, compare_item is simply None
# and the table looks exactly as it did before this feature was added.
#
# Manual override: selecting a row here always wins, immediately -- the
# automatic block above only writes before_stac_item/after_stac_item when
# the search results change, so a manual pick made afterward is never
# overwritten on a later rerun.
before_col, after_col = st.columns(2)

with before_col:
    if "before_stac_items" in st.session_state:
        items = st.session_state["before_stac_items"]
        if items:
            selected = scene_picker(
                items,
                key_prefix="before",
                title="Before — Select a Scene",
                compare_item=st.session_state.get("after_stac_item"),
                aoi=aoi,
            )
            if selected is not None:
                st.session_state["before_stac_item"] = selected

with after_col:
    if "after_stac_items" in st.session_state:
        items = st.session_state["after_stac_items"]
        if items:
            selected = scene_picker(
                items,
                key_prefix="after",
                title="After — Select a Scene",
                compare_item=st.session_state.get("before_stac_item"),
                aoi=aoi,
            )
            if selected is not None:
                st.session_state["after_stac_item"] = selected

before_item = st.session_state.get("before_stac_item")
after_item = st.session_state.get("after_stac_item")

# --- Comparison ---
if before_item is not None and after_item is not None:
    change_display(before_item, after_item, aoi, preset_key, key_prefix="change")
else:
    st.info("Search for and select a scene on both sides to run the comparison.")
