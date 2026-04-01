
from __future__ import annotations

import pandas as pd
import streamlit as st

from research_engine import load_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">6 · Brainwave Explorer</div>', unsafe_allow_html=True)
    df = load_frequencies()
    subset = df[df["evidence_type"].isin(["Experimental research", "Brainwave entrainment research"])].copy()
    if subset.empty:
        subset = df.head(10)
    st.dataframe(subset[["condition", "frequency_hz", "evidence_type", "citation_source"]], use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Brainwave Explorer", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
    main()
