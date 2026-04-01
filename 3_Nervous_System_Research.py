
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from research_engine import load_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">3 · Nervous System Research</div>', unsafe_allow_html=True)
    df = load_frequencies()
    subset = df[df["category"].str.contains("brain", case=False, na=False) | df["organ"].str.contains("Brain", na=False)]
    if subset.empty:
        subset = df.head(10)
    fig = go.Figure(
        data=[go.Bar(x=subset["condition"], y=subset["frequency_hz"])]
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b1020", plot_bgcolor="#0b1020", margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(subset[["condition", "frequency_hz", "evidence_type", "citation_source"]], use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Nervous System Research", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
    main()
