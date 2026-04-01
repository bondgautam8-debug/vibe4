
from __future__ import annotations

import streamlit as st

from pathlib import Path
import pandas as pd

from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">7 · Research Papers</div>', unsafe_allow_html=True)
    path = Path(__file__).resolve().parent / "research_papers.csv"
    df = pd.read_csv(path)
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Research Papers", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
    main()
