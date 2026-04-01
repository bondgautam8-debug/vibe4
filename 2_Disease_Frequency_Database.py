
from __future__ import annotations

import streamlit as st

from research_engine import load_frequencies, search_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">2 · Disease & Frequency Database</div>', unsafe_allow_html=True)
    q = st.text_input("Search the database", placeholder="anxiety, sleep, pain, heart, liver...")
    df = load_frequencies()
    if len(q.strip()) >= 2:
        res = search_frequencies(q, df)
        st.write(f"Found {len(res)} matches")
        st.dataframe(res, use_container_width=True)
    else:
        st.dataframe(df.head(25), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Disease Frequency Database", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")
    main()
