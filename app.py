
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import streamlit as st

from research_engine import load_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header

st.set_page_config(page_title="GFTRE", page_icon="🌀", layout="wide", initial_sidebar_state="expanded")
inject_css()

BASE_DIR = Path(__file__).resolve().parent

PAGES = [
    ("Home", "app"),
    ("1 · Frequency Explorer", "1_Frequency_Explorer.py"),
    ("2 · Disease Database", "2_Disease_Frequency_Database.py"),
    ("3 · Nervous System Research", "3_Nervous_System_Research.py"),
    ("4 · Full Body Map", "4_Human_Body_Map.py"),
    ("5 · Audio Lab", "5_Audio_Lab.py"),
    ("6 · Brainwave Explorer", "6_Brainwave_Explorer.py"),
    ("7 · Research Papers", "7_Research_Papers.py"),
]


def load_page_module(filename: str):
    module_name = filename.replace(".", "_").replace("-", "_")
    path = BASE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def home() -> None:
    df = load_frequencies()
    render_disclaimer()
    st.markdown('<div class="hero-title">🌀 Global Frequency Therapy Research Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        "A research browser for frequency claims, brainwave bands, educational audio previews, and a full body map.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("CSV rows", len(df))
    with c2:
        st.metric("Evidence labels", df["evidence_type"].nunique())
    with c3:
        st.metric("Body map organs", 50)
    st.markdown("#### Use the sidebar to open any page.")
    st.info("Page 4 contains the full head-to-toe body map with organ cards, search, and audio preview controls.")


def main() -> None:
    render_sidebar_header()
    choice = st.sidebar.radio("Navigation", [label for label, _ in PAGES], index=0)
    if choice == "Home":
        home()
        return
    filename = dict(PAGES)[choice]
    module = load_page_module(filename)
    if hasattr(module, "main"):
        module.main()
    else:
        st.error(f"{filename} does not expose a main() function.")


if __name__ == "__main__":
    main()
