
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from audio_generator import apply_fade, audio_to_wav_bytes, generate_sine_wave
from frequency_visualizer import make_frequency_bar_chart
from research_engine import load_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">1 · Frequency Explorer</div>', unsafe_allow_html=True)
    st.caption("Waveform preview and a compact view of the frequency database.")

    df = load_frequencies().head(20)
    fig = make_frequency_bar_chart(df, title="Sample Frequency Explorer")
    st.plotly_chart(fig, use_container_width=True)

    freq = st.slider("Preview frequency", 1.0, 1000.0, 40.0, 1.0)
    duration = st.slider("Preview duration", 2, 15, 5)
    audio = apply_fade(generate_sine_wave(freq, duration))
    st.audio(audio_to_wav_bytes(audio), format="audio/wav")

    st.dataframe(df[["condition", "frequency_hz", "evidence_type", "citation_source"]], use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Frequency Explorer", page_icon="🎵", layout="wide", initial_sidebar_state="expanded")
    main()
