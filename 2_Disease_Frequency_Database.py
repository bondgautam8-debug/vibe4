
    

    
from __future__ import annotations

import pandas as pd
import streamlit as st
from research_engine import load_frequencies, search_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header
from audio_generator import generate_sine_wave, apply_fade, audio_to_wav_bytes


def _play_frequency(freq_hz: float, duration: float = 10.0) -> bytes:
    audio = generate_sine_wave(freq_hz, duration)
    audio = apply_fade(audio)
    return audio_to_wav_bytes(audio)


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">2 · Disease & Frequency Database</div>', unsafe_allow_html=True)

    q = st.text_input("Search the database", placeholder="anxiety, sleep, pain, heart, liver...")

    df = load_frequencies()

    if len(q.strip()) >= 2:
        res = search_frequencies(q, df)
        st.write(f"Found **{len(res)}** matches")

        for i, row in res.iterrows():
            condition = str(row["condition"]) if "condition" in row.index else "Unknown"
            freq_hz = row["frequency_hz"] if "frequency_hz" in row.index else None
            evidence = str(row["evidence_type"]) if "evidence_type" in row.index else ""
            summary = str(row["research_summary"]) if "research_summary" in row.index else ""

            with st.container():
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"### {condition}")
                    if pd.notna(freq_hz):
                        st.markdown(f"🎵 **Frequency:** `{freq_hz} Hz`")
                    if evidence:
                        st.markdown(f"📋 **Evidence:** {evidence}")
                    if summary and summary != "nan":
                        st.caption(summary)

                with col2:
                    if pd.notna(freq_hz):
                        try:
                            hz = float(freq_hz)
                            if st.button(f"▶ Play {hz:.1f} Hz", key=f"play_{i}"):
                                wav = _play_frequency(hz)
                                st.audio(wav, format="audio/wav", autoplay=True)
                        except (ValueError, TypeError):
                            st.caption("No playback")

                st.divider()
    else:
        st.info("Type at least 2 characters to search. Example: **anxiety**, **sleep**, **pain**")
        st.dataframe(df.head(25), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Disease Frequency Database", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")
    main()
