
    
from __future__ import annotations

import streamlit as st
from research_engine import load_frequencies, search_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header
from audio_generator import (
    generate_sine_wave,
    apply_fade,
    audio_to_wav_bytes,
)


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

        for _, row in res.iterrows():
            with st.container():
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"### {row.get('condition', row.get('name', 'Unknown'))}")
                    freq_val = row.get("frequency_hz", row.get("frequency", None))
                    if freq_val is not None:
                        st.markdown(f"🎵 **Frequency:** `{freq_val} Hz`")
                    evidence = row.get("evidence_type", "")
                    if evidence:
                        st.markdown(f"📋 **Evidence:** {evidence}")
                    notes = row.get("notes", row.get("description", ""))
                    if notes:
                        st.caption(str(notes))

                with col2:
                    freq_val = row.get("frequency_hz", row.get("frequency", None))
                    if freq_val is not None:
                        try:
                            hz = float(str(freq_val).split("–")[0].split("-")[0].strip())
                            if st.button(f"▶ Play {hz} Hz", key=f"play_{_}_{hz}"):
                                wav = _play_frequency(hz)
                                st.audio(wav, format="audio/wav")
                        except (ValueError, TypeError):
                            st.caption("No playback")

                st.divider()
    else:
        st.info("Type at least 2 characters to search. Example: **anxiety**, **sleep**, **pain**")
        st.dataframe(df.head(25), use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Disease Frequency Database", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")
    main()
