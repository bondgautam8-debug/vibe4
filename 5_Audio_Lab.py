
from __future__ import annotations

import streamlit as st

from audio_generator import apply_fade, audio_to_wav_bytes, generate_binaural_beat, generate_sine_wave, generate_solfeggio_tone
from shared_styles import inject_css, render_disclaimer, render_sidebar_header


def main() -> None:
    inject_css()
    render_sidebar_header()
    render_disclaimer()

    st.markdown('<div class="hero-title">5 · Audio Lab</div>', unsafe_allow_html=True)
    freq = st.number_input("Frequency (Hz)", min_value=0.1, max_value=20000.0, value=40.0, step=1.0)
    duration = st.slider("Duration", 3, 30, 8)
    mode = st.radio("Waveform", ["sine", "solfeggio", "binaural"], horizontal=True)

    if st.button("Generate"):
        try:
            if mode == "binaural" or freq < 20:
                audio = apply_fade(generate_binaural_beat(200.0, freq, duration))
                st.audio(audio_to_wav_bytes(audio, stereo=True), format="audio/wav")
            elif mode == "solfeggio":
                audio = apply_fade(generate_solfeggio_tone(freq, duration))
                st.audio(audio_to_wav_bytes(audio), format="audio/wav")
            else:
                audio = apply_fade(generate_sine_wave(freq, duration))
                st.audio(audio_to_wav_bytes(audio), format="audio/wav")
        except Exception as exc:
            st.error(f"Audio generation failed: {exc}")


if __name__ == "__main__":
    st.set_page_config(page_title="Audio Lab", page_icon="🔊", layout="wide", initial_sidebar_state="expanded")
    main()
