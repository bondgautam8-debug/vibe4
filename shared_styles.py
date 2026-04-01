
from __future__ import annotations

import streamlit as st


def inject_css() -> None:
    """Inject shared CSS once per page."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700&family=Rajdhani:wght@400;500;700&family=Share+Tech+Mono&display=swap');

        :root {
            --bg: #0b1020;
            --panel: rgba(16, 22, 42, 0.92);
            --panel-2: rgba(18, 26, 50, 0.96);
            --border: rgba(255,255,255,0.08);
            --text: #e8ebff;
            --muted: #9aa4c7;
            --gold: #f5d76e;
            --purple: #8b5cf6;
            --cyan: #00bfff;
            --teal: #00ffff;
            --green: #00ff7f;
            --orange: #ffd700;
            --blue: #4169e1;
            --magenta: #ff00ff;
        }

        html, body, [class*="css"]  {
            font-family: "Rajdhani", sans-serif;
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }

        .hero-title {
            font-family: "Orbitron", sans-serif;
            font-size: 2rem;
            color: var(--gold);
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }

        .hero-subtitle {
            color: var(--muted);
            margin-top: 0;
            font-size: 1rem;
        }

        .section-label {
            font-family: "Orbitron", sans-serif;
            font-size: 0.72rem;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: var(--purple);
            margin: 0.65rem 0 0.35rem;
            opacity: 0.95;
        }

        .freq-card, .research-card, .dash-card {
            background: linear-gradient(180deg, rgba(22, 28, 54, 0.98), rgba(13, 18, 36, 0.98));
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1rem 1.1rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.18);
        }

        .pill {
            display: inline-block;
            border-radius: 999px;
            padding: 0.28rem 0.6rem;
            margin: 0.12rem 0.15rem;
            font-size: 0.76rem;
            line-height: 1;
        }

        .badge {
            display: inline-block;
            border-radius: 999px;
            padding: 0.28rem 0.7rem;
            font-size: 0.75rem;
            line-height: 1;
            border: 1px solid rgba(255,255,255,0.14);
        }

        .mono {
            font-family: "Share Tech Mono", monospace;
        }

        .sidebar-note {
            font-size: 0.84rem;
            color: var(--muted);
            margin-top: 0.35rem;
        }

        .stButton > button {
            width: 100%;
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.12);
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] {
            border-left: 4px solid var(--gold) !important;
            box-shadow: 0 0 16px rgba(245, 215, 110, 0.18);
            background: rgba(245, 215, 110, 0.08);
        }

        .disclaimer {
            background: rgba(245, 215, 110, 0.08);
            border: 1px solid rgba(245, 215, 110, 0.25);
            border-radius: 16px;
            padding: 0.9rem 1rem;
            color: #f0f2ff;
            margin: 0.6rem 0 1rem;
        }

        .disclaimer strong {
            color: var(--gold);
        }

        .small-muted {
            color: var(--muted);
            font-size: 0.92rem;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_header() -> None:
    st.sidebar.markdown(
        """
        <div style="padding:0.5rem 0 0.3rem;">
            <div style="font-family:Orbitron,sans-serif;font-size:1rem;color:#f5d76e;letter-spacing:0.04em;">
                Global Frequency Therapy Research Explorer
            </div>
            <div class="sidebar-note">Educational research browser with audio previews.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="disclaimer">
            <strong>Scientific disclaimer:</strong>
            This platform is for educational and research use only. It does not provide diagnosis, medical advice, or treatment.
            Frequency associations are labeled by evidence type so experimental findings, entrainment research, hypotheses,
            and traditional associations stay clearly separated.
        </div>
        """,
        unsafe_allow_html=True,
    )
