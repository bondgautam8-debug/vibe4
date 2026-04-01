
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent

EVIDENCE_COLORS = {
    "Experimental research": "#00FF7F",
    "Brainwave entrainment research": "#00BFFF",
    "Sound therapy hypothesis": "#FFD700",
    "Traditional sound-therapy association": "#DEB887",
}

EVIDENCE_ICONS = {
    "Experimental research": "🔬",
    "Brainwave entrainment research": "🧠",
    "Sound therapy hypothesis": "🔮",
    "Traditional sound-therapy association": "🕉",
}

EVIDENCE_ORDER = {
    "Experimental research": 0,
    "Brainwave entrainment research": 1,
    "Sound therapy hypothesis": 2,
    "Traditional sound-therapy association": 3,
}


@st.cache_data(show_spinner=False)
def load_frequencies() -> pd.DataFrame:
    path = DATA_DIR / "frequencies_database.csv"
    df = pd.read_csv(path)
    df = df.dropna(subset=["frequency_hz"]).copy()
    df["frequency_hz"] = pd.to_numeric(df["frequency_hz"], errors="coerce")
    df = df.dropna(subset=["frequency_hz"]).copy()
    for col in ["condition", "category", "evidence_type", "mechanism_hypothesis", "research_summary", "citation_source"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    if "organ" not in df.columns:
        df["organ"] = ""
    return df


def _score_query(text: str, query: str) -> bool:
    text = (text or "").lower()
    query = (query or "").lower()
    return query in text


def search_frequencies(query: str, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if df is None:
        df = load_frequencies()

    q = (query or "").strip().lower()
    if len(q) < 2:
        return df.iloc[0:0].copy()

    mask = (
        df["condition"].str.lower().str.contains(q, na=False)
        | df["category"].str.lower().str.contains(q, na=False)
        | df["mechanism_hypothesis"].str.lower().str.contains(q, na=False)
        | df["research_summary"].str.lower().str.contains(q, na=False)
        | df["citation_source"].str.lower().str.contains(q, na=False)
        | df.get("organ", pd.Series([""] * len(df))).astype(str).str.lower().str.contains(q, na=False)
    )
    result = df.loc[mask].copy()
    if result.empty:
        return result

    result["_evidence_rank"] = result["evidence_type"].map(EVIDENCE_ORDER).fillna(99).astype(int)
    result["_condition"] = result["condition"].astype(str)
    result = result.sort_values(["_evidence_rank", "_condition"], ascending=[True, True]).drop(columns=["_evidence_rank", "_condition"])
    return result.reset_index(drop=True)
