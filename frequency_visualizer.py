
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import pandas as pd
import plotly.graph_objects as go

from research_engine import EVIDENCE_COLORS, EVIDENCE_ICONS


def make_frequency_bar_chart(df: pd.DataFrame, title: str = "Frequency Map") -> go.Figure:
    fig = go.Figure()
    if df is None or df.empty:
        fig.add_annotation(text="No data available", x=0.5, y=0.5, showarrow=False)
        fig.update_layout(template="plotly_dark")
        return fig

    colors = [EVIDENCE_COLORS.get(x, "#AAAAAA") for x in df["evidence_type"].astype(str)]
    fig.add_trace(
        go.Bar(
            x=df["organ"].astype(str).fillna(df["condition"].astype(str)),
            y=df["frequency_hz"],
            marker_color=colors,
            hovertemplate="%{x}<br>%{y:.2f} Hz<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b1020",
        plot_bgcolor="#0b1020",
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="Organ / Condition",
        yaxis_title="Hz",
    )
    return fig


def plot_solfeggio_wheel(df: pd.DataFrame) -> go.Figure:
    """Wheel chart using Barpolar + Scatterpolar(mode='text') only."""
    fig = go.Figure()
    if df is None or df.empty:
        fig.add_annotation(text="No frequency data", x=0.5, y=0.5, showarrow=False)
        fig.update_layout(template="plotly_dark")
        return fig

    n = len(df)
    theta = [i * (360 / n) for i in range(n)]
    widths = [360 / n] * n
    r = [1] * n
    colors = [EVIDENCE_COLORS.get(x, "#888888") for x in df["evidence_type"].astype(str)]

    fig.add_trace(
        go.Barpolar(
            r=r,
            theta=theta,
            width=widths,
            marker_color=colors,
            opacity=0.9,
            hovertemplate="%{customdata[0]}<br>%{customdata[1]:.1f} Hz<extra></extra>",
            customdata=df[["condition", "frequency_hz"]].to_numpy(),
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=[1.08] * n,
            theta=theta,
            mode="text",
            text=df["condition"].astype(str),
            textfont=dict(size=11),
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1020",
        plot_bgcolor="#0b1020",
        polar=dict(
            bgcolor="#0b1020",
            radialaxis=dict(visible=False, range=[0, 1.2]),
            angularaxis=dict(showticklabels=False, ticks=""),
        ),
        margin=dict(l=20, r=20, t=20, b=20),
        showlegend=False,
    )
    return fig
