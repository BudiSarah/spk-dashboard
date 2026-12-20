"""charts/tahap1.py — Plotly figure functions for Tab 1 (Wisman Forecasting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL

# ── Colour palette ─────────────────────────────────────────────────────────────
COLORS = {
    "Air":  "#1565C0",   # dark blue
    "Sea":  "#2E7D32",   # dark green
    "Land": "#E65100",   # dark orange
    "forecast": "#C62828",  # crimson
    "covid": "rgba(220,53,69,0.08)",
}

MODEL_ORDER = [
    "MA-3", "MA-12", "WMA-12", "SES", "Holt",
    "HW-Add", "HW-Mul", "ARIMA(2,1,2)", "ARIMA(1,1,1)", "ARIMA-auto",
]

BEST_MODELS = {"Air": "HW-Mul", "Sea": "HW-Mul", "Land": "SES"}


# ── 1. Full historical series ──────────────────────────────────────────────────

def fig_t1_full_series(t1_csv: pd.DataFrame) -> go.Figure:
    """Line chart of Air/Sea/Land monthly visits, Jan 2008 – Oct 2026."""
    fig = go.Figure()

    for entry, color in [("Air", COLORS["Air"]), ("Sea", COLORS["Sea"]), ("Land", COLORS["Land"])]:
        df_e = t1_csv[t1_csv["Entry"] == entry].sort_values("Date")
        fig.add_trace(go.Scatter(
            x=df_e["Date"], y=df_e["Visits"],
            mode="lines", name=entry,
            line=dict(color=color, width=1.8),
            hovertemplate="<b>%{x|%b %Y}</b><br>Kunjungan: %{y:,}<extra>" + entry + "</extra>",
        ))

    # COVID shading
    fig.add_vrect(
        x0="2020-03-01", x1="2021-12-01",
        fillcolor="red", opacity=0.07, layer="below", line_width=0,
        annotation_text="COVID-19", annotation_position="top left",
        annotation_font_size=11, annotation_font_color="#c62828",
    )

    fig.update_layout(
        title=dict(
            text="Kunjungan Wisatawan Mancanegara ke Indonesia (Jan 2008 – Okt 2026)",
            font=dict(size=14),
        ),
        xaxis_title="Bulan",
        yaxis_title="Jumlah Kunjungan",
        yaxis=dict(tickformat=","),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


# ── 2. MAPE heatmap ────────────────────────────────────────────────────────────

def fig_t1_mape_heatmap(t1_metrics: pd.DataFrame) -> go.Figure:
    """Heatmap of MAPE (%) for all model × entry combinations."""
    # Keep only models that appear in the standard order
    standard_models = [
        "MA-3", "MA-12", "WMA-12", "SES", "Holt",
        "HW-Add", "HW-Mul", "ARIMA(2,1,2)", "ARIMA(1,1,1)", "ARIMA-auto",
    ]
    entries = ["Air", "Sea", "Land"]

    pivot = t1_metrics.pivot_table(
        index="Model", columns="Entry", values="MAPE", aggfunc="first"
    )
    # Reindex to canonical order, filling missing with NaN
    models_present = [m for m in standard_models if m in pivot.index]
    pivot = pivot.reindex(index=models_present, columns=entries)

    z    = pivot.values
    text = [[f"{v:.2f}%" if not np.isnan(v) else "" for v in row] for row in z]

    # Mark best model per column with ★
    best = {"Air": "HW-Mul", "Sea": "HW-Mul", "Land": "SES"}
    for ci, entry in enumerate(entries):
        for ri, model in enumerate(models_present):
            if best.get(entry) == model:
                text[ri][ci] = f"★ {text[ri][ci]}"

    fig = go.Figure(go.Heatmap(
        z=z,
        x=entries,
        y=models_present,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorscale="RdYlGn_r",
        zmin=5, zmax=15,
        colorbar=dict(title="MAPE (%)", ticksuffix="%"),
        hovertemplate="Model: %{y}<br>Jalur: %{x}<br>MAPE: %{z:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="MAPE (%) — Semua Model × Jalur Masuk", font=dict(size=14)),
        xaxis_title="Jalur Masuk",
        yaxis_title="Model",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=120, r=20, t=60, b=40),
        height=380,
    )
    return fig


# ── 3. STL decomposition ───────────────────────────────────────────────────────

def fig_t1_stl(t1_csv: pd.DataFrame, entry_key: str = "Air") -> go.Figure:
    """4-panel STL decomposition for the given entry point."""
    df_e = t1_csv[t1_csv["Entry"] == entry_key].sort_values("Date")
    series = pd.Series(df_e["Visits"].values, index=pd.DatetimeIndex(df_e["Date"]))

    result = STL(series, period=12, robust=True).fit()

    components = [
        ("Original",  series,         COLORS.get(entry_key, "#555555")),
        ("Trend",     result.trend,   "#1a237e"),
        ("Seasonal",  result.seasonal, "#388e3c"),
        ("Residual",  result.resid,   "#e53935"),
    ]

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        subplot_titles=[c[0] for c in components],
        vertical_spacing=0.07,
    )

    for i, (name, comp, color) in enumerate(components, start=1):
        mode = "lines" if name != "Residual" else "markers"
        fig.add_trace(
            go.Scatter(
                x=series.index, y=comp.values,
                mode=mode, name=name,
                line=dict(color=color, width=1.4) if mode == "lines" else None,
                marker=dict(color=color, size=3) if mode == "markers" else None,
                hovertemplate="%{x|%b %Y}: %{y:,}<extra>" + name + "</extra>",
                showlegend=False,
            ),
            row=i, col=1,
        )
        fig.update_yaxes(tickformat=",", row=i, col=1)

    fig.update_layout(
        title=dict(
            text=f"STL Decomposition — {entry_key} Entry (period=12, robust)",
            font=dict(size=14),
        ),
        height=620,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=70, b=40),
    )
    return fig


# ── 4. 12-month forecast ───────────────────────────────────────────────────────

def fig_t1_forecast(t1_csv: pd.DataFrame, t1_forecasts: dict) -> go.Figure:
    """3-panel chart: last 36 months historical + 12-month forecast per entry."""
    entries = ["Air", "Sea", "Land"]
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=False,
        subplot_titles=[
            f"{e} — Model: {BEST_MODELS[e]}" for e in entries
        ],
        vertical_spacing=0.1,
    )

    for row, entry in enumerate(entries, start=1):
        color = COLORS[entry]
        df_e = t1_csv[t1_csv["Entry"] == entry].sort_values("Date")
        series = pd.Series(
            df_e["Visits"].values, index=pd.DatetimeIndex(df_e["Date"])
        )
        hist = series.iloc[-36:]
        fc   = t1_forecasts[entry]

        # Historical trace
        fig.add_trace(
            go.Scatter(
                x=hist.index, y=hist.values,
                mode="lines", name=f"{entry} Historis",
                line=dict(color="#9e9e9e", width=1.6),
                hovertemplate="%{x|%b %Y}: %{y:,}<extra>Historis</extra>",
                showlegend=(row == 1),
                legendgroup="hist",
            ),
            row=row, col=1,
        )

        # Forecast trace
        fig.add_trace(
            go.Scatter(
                x=fc.index, y=fc.values,
                mode="lines+markers", name=f"{entry} Forecast",
                line=dict(color=color, width=2, dash="dash"),
                marker=dict(color=color, size=6),
                hovertemplate="%{x|%b %Y}: %{y:,}<extra>Forecast</extra>",
                showlegend=(row == 1),
                legendgroup="fc",
            ),
            row=row, col=1,
        )

        # Vertical line at forecast start
        fig.add_vline(
            x="2026-10-15", line_dash="dot", line_color="#757575",
            row=row, col=1,
        )

        fig.update_yaxes(tickformat=",", row=row, col=1)

    fig.update_layout(
        title=dict(
            text="Proyeksi 12 Bulan ke Depan — Nov 2026 s/d Okt 2027",
            font=dict(size=14),
        ),
        height=680,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=70, b=40),
    )
    return fig
