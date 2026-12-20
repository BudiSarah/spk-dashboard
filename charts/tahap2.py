"""charts/tahap2.py — Plotly figure functions for Tab 2 (PJM Load Forecasting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {
    "HW_Mul": "#e65100",    # orange
    "SARIMA": "#1565c0",    # royalblue
    "LSTM":   "#2e7d32",    # green
    "actual": "#212121",    # near-black
}

DAY_LABELS = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]


# ── 1. Full PJME historical series (daily mean) ────────────────────────────────

def fig_t2_full_series(t2_pjme_daily: pd.DataFrame) -> go.Figure:
    """Line chart of PJME daily mean MW 2002–2018."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t2_pjme_daily["Date"],
        y=t2_pjme_daily["MW"],
        mode="lines",
        name="PJME Daily Mean",
        line=dict(color=COLORS["SARIMA"], width=0.8),
        hovertemplate="%{x|%d %b %Y}: %{y:,.0f} MW<extra></extra>",
    ))

    # Shade test set (Jul–Aug 2018)
    fig.add_vrect(
        x0="2018-07-04", x1="2018-08-03",
        fillcolor="rgba(255,165,0,0.15)", layer="below", line_width=0,
        annotation_text="Test Set", annotation_position="top left",
        annotation_font_size=11,
    )

    fig.update_layout(
        title=dict(text="PJME — Konsumsi Listrik Harian (Jan 2002 – Agu 2018)", font=dict(size=14)),
        xaxis_title="Tanggal",
        yaxis_title="MW (Rata-rata Harian)",
        yaxis=dict(tickformat=","),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=60, b=40),
        hovermode="x unified",
    )
    return fig


# ── 2. Heatmap: average MW by hour-of-day × day-of-week ───────────────────────

def fig_t2_heatmap_hourday(t2_pjme_heatmap: pd.Series) -> go.Figure:
    """Heatmap: rows=hour (0–23), cols=day-of-week (Mon–Sun)."""
    df = pd.DataFrame({
        "hour": t2_pjme_heatmap.index.hour,
        "dow":  t2_pjme_heatmap.index.dayofweek,
        "MW":   t2_pjme_heatmap.values,
    })
    pivot = df.groupby(["hour", "dow"])["MW"].mean().unstack(level="dow")
    pivot.columns = DAY_LABELS

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=DAY_LABELS,
        y=[f"{h:02d}:00" for h in range(24)],
        colorscale="Plasma",
        colorbar=dict(title="MW"),
        hovertemplate="Jam %{y}  %{x}<br>Rata-rata: %{z:,.0f} MW<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Profil Beban — Rata-rata MW per Jam × Hari dalam Seminggu", font=dict(size=14)),
        xaxis_title="Hari",
        yaxis_title="Jam",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=60, b=40),
        height=460,
    )
    return fig


# ── 3. Model comparison bar chart ─────────────────────────────────────────────

def fig_t2_model_comparison(t2_results: dict) -> go.Figure:
    """Grouped bar chart comparing MAE, RMSE, MAPE, and runtime."""
    models  = ["HW_Mul", "SARIMA", "LSTM"]
    results = t2_results["results"]
    colors  = [COLORS["HW_Mul"], COLORS["SARIMA"], COLORS["LSTM"]]
    labels  = ["HW-Mul", "SARIMA", "LSTM"]

    fig = make_subplots(
        rows=1, cols=4,
        subplot_titles=["MAE (MW)", "RMSE (MW)", "MAPE (%)", "Waktu (menit)"],
        shared_yaxes=False,
    )

    metrics = [
        ("MAE",    [results[m]["MAE"]           for m in models], "MW"),
        ("RMSE",   [results[m]["RMSE"]          for m in models], "MW"),
        ("MAPE",   [results[m]["MAPE"]          for m in models], "%"),
        ("Waktu",  [results[m]["time_s"] / 60   for m in models], "mnt"),
    ]

    for col, (metric, vals, unit) in enumerate(metrics, start=1):
        for label, val, color, model in zip(labels, vals, colors, models):
            is_best = (model == "SARIMA")
            fig.add_trace(
                go.Bar(
                    name=label, x=[label], y=[val],
                    marker_color=color,
                    marker_line_width=3 if is_best else 0,
                    marker_line_color="#ffd700" if is_best else color,
                    text=[f"{val:,.1f}{unit}"],
                    textposition="outside",
                    hovertemplate=f"{label} — {metric}: %{{y:,.2f}} {unit}<extra></extra>",
                    showlegend=(col == 1),
                    legendgroup=label,
                ),
                row=1, col=col,
            )

    fig.update_layout(
        title=dict(text="Perbandingan Model — MAE / RMSE / MAPE / Waktu Komputasi", font=dict(size=14)),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=50, r=20, t=80, b=40),
        height=380,
    )
    return fig


# ── 4. LSTM loss curve ─────────────────────────────────────────────────────────

def fig_t2_lstm_loss(lstm_loss: dict) -> go.Figure:
    """Line chart of LSTM train/val loss over epochs."""
    epochs = list(range(1, len(lstm_loss["train"]) + 1))
    best   = lstm_loss["best_epoch"]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=epochs, y=lstm_loss["train"],
        mode="lines+markers", name="Train Loss",
        line=dict(color="#1565c0", width=2),
        marker=dict(size=6),
        hovertemplate="Epoch %{x}: %{y:.5f}<extra>Train</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=lstm_loss["val"],
        mode="lines+markers", name="Val Loss",
        line=dict(color="#c62828", width=2),
        marker=dict(size=6),
        hovertemplate="Epoch %{x}: %{y:.5f}<extra>Val</extra>",
    ))
    fig.add_vline(
        x=best, line_dash="dot", line_color="#757575",
        annotation_text=f"Best (epoch {best})",
        annotation_position="top right",
        annotation_font_size=11,
    )

    fig.update_layout(
        title=dict(text="LSTM — Loss Curve (MSE, 10 Epochs, Early Stop)", font=dict(size=14)),
        xaxis_title="Epoch",
        yaxis_title="MSE Loss",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=60, b=40),
        height=320,
    )
    return fig


# ── 5. Overlay forecast vs actual ─────────────────────────────────────────────

def fig_t2_overlay(
    t2_pjme_test: pd.DataFrame,
    t2_sarima: "pd.Series | None",
    t2_hw: "pd.Series | None",
) -> go.Figure:
    """Actual vs HW and SARIMA forecasts over 30-day test period."""
    if t2_sarima is None or t2_hw is None:
        fig = go.Figure()
        fig.add_annotation(
            text=(
                "⚠️  Data prediksi belum tersedia.<br>"
                "Jalankan: <b>python export_tahap2_preds.py</b><br>"
                "kemudian restart dashboard."
            ),
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=16), align="center",
        )
        fig.update_layout(
            title=dict(text="Overlay Forecast vs Aktual — Test Set 30 Hari (Jul–Agu 2018)", font=dict(size=14)),
            height=400, plot_bgcolor="#f8f9fa", paper_bgcolor="#ffffff",
        )
        return fig

    test_dt = pd.to_datetime(t2_pjme_test["Datetime"])
    actual  = t2_pjme_test["MW"].values
    n       = len(actual)

    # Align prediction series to test index
    hw_vals     = t2_hw.reindex(test_dt).interpolate("linear").values[:n]
    sarima_vals = t2_sarima.reindex(test_dt).interpolate("linear").values[:n]

    # Compute MAPE
    mask = actual != 0
    hw_mape     = np.mean(np.abs((actual[mask] - hw_vals[mask])     / actual[mask])) * 100
    sarima_mape = np.mean(np.abs((actual[mask] - sarima_vals[mask]) / actual[mask])) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=test_dt, y=actual,
        mode="lines", name="Aktual",
        line=dict(color=COLORS["actual"], width=1.8),
        hovertemplate="%{x|%d %b %H:%M}: %{y:,.0f} MW<extra>Aktual</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test_dt, y=hw_vals,
        mode="lines", name=f"HW-Mul (MAPE={hw_mape:.2f}%)",
        line=dict(color=COLORS["HW_Mul"], width=1.4, dash="dash"),
        hovertemplate="%{x|%d %b %H:%M}: %{y:,.0f} MW<extra>HW-Mul</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test_dt, y=sarima_vals,
        mode="lines", name=f"SARIMA (MAPE={sarima_mape:.2f}%)",
        line=dict(color=COLORS["SARIMA"], width=1.4, dash="dashdot"),
        hovertemplate="%{x|%d %b %H:%M}: %{y:,.0f} MW<extra>SARIMA</extra>",
    ))

    # LSTM annotation (re-training requires GPU)
    fig.add_annotation(
        text="LSTM: MAPE=9.20% (lihat notebook untuk prediksi lengkap — butuh GPU re-training)",
        xref="paper", yref="paper", x=0.01, y=0.04,
        showarrow=False, font=dict(size=10, color="#555"),
        bgcolor="rgba(255,255,255,0.8)", bordercolor="#ccc", borderwidth=1,
    )

    fig.update_layout(
        title=dict(text="Overlay Forecast vs Aktual — Test Set 30 Hari (Jul–Agu 2018)", font=dict(size=14)),
        xaxis_title="Waktu",
        yaxis_title="MW",
        yaxis=dict(tickformat=","),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=60, b=40),
        height=420,
    )
    return fig


# ── 6. MAE per hour-of-day ─────────────────────────────────────────────────────

def fig_t2_error_by_hour(
    t2_pjme_test: pd.DataFrame,
    t2_sarima: "pd.Series | None",
    t2_hw: "pd.Series | None",
) -> go.Figure:
    """Grouped bar chart: average MAE per hour-of-day for HW and SARIMA."""
    if t2_sarima is None or t2_hw is None:
        fig = go.Figure()
        fig.add_annotation(
            text="Jalankan export_tahap2_preds.py untuk menghasilkan data prediksi.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14),
        )
        fig.update_layout(
            title=dict(text="MAE per Jam dalam Sehari — Perbandingan Model", font=dict(size=14)),
            height=360, plot_bgcolor="#f8f9fa", paper_bgcolor="#ffffff",
        )
        return fig

    test_dt = pd.to_datetime(t2_pjme_test["Datetime"])
    actual  = t2_pjme_test["MW"].values
    n       = len(actual)

    hw_vals     = t2_hw.reindex(test_dt).interpolate("linear").values[:n]
    sarima_vals = t2_sarima.reindex(test_dt).interpolate("linear").values[:n]

    df_err = pd.DataFrame({
        "hour":    test_dt.dt.hour,
        "hw_err":  np.abs(actual - hw_vals),
        "sar_err": np.abs(actual - sarima_vals),
    })
    by_hour = df_err.groupby("hour")[["hw_err", "sar_err"]].mean()

    hours = list(range(24))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hours, y=by_hour["hw_err"].values,
        name="HW-Mul", marker_color=COLORS["HW_Mul"], opacity=0.85,
        hovertemplate="Jam %{x}:00<br>MAE: %{y:,.0f} MW<extra>HW-Mul</extra>",
    ))
    fig.add_trace(go.Bar(
        x=hours, y=by_hour["sar_err"].values,
        name="SARIMA", marker_color=COLORS["SARIMA"], opacity=0.85,
        hovertemplate="Jam %{x}:00<br>MAE: %{y:,.0f} MW<extra>SARIMA</extra>",
    ))

    fig.update_layout(
        title=dict(text="MAE per Jam dalam Sehari — HW-Mul vs SARIMA", font=dict(size=14)),
        xaxis=dict(title="Jam", tickmode="linear", tick0=0, dtick=2),
        yaxis=dict(title="MAE (MW)", tickformat=","),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=70, r=20, t=60, b=40),
        height=360,
    )
    return fig
