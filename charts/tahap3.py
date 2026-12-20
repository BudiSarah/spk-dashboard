"""charts/tahap3.py — Plotly figure functions for Tab 3 (MCDM)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ZONES    = ["AEP", "COMED", "DAYTON", "DOM", "DUQ", "FE"]
CRITERIA = ["C1\nPeakForecast", "C2\nGrowthRate", "C3\nMAPE", "C4\nPAR", "C5\nSeasStrength"]
CRITERIA_SHORT = ["C1 PeakForecast", "C2 GrowthRate", "C3 MAPE", "C4 PAR", "C5 SeasonalStrength"]
CRITERIA_KEYS  = ["C1_PeakForecast", "C2_GrowthRate", "C3_MAPE", "C4_PAR", "C5_SeasonalStrength"]
CRITERIA_TYPES = ["benefit", "benefit", "cost", "benefit", "benefit"]  # from JSON

TOP2_COLOR  = "#2d6a4f"   # dark green
OTHER_COLOR = "#adb5bd"   # grey
ZONE_COLORS = {
    "DOM": "#1565c0", "AEP": "#2e7d32", "COMED": "#e65100",
    "FE": "#6a1b9a", "DAYTON": "#00838f", "DUQ": "#c62828",
}

# RGBA fill colours for radar chart (semi-transparent)
ZONE_FILLS = {
    "DOM":    "rgba(21,101,192,0.12)",
    "AEP":    "rgba(46,125,50,0.12)",
    "COMED":  "rgba(230,81,0,0.12)",
    "FE":     "rgba(106,27,154,0.12)",
    "DAYTON": "rgba(0,131,143,0.12)",
    "DUQ":    "rgba(198,40,40,0.12)",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def _get_decision_matrix(t3: dict) -> pd.DataFrame:
    dm = t3["decision_matrix"]
    rows = {}
    for crit_key in CRITERIA_KEYS:
        rows[crit_key] = {z: dm[crit_key][z] for z in ZONES}
    return pd.DataFrame(rows, index=ZONES)   # shape (6 zones × 5 criteria)


# ── 1. Decision matrix heatmap ────────────────────────────────────────────────

def fig_t3_decision_matrix(t3_results: dict) -> go.Figure:
    """Heatmap of normalized decision matrix, tooltip shows raw values."""
    dm_df = _get_decision_matrix(t3_results)   # zones × criteria

    raw   = dm_df.values.astype(float)         # (6, 5)
    normed = np.zeros_like(raw)
    for j, ctype in enumerate(CRITERIA_TYPES):
        col = raw[:, j]
        norm = _minmax_normalize(col)
        normed[:, j] = norm if ctype == "benefit" else (1 - norm)

    text_vals = [[f"{raw[i, j]:,.2f}" for j in range(5)] for i in range(6)]

    fig = go.Figure(go.Heatmap(
        z=normed,
        x=CRITERIA_SHORT,
        y=ZONES,
        text=text_vals,
        texttemplate="%{text}",
        textfont=dict(size=10),
        colorscale="Blues",
        zmin=0, zmax=1,
        colorbar=dict(title="Skor\nNormalisasi"),
        hovertemplate="<b>%{y}</b> — %{x}<br>Nilai Asli: %{text}<br>Norm: %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Decision Matrix — 6 Zona PJM × 5 Kriteria (ternormalisasi)", font=dict(size=14)),
        xaxis_title="Kriteria",
        yaxis_title="Zona",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=80, r=20, t=60, b=60),
        height=360,
    )
    return fig


# ── 2. AHP weights bar chart ───────────────────────────────────────────────────

def fig_t3_ahp_weights(t3_results: dict) -> go.Figure:
    """Horizontal bar chart of AHP criterion weights."""
    ahp     = t3_results["ahp"]
    weights = ahp["weights"]          # list[float], order = CRITERIA_KEYS
    cr      = ahp["CR"]
    consistent = cr < 0.1

    crit_labels = ["C1 PeakForecast", "C2 GrowthRate", "C3 MAPE", "C4 PAR", "C5 SeasonalStrength"]
    # Sort descending
    pairs = sorted(zip(weights, crit_labels), reverse=True)
    sorted_w, sorted_labels = zip(*pairs)

    pct_text = [f"{w*100:.1f}%" for w in sorted_w]

    fig = go.Figure(go.Bar(
        x=list(sorted_w),
        y=list(sorted_labels),
        orientation="h",
        text=pct_text,
        textposition="outside",
        marker_color="#1565c0",
        marker_line_width=0,
        hovertemplate="%{y}: %{x:.4f} (%{text})<extra></extra>",
    ))

    cr_label = f"CR = {cr:.4f} — {'Konsisten ✓' if consistent else 'Tidak Konsisten ✗'}"
    fig.add_annotation(
        text=cr_label, xref="paper", yref="paper",
        x=0.99, y=-0.18, showarrow=False,
        font=dict(size=12, color="#2e7d32" if consistent else "#c62828"),
        xanchor="right",
    )

    fig.update_layout(
        title=dict(text="Bobot Kriteria AHP (Prioritas Pemangku Kepentingan)", font=dict(size=14)),
        xaxis=dict(title="Bobot", tickformat=".0%", range=[0, max(sorted_w) * 1.3]),
        yaxis_title="",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=150, r=60, t=60, b=60),
        height=320,
    )
    return fig


# ── 3. TOPSIS closeness coefficient bar chart ─────────────────────────────────

def fig_t3_topsis_scores(t3_results: dict) -> go.Figure:
    """Bar chart of TOPSIS Ci scores, top-2 highlighted."""
    topsis  = t3_results["topsis"]
    zones   = topsis["zones"]
    ci      = topsis["Ci"]
    ranking = topsis["ranking"]

    # Sort by Ci descending
    pairs = sorted(zip(ci, zones), reverse=True)
    sorted_ci, sorted_zones = zip(*pairs)

    colors = [
        TOP2_COLOR if ranking.get(z, 99) <= 2 else OTHER_COLOR
        for z in sorted_zones
    ]
    rank_text = [f"Rank #{ranking.get(z, '—')}" for z in sorted_zones]

    fig = go.Figure(go.Bar(
        x=list(sorted_zones),
        y=list(sorted_ci),
        text=[f"{v:.4f}" for v in sorted_ci],
        textposition="outside",
        marker_color=colors,
        customdata=rank_text,
        hovertemplate="<b>%{x}</b><br>Ci = %{y:.4f}<br>%{customdata}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="TOPSIS — Closeness Coefficient (Ci) per Zona", font=dict(size=14)),
        xaxis_title="Zona PJM",
        yaxis=dict(title="Ci Score", range=[0, max(sorted_ci) * 1.25]),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=60, b=40),
        height=360,
    )

    # Annotate top 2
    for zone in sorted_zones[:2]:
        rank = ranking.get(zone, "?")
        fig.add_annotation(
            x=zone, y=dict(zip(zones, ci))[zone] + max(sorted_ci) * 0.05,
            text=f"🥇 Prioritas #{rank}" if rank == 1 else f"🥈 Prioritas #{rank}",
            showarrow=False, font=dict(size=11, color=TOP2_COLOR),
        )

    return fig


# ── 4. Radar chart — top 3 zones ──────────────────────────────────────────────

def fig_t3_radar(t3_results: dict) -> go.Figure:
    """Spider/radar chart for top-3 zones (DOM, AEP, COMED) × 5 criteria."""
    dm_df  = _get_decision_matrix(t3_results)   # zones × criteria
    topsis = t3_results["topsis"]
    ranking = topsis["ranking"]

    # Pick top 3 by TOPSIS ranking
    top3 = sorted(ranking, key=lambda z: ranking[z])[:3]

    # Normalize criteria to 0–1, invert cost criteria so higher = better
    normed = {}
    for j, (key, ctype) in enumerate(zip(CRITERIA_KEYS, CRITERIA_TYPES)):
        col = dm_df[key].values.astype(float)
        norm = _minmax_normalize(col)
        if ctype == "cost":
            norm = 1 - norm
        normed[key] = dict(zip(ZONES, norm))

    theta = ["C1 PeakForecast", "C2 GrowthRate", "C3 MAPE (inv)", "C4 PAR", "C5 SeasonalStrength"]
    # Close loop
    theta_closed = theta + [theta[0]]

    fig = go.Figure()
    for zone in top3:
        values = [normed[k][zone] for k in CRITERIA_KEYS]
        values_closed = values + [values[0]]
        rank = ranking[zone]
        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=theta_closed,
            fill="toself",
            name=f"{zone} (#{rank})",
            line=dict(color=ZONE_COLORS.get(zone, "#555555"), width=2),
            fillcolor=ZONE_FILLS.get(zone, "rgba(100,100,100,0.10)"),
            hovertemplate="%{theta}: %{r:.3f}<extra>" + zone + "</extra>",
        ))

    fig.update_layout(
        title=dict(text="Profil Kriteria — Top 3 Zona (Radar)", font=dict(size=14)),
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickformat=".1f"),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        paper_bgcolor="#ffffff",
        margin=dict(l=40, r=40, t=70, b=80),
        height=440,
    )
    return fig


# ── 5. Sensitivity analysis ────────────────────────────────────────────────────

def fig_t3_sensitivity(t3_results: dict) -> go.Figure:
    """
    Line chart: vary C1 weight by ±20% in steps of 5%,
    rescale other weights proportionally, recompute TOPSIS Ci per zone.
    """
    ahp     = t3_results["ahp"]
    base_w  = np.array(ahp["weights"])          # shape (5,)
    dm      = t3_results["decision_matrix"]
    topsis  = t3_results["topsis"]
    ranking = topsis["ranking"]

    # Build raw matrix (zones × criteria)
    raw = np.array([
        [dm[k][z] for k in CRITERIA_KEYS]
        for z in ZONES
    ], dtype=float)   # (6, 5)

    # For TOPSIS, benefit criteria maximize, cost minimize
    # Normalize raw matrix (vector normalization as in TOPSIS)
    norms = np.sqrt((raw ** 2).sum(axis=0))
    norms[norms == 0] = 1
    norm_matrix = raw / norms   # (6, 5)

    def topsis_ci(weights: np.ndarray) -> dict[str, float]:
        wm  = norm_matrix * weights             # weighted normalized
        ideal_pos = np.where(
            [t == "benefit" for t in CRITERIA_TYPES],
            wm.max(axis=0), wm.min(axis=0)
        )
        ideal_neg = np.where(
            [t == "benefit" for t in CRITERIA_TYPES],
            wm.min(axis=0), wm.max(axis=0)
        )
        d_pos = np.sqrt(((wm - ideal_pos) ** 2).sum(axis=1))
        d_neg = np.sqrt(((wm - ideal_neg) ** 2).sum(axis=1))
        ci    = d_neg / (d_pos + d_neg + 1e-12)
        return dict(zip(ZONES, ci))

    # Perturbation range
    deltas = np.arange(-0.20, 0.21, 0.05)
    results: dict[str, list] = {z: [] for z in ZONES}

    for delta in deltas:
        new_w = base_w.copy()
        new_w[0] = base_w[0] * (1 + delta)
        # Rescale remaining weights proportionally
        remaining_sum = new_w[1:].sum()
        target = 1 - new_w[0]
        if remaining_sum > 0 and target > 0:
            new_w[1:] = new_w[1:] * target / remaining_sum
        new_w = np.clip(new_w, 0, 1)
        new_w /= new_w.sum()
        ci_dict = topsis_ci(new_w)
        for z in ZONES:
            results[z].append(ci_dict[z])

    delta_pct = [f"{d*100:+.0f}%" for d in deltas]

    fig = go.Figure()
    for zone in ZONES:
        rank = ranking.get(zone, 99)
        is_top2 = rank <= 2
        fig.add_trace(go.Scatter(
            x=delta_pct,
            y=results[zone],
            mode="lines+markers",
            name=f"{zone} (#{rank})",
            line=dict(
                color=ZONE_COLORS.get(zone, "#adb5bd"),
                width=3 if is_top2 else 1.2,
                dash="solid" if is_top2 else "dot",
            ),
            marker=dict(size=6 if is_top2 else 4),
            hovertemplate=f"<b>{zone}</b>  Δw₁=%{{x}}<br>Ci=%{{y:.4f}}<extra></extra>",
        ))

    # Mark the "no change" point with a shape (categorical x-axis)
    zero_idx = delta_pct.index("+0%") if "+0%" in delta_pct else None
    if zero_idx is not None:
        fig.add_shape(
            type="line",
            x0=zero_idx, x1=zero_idx,
            y0=0, y1=1, yref="paper",
            line=dict(dash="dash", color="#9e9e9e", width=1.5),
        )
        fig.add_annotation(
            x=zero_idx, y=1.0, yref="paper",
            text="Bobot asli", showarrow=False,
            font=dict(size=11, color="#757575"), yanchor="bottom",
        )

    fig.update_layout(
        title=dict(text="Analisis Sensitivitas — Variasi Bobot C1 (PeakForecast) ±20%", font=dict(size=14)),
        xaxis_title="Perubahan Bobot C1",
        yaxis=dict(title="Ci Score"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=60, b=100),
        height=420,
    )
    return fig


# ── 6. ELECTRE concordance heatmap ────────────────────────────────────────────

def fig_t3_electre_concordance(t3_results: dict) -> go.Figure:
    """Heatmap of ELECTRE I concordance matrix (6×6)."""
    conc = t3_results["electre"]["concordance"]
    z    = np.array(conc)

    # Mask diagonal (self-comparison = 0)
    for i in range(len(z)):
        z[i][i] = np.nan

    text_vals = [
        [f"{z[i][j]:.3f}" if not np.isnan(z[i][j]) else "—" for j in range(len(ZONES))]
        for i in range(len(ZONES))
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=ZONES,
        y=ZONES,
        text=text_vals,
        texttemplate="%{text}",
        textfont=dict(size=10),
        colorscale="Greens",
        zmin=0, zmax=1,
        colorbar=dict(title="Concordance\nIndex"),
        hovertemplate="<b>%{y}</b> outranks <b>%{x}</b><br>C = %{text}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="ELECTRE I — Matriks Concordance (baris outranks kolom)", font=dict(size=14)),
        xaxis_title="Alternatif j",
        yaxis_title="Alternatif i",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=80, r=20, t=60, b=60),
        height=380,
    )
    return fig
