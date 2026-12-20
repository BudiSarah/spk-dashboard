"""
app.py — SPK Dashboard
Dash (Plotly) dashboard for the 3-stage Decision Support System project.
Run:  python app.py
Open: http://localhost:8050
"""
from __future__ import annotations

import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go

import data_loader
import charts.tahap1 as t1
import charts.tahap2 as t2
import charts.tahap3 as t3

# ── Load data once at startup ──────────────────────────────────────────────────
DATA = data_loader.load_all_data()

# ── Pre-compute all static figures ────────────────────────────────────────────
FIG = {
    # Tahap 1
    "t1_full":     t1.fig_t1_full_series(DATA["t1_csv"]),
    "t1_mape":     t1.fig_t1_mape_heatmap(DATA["t1_metrics"]),
    "t1_forecast": t1.fig_t1_forecast(DATA["t1_csv"], DATA["t1_forecasts"]),
    "t1_stl_Air":  t1.fig_t1_stl(DATA["t1_csv"], "Air"),
    # Tahap 2
    "t2_full":     t2.fig_t2_full_series(DATA["t2_pjme_daily"]),
    "t2_heatmap":  t2.fig_t2_heatmap_hourday(DATA["t2_pjme_heatmap"]),
    "t2_models":   t2.fig_t2_model_comparison(DATA["t2_results"]),
    "t2_loss":     t2.fig_t2_lstm_loss(DATA["lstm_loss"]),
    "t2_overlay":  t2.fig_t2_overlay(DATA["t2_pjme_test"], DATA["t2_sarima"], DATA["t2_hw"]),
    "t2_errhour":  t2.fig_t2_error_by_hour(DATA["t2_pjme_test"], DATA["t2_sarima"], DATA["t2_hw"]),
    # Tahap 3
    "t3_dm":       t3.fig_t3_decision_matrix(DATA["t3_results"]),
    "t3_ahp":      t3.fig_t3_ahp_weights(DATA["t3_results"]),
    "t3_topsis":   t3.fig_t3_topsis_scores(DATA["t3_results"]),
    "t3_radar":    t3.fig_t3_radar(DATA["t3_results"]),
    "t3_sens":     t3.fig_t3_sensitivity(DATA["t3_results"]),
    "t3_electre":  t3.fig_t3_electre_concordance(DATA["t3_results"]),
}

# ── Style constants ────────────────────────────────────────────────────────────
FONT_FAMILY = "'Segoe UI', 'Inter', system-ui, sans-serif"
BG_PAGE     = "#f5f7fa"
BG_CARD     = "#ffffff"
BLUE_DARK   = "#1a237e"
BLUE_MID    = "#1565c0"
BORDER      = "1px solid #e0e0e0"
SHADOW      = "0 1px 3px rgba(0,0,0,0.10)"
RADIUS      = "8px"

CARD_STYLE = {
    "backgroundColor": BG_CARD,
    "border": BORDER,
    "borderRadius": RADIUS,
    "padding": "16px 20px",
    "boxShadow": SHADOW,
    "flex": "1",
    "minWidth": "160px",
    "textAlign": "center",
}
KPI_NUM_STYLE = {
    "fontSize": "22px",
    "fontWeight": "700",
    "color": BLUE_DARK,
    "margin": "4px 0 2px",
}
KPI_LBL_STYLE = {
    "fontSize": "12px",
    "color": "#616161",
    "lineHeight": "1.3",
}

GRAPH_CONFIG = {"displayModeBar": True, "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def kpi_card(value: str, label: str) -> html.Div:
    return html.Div([
        html.Div(value, style=KPI_NUM_STYLE),
        html.Div(label, style=KPI_LBL_STYLE),
    ], style=CARD_STYLE)


def section_title(text: str) -> html.Div:
    return html.Div(text, style={
        "fontSize": "13px", "fontWeight": "600",
        "color": "#424242", "borderLeft": f"3px solid {BLUE_DARK}",
        "paddingLeft": "10px", "margin": "24px 0 8px",
    })


def graph(fig_key: str, height: int | None = None) -> dcc.Graph:
    kwargs: dict = {"figure": FIG[fig_key], "config": GRAPH_CONFIG}
    if height:
        kwargs["style"] = {"height": f"{height}px"}
    return dcc.Graph(**kwargs)


# ── Tab 1 layout ───────────────────────────────────────────────────────────────

def tab1_layout() -> html.Div:
    return html.Div([
        # KPI row
        html.Div([
            kpi_card("6", "Metode Dibandingkan"),
            kpi_card("HW-Mul / SES", "Model Terbaik\n(Air & Sea / Land)"),
            kpi_card("Nov 2026 – Okt 2027", "Periode Forecast"),
            kpi_card("226 bulan", "Rentang Data\n(Jan 2008 – Okt 2026)"),
        ], style={"display": "flex", "gap": "16px", "marginBottom": "20px", "flexWrap": "wrap"}),

        section_title("Data Historis — Kunjungan Wisatawan Mancanegara"),
        graph("t1_full"),

        section_title("Proyeksi 12 Bulan ke Depan (Nov 2026 – Okt 2027)"),
        html.Div([
            html.Div(graph("t1_forecast"),
                     style={"flex": "6", "minWidth": "0"}),
            html.Div(graph("t1_mape"),
                     style={"flex": "4", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}),

        section_title("STL Decomposition"),
        html.Div([
            html.Label("Pilih Jalur Masuk:", style={"fontWeight": "600", "marginRight": "10px"}),
            dcc.Dropdown(
                id="stl-dropdown",
                options=[{"label": e, "value": e} for e in ["Air", "Sea", "Land"]],
                value="Air",
                clearable=False,
                style={"width": "180px", "display": "inline-block", "verticalAlign": "middle"},
            ),
        ], style={"margin": "8px 0 4px"}),
        dcc.Graph(id="stl-chart", config=GRAPH_CONFIG),
    ], style={"padding": "20px"})


# ── Tab 2 layout ───────────────────────────────────────────────────────────────

def tab2_layout() -> html.Div:
    t2r = DATA["t2_results"]
    best_mape = t2r["results"]["SARIMA"]["MAPE"]
    return html.Div([
        html.Div([
            kpi_card("145.392", "Observasi (Jam)"),
            kpi_card("Jan 2002 – Agu 2018", "Periode Data"),
            kpi_card("SARIMA", "Model Terbaik"),
            kpi_card(f"{best_mape:.2f}%", "MAPE Terbaik"),
        ], style={"display": "flex", "gap": "16px", "marginBottom": "20px", "flexWrap": "wrap"}),

        section_title("Deret Waktu PJME — Konsumsi Listrik Harian"),
        graph("t2_full"),

        html.Div([
            html.Div([
                section_title("Profil Musiman (Jam × Hari)"),
                graph("t2_heatmap"),
            ], style={"flex": "1", "minWidth": "0"}),
            html.Div([
                section_title("LSTM — Loss Curve"),
                graph("t2_loss"),
            ], style={"flex": "1", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}),

        section_title("Perbandingan Metrik Semua Model"),
        graph("t2_models"),

        section_title("Overlay Forecast vs Aktual — Test Set 30 Hari"),
        graph("t2_overlay"),

        section_title("MAE per Jam dalam Sehari"),
        graph("t2_errhour"),
    ], style={"padding": "20px"})


# ── Tab 3 layout ───────────────────────────────────────────────────────────────

def tab3_layout() -> html.Div:
    topsis  = DATA["t3_results"]["topsis"]
    ranking = topsis["ranking"]
    top1    = min(ranking, key=lambda z: ranking[z])
    top2    = sorted(ranking, key=lambda z: ranking[z])[1]
    return html.Div([
        html.Div([
            kpi_card("6", "Zona Alternatif"),
            kpi_card("5", "Kriteria Keputusan"),
            kpi_card(f"#{1} {top1}", "Zona Prioritas Utama"),
            kpi_card(f"#{2} {top2}", "Zona Prioritas Kedua"),
        ], style={"display": "flex", "gap": "16px", "marginBottom": "20px", "flexWrap": "wrap"}),

        section_title("Decision Matrix — 6 Zona × 5 Kriteria"),
        graph("t3_dm"),

        html.Div([
            html.Div([
                section_title("Bobot Kriteria (AHP)"),
                graph("t3_ahp"),
            ], style={"flex": "4", "minWidth": "0"}),
            html.Div([
                section_title("TOPSIS — Closeness Coefficient"),
                graph("t3_topsis"),
            ], style={"flex": "6", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}),

        html.Div([
            html.Div([
                section_title("Profil Kriteria — Radar Top 3 Zona"),
                graph("t3_radar"),
            ], style={"flex": "1", "minWidth": "0"}),
            html.Div([
                section_title("Analisis Sensitivitas (Variasi Bobot C1 ±20%)"),
                graph("t3_sens"),
            ], style={"flex": "1", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}),

        section_title("ELECTRE I — Matriks Concordance"),
        graph("t3_electre"),
    ], style={"padding": "20px"})


# ── App layout ─────────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    title="SPK Dashboard — Kelompok 2",
    suppress_callback_exceptions=True,
)

# Expose Flask server for gunicorn: `gunicorn app:server`
server = app.server

app.layout = html.Div([
    # ── Header ──────────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span("Dashboard SPK", style={
                "fontSize": "20px", "fontWeight": "700", "color": "#ffffff",
            }),
            html.Span(" — Peramalan & Multi-Criteria Decision Making", style={
                "fontSize": "16px", "color": "#bbdefb", "marginLeft": "6px",
            }),
        ]),
        html.Div("Kelompok 2 | Sistem Pendukung Keputusan", style={
            "fontSize": "12px", "color": "#90caf9",
        }),
    ], style={
        "backgroundColor": BLUE_DARK,
        "padding": "14px 24px",
        "display": "flex",
        "justifyContent": "space-between",
        "alignItems": "center",
    }),

    # ── Tabs ────────────────────────────────────────────────────────────────
    dcc.Tabs(
        id="main-tabs",
        value="tab-1",
        children=[
            dcc.Tab(label="📈  Tahap 1 — Wisatawan Mancanegara", value="tab-1",
                    selected_style={"fontWeight": "700", "borderTop": f"3px solid {BLUE_DARK}",
                                    "color": BLUE_DARK},
                    style={"fontFamily": FONT_FAMILY, "padding": "10px 20px"}),
            dcc.Tab(label="⚡  Tahap 2 — Beban Listrik PJM",    value="tab-2",
                    selected_style={"fontWeight": "700", "borderTop": f"3px solid {BLUE_DARK}",
                                    "color": BLUE_DARK},
                    style={"fontFamily": FONT_FAMILY, "padding": "10px 20px"}),
            dcc.Tab(label="🏆  Tahap 3 — MCDM (AHP + TOPSIS + ELECTRE)", value="tab-3",
                    selected_style={"fontWeight": "700", "borderTop": f"3px solid {BLUE_DARK}",
                                    "color": BLUE_DARK},
                    style={"fontFamily": FONT_FAMILY, "padding": "10px 20px"}),
        ],
        style={"fontFamily": FONT_FAMILY, "backgroundColor": BG_CARD, "borderBottom": BORDER},
    ),
    html.Div(id="tab-content", style={"backgroundColor": BG_PAGE, "minHeight": "80vh"}),

    # ── Footer ───────────────────────────────────────────────────────────────
    html.Div([
        "Daffa Dhiyaa Candra (2404286)  ·  "
        "Muhammad Attala Rafikasya (2403310)  ·  "
        "Zulfian Rais Almanshur (2400325)",
    ], style={
        "textAlign": "center", "fontSize": "12px",
        "color": "#9e9e9e", "padding": "16px",
        "borderTop": BORDER, "backgroundColor": BG_CARD,
        "fontFamily": FONT_FAMILY,
    }),
], style={"fontFamily": FONT_FAMILY, "margin": "0", "padding": "0"})


# ── Callbacks ──────────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab: str) -> html.Div:
    if tab == "tab-1":
        return tab1_layout()
    if tab == "tab-2":
        return tab2_layout()
    if tab == "tab-3":
        return tab3_layout()
    return html.Div("Tab tidak ditemukan.")


@app.callback(Output("stl-chart", "figure"), Input("stl-dropdown", "value"))
def update_stl(entry_key: str) -> go.Figure:
    cache_key = f"t1_stl_{entry_key}"
    if cache_key not in FIG:
        FIG[cache_key] = t1.fig_t1_stl(DATA["t1_csv"], entry_key)
    return FIG[cache_key]


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8050))
    print(f"Starting SPK Dashboard on http://0.0.0.0:{port} …")
    app.run(host="0.0.0.0", debug=False, port=port)
