"""
Fase 5: Dashboard interattiva semplificata a 4 step — AI-Driven Liquidity Risk & Dual Early Warning.

Avvio locale:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ews_engine import (
    EXO_SCENARIOS,
    PRESET_SCENARIOS,
    add_cross_domain_features,
    apply_exo_scenario,
    apply_user_shock_to_endogenous,
    score_dual_ews,
    translate_comment_to_shock,
)

# ---------------------------------------------------------------------------
# Configurazione pagina (tema nativo in .streamlit/config.toml)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Liquidity Risk & Dual EWS",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

SEM_COLORS = {"Verde": "#15803d", "Giallo": "#d97706", "Rosso": "#dc2626"}
GROUP_COLORS = {"Endogena": "#1d4ed8", "Esogena": "#d97706", "Cross-Domain": "#dc2626"}
PLOTLY_CFG = {"displayModeBar": False}
NEUTRAL_TEXT = PRESET_SCENARIOS["Baseline neutra"]

# Etichette leggibili per il grafico SHAP (evita nomi tecnici grezzi)
FEATURE_LABELS = {
    "current_ratio": "Current ratio (liquidità corr.)",
    "quick_ratio": "Quick ratio (liquidità secca)",
    "cash_ratio": "Cash ratio (cassa immediata)",
    "NWCR_ratio": "Capitale circolante netto (NWCR)",
    "OCF_ratio": "OCF ratio (cassa operativa)",
    "FCFTD_ratio": "FCF / Debito totale",
    "CFTD_ratio": "CF / Debito totale",
    "Debt_to_liabilities_ratio": "Debito / Passività totali",
    "Net_debt_to_OCF_ratio": "Debito netto / OCF",
    "cash_ratio_Lag_1": "Cash ratio (trim. prec.)",
    "OCF_ratio_Lag_1": "OCF ratio (trim. prec.)",
    "FCFTD_ratio_Lag_1": "FCF / Debito (trim. prec.)",
    "OCF_ratio_Delta_QoQ": "Variazione OCF (QoQ)",
    "Euribor_3M": "Euribor 3M",
    "Bank_Credit_Spread_IT": "Spread credito bancario IT",
    "Spread_BTP_Bund_bps": "Spread BTP–Bund (bps)",
    "BLS_Credit_Tightening": "Restrizioni credito (BLS)",
    "HICP_Inflation_IT": "Inflazione HICP Italia",
    "TTF_Gas_Mean": "Prezzo gas TTF (media)",
    "FTSEMIB_Ret_QoQ": "Rendimento FTSE-MIB (QoQ)",
    "Industrials_Ret_QoQ": "Rendimento Industriali (QoQ)",
    "VIX_Max": "Volatilità VIX (max)",
    "Euribor_3M_Delta_QoQ": "Variazione Euribor 3M (QoQ)",
    "Spread_BTP_Bund_Delta_QoQ": "Variazione spread BTP–Bund (QoQ)",
    "TTF_Gas_Shock_QoQ": "Shock prezzo gas TTF (QoQ)",
    "HICP_Inflation_Lag_1": "Inflazione HICP (trim. prec.)",
    "BLS_Tightening_Lag_1": "Restrizioni credito BLS (trim. prec.)",
    "Debt_Cost_Pressure": "Pressione costo del debito",
    "Rollover_Crunch_Exposure": "Esposizione rollover × credit crunch",
    "Energy_Inflation_Strain": "Tensione energia × inflazione",
}


def fmt_int(n: int) -> str:
    """Formatta interi con separatore migliaia italiano (es. 4.000)."""
    return f"{int(n):,}".replace(",", ".")


def fmt_signed(val: float, decimals: int = 4) -> str:
    """Evita '-0.0000' formattando lo zero numerico come '+0.0000'."""
    clean = 0.0 if abs(val) < (0.5 * 10 ** (-decimals)) else val
    return f"{clean:+.{decimals}f}"

STEPS = [
    ("1. Contesto e perimetro", ":material/dataset:"),
    ("2. Scenario what-if", ":material/edit_note:"),
    ("3. Previsioni cash flow", ":material/show_chart:"),
    ("4. Dual early warning", ":material/shield:"),
]

REQUIRED_FILES = {
    "dual_user": PROCESSED_DIR / "Dataset_dual_user_scenario_4000.csv",
    "endo_base": PROCESSED_DIR / "Dataset_synthetic_baseline.csv",
    "exo_hist": PROCESSED_DIR / "Dataset_exogenous_clean.csv",
    "ews_cfg": PROCESSED_DIR / "ews_config_and_metrics.json",
    "model_meta": MODELS_DIR / "cashflow_forecast_metadata.json",
    "ridge": MODELS_DIR / "cashflow_forecast_best_model.joblib",
    "xgb_aux": MODELS_DIR / "cashflow_xgb_shap_aux.joblib",
    "iso_forest": MODELS_DIR / "ews_isolation_forest.joblib",
    "iso_scaler": MODELS_DIR / "ews_anomaly_scaler.joblib",
    "nlp_clf": MODELS_DIR / "user_comment_classifier.joblib",
}


# ---------------------------------------------------------------------------
# Caricamento dati e modelli con cache
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data_bundle() -> dict[str, Any]:
    return {
        "dual_user_exo": pd.read_csv(REQUIRED_FILES["dual_user"], parse_dates=["Date"]),
        "endo_base": pd.read_csv(REQUIRED_FILES["endo_base"]),
        "exo_hist": pd.read_csv(REQUIRED_FILES["exo_hist"], parse_dates=["Date"]),
        "ews_cfg": json.loads(REQUIRED_FILES["ews_cfg"].read_text(encoding="utf-8")),
        "model_meta": json.loads(REQUIRED_FILES["model_meta"].read_text(encoding="utf-8")),
    }


@st.cache_resource(show_spinner=False)
def load_models_bundle() -> dict[str, Any]:
    return {
        "ridge": joblib.load(REQUIRED_FILES["ridge"]),
        "xgb_aux": joblib.load(REQUIRED_FILES["xgb_aux"]),
        "iso_forest": joblib.load(REQUIRED_FILES["iso_forest"]),
        "iso_scaler": joblib.load(REQUIRED_FILES["iso_scaler"]),
        "nlp_clf": joblib.load(REQUIRED_FILES["nlp_clf"]),
    }


missing_files = [str(p) for p in REQUIRED_FILES.values() if not p.exists()]
if missing_files:
    st.error(
        "File richiesti mancanti. Esegui prima la pipeline dei notebook (`01` → `07`):\n\n"
        + "\n".join(f"- `{m}`" for m in missing_files),
        icon=":material/error:",
    )
    st.stop()

try:
    data = load_data_bundle()
    models = load_models_bundle()
except Exception as exc:
    st.error(f"Errore nel caricamento degli artefatti: `{type(exc).__name__}: {exc}`", icon=":material/error:")
    st.stop()

# Configurazione fissa (parametri tecnici non modificabili dall'utente)
ews_cfg = data["ews_cfg"]
model_meta = data["model_meta"]
exo_cols = model_meta["feature_groups"]["exogenous"]
endo_cols = model_meta["feature_groups"]["endogenous"]
feat_cols = model_meta["feature_list"]

W_ENDO = float(ews_cfg["weights"]["w_endo"])
W_EXO = round(1.0 - W_ENDO, 2)
W_SENT = float(ews_cfg["weights"]["w_sent_historical_default"])
T_YELLOW = float(ews_cfg["thresholds"].get("numeric_yellow", 0.40))
T_RED = float(ews_cfg["thresholds"].get("numeric_red", 0.62))
_port_rule = ews_cfg["thresholds"].get("portfolio_semaphore_rule", {})
# Regola semaforo di portafoglio (Alternativa B): basata sulla quota % di osservazioni in Rosso (score >= T_RED)
RED_SHARE_YELLOW = float(_port_rule.get("verde_max_pct", 10.0))
RED_SHARE_RED = float(_port_rule.get("giallo_max_pct", 25.0))
RMSE_OOF = float(ews_cfg["validation_reference"]["gkf_rmse_oof"])
GKF_R2 = float(ews_cfg["validation_reference"]["gkf_r2"])
ALERT_OCF_THR = float(ews_cfg["thresholds"]["alert_ocf_threshold"])
Z80 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci80"])
Z90 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci90"])
CLIP_LO, CLIP_HI = ews_cfg["thresholds"]["display_clip_range"]
ALL_DATES = sorted(data["exo_hist"]["Date"].dt.strftime("%Y-%m-%d").unique().tolist())


# ---------------------------------------------------------------------------
# Stato di sessione essenziale
# ---------------------------------------------------------------------------
def _init_defaults() -> dict[str, Any]:
    return {
        "step_idx": 0,
        "sub_step_3": "3.1 Andamento e bande",
        "sub_step_4": "4.1 Cruscotto semafori",
        "user_comment": "",
        "exo_scenario": "Storico medio",
    }


for k, v in _init_defaults().items():
    if k not in st.session_state:
        st.session_state[k] = v


def go_step(idx: int) -> None:
    st.session_state["step_idx"] = max(0, min(len(STEPS) - 1, idx))


def sync_comment() -> None:
    st.session_state["user_comment"] = st.session_state.get("w_user_comment", "")


def sync_exo_scenario() -> None:
    picked = st.session_state.get("w_exo_scenario")
    if picked in EXO_SCENARIOS:
        st.session_state["exo_scenario"] = picked


def reset_to_neutral() -> None:
    st.session_state["user_comment"] = ""
    st.session_state["w_user_comment"] = ""


def reset_all() -> None:
    for k, v in _init_defaults().items():
        st.session_state[k] = v
    st.session_state["w_user_comment"] = ""
    st.session_state["w_exo_scenario"] = "Storico medio"


# ---------------------------------------------------------------------------
# Calcolo live scenario (default = baseline neutra + storico medio)
# ---------------------------------------------------------------------------
raw_comment = str(st.session_state["user_comment"]).strip()
is_neutral_input = not raw_comment
exo_scenario = str(st.session_state["exo_scenario"])
if exo_scenario not in EXO_SCENARIOS:
    exo_scenario = "Storico medio"
active_shock = translate_comment_to_shock(
    NEUTRAL_TEXT if is_neutral_input else raw_comment,
    models["nlp_clf"],
)
score_val = float(active_shock["sentiment_intensity_score"])
pred_cls = str(active_shock["predicted_class"])
guardrail_used = bool(active_shock.get("negation_guardrail_applied", False))
EXO_SUBW = ews_cfg["weights"]["exo_subweights"]


@st.cache_data(show_spinner=False, max_entries=1)
def compute_baseline_scored() -> pd.DataFrame:
    """Calcola e memorizza una sola volta la baseline neutra su tutto il portafoglio."""
    df_endo_b = data["endo_base"]
    df_exo_part_b = data["dual_user_exo"][["Date"] + exo_cols]
    df_dual_b = add_cross_domain_features(df_endo_b, df_exo_part_b, exo_cols)
    df_dual_b.loc[df_dual_b["OCF_ratio"] <= 0, "Net_debt_to_OCF_ratio"] = 25.0
    df_sb, _ = score_dual_ews(
        df_dual_b,
        ridge_model=models["ridge"],
        xgb_model=models["xgb_aux"],
        iso_forest=models["iso_forest"],
        anom_scaler=models["iso_scaler"],
        df_exo_hist=data["exo_hist"],
        model_meta=model_meta,
        ews_cfg=ews_cfg,
        sentiment_score_val=0.0,
        w_endo=W_ENDO, w_exo=W_EXO, w_sent=W_SENT,
        t_yellow=T_YELLOW, t_red=T_RED,
        compute_shap_matrix=False,
    )
    return df_sb


@st.cache_data(show_spinner=False, max_entries=64)
def run_user_scoring(shock_json_str: str, exo_scenario_key: str) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Calcola solo lo scenario what-if utente (endogeno + contesto macro) con cache limitata."""
    shock_dict = json.loads(shock_json_str)
    s_val = float(shock_dict["sentiment_intensity_score"])
    df_endo_u = apply_user_shock_to_endogenous(data["endo_base"], shock_dict)
    df_exo_part_u = apply_exo_scenario(
        data["dual_user_exo"][["Date"] + exo_cols], data["exo_hist"], exo_cols, EXO_SUBW, exo_scenario_key
    )
    df_dual_u = add_cross_domain_features(df_endo_u, df_exo_part_u, exo_cols)
    return score_dual_ews(
        df_dual_u,
        ridge_model=models["ridge"],
        xgb_model=models["xgb_aux"],
        iso_forest=models["iso_forest"],
        anom_scaler=models["iso_scaler"],
        df_exo_hist=data["exo_hist"],
        model_meta=model_meta,
        ews_cfg=ews_cfg,
        sentiment_score_val=s_val,
        w_endo=W_ENDO, w_exo=W_EXO, w_sent=W_SENT,
        t_yellow=T_YELLOW, t_red=T_RED,
        compute_shap_matrix=True,
    )


df_base = compute_baseline_scored()
df_user, shap_mat = run_user_scoring(json.dumps(active_shock, sort_keys=True), exo_scenario)


# ---------------------------------------------------------------------------
# Sidebar essenziale: navigazione + riepilogo fisso + reset
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/analytics: Liquidity Risk EWS")
    st.caption("Percorso guidato in 4 step")

    for i, (label, icon) in enumerate(STEPS):
        st.button(
            label,
            key=f"nav_step_{i}",
            icon=icon,
            type="primary" if st.session_state["step_idx"] == i else "tertiary",
            width="stretch",
            on_click=go_step,
            args=(i,),
        )

    st.space("small")
    with st.container(border=True):
        st.caption("Riepilogo attivo")
        st.markdown("**Portafoglio:** `4.000` profili")
        st.markdown(f"**Orizzonte:** `{ALL_DATES[0][:7]}` → `{ALL_DATES[-1][:7]}`")
        st.markdown("**Regimi:** tutti (`22` trimestri)")
        exo_badge_col = {"Favorevole": "green", "Storico medio": "blue", "Stress moderato": "orange", "Crisi 2022": "red"}.get(exo_scenario, "gray")
        st.markdown("**Macro (esogeno):**")
        st.badge(exo_scenario, color=exo_badge_col)
        st.markdown("**Scenario aziendale:**")
        b_col = {"Scenario_Negativo": "red", "Scenario_Neutro": "blue", "Scenario_Positivo": "green"}.get(pred_cls, "gray")
        st.badge(f"{pred_cls.replace('Scenario_', '')} ({score_val:+.2f})", color=b_col)

    st.button(
        "Ripristina baseline",
        icon=":material/restart_alt:",
        width="stretch",
        on_click=reset_all,
    )


# ---------------------------------------------------------------------------
# Helpers UI riutilizzabili
# ---------------------------------------------------------------------------
cur_step = int(st.session_state["step_idx"])
st.progress((cur_step + 1) / len(STEPS), text=f"Step {cur_step + 1} di {len(STEPS)} — {STEPS[cur_step][0]}")


def info_popover(title: str, body: str) -> None:
    """Piccola legenda cliccabile con etichetta uniforme non troncata."""
    with st.popover("Info", icon=":material/info:", width="content"):
        st.markdown(f"**{title}**")
        st.caption(body)


def card_header_with_info(heading: str, info_title: str, info_body: str, *, icon: str | None = None) -> None:
    """Intestazione card con titolo a sinistra e popover Info sempre allineato e leggibile."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader(heading, icon=icon, width="content")
        info_popover(info_title, info_body)


def _sem_state(value: float) -> str:
    return "Verde" if value < T_YELLOW else ("Giallo" if value < T_RED else "Rosso")


def _portfolio_sem_state(red_share_pct: float) -> str:
    """Semaforo di portafoglio sulla quota % di osservazioni in fascia Rosso (soglie individuali 0.40 / 0.62 invariate)."""
    return "Verde" if red_share_pct < RED_SHARE_YELLOW else ("Giallo" if red_share_pct < RED_SHARE_RED else "Rosso")


SEM_UI = {
    "Verde": {
        "badge_color": "green",
        "icon": ":material/check_circle:",
        "headline": "Basso rischio di liquidità",
    },
    "Giallo": {
        "badge_color": "orange",
        "icon": ":material/warning:",
        "headline": "Area di attenzione",
    },
    "Rosso": {
        "badge_color": "red",
        "icon": ":material/error:",
        "headline": "Tensione critica di liquidità",
    },
}


def build_traffic_light_html(active_sem: str) -> str:
    """Semaforo verticale (Rosso / Giallo / Verde) in HTML puro con div circolari (non filtrato da DOMPurify)."""
    specs = [
        ("Rosso", "#ef4444", "0 0 14px 4px rgba(239,68,68,0.65), inset 0 -3px 6px rgba(127,29,29,0.55)", "#4c1d1d"),
        ("Giallo", "#facc15", "0 0 14px 4px rgba(250,204,21,0.68), inset 0 -3px 6px rgba(113,63,18,0.45)", "#4a3b14"),
        ("Verde", "#22c55e", "0 0 14px 4px rgba(34,197,94,0.65), inset 0 -3px 6px rgba(20,83,45,0.55)", "#173d26"),
    ]
    lamps_html = []
    for name, bright, glow, dim in specs:
        if name == active_sem:
            lamp_style = (
                f"width:34px;height:34px;border-radius:50%;"
                f"background:radial-gradient(circle at 35% 32%, #ffffff 0%, {bright} 38%, {bright} 100%);"
                f"box-shadow:{glow};border:2px solid #ffffff;"
            )
        else:
            lamp_style = (
                f"width:34px;height:34px;border-radius:50%;"
                f"background:{dim};border:1.5px solid #334155;opacity:0.65;"
            )
        lamps_html.append(f'<div title="{name}" style="{lamp_style}"></div>')

    return (
        f'<div role="img" aria-label="Semaforo attivo: {active_sem}" '
        f'style="display:flex;align-items:center;justify-content:center;padding:2px 0;">'
        f'<div style="width:62px;padding:12px 10px;border-radius:20px;'
        f'background:linear-gradient(180deg, #1e293b 0%, #0f172a 100%);'
        f'border:2px solid #334155;box-shadow:0 4px 12px rgba(15,23,42,0.18);'
        f'display:flex;flex-direction:column;align-items:center;gap:10px;">'
        f'{"".join(lamps_html)}'
        f'</div></div>'
    )


def render_traffic_light_banner() -> None:
    """Banner principale Step 4 con semaforo grafico Rosso/Giallo/Verde (regola % Rosso di portafoglio)."""
    comb_u = float(df_user["combined_risk_score"].mean())
    comb_b = float(df_base["combined_risk_score"].mean())

    order_sem = ["Verde", "Giallo", "Rosso"]
    pct_u = (df_user["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0) / len(df_user) * 100).to_dict()
    pct_b = (df_base["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0) / len(df_base) * 100).to_dict()
    red_u = float(pct_u["Rosso"])
    red_b = float(pct_b["Rosso"])
    sem_u = _portfolio_sem_state(red_u)
    sem_b = _portfolio_sem_state(red_b)
    ui = SEM_UI[sem_u]

    with st.container(border=True):
        c_lamp, c_info = st.columns([0.85, 4.15], vertical_alignment="center")
        with c_lamp:
            st.html(build_traffic_light_html(sem_u), width="content")
        with c_info:
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.badge(
                        f"SEMAFORO {sem_u.upper()}",
                        icon=ui["icon"],
                        color=ui["badge_color"],
                    )
                    if abs(red_u - red_b) >= 0.05 or abs(comb_u - comb_b) >= 0.0005:
                        arrow_txt = f"Baseline: {sem_b} ({red_b:.1f}%) → What-if: {sem_u} ({red_u:.1f}%)"
                    else:
                        arrow_txt = f"Scenario neutro attivo (quota in Rosso: {red_u:.1f}%)"
                    st.caption(arrow_txt)
                info_popover(
                    "Criterio del semaforo di portafoglio",
                    f"Ogni singola azienda viene classificata con le soglie invariate della Fase 4 "
                    f"(Verde < {T_YELLOW:.2f}, Giallo {T_YELLOW:.2f}–{T_RED:.2f}, Rosso ≥ {T_RED:.2f}). "
                    f"Il semaforo principale evita che la media nasconda le code di rischio e misura la quota di aziende in **Rosso**: "
                    f"**Verde (< {RED_SHARE_YELLOW:.0f}%)**, **Giallo ({RED_SHARE_YELLOW:.0f}%–{RED_SHARE_RED:.0f}%)**, **Rosso (≥ {RED_SHARE_RED:.0f}%)**.",
                )

            st.markdown(f"### Semaforo **{sem_u}** — {ui['headline']}")
            st.caption(
                f"Quota osservazioni in Rosso: {red_u:.1f}% (score medio: {comb_u:.3f}) · "
                f"Regola portafoglio: Verde < {RED_SHARE_YELLOW:.0f}%, Giallo {RED_SHARE_YELLOW:.0f}–{RED_SHARE_RED:.0f}%, Rosso ≥ {RED_SHARE_RED:.0f}%"
            )
            with st.container(horizontal=True, gap="small"):
                st.badge(f"Verde: {pct_u['Verde']:.1f}%", color="green", icon=":material/circle:")
                st.badge(f"Giallo: {pct_u['Giallo']:.1f}%", color="orange", icon=":material/circle:")
                d_red = red_u - red_b
                red_lbl = f"Rosso: {red_u:.1f}%"
                if abs(d_red) >= 0.05:
                    red_lbl += f" ({d_red:+.1f} pp)"
                st.badge(red_lbl, color="red", icon=":material/circle:")


def make_gauge(title: str, value: float) -> go.Figure:
    col_bar = SEM_COLORS[_sem_state(value)]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"valueformat": ".3f", "font": {"size": 24}},
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 1], "tickwidth": 1, "dtick": 0.25, "tickfont": {"size": 10}},
            "bar": {"color": col_bar, "thickness": 0.32},
            "steps": [
                {"range": [0, T_YELLOW], "color": "rgba(34, 197, 94, 0.22)"},
                {"range": [T_YELLOW, T_RED], "color": "rgba(250, 204, 21, 0.26)"},
                {"range": [T_RED, 1.0], "color": "rgba(239, 68, 68, 0.22)"},
            ],
            "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.85, "value": value},
        },
    ))
    fig.update_layout(height=175, margin=dict(l=22, r=26, t=38, b=4))
    return fig


def render_step_footer(step_idx: int) -> None:
    st.space("medium")
    c_prev, c_mid, c_next = st.columns([1.3, 1.4, 1.3], vertical_alignment="center")
    with c_prev:
        if step_idx > 0:
            st.button(
                f"Step {step_idx} · Indietro",
                icon=":material/arrow_back:",
                width="stretch",
                key=f"btn_prev_{step_idx}",
                on_click=go_step,
                args=(step_idx - 1,),
            )
    with c_mid:
        st.caption(f"Passaggio {step_idx + 1} di {len(STEPS)}", text_alignment="center")
    with c_next:
        if step_idx < len(STEPS) - 1:
            st.button(
                f"Avanti · Step {step_idx + 2}",
                icon=":material/arrow_forward:",
                icon_position="right",
                type="primary",
                width="stretch",
                key=f"btn_next_{step_idx}",
                on_click=go_step,
                args=(step_idx + 1,),
            )


def render_kpi_strip() -> None:
    cf_b = float(df_base["pred_ocf_ridge"].mean())
    cf_u = float(df_user["pred_ocf_ridge"].mean())
    cf_d = cf_u - cf_b
    endo_m = float(df_user["endo_risk_score"].mean())
    exo_m = float(df_user["exo_risk_score"].mean())
    exo_b = float(df_base["exo_risk_score"].mean())
    exo_d = exo_m - exo_b
    comb_m = float(df_user["combined_risk_score"].mean())
    comb_b = float(df_base["combined_risk_score"].mean())
    red_pct_u = float((df_user["ews_semaphore"] == "Rosso").mean() * 100)
    sem = _portfolio_sem_state(red_pct_u)

    r1_c1, r1_c2 = st.columns(2)
    r1_c1.metric(
        "Cash flow atteso t+1 (OCF ratio)",
        f"{cf_u:+.4f}",
        f"{cf_d:+.4f}" if abs(cf_d) >= 5e-5 else 0,
        delta_description="vs baseline",
        help="Media del rapporto Flusso di Cassa Operativo / Passività Correnti previsto nel trimestre successivo (modello Ridge). Più alto è, migliore è la liquidità.",
        border=True,
        height="stretch",
    )
    r1_c2.metric(
        f"Risk score combinato — {sem}",
        f"{comb_m:.3f}",
        f"{comb_m - comb_b:+.3f}" if abs(comb_m - comb_b) >= 5e-4 else 0,
        delta_color="inverse",
        delta_description="vs baseline",
        help=f"Media dello score combinato [0, 1] (endogeno {int(W_ENDO*100)}% + esogeno {int(W_EXO*100)}%). L'etichetta riflette il semaforo di portafoglio su % Rosso ({red_pct_u:.1f}%): Verde < {RED_SHARE_YELLOW:.0f}%, Giallo {RED_SHARE_YELLOW:.0f}–{RED_SHARE_RED:.0f}%, Rosso ≥ {RED_SHARE_RED:.0f}%.",
        border=True,
        height="stretch",
    )
    r2_c1, r2_c2 = st.columns(2)
    r2_c1.metric(
        "Alert endogeno (azienda)",
        f"{endo_m:.3f}",
        f"{int(df_user['endo_anomaly_flag'].sum())} anomalie IF",
        delta_color="off",
        help="Rischio interno [0, 1]: previsione Ridge sotto soglia, stress di bilancio, rischio credit crunch (XGBoost) e anomalie rilevate da Isolation Forest.",
        border=True,
        height="stretch",
    )
    r2_c2.metric(
        "Alert esogeno (macro e mercato)",
        f"{exo_m:.3f}",
        f"{exo_d:+.3f}" if abs(exo_d) >= 5e-4 else 0,
        delta_color="inverse",
        delta_description="vs baseline" if abs(exo_d) >= 5e-4 else exo_scenario,
        help="Rischio esterno [0, 1] ancorato ai 22 trimestri storici (tassi BCE, spread BTP-Bund, restrizioni BLS, inflazione, gas TTF e VIX) e shiftato in base al contesto macro scelto in Step 2.",
        border=True,
        height="stretch",
    )


def render_compact_warnings() -> None:
    n_ocf_neg = int(df_user["ocf_non_positive_flag"].sum())
    n_crunch = int(df_user["credit_crunch_flag"].sum())
    msgs = []
    if n_ocf_neg > 0:
        msgs.append(f"`OCF ≤ 0` su **{fmt_int(n_ocf_neg)}** profili (rapporto Debito/OCF saturato a `+25.0`)")
    if abs(score_val) > 1.0:
        msgs.append(f"Shock estremo: valori visualizzati limitati a `[{CLIP_LO}, {CLIP_HI}]`")
    if n_crunch > 0:
        msgs.append(f"**Credit crunch** attivo su **{fmt_int(n_crunch)}** profili")
    if msgs:
        st.warning(" · ".join(msgs), icon=":material/warning:")


# ---------------------------------------------------------------------------
# STEP 1 — Contesto e perimetro (sola lettura, configurazione predefinita)
# ---------------------------------------------------------------------------
if cur_step == 0:
    st.title("Contesto e perimetro di analisi", icon=":material/dataset:")
    st.caption("Il sistema analizza l'intero portafoglio simulato su tutto l'arco storico disponibile, senza filtri preliminari.")

    c1, c2 = st.columns(2, border=True)
    with c1:
        st.markdown("#### :material/groups: 1.1 Profilo di analisi")
        st.badge("Portafoglio fisso", icon=":material/lock:", color="blue")
        st.markdown("**Portafoglio sintetico da 4.000 aziende**")
        st.caption(
            "Profili contabili corporate generati via Gaussian Copula a partire dai bilanci reali "
            "FTSE-MIB (escluse società finanziarie e assicurative)."
        )
    with c2:
        st.markdown("#### :material/calendar_month: 1.2 Orizzonte e regime macro")
        st.badge("Intero arco storico", icon=":material/lock:", color="blue")
        st.markdown(f"**22 trimestri storici**\n\n`{ALL_DATES[0]}` → `{ALL_DATES[-1]}`")
        st.caption(
            "Include automaticamente sia i trimestri normali sia gli episodi storici di stress "
            "macroeconomico (tassi BCE, energia e inflazione 2022–2023)."
        )

    st.space("small")
    stress_pct = (df_base["macro_stress_regime"] == "Stress Macro").mean() * 100
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Osservazioni",
        fmt_int(len(df_base)),
        help="Numero totale di profili azienda × trimestre analizzati nello stress-test controfattuale.",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Trimestri storici",
        f"{df_base['Date'].nunique()} / 22",
        help="Copertura completa della serie esogena BCE/Eurostat/mercato.",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Quota stress macro",
        f"{stress_pct:.1f}%",
        help="Trimestri in cui le banche restringono il credito (BLS > 5) o lo spread BTP-Bund supera 150 bps.",
        border=True,
        height="stretch",
    )

    render_step_footer(cur_step)


# ---------------------------------------------------------------------------
# STEP 2 — Scenario what-if (preset neutro + testo libero, niente avanzati)
# ---------------------------------------------------------------------------
elif cur_step == 1:
    st.title("Scenario what-if", icon=":material/edit_note:")
    st.caption("Parti dalla baseline neutra oppure descrivi in italiano un'ipotesi aziendale per simulare l'impatto sulla liquidità.")

    left, right = st.columns([1.15, 1.05])
    with left.container(border=True, height="stretch"):
        card_header_with_info(
            "2.1 Definizione scenario",
            "Come funzionano i due canali",
            "Il commento in italiano (incluse le negazioni) modifica solo gli indicatori aziendali interni. "
            "Il selettore di contesto macro applica uno shock separato alle variabili esterne (tassi, spread, credito BLS, gas e inflazione), "
            "ricalcolando anche i canali cross-domain e le previsioni di cash flow.",
            icon=":material/chat:",
        )

        st.button(
            "Baseline neutra (nessuno shock)",
            icon=":material/horizontal_rule:",
            type="primary" if is_neutral_input else "secondary",
            on_click=reset_to_neutral,
        )
        st.text_area(
            "Descrivi uno scenario aziendale (opzionale)",
            value=st.session_state["user_comment"],
            height=100,
            placeholder="Es.: Forte calo degli incassi dai clienti e peggioramento dei flussi di cassa operativi",
            key="w_user_comment",
            on_change=sync_comment,
        )
        if is_neutral_input:
            st.caption("Nessun testo inserito: è attivo lo **scenario aziendale neutro**.")
        else:
            st.caption("Per tornare alla condizione neutra, svuota il campo o premi **Baseline neutra**.")

        st.space("small")
        st.markdown("**Contesto macroeconomico (alert esogeno)**")
        st.segmented_control(
            "Contesto macroeconomico",
            list(EXO_SCENARIOS.keys()),
            default=exo_scenario,
            label_visibility="collapsed",
            key="w_exo_scenario",
            on_change=sync_exo_scenario,
        )
        st.caption(EXO_SCENARIOS[exo_scenario]["description"])

    with right.container(border=True, height="stretch"):
        st.subheader("Interpretazione automatica", icon=":material/psychology:")
        b_color = {"Scenario_Negativo": "red", "Scenario_Neutro": "blue", "Scenario_Positivo": "green"}.get(pred_cls, "gray")
        st.badge(pred_cls.replace("_", " "), icon=":material/label:", color=b_color)
        if guardrail_used:
            st.badge("Negazione riconosciuta", icon=":material/verified_user:", color="blue")

        st.metric(
            "Score intensità",
            fmt_signed(score_val, 4),
            help="Valore tra -1.25 (forte peggioramento) e +1.25 (forte miglioramento); 0.00 = nessuno shock.",
            border=False,
        )
        adj = active_shock["endogenous_adjustments"]
        st.markdown(
            f"""| Indicatore | Variazione |
| :--- | ---: |
| Liquidità (mult.) | `×{adj['liquidity_ratios_multiplier']:.4f}` |
| OCF ratio | `{fmt_signed(adj['ocf_ratio_shift'], 4)}` |
| FCF / CFTD | `{fmt_signed(adj['fcf_cftd_ratio_shift'], 4)}` |
| NWCR ratio | `{fmt_signed(adj['nwcr_ratio_shift'], 4)}` |
| Leva (debito) | `{fmt_signed(adj['debt_ratio_shift'], 4)}` |"""
        )
        if abs(score_val) > 1.0:
            st.warning(f"Shock estremo: le previsioni saranno limitate in `[{CLIP_LO}, {CLIP_HI}]`.", icon=":material/warning:")

        exo_b_m = float(df_base["exo_risk_score"].mean())
        exo_u_m = float(df_user["exo_risk_score"].mean())
        d_exo = exo_u_m - exo_b_m
        d_exo_col = "red" if d_exo >= 5e-4 else ("green" if d_exo <= -5e-4 else "gray")
        d_spread = float(df_user["Spread_BTP_Bund_bps"].mean() - df_base["Spread_BTP_Bund_bps"].mean())
        d_gas = float(df_user["TTF_Gas_Mean"].mean() - df_base["TTF_Gas_Mean"].mean())
        d_bls = float(df_user["BLS_Credit_Tightening"].mean() - df_base["BLS_Credit_Tightening"].mean())
        st.caption(
            f"**Macro attivo ({exo_scenario}):** alert esogeno **{exo_u_m:.3f}** "
            f"(:{d_exo_col}[{fmt_signed(d_exo, 3)}] vs storico) · "
            f"Spread **{d_spread:+.0f}** bps · Gas **{d_gas:+.1f}** · BLS **{d_bls:+.1f}**"
        )

    render_step_footer(cur_step)


# ---------------------------------------------------------------------------
# STEP 3 — Previsioni cash flow (più leggibile + legende (i))
# ---------------------------------------------------------------------------
elif cur_step == 2:
    st.title("Previsioni cash flow", icon=":material/show_chart:")
    st.caption("Confronto tra evoluzione attesa in condizione neutra (baseline) e nello scenario selezionato.")

    render_kpi_strip()
    render_compact_warnings()

    sub3 = st.segmented_control(
        "Sotto-step 3",
        ["3.1 Andamento e bande", "3.2 Impatto Δ per regime"],
        default=st.session_state["sub_step_3"],
        label_visibility="collapsed",
        key="ctrl_sub3",
    )
    if sub3:
        st.session_state["sub_step_3"] = sub3
    sub3 = st.session_state["sub_step_3"]

    if sub3 == "3.1 Andamento e bande":
        with st.container(border=True):
            card_header_with_info(
                "Andamento trimestrale e bande di incertezza",
                "Come leggere questo grafico",
                "La linea blu mostra il cash flow atteso medio senza shock; la linea rossa mostra lo scenario what-if. "
                f"Le fasce azzurre indicano il margine di errore statistico del modello (±1.28×RMSE ≈ ±{Z80*RMSE_OOF:.2f} all'80% e "
                f"±1.64×RMSE ≈ ±{Z90*RMSE_OOF:.2f} al 90%). Sotto la linea tratteggiata {ALERT_OCF_THR:.3f} scatta la soglia di attenzione.",
            )

            ts_b = df_base.groupby("Date", as_index=False).agg(
                pred=("pred_ocf_ridge", "mean"),
                ci80_low=("ci80_low", "mean"), ci80_high=("ci80_high", "mean"),
                ci90_low=("ci90_low", "mean"), ci90_high=("ci90_high", "mean"),
            )
            ts_u = df_user.groupby("Date", as_index=False).agg(pred=("pred_ocf_ridge", "mean"))

            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=pd.concat([ts_b["Date"], ts_b["Date"].iloc[::-1]]),
                y=pd.concat([ts_b["ci90_high"], ts_b["ci90_low"].iloc[::-1]]),
                fill="toself", fillcolor="rgba(29, 78, 216, 0.10)", line=dict(width=0),
                name="Banda incertezza 90%", hoverinfo="skip",
            ))
            fig_ts.add_trace(go.Scatter(
                x=pd.concat([ts_b["Date"], ts_b["Date"].iloc[::-1]]),
                y=pd.concat([ts_b["ci80_high"], ts_b["ci80_low"].iloc[::-1]]),
                fill="toself", fillcolor="rgba(29, 78, 216, 0.20)", line=dict(width=0),
                name="Banda incertezza 80%", hoverinfo="skip",
            ))
            fig_ts.add_trace(go.Scatter(
                x=ts_b["Date"], y=ts_b["pred"], mode="lines+markers",
                name="Baseline neutra", line=dict(color="#1d4ed8", width=2.4),
            ))
            fig_ts.add_trace(go.Scatter(
                x=ts_u["Date"], y=ts_u["pred"], mode="lines+markers",
                name="Scenario what-if", line=dict(color="#dc2626", width=2.6, dash="dash"),
            ))
            fig_ts.add_hline(
                y=ALERT_OCF_THR, line_dash="dot", line_color="#0f172a",
                annotation_text=f"Soglia attenzione ({ALERT_OCF_THR:.3f})",
                annotation_position="top left", annotation_yshift=8,
            )
            fig_ts.update_layout(
                height=400, margin=dict(l=20, r=20, t=34, b=20),
                yaxis_title="Cash flow atteso (OCF ratio)", xaxis_title="Trimestre",
                legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
            )
            st.plotly_chart(fig_ts, width="stretch", config=PLOTLY_CFG)

    else:
        df_delta = pd.DataFrame({
            "Delta": df_user["pred_ocf_ridge"].to_numpy() - df_base["pred_ocf_ridge"].to_numpy(),
            "Regime": df_user["macro_stress_regime"].to_numpy(),
        })
        c_chart, c_sum = st.columns([1.55, 1.0])
        with c_chart.container(border=True, height="stretch"):
            card_header_with_info(
                "Variazione attesa (Δ) per regime",
                "Cos'è il Δ (Delta)",
                "È la differenza tra il cash flow previsto nello scenario what-if e quello della baseline neutra. "
                "Valori negativi indicano un peggioramento della cassa; il confronto separa trimestri normali da trimestri di stress macro.",
            )
            fig_d = px.histogram(
                df_delta, x="Delta", color="Regime", barmode="overlay", nbins=40,
                color_discrete_map={"Normale": "#1d4ed8", "Stress Macro": "#dc2626"},
                opacity=0.55,
            )
            fig_d.add_vline(
                x=float(df_delta["Delta"].mean()), line_dash="dash", line_color="#0f172a",
                annotation_text=f"Media {df_delta['Delta'].mean():+.3f}",
                annotation_position="top", annotation_yshift=6,
            )
            fig_d.update_layout(
                height=340, margin=dict(l=20, r=20, t=42, b=20),
                xaxis_title="Δ cash flow atteso", yaxis_title="Numero di aziende",
                legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
            )
            st.plotly_chart(fig_d, width="stretch", config=PLOTLY_CFG)

        with c_sum.container(border=True, height="stretch"):
            st.subheader("Sintesi")
            pct_worse = float((df_delta["Delta"] < -1e-6).mean() * 100)
            pct_better = float((df_delta["Delta"] > 1e-6).mean() * 100)
            st.metric("Media Δ", f"{df_delta['Delta'].mean():+.4f}", border=True)
            st.metric("Mediana Δ", f"{df_delta['Delta'].median():+.4f}", border=True)
            st.space("stretch")
            st.caption(f"In peggioramento: **{pct_worse:.1f}%** · in miglioramento: **{pct_better:.1f}%**")

        with st.container(border=True):
            st.markdown("**Confronto sintetico tra regimi**")
            tbl_reg = df_delta.groupby("Regime")["Delta"].agg(["count", "mean", "median"]).reset_index()
            tbl_reg.columns = ["Regime", "N", "Media", "Med."]
            st.dataframe(
                tbl_reg.round(4),
                hide_index=True,
                width="stretch",
                column_config={
                    "Regime": st.column_config.TextColumn("Regime"),
                    "N": st.column_config.NumberColumn("Osservazioni", format="%d"),
                    "Media": st.column_config.NumberColumn("Media Δ", format="%+.4f"),
                    "Med.": st.column_config.NumberColumn("Mediana Δ", format="%+.4f"),
                },
            )

    render_step_footer(cur_step)


# ---------------------------------------------------------------------------
# STEP 4 — Dual early warning (SOLO 4.1 e 4.2)
# ---------------------------------------------------------------------------
else:
    st.title("Dual early warning", icon=":material/shield:")
    st.caption(f"Semaforo basato su rischio aziendale interno ({int(W_ENDO*100)}%) e rischio macro esterno ({int(W_EXO*100)}%).")

    render_traffic_light_banner()
    render_kpi_strip()
    render_compact_warnings()

    sub4 = st.segmented_control(
        "Sotto-step 4",
        ["4.1 Cruscotto semafori", "4.2 Explainability (SHAP)"],
        default=st.session_state["sub_step_4"],
        label_visibility="collapsed",
        key="ctrl_sub4",
    )
    if sub4:
        st.session_state["sub_step_4"] = sub4
    sub4 = st.session_state["sub_step_4"]

    if sub4 == "4.1 Cruscotto semafori":
        st.caption(f"Valori medi dei 3 pilastri (scala individuale invariata: Verde < {T_YELLOW:.2f}, Giallo {T_YELLOW:.2f}–{T_RED:.2f}, Rosso ≥ {T_RED:.2f}).")
        endo_m = float(df_user["endo_risk_score"].mean())
        exo_m = float(df_user["exo_risk_score"].mean())
        comb_m = float(df_user["combined_risk_score"].mean())

        gauge_specs = [
            ("Alert endogeno", endo_m, "Indicatore di rischio endogeno"),
            ("Alert esogeno", exo_m, "Indicatore di rischio esogeno"),
            ("Risk combinato", comb_m, "Indicatore di rischio combinato"),
        ]
        for col, (g_title, g_val, g_alt) in zip(st.columns(3), gauge_specs):
            g_sem = _sem_state(g_val)
            g_ui = SEM_UI[g_sem]
            with col.container(border=True, height="stretch"):
                st.plotly_chart(make_gauge(g_title, g_val), width="stretch", config=PLOTLY_CFG, alt=g_alt)
                with st.container(horizontal=True, horizontal_alignment="center"):
                    st.badge(g_sem, icon=g_ui["icon"], color=g_ui["badge_color"])

        order_sem = ["Verde", "Giallo", "Rosso"]
        sb = df_base["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0)
        su = df_user["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0)

        with st.container(border=True):
            card_header_with_info(
                "Distribuzione semafori: baseline vs what-if",
                "Soglie del semaforo",
                f"**Verde (< {T_YELLOW:.2f}):** basso rischio. **Giallo ([{T_YELLOW:.2f}, {T_RED:.2f})):** area di attenzione. "
                f"**Rosso (≥ {T_RED:.2f}):** tensione critica di liquidità.",
            )
            pb_vals = (sb / len(df_base) * 100).round(2)
            pu_vals = (su / len(df_user) * 100).round(2)
            if not np.allclose(pb_vals, pu_vals):
                st.caption(
                    f"Variazione quota What-if vs Baseline: "
                    f"Verde **{pu_vals['Verde'] - pb_vals['Verde']:+.1f} pp** · "
                    f"Giallo **{pu_vals['Giallo'] - pb_vals['Giallo']:+.1f} pp** · "
                    f"Rosso **{pu_vals['Rosso'] - pb_vals['Rosso']:+.1f} pp**"
                )
            df_sem_plot = pd.DataFrame({
                "Semaforo": order_sem * 2,
                "Quota_%": list(pb_vals) + list(pu_vals),
                "Scenario": ["Baseline"] * 3 + ["What-if"] * 3,
            })
            fig_sem = px.bar(
                df_sem_plot, x="Semaforo", y="Quota_%", color="Scenario", barmode="group",
                text=df_sem_plot["Quota_%"].map(lambda v: f"{v:.1f}%"),
                color_discrete_map={"Baseline": "#1d4ed8", "What-if": "#dc2626"},
            )
            fig_sem.update_traces(textposition="outside")
            fig_sem.update_layout(
                height=300, margin=dict(l=20, r=20, t=28, b=15),
                yaxis_title="% osservazioni",
                yaxis_range=[0, max(float(df_sem_plot["Quota_%"].max()) * 1.24, 15)],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_sem, width="stretch", config=PLOTLY_CFG, alt="Distribuzione percentuale semafori baseline e what-if")

        with st.container(border=True):
            card_header_with_info(
                "Matrice di transizione (Baseline → What-if)",
                "Come leggere la matrice",
                "Ogni riga è il semaforo nella baseline e ogni colonna è il semaforo dopo lo scenario what-if. "
                "I numeri fuori diagonale mostrano quante aziende cambiano fascia di rischio.",
            )
            st.caption("Numero di profili che restano invariati (diagonale) o cambiano fascia di rischio.")
            st.space("small")
            trans = pd.crosstab(
                pd.Categorical(df_base["ews_semaphore"], categories=order_sem, ordered=True),
                pd.Categorical(df_user["ews_semaphore"], categories=order_sem, ordered=True),
                rownames=["Baseline"], colnames=["What-if"], dropna=False,
            )
            st.dataframe(trans, width="stretch")

    else:
        with st.container(border=True):
            card_header_with_info(
                "Principali driver dell'allerta (exact TreeSHAP)",
                "Come leggere il grafico SHAP",
                "Misura l'impatto medio di ciascuna variabile sulla previsione di cash flow (modello XGBoost). "
                "I colori distinguono fattori interni aziendali (Endogena), fattori di mercato/BCE (Esogena) e interazioni (Cross-Domain).",
            )
            vals = np.abs(shap_mat).mean(axis=0)
            groups = ["Endogena" if f in endo_cols else ("Esogena" if f in exo_cols else "Cross-Domain") for f in feat_cols]
            df_sh = pd.DataFrame({
                "Feature": [FEATURE_LABELS.get(f, f.replace("_", " ")) for f in feat_cols],
                "MeanAbsSHAP": vals,
                "Gruppo": groups,
            }).sort_values("MeanAbsSHAP", ascending=False).head(12).iloc[::-1]

            fig_sh = px.bar(
                df_sh, x="MeanAbsSHAP", y="Feature", orientation="h", color="Gruppo",
                color_discrete_map=GROUP_COLORS,
            )
            fig_sh.update_layout(
                height=420, margin=dict(l=10, r=20, t=20, b=20),
                xaxis_title="Impatto medio |SHAP| sul cash flow atteso",
                yaxis_title="",
            )
            st.plotly_chart(fig_sh, width="stretch", config=PLOTLY_CFG)

            grp_sum = pd.Series(vals, index=groups).groupby(level=0).sum()
            grp_pct = (grp_sum / max(float(grp_sum.sum()), 1e-9) * 100).round(1)
            c_e, c_c, c_x = st.columns(3)
            c_e.metric("Endogene", f"{grp_pct.get('Endogena', 0.0):.1f}%", border=True)
            c_c.metric("Cross-Domain", f"{grp_pct.get('Cross-Domain', 0.0):.1f}%", border=True)
            c_x.metric("Esogene", f"{grp_pct.get('Esogena', 0.0):.1f}%", border=True)

    with st.expander("Nota metodologica", icon=":material/menu_book:"):
        st.caption(
            f"Modello primario: **{model_meta['model_name']}** validato con **GroupKFold(5) su Date** "
            f"(22 trimestri · R² = {GKF_R2:.4f} · RMSE = {RMSE_OOF:.4f}). "
            "Explainability: **XGBoost Duale** con exact TreeSHAP. Anomaly detection: **Isolation Forest**. "
            "I 4.000 profili costituiscono uno **stress-test controfattuale** (non una serie storica congiunta). "
            f"Semaforo di portafoglio basato sulla quota in fascia Rosso (soglie individuali invariate {T_YELLOW:.2f} / {T_RED:.2f}): "
            f"Verde < {RED_SHARE_YELLOW:.0f}%, Giallo {RED_SHARE_YELLOW:.0f}–{RED_SHARE_RED:.0f}%, Rosso ≥ {RED_SHARE_RED:.0f}%. "
            f"Overlay FinBERT disattivato di default (w_sent = {W_SENT:.2f}, modalità demo lessicale offline)."
        )

    render_step_footer(cur_step)
