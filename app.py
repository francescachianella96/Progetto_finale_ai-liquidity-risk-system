"""
Fase 5: Dashboard Interattiva di Risk Management & Dual Early Warning (Streamlit + Plotly).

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
    PRESET_SCENARIOS,
    add_cross_domain_features,
    apply_user_shock_to_endogenous,
    score_dual_ews,
    translate_comment_to_shock,
)

# ---------------------------------------------------------------------------
# Configurazione pagina e stile
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Liquidity Risk & Dual EWS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

SEM_COLORS = {"Verde": "#2e9e5b", "Giallo": "#e6a817", "Rosso": "#cc3333"}
GROUP_COLORS = {"Endogena": "#2b6cb0", "Esogena": "#dd6b20", "Cross-Domain": "#c53030"}

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #0f172a; line-height: 1.2; }
    .kpi-delta { font-size: 0.85rem; margin-top: 0.25rem; color: #334155; }
    .sem-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.82rem;
        margin-left: 0.4rem;
    }
    .footer-box {
        background: #f1f5f9;
        border-left: 4px solid #2b6cb0;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        font-size: 0.84rem;
        color: #334155;
        margin-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Caricamento con cache (gestione errori esplicita)
# ---------------------------------------------------------------------------
REQUIRED_FILES = {
    "ews_base": PROCESSED_DIR / "Dataset_ews_output_4000.csv",
    "ews_user": PROCESSED_DIR / "Dataset_ews_user_scenario_4000.csv",
    "dual_user": PROCESSED_DIR / "Dataset_dual_user_scenario_4000.csv",
    "endo_base": PROCESSED_DIR / "Dataset_synthetic_baseline.csv",
    "exo_hist": PROCESSED_DIR / "Dataset_exogenous_clean.csv",
    "real_ftse": PROCESSED_DIR / "Dataset_analysis.csv",
    "user_shock": PROCESSED_DIR / "user_scenario_shock.json",
    "ews_cfg": PROCESSED_DIR / "ews_config_and_metrics.json",
    "model_meta": MODELS_DIR / "cashflow_forecast_metadata.json",
    "ridge": MODELS_DIR / "cashflow_forecast_best_model.joblib",
    "xgb_aux": MODELS_DIR / "cashflow_xgb_shap_aux.joblib",
    "iso_forest": MODELS_DIR / "ews_isolation_forest.joblib",
    "iso_scaler": MODELS_DIR / "ews_anomaly_scaler.joblib",
    "nlp_clf": MODELS_DIR / "user_comment_classifier.joblib",
}


def check_required_files() -> list[str]:
    return [str(p) for p in REQUIRED_FILES.values() if not p.exists()]


@st.cache_data(show_spinner=False)
def load_data_bundle() -> dict[str, Any]:
    return {
        "ews_base_precomp": pd.read_csv(REQUIRED_FILES["ews_base"], parse_dates=["Date"]),
        "ews_user_precomp": pd.read_csv(REQUIRED_FILES["ews_user"], parse_dates=["Date"]),
        "dual_user_exo": pd.read_csv(REQUIRED_FILES["dual_user"], parse_dates=["Date"]),
        "endo_base": pd.read_csv(REQUIRED_FILES["endo_base"]),
        "exo_hist": pd.read_csv(REQUIRED_FILES["exo_hist"], parse_dates=["Date"]),
        "real_ftse": pd.read_csv(REQUIRED_FILES["real_ftse"], parse_dates=["Date"]),
        "user_shock_saved": json.loads(REQUIRED_FILES["user_shock"].read_text(encoding="utf-8")),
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


missing = check_required_files()
if missing:
    st.error(
        "File richiesti mancanti. Esegui prima la pipeline dei notebook (`01` → `07`):\n\n"
        + "\n".join(f"- `{m}`" for m in missing)
    )
    st.stop()

try:
    data = load_data_bundle()
    models = load_models_bundle()
except Exception as exc:
    st.error(f"Errore nel caricamento degli artefatti: `{type(exc).__name__}: {exc}`")
    st.stop()

ews_cfg = data["ews_cfg"]
model_meta = data["model_meta"]
exo_cols = model_meta["feature_groups"]["exogenous"]
endo_cols = model_meta["feature_groups"]["endogenous"]
cross_cols = model_meta["feature_groups"]["cross_domain"]
feat_cols = model_meta["feature_list"]
rmse_oof = float(ews_cfg["validation_reference"]["gkf_rmse_oof"])
gkf_r2 = float(ews_cfg["validation_reference"]["gkf_r2"])
alert_ocf_thr = float(ews_cfg["thresholds"]["alert_ocf_threshold"])
z80 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci80"])
z90 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci90"])
clip_lo, clip_hi = ews_cfg["thresholds"]["display_clip_range"]

# ---------------------------------------------------------------------------
# Sidebar di controllo
# ---------------------------------------------------------------------------
st.sidebar.title("Controlli Scenario")
st.sidebar.caption("AI-Driven Liquidity Risk & Dual EWS")

view_mode = st.sidebar.radio(
    "Profilo di analisi",
    [
        "Portafoglio sintetico (4.000)",
        "Singolo record sintetico",
        "Azienda reale FTSE-MIB (scenario)",
    ],
    index=0,
)

selected_company = None
selected_record_idx = None
if view_mode == "Singolo record sintetico":
    selected_record_idx = st.sidebar.number_input(
        "Indice osservazione (0–3999)", min_value=0, max_value=len(data["endo_base"]) - 1, value=0, step=1
    )
elif view_mode == "Azienda reale FTSE-MIB (scenario)":
    real_tickers = sorted(data["real_ftse"]["FTSE_Code"].unique().tolist())
    selected_company = st.sidebar.selectbox("Ticker Corporate FTSE-MIB", real_tickers, index=0)
    st.sidebar.info(
        "**Nota:** la vista su aziende reali FTSE-MIB rappresenta un'**inferenza di scenario** "
        "(ultimo bilancio disponibile proiettato sui 22 trimestri storici), **non** un backtest storico multi-annuale."
    )

regime_filter = st.sidebar.selectbox(
    "Regime macro storico",
    ["Tutti", "Normale", "Stress Macro"],
    index=0,
    help="Stress Macro: BLS_Credit_Tightening > 5.0 oppure Spread_BTP_Bund_bps > 150.0",
)

all_dates = sorted(data["exo_hist"]["Date"].dt.strftime("%Y-%m-%d").unique().tolist())
date_range = st.sidebar.select_slider(
    "Orizzonte trimestri (`Date`)",
    options=all_dates,
    value=(all_dates[0], all_dates[-1]),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Scenario What-If (NLP)")

preset_options = ["Scenario salvato (Fase 4)"] + list(PRESET_SCENARIOS.keys()) + ["Testo libero personalizzato"]
selected_preset = st.sidebar.selectbox("Preset scenario", preset_options, index=0)

if selected_preset == "Scenario salvato (Fase 4)":
    default_comment = data["user_shock_saved"]["user_comment"]
elif selected_preset == "Testo libero personalizzato":
    default_comment = ""
else:
    default_comment = PRESET_SCENARIOS[selected_preset]

user_comment = st.sidebar.text_area(
    "Commento in italiano",
    value=default_comment,
    height=78,
    placeholder="Es.: Forte calo degli incassi e tensione di liquidità...",
)

# Traduzione live via pipeline NLP (04_user_input_ML.ipynb)
active_shock: dict[str, Any]
if selected_preset == "Scenario salvato (Fase 4)" and user_comment.strip() == data["user_shock_saved"]["user_comment"].strip():
    active_shock = data["user_shock_saved"]
else:
    if not user_comment.strip():
        st.sidebar.warning("Inserisci un testo oppure scegli un preset. In uso **Baseline neutra**.")
        active_shock = translate_comment_to_shock(PRESET_SCENARIOS["Baseline neutra"], models["nlp_clf"])
    else:
        try:
            active_shock = translate_comment_to_shock(user_comment, models["nlp_clf"])
        except Exception as exc:
            st.sidebar.error(f"Errore NLP: {exc}")
            st.stop()

score_val = float(active_shock["sentiment_intensity_score"])
pred_cls = active_shock["predicted_class"]
guardrail_used = bool(active_shock.get("negation_guardrail_applied", False))
st.sidebar.caption(
    f"Classe NLP: **{pred_cls}** · Score: **`{score_val:+.4f}`**"
    + (" · *guardrail negazione attivo*" if guardrail_used else "")
)

with st.sidebar.expander("Parametri avanzati", expanded=False):
    w_endo = st.slider("Peso Alert Endogeno (`w_endo`)", 0.20, 0.90, float(ews_cfg["weights"]["w_endo"]), 0.05)
    w_exo = round(1.0 - w_endo, 2)
    st.caption(f"Peso Alert Esogeno automatico (`w_exo`): **`{w_exo:.2f}`**")
    w_sent = st.slider(
        "Overlay Sentiment FinBERT (`w_sent`)",
        0.00, 0.40, float(ews_cfg["weights"]["w_sent_historical_default"]), 0.05,
        help="Overlay dimostrativo su 6 headline (nessuna serie storica di news sui 22 trimestri).",
    )
    model_view = st.radio(
        "Modello previsione principale",
        ["Ridge (primario, GKF)", "XGBoost (vista non-lineare)"],
        index=0,
    )
    t_yellow = st.slider("Soglia Giallo", 0.25, 0.55, 0.40, 0.01)
    t_red = st.slider("Soglia Rosso", 0.45, 0.85, 0.62, 0.01)
    if t_yellow >= t_red:
        st.warning("La soglia Giallo deve essere inferiore alla soglia Rosso: ripristinate soglie default.")
        t_yellow, t_red = 0.40, 0.62

# ---------------------------------------------------------------------------
# Costruzione e scoring dei dataset (Baseline vs Scenario What-If)
# ---------------------------------------------------------------------------
if view_mode == "Azienda reale FTSE-MIB (scenario)":
    df_comp_rows = data["real_ftse"][data["real_ftse"]["FTSE_Code"] == selected_company].sort_values("Date")
    latest_row = df_comp_rows.iloc[[-1]][endo_cols].reset_index(drop=True)
    # Replica ultimo bilancio reale su tutti i 22 trimestri storici per inferenza di scenario
    df_endo_b = pd.concat([latest_row] * len(data["exo_hist"]), ignore_index=True)
    df_exo_part = data["exo_hist"].sort_values("Date").reset_index(drop=True)
    df_dual_base = add_cross_domain_features(df_endo_b, df_exo_part, exo_cols)
    df_dual_base.loc[df_dual_base["OCF_ratio"] <= 0, "Net_debt_to_OCF_ratio"] = 25.0
    df_endo_u = apply_user_shock_to_endogenous(df_endo_b, active_shock)
    df_dual_user = add_cross_domain_features(df_endo_u, df_exo_part, exo_cols)
    context_label = f"{selected_company} (ultimo bilancio: {df_comp_rows['Date'].iloc[-1].date()} proiettato su 22 trimestri)"
else:
    df_endo_b = data["endo_base"]
    df_exo_part = data["dual_user_exo"][["Date"] + exo_cols]
    df_dual_base = add_cross_domain_features(df_endo_b, df_exo_part, exo_cols)
    df_dual_base.loc[df_dual_base["OCF_ratio"] <= 0, "Net_debt_to_OCF_ratio"] = 25.0
    df_endo_u = apply_user_shock_to_endogenous(df_endo_b, active_shock)
    df_dual_user = add_cross_domain_features(df_endo_u, df_exo_part, exo_cols)
    context_label = (
        f"Singolo record sintetico #{selected_record_idx}"
        if view_mode == "Singolo record sintetico"
        else "Portafoglio sintetico controfattuale (4.000 osservazioni)"
    )

df_scored_base, _ = score_dual_ews(
    df_dual_base,
    ridge_model=models["ridge"],
    xgb_model=models["xgb_aux"],
    iso_forest=models["iso_forest"],
    anom_scaler=models["iso_scaler"],
    df_exo_hist=data["exo_hist"],
    model_meta=model_meta,
    ews_cfg=ews_cfg,
    sentiment_score_val=0.0,
    w_endo=w_endo, w_exo=w_exo, w_sent=w_sent,
    t_yellow=t_yellow, t_red=t_red,
    compute_shap_matrix=False,
)
df_scored_user, shap_mat_user = score_dual_ews(
    df_dual_user,
    ridge_model=models["ridge"],
    xgb_model=models["xgb_aux"],
    iso_forest=models["iso_forest"],
    anom_scaler=models["iso_scaler"],
    df_exo_hist=data["exo_hist"],
    model_meta=model_meta,
    ews_cfg=ews_cfg,
    sentiment_score_val=score_val,
    w_endo=w_endo, w_exo=w_exo, w_sent=w_sent,
    t_yellow=t_yellow, t_red=t_red,
    compute_shap_matrix=True,
)

# Applicazione filtri sidebar
date_lo, date_hi = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
if view_mode == "Singolo record sintetico":
    mask = np.zeros(len(df_scored_base), dtype=bool)
    mask[int(selected_record_idx)] = True
else:
    mask = ((df_scored_base["Date"] >= date_lo) & (df_scored_base["Date"] <= date_hi)).to_numpy()
    if regime_filter != "Tutti":
        mask = mask & (df_scored_base["macro_stress_regime"].to_numpy() == regime_filter)

df_b_view = df_scored_base.loc[mask].copy().reset_index(drop=True)
df_u_view = df_scored_user.loc[mask].copy().reset_index(drop=True)
shap_view = shap_mat_user[mask] if shap_mat_user is not None else None

if df_b_view.empty:
    st.warning("Nessuna osservazione corrisponde ai filtri selezionati (orizzonte / regime). Allarga la selezione in sidebar.")
    st.stop()

pred_col = "pred_ocf_ridge" if model_view.startswith("Ridge") else "pred_ocf_xgb"
model_short = "Ridge" if model_view.startswith("Ridge") else "XGBoost"

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("AI-Driven Liquidity Risk & Dual Early Warning")
st.caption(
    f"**Vista attiva:** {context_label} · **Osservazioni filtrate:** `{len(df_u_view):,}` · "
    f"**Regime:** `{regime_filter}` · **Modello primario:** `{model_short}`"
)

if view_mode == "Azienda reale FTSE-MIB (scenario)":
    st.info(
        f"Visualizzazione di **inferenza di scenario** per **`{selected_company}`**: "
        "i rapporti dell'ultimo bilancio disponibile vengono sottoposti ai 22 regimi macro storici. Non rappresenta un backtest storico multi-annuale."
    )

# ---------------------------------------------------------------------------
# KPI Cards superiori
# ---------------------------------------------------------------------------
cf_base_mean = float(df_b_view[pred_col].mean())
cf_user_mean = float(df_u_view[pred_col].mean())
cf_delta = cf_user_mean - cf_base_mean

endo_mean = float(df_u_view["endo_risk_score"].mean())
exo_mean = float(df_u_view["exo_risk_score"].mean())
comb_mean = float(df_u_view["combined_risk_score"].mean())
comb_base_mean = float(df_b_view["combined_risk_score"].mean())
comb_sem = "Verde" if comb_mean < t_yellow else ("Giallo" if comb_mean < t_red else "Rosso")
sem_color = SEM_COLORS[comb_sem]

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Cash Flow Atteso t+1 ({model_short})</div>
            <div class="kpi-value">{cf_user_mean:+.4f}</div>
            <div class="kpi-delta">Base: <b>{cf_base_mean:+.4f}</b> · Δ: <b>{cf_delta:+.4f}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Risk Score Combinato [0, 1]</div>
            <div class="kpi-value">{comb_mean:.3f}<span class="sem-badge" style="background:{sem_color};">{comb_sem}</span></div>
            <div class="kpi-delta">Base: <b>{comb_base_mean:.3f}</b> · Δ: <b>{comb_mean - comb_base_mean:+.3f}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Alert Endogeno (peso {w_endo:.2f})</div>
            <div class="kpi-value">{endo_mean:.3f}</div>
            <div class="kpi-delta">Anomalie IF: <b>{int(df_u_view['endo_anomaly_flag'].sum())}</b> ({df_u_view['endo_anomaly_flag'].mean()*100:.1f}%)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Alert Esogeno (peso {w_exo:.2f})</div>
            <div class="kpi-value">{exo_mean:.3f}</div>
            <div class="kpi-delta">Stress macro: <b>{(df_u_view['macro_stress_regime']=='Stress Macro').mean()*100:.1f}%</b> · w_sent: <b>{w_sent:.2f}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )

# Warning automatici dinamici
n_ocf_neg = int(df_u_view["ocf_non_positive_flag"].sum())
n_crunch = int(df_u_view["credit_crunch_flag"].sum())
warn_msgs = []
if n_ocf_neg > 0:
    warn_msgs.append(
        f"**`OCF_ratio <= 0` attivo su `{n_ocf_neg}` osservazioni ({n_ocf_neg/len(df_u_view)*100:.1f}%):** "
        "`Net_debt_to_OCF_ratio` saturato a **`+25.0`** per evitare falsi miglioramenti da denominatore negativo."
    )
if abs(score_val) > 1.0:
    warn_msgs.append(
        f"**Shock utente estremo (`|score| = {abs(score_val):.3f} > 1.0`):** "
        f"clipping di visualizzazione attivo sull'intervallo **`[{clip_lo}, {clip_hi}]`** per contenere l'estrapolazione lineare di Ridge."
    )
if n_crunch > 0:
    warn_msgs.append(
        f"**Condizione di *Credit Crunch* attiva su `{n_crunch}` osservazioni ({n_crunch/len(df_u_view)*100:.1f}%):** "
        "`quick_ratio < 0.65 & Debt_to_liabilities_ratio > 0.52 & BLS_Credit_Tightening > 5.0`."
    )
if warn_msgs:
    st.warning("\n\n".join(warn_msgs))

# ---------------------------------------------------------------------------
# Tab principali
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "1. Previsioni & What-If",
    "2. Dual Early Warning & Explainability",
    "3. Casi Critici & Export CSV",
])

# === TAB 1: Previsioni & What-If ===
with tab1:
    c_left, c_right = st.columns([1.45, 1.0])

    with c_left:
        st.subheader(f"Baseline vs Scenario What-If lungo i trimestri ({model_short})")
        ts_b = df_b_view.groupby("Date", as_index=False).agg(
            pred=(pred_col, "mean"),
            ci80_low=("ci80_low", "mean"),
            ci80_high=("ci80_high", "mean"),
            ci90_low=("ci90_low", "mean"),
            ci90_high=("ci90_high", "mean"),
        )
        ts_u = df_u_view.groupby("Date", as_index=False).agg(
            pred=(pred_col, "mean"),
            ci80_low=("ci80_low", "mean"),
            ci80_high=("ci80_high", "mean"),
            ci90_low=("ci90_low", "mean"),
            ci90_high=("ci90_high", "mean"),
        )

        fig_ts = go.Figure()
        # Bande incertezza out-of-fold (90% e 80%) sulla previsione Baseline Ridge
        fig_ts.add_trace(go.Scatter(
            x=pd.concat([ts_b["Date"], ts_b["Date"].iloc[::-1]]),
            y=pd.concat([ts_b["ci90_high"], ts_b["ci90_low"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(43, 108, 176, 0.12)", line=dict(width=0),
            name=f"Banda ~90% (±1.64×RMSE = ±{z90*rmse_oof:.3f})", hoverinfo="skip",
        ))
        fig_ts.add_trace(go.Scatter(
            x=pd.concat([ts_b["Date"], ts_b["Date"].iloc[::-1]]),
            y=pd.concat([ts_b["ci80_high"], ts_b["ci80_low"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(43, 108, 176, 0.22)", line=dict(width=0),
            name=f"Banda ~80% (±1.28×RMSE = ±{z80*rmse_oof:.3f})", hoverinfo="skip",
        ))
        fig_ts.add_trace(go.Scatter(
            x=ts_b["Date"], y=ts_b["pred"], mode="lines+markers",
            name="Baseline neutra", line=dict(color="#2b6cb0", width=2.4),
        ))
        fig_ts.add_trace(go.Scatter(
            x=ts_u["Date"], y=ts_u["pred"], mode="lines+markers",
            name=f"Scenario What-If ({pred_cls})", line=dict(color="#cc3333", width=2.6, dash="dash"),
        ))
        fig_ts.add_hline(
            y=alert_ocf_thr, line_dash="dot", line_color="#0f172a",
            annotation_text=f"Soglia critica ({alert_ocf_thr:.3f})", annotation_position="bottom right",
        )
        fig_ts.update_layout(
            height=410, margin=dict(l=20, r=20, t=25, b=20),
            yaxis_title="Target_OCF_ratio_NextQ (media)", xaxis_title="Trimestre (Date)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_ts, width="stretch")

    with c_right:
        st.subheader("Distribuzione Δ (Utente − Baseline) per Regime")
        df_delta = pd.DataFrame({
            "Delta": df_u_view[pred_col].to_numpy() - df_b_view[pred_col].to_numpy(),
            "Regime": df_u_view["macro_stress_regime"].to_numpy(),
        })
        if len(df_delta) == 1:
            st.metric("Δ puntuale singolo record", f"{df_delta['Delta'].iloc[0]:+.4f}")
            st.caption(f"Regime: **{df_delta['Regime'].iloc[0]}**")
        else:
            fig_d = px.histogram(
                df_delta, x="Delta", color="Regime", barmode="overlay", nbins=40,
                color_discrete_map={"Normale": "#2b6cb0", "Stress Macro": "#cc3333"},
                opacity=0.58,
            )
            fig_d.add_vline(
                x=float(df_delta["Delta"].mean()), line_dash="dash", line_color="#0f172a",
                annotation_text=f"Media {df_delta['Delta'].mean():+.3f}",
            )
            fig_d.update_layout(
                height=410, margin=dict(l=20, r=20, t=25, b=20),
                xaxis_title="Δ OCF_ratio atteso (t+1)", yaxis_title="Frequenza",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_d, width="stretch")

    if model_view.startswith("Ridge"):
        st.caption(
            f"Bande di incertezza calcolate con **`RMSE_OOF = {rmse_oof:.4f}`** (`GroupKFold(5)` su `Date`). "
            f"Confronto rapido con XGBoost: media scenario utente `Ridge = {df_u_view['pred_ocf_ridge'].mean():+.4f}` vs `XGBoost = {df_u_view['pred_ocf_xgb'].mean():+.4f}`."
        )

# === TAB 2: Dual Early Warning & Explainability ===
with tab2:
    st.subheader("Cruscotto Dual Early Warning (Scenario What-If filtrato)")
    g1, g2, g3 = st.columns(3)

    def make_gauge(title: str, value: float, ty: float, tr: float) -> go.Figure:
        col_bar = SEM_COLORS["Verde"] if value < ty else (SEM_COLORS["Giallo"] if value < tr else SEM_COLORS["Rosso"])
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ".3f"},
            title={"text": title, "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 1], "tickwidth": 1},
                "bar": {"color": col_bar, "thickness": 0.30},
                "steps": [
                    {"range": [0, ty], "color": "rgba(46, 158, 91, 0.22)"},
                    {"range": [ty, tr], "color": "rgba(230, 168, 23, 0.25)"},
                    {"range": [tr, 1.0], "color": "rgba(204, 51, 51, 0.24)"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": value},
            },
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
        return fig

    g1.plotly_chart(make_gauge("Alert Endogeno", endo_mean, t_yellow, t_red), width="stretch")
    g2.plotly_chart(make_gauge("Alert Esogeno", exo_mean, t_yellow, t_red), width="stretch")
    g3.plotly_chart(make_gauge("Risk Score Combinato", comb_mean, t_yellow, t_red), width="stretch")

    c_sem, c_shap = st.columns([1.0, 1.3])
    with c_sem:
        st.subheader("Distribuzione Semafori: Baseline vs What-If")
        order_sem = ["Verde", "Giallo", "Rosso"]
        sb = df_b_view["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0)
        su = df_u_view["ews_semaphore"].value_counts().reindex(order_sem, fill_value=0)
        df_sem_plot = pd.DataFrame({
            "Semaforo": order_sem * 2,
            "Quota_%": list((sb / len(df_b_view) * 100).round(2)) + list((su / len(df_u_view) * 100).round(2)),
            "Conteggio": list(sb.values) + list(su.values),
            "Scenario": ["Baseline"] * 3 + ["What-If Utente"] * 3,
        })
        fig_sem = px.bar(
            df_sem_plot, x="Semaforo", y="Quota_%", color="Scenario", barmode="group",
            text=df_sem_plot["Quota_%"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"Baseline": "#2b6cb0", "What-If Utente": "#cc3333"},
        )
        fig_sem.update_traces(textposition="outside")
        fig_sem.update_layout(
            height=340, margin=dict(l=20, r=20, t=20, b=20),
            yaxis_title="% osservazioni", yaxis_range=[0, max(df_sem_plot["Quota_%"].max() * 1.22, 10)],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_sem, width="stretch")

        # Matrice di transizione compatta
        trans = pd.crosstab(
            pd.Categorical(df_b_view["ews_semaphore"], categories=order_sem, ordered=True),
            pd.Categorical(df_u_view["ews_semaphore"], categories=order_sem, ordered=True),
            rownames=["Baseline"], colnames=["What-If"], dropna=False,
        )
        st.caption("Matrice di transizione (`Baseline → What-If`):")
        st.dataframe(trans, width="stretch")

    with c_shap:
        shap_title = (
            "Contributi SHAP (Singola Osservazione — XGBoost)"
            if len(df_u_view) == 1
            else "Principali Driver dell'Allerta (Mean |SHAP| — XGBoost)"
        )
        st.subheader(shap_title)
        if shap_view is not None and len(shap_view) > 0:
            if len(df_u_view) == 1:
                vals = shap_view[0]
                df_sh = pd.DataFrame({
                    "Feature": feat_cols,
                    "Valore": vals,
                    "AbsVal": np.abs(vals),
                    "Gruppo": [
                        "Endogena" if f in endo_cols else ("Esogena" if f in exo_cols else "Cross-Domain")
                        for f in feat_cols
                    ],
                }).sort_values("AbsVal", ascending=False).head(12).iloc[::-1]
                fig_sh = px.bar(
                    df_sh, x="Valore", y="Feature", orientation="h", color="Gruppo",
                    color_discrete_map=GROUP_COLORS,
                )
                fig_sh.add_vline(x=0.0, line_color="#0f172a", line_width=1.2)
                fig_sh.update_layout(
                    height=430, margin=dict(l=10, r=20, t=20, b=20),
                    xaxis_title="Contributo SHAP su OCF_ratio t+1 (negativo = peggiora rischio)",
                )
            else:
                vals = np.abs(shap_view).mean(axis=0)
                df_sh = pd.DataFrame({
                    "Feature": feat_cols,
                    "MeanAbsSHAP": vals,
                    "Gruppo": [
                        "Endogena" if f in endo_cols else ("Esogena" if f in exo_cols else "Cross-Domain")
                        for f in feat_cols
                    ],
                }).sort_values("MeanAbsSHAP", ascending=False).head(12).iloc[::-1]
                fig_sh = px.bar(
                    df_sh, x="MeanAbsSHAP", y="Feature", orientation="h", color="Gruppo",
                    color_discrete_map=GROUP_COLORS,
                )
                fig_sh.update_layout(
                    height=430, margin=dict(l=10, r=20, t=20, b=20),
                    xaxis_title="Mean |SHAP| su Target_OCF_ratio_NextQ",
                )
            st.plotly_chart(fig_sh, width="stretch")

# === TAB 3: Casi Critici & Export CSV ===
with tab3:
    st.subheader("Esplorazione Casi Critici (Scenario What-If)")
    f1, f2, f3, f4 = st.columns(4)
    sem_sel = f1.multiselect("Semaforo", ["Rosso", "Giallo", "Verde"], default=["Rosso"])
    only_crunch = f2.checkbox("Solo Credit Crunch", value=False)
    only_ocf_neg = f3.checkbox("Solo OCF_ratio <= 0", value=False)
    only_anom = f4.checkbox("Solo Anomalie IF", value=False)

    df_tbl = df_u_view.copy()
    if sem_sel:
        df_tbl = df_tbl[df_tbl["ews_semaphore"].isin(sem_sel)]
    if only_crunch:
        df_tbl = df_tbl[df_tbl["credit_crunch_flag"] == 1]
    if only_ocf_neg:
        df_tbl = df_tbl[df_tbl["ocf_non_positive_flag"] == 1]
    if only_anom:
        df_tbl = df_tbl[df_tbl["endo_anomaly_flag"] == 1]

    show_cols = [
        "Date", "macro_stress_regime", "ews_semaphore", "combined_risk_score",
        "endo_risk_score", "exo_risk_score", "pred_ocf_ridge", "pred_ocf_xgb",
        "OCF_ratio", "quick_ratio", "Debt_to_liabilities_ratio", "Net_debt_to_OCF_ratio",
        "credit_crunch_flag", "ocf_non_positive_flag", "endo_anomaly_flag",
        "top_risk_driver_shap",
    ]
    df_tbl_out = df_tbl[[c for c in show_cols if c in df_tbl.columns]].sort_values(
        "combined_risk_score", ascending=False
    ).reset_index(drop=True)

    st.caption(f"Righe corrispondenti ai filtri: **`{len(df_tbl_out):,}`**")
    st.dataframe(df_tbl_out.head(500), width="stretch", height=380)

    csv_bytes = df_tbl_out.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Scarica CSV filtrato",
        data=csv_bytes,
        file_name="ews_casi_critici_filtrati.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Footer / Nota metodologica
# ---------------------------------------------------------------------------
st.markdown(
    f"""<div class="footer-box">
        <b>Nota metodologica:</b> il modello predittivo primario è <b>{model_meta['model_name']}</b>
        validato con <b>GroupKFold(5) su <code>Date</code></b> (22 trimestri storici,
        <code>R² = {gkf_r2:.4f}</code>, <code>RMSE = {rmse_oof:.4f}</code>). La vista non-lineare e
        la scomposizione SHAP utilizzano <b>XGBoost Duale</b>; l'anomaly detection utilizza <b>Isolation Forest</b>.
        Il dataset da 4.000 righe è uno <b>stress-test controfattuale</b> (bilanci simulati via Gaussian Copula
        abbinati ai 22 trimestri macro BCE/Eurostat/mercato 2021Q2–2026Q3). L'overlay FinBERT è configurabile
        (stato runtime: <code>{ews_cfg['finbert_sentiment_overlay']['engine']}</code>, default <code>w_sent = 0.0</code>).
        Eventuali viste su aziende reali FTSE-MIB costituiscono <b>inferenza di scenario</b>, non backtest storico multi-annuale.
    </div>""",
    unsafe_allow_html=True,
)
