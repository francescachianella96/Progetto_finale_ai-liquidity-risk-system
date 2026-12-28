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
    PRESET_SCENARIOS,
    add_cross_domain_features,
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
T_YELLOW = 0.40
T_RED = 0.62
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
    }


for k, v in _init_defaults().items():
    if k not in st.session_state:
        st.session_state[k] = v


def go_step(idx: int) -> None:
    st.session_state["step_idx"] = max(0, min(len(STEPS) - 1, idx))


def sync_comment() -> None:
    st.session_state["user_comment"] = st.session_state.get("w_user_comment", "")


def reset_to_neutral() -> None:
    st.session_state["user_comment"] = ""
    st.session_state["w_user_comment"] = ""


def reset_all() -> None:
    for k, v in _init_defaults().items():
        st.session_state[k] = v
    st.session_state["w_user_comment"] = ""


# ---------------------------------------------------------------------------
# Calcolo live scenario (default = baseline neutra)
# ---------------------------------------------------------------------------
raw_comment = str(st.session_state["user_comment"]).strip()
is_neutral_input = not raw_comment
active_shock = translate_comment_to_shock(
    NEUTRAL_TEXT if is_neutral_input else raw_comment,
    models["nlp_clf"],
)
score_val = float(active_shock["sentiment_intensity_score"])
pred_cls = str(active_shock["predicted_class"])
guardrail_used = bool(active_shock.get("negation_guardrail_applied", False))


@st.cache_data(show_spinner=False)
def run_full_scoring(shock_json_str: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    shock_dict = json.loads(shock_json_str)
    s_val = float(shock_dict["sentiment_intensity_score"])

    df_endo_b = data["endo_base"]
    df_exo_part = data["dual_user_exo"][["Date"] + exo_cols]

    df_dual_b = add_cross_domain_features(df_endo_b, df_exo_part, exo_cols)
    df_dual_b.loc[df_dual_b["OCF_ratio"] <= 0, "Net_debt_to_OCF_ratio"] = 25.0
    df_endo_u = apply_user_shock_to_endogenous(df_endo_b, shock_dict)
    df_dual_u = add_cross_domain_features(df_endo_u, df_exo_part, exo_cols)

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
    df_su, shap_u = score_dual_ews(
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
    return df_sb, df_su, shap_u


df_base, df_user, shap_mat = run_full_scoring(json.dumps(active_shock, sort_keys=True))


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
        st.markdown("**Scenario:**")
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


def make_gauge(title: str, value: float) -> go.Figure:
    col_bar = SEM_COLORS["Verde"] if value < T_YELLOW else (SEM_COLORS["Giallo"] if value < T_RED else SEM_COLORS["Rosso"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"valueformat": ".3f", "font": {"size": 24}},
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 1], "tickwidth": 1, "dtick": 0.25, "tickfont": {"size": 10}},
            "bar": {"color": col_bar, "thickness": 0.30},
            "steps": [
                {"range": [0, T_YELLOW], "color": "rgba(21, 128, 61, 0.16)"},
                {"range": [T_YELLOW, T_RED], "color": "rgba(217, 119, 6, 0.18)"},
                {"range": [T_RED, 1.0], "color": "rgba(220, 38, 38, 0.18)"},
            ],
            "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": value},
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
    comb_m = float(df_user["combined_risk_score"].mean())
    comb_b = float(df_base["combined_risk_score"].mean())
    sem = "Verde" if comb_m < T_YELLOW else ("Giallo" if comb_m < T_RED else "Rosso")

    r1_c1, r1_c2 = st.columns(2)
    r1_c1.metric(
        "Cash flow atteso t+1 (OCF ratio)",
        f"{cf_u:+.4f}",
        f"{cf_d:+.4f}" if not np.isclose(cf_d, 0.0) else 0,
        delta_description="vs baseline",
        help="Media del rapporto Flusso di Cassa Operativo / Passività Correnti previsto nel trimestre successivo (modello Ridge). Più alto è, migliore è la liquidità.",
        border=True,
        height="stretch",
    )
    r1_c2.metric(
        f"Risk score combinato — {sem}",
        f"{comb_m:.3f}",
        f"{comb_m - comb_b:+.3f}" if not np.isclose(comb_m - comb_b, 0.0) else 0,
        delta_color="inverse",
        delta_description="vs baseline",
        help=f"Indicatore sintetico [0, 1] che unisce rischio endogeno ({int(W_ENDO*100)}%) ed esogeno ({int(W_EXO*100)}%). Verde < {T_YELLOW:.2f}, Giallo [{T_YELLOW:.2f}, {T_RED:.2f}), Rosso ≥ {T_RED:.2f}.",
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
        f"{(df_user['macro_stress_regime'] == 'Stress Macro').mean()*100:.0f}% trimestri stress",
        delta_color="off",
        help="Rischio esterno [0, 1] calcolato sui 22 trimestri storici: tassi BCE, spread BTP-Bund, restrizioni creditizie BLS, inflazione, gas TTF e volatilità VIX.",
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
            "Come funziona il testo libero",
            "Il modello NLP interpreta il tuo commento in italiano (incluse le negazioni come 'non voglio scenari negativi') "
            "e modifica solo gli indicatori aziendali interni. Le condizioni macroeconomiche restano invariate.",
            icon=":material/chat:",
        )

        st.button(
            "Baseline neutra (nessuno shock)",
            icon=":material/horizontal_rule:",
            type="primary" if is_neutral_input else "secondary",
            on_click=reset_to_neutral,
        )
        st.text_area(
            "Descrivi uno scenario personalizzato (opzionale)",
            value=st.session_state["user_comment"],
            height=115,
            placeholder="Es.: Forte calo degli incassi dai clienti e peggioramento dei flussi di cassa operativi",
            key="w_user_comment",
            on_change=sync_comment,
        )
        if is_neutral_input:
            st.caption("Nessun testo inserito: è attivo lo **scenario neutro** (confronto baseline vs baseline).")
        else:
            st.caption("Per tornare alla condizione neutra, svuota il campo o premi **Baseline neutra**.")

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
        endo_m = float(df_user["endo_risk_score"].mean())
        exo_m = float(df_user["exo_risk_score"].mean())
        comb_m = float(df_user["combined_risk_score"].mean())

        g1, g2, g3 = st.columns(3)
        with g1.container(border=True):
            st.plotly_chart(make_gauge("Alert endogeno", endo_m), width="stretch", config=PLOTLY_CFG)
        with g2.container(border=True):
            st.plotly_chart(make_gauge("Alert esogeno", exo_m), width="stretch", config=PLOTLY_CFG)
        with g3.container(border=True):
            st.plotly_chart(make_gauge("Risk combinato", comb_m), width="stretch", config=PLOTLY_CFG)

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
            df_sem_plot = pd.DataFrame({
                "Semaforo": order_sem * 2,
                "Quota_%": list((sb / len(df_base) * 100).round(2)) + list((su / len(df_user) * 100).round(2)),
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
            st.plotly_chart(fig_sem, width="stretch", config=PLOTLY_CFG)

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
            f"Overlay FinBERT disattivato di default (w_sent = {W_SENT:.2f}, modalità demo lessicale offline)."
        )

    render_step_footer(cur_step)
