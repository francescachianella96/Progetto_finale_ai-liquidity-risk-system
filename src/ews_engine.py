"""
Motore di inferenza e scoring real-time per la Dashboard Fase 5 (Dual Early Warning).
Mantiene coerenza matematica esatta con i notebook 04, 05, 06 e 07.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

ITALIAN_STOPWORDS = [
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una",
    "di", "a", "da", "in", "con", "su", "per", "tra", "fra",
    "del", "dello", "della", "dei", "degli", "delle", "dell",
    "al", "allo", "alla", "ai", "agli", "alle", "all",
    "dal", "dallo", "dalla", "dai", "dagli", "dalle",
    "nel", "nello", "nella", "nei", "negli", "nelle", "nell",
    "sul", "sullo", "sulla", "sui", "sugli", "sulle",
    "e", "ed", "o", "che", "come", "col", "fai", "genera",
    "simula", "applica", "usa", "ipotesi", "simulazione", "aziendale", "aziendali",
]

NEGATION_TRIGGERS = {
    "non", "senza", "nessun", "nessuno", "nessuna",
    "evita", "evitare", "escludi", "escludere", "assenza", "no",
}

NEGATED_NEGATIVE_RE = re.compile(
    r"\b(non|senza|nessun\w*|evita\w*|esclud\w*)\b[^.,;]{0,35}\b(negativ\w*|stress|crisi|peggior\w*|croll\w*|recession\w*|default|insolvenz\w*|sfavorevol\w*|avvers\w*|perdita|carenza)\b",
    re.IGNORECASE,
)
NEGATED_POSITIVE_RE = re.compile(
    r"\b(non|senza|nessun\w*|evita\w*|esclud\w*)\b[^.,;]{0,35}\b(positiv\w*|crescita|miglior\w*|espansion\w*|surplus|ottimist\w*|recupero)\b",
    re.IGNORECASE,
)
INTENSIFIERS = re.compile(
    r"\b(molto|forte|fortemente|severo|severa|grave|drastico|drastica|pesante|crollo|estremo|estrema)\b",
    re.IGNORECASE,
)
ATTENUATORS = re.compile(
    r"\b(lieve|leggero|leggera|moderato|moderata|poco|contenuto)\b",
    re.IGNORECASE,
)

# Direzione di rischio delle variabili esogene (allineata a 07_dual_ews.ipynb)
EXO_DIRECTION = {
    "BLS_Credit_Tightening": +1,
    "Spread_BTP_Bund_bps": +1,
    "Euribor_3M": +1,
    "Bank_Credit_Spread_IT": +1,
    "TTF_Gas_Mean": +1,
    "HICP_Inflation_IT": +1,
    "TTF_Gas_Shock_QoQ": +1,
    "VIX_Max": +1,
    "FTSEMIB_Ret_QoQ": -1,
    "Industrials_Ret_QoQ": -1,
}

PRESET_SCENARIOS = {
    "Baseline neutra": "Mantieni scenario neutro senza variazioni ai flussi di cassa",
    "Andamento negativo nei prossimi 3 mesi": "Andamento negativo con peggioramento dei flussi di cassa operativi",
    "Tensioni su incassi e tassi": "Forte stress e grave crollo degli incassi clienti e carenza di liquidità",
    "Espansione e generazione di cassa": "Forte crescita dei margini, miglioramento dei flussi operativi e riduzione del debito",
}

# Scenari macroeconomici esogeni discreti ancorati ai regimi storici reali (22 trimestri)
EXO_SCENARIOS: dict[str, dict[str, str]] = {
    "Favorevole": {
        "description": "Condizioni calme (quartile storico a minor stress: spread ridotto, credito espansivo, energia moderata).",
    },
    "Storico medio": {
        "description": "Serie storica reale invariata sui 22 trimestri (2021-06 → 2026-09).",
    },
    "Stress moderato": {
        "description": "Contesto orientato ai 10 trimestri di stress macro (stretta creditizia BLS e spread più elevati).",
    },
    "Crisi 2022": {
        "description": "Shock energetico e creditizio analogo al 2022 (gas TTF, inflazione HICP e spread sui massimi storici).",
    },
}


def preprocess_italian_negation(text: str, scope: int = 3) -> str:
    """Marca con prefisso 'neg_' fino a 3 token significativi dopo una negazione italiana."""
    tokens = re.findall(r"[a-zàèéìòù']+", text.lower())
    out: list[str] = []
    neg_left = 0
    for tok in tokens:
        if tok in NEGATION_TRIGGERS:
            out.append(tok)
            neg_left = scope
        elif neg_left > 0:
            if tok not in ITALIAN_STOPWORDS:
                out.append(f"neg_{tok}")
                neg_left -= 1
            else:
                out.append(tok)
        else:
            out.append(tok)
    return " ".join(out)


def translate_comment_to_shock(user_text: str, nlp_pipeline: Any) -> dict[str, Any]:
    """Traduce un commento in italiano nei 5 parametri di shock endogeno (stessa logica Fase 2.3)."""
    cleaned = (user_text or "").strip()
    if not cleaned:
        raise ValueError("Inserisci un commento testuale valido oppure seleziona un preset.")

    proc_text = preprocess_italian_negation(cleaned)
    pred_class = str(nlp_pipeline.predict([proc_text])[0])
    probs = nlp_pipeline.predict_proba([proc_text])[0]
    class_probs = {str(k): float(v) for k, v in zip(nlp_pipeline.classes_, probs)}

    guardrail_applied = False
    if pred_class == "Scenario_Negativo" and NEGATED_NEGATIVE_RE.search(cleaned):
        pred_class = "Scenario_Neutro"
        guardrail_applied = True
    elif pred_class == "Scenario_Positivo" and NEGATED_POSITIVE_RE.search(cleaned):
        pred_class = "Scenario_Neutro"
        guardrail_applied = True

    raw_score = float(class_probs["Scenario_Positivo"] - class_probs["Scenario_Negativo"])
    if pred_class == "Scenario_Neutro":
        effective_score = 0.0
        multiplier = 1.0
    else:
        multiplier = 1.0
        if INTENSIFIERS.search(cleaned):
            multiplier = 1.25
        elif ATTENUATORS.search(cleaned):
            multiplier = 0.65
        effective_score = float(np.clip(raw_score * multiplier, -1.25, 1.25))

    return {
        "user_comment": cleaned,
        "predicted_class": pred_class,
        "negation_guardrail_applied": guardrail_applied,
        "intensity_multiplier": multiplier,
        "probabilities": {k: round(v, 4) for k, v in class_probs.items()},
        "sentiment_intensity_score": round(effective_score, 4),
        "endogenous_adjustments": {
            "liquidity_ratios_multiplier": round(1.0 + (0.28 * effective_score), 4),
            "ocf_ratio_shift": round(0.10 * effective_score, 4),
            "fcf_cftd_ratio_shift": round(0.08 * effective_score, 4),
            "nwcr_ratio_shift": round(0.06 * effective_score, 4),
            "debt_ratio_shift": round(-0.08 * effective_score, 4),
        },
    }


def add_cross_domain_features(df_endo: pd.DataFrame, df_exo: pd.DataFrame, exo_cols: list[str]) -> pd.DataFrame:
    """Combina blocco endogeno ed esogeno e calcola i 3 canali cross-domain."""
    df_m = pd.concat(
        [df_exo[["Date"]].reset_index(drop=True), df_endo.reset_index(drop=True), df_exo[exo_cols].reset_index(drop=True)],
        axis=1,
    )
    eff_rate = np.maximum(0.1, df_m["Euribor_3M"] + df_m["Bank_Credit_Spread_IT"])
    df_m["Debt_Cost_Pressure"] = df_m["Debt_to_liabilities_ratio"] * eff_rate
    df_m["Rollover_Crunch_Exposure"] = (1.0 / df_m["quick_ratio"].clip(lower=0.10)) * np.maximum(
        0.0, df_m["BLS_Credit_Tightening"]
    )
    df_m["Energy_Inflation_Strain"] = (
        (df_m["TTF_Gas_Mean"] / 50.0) + (df_m["HICP_Inflation_IT"] / 5.0)
    ) * (1.0 - df_m["NWCR_ratio"])
    return df_m


def apply_user_shock_to_endogenous(df_endo: pd.DataFrame, shock_cfg: dict[str, Any]) -> pd.DataFrame:
    """Applica lo shock utente esclusivamente agli indicatori endogeni, preservando i vincoli contabili."""
    df_mod = df_endo.copy()
    adj = shock_cfg["endogenous_adjustments"]

    liq_mult = float(adj["liquidity_ratios_multiplier"])
    ocf_shift = float(adj["ocf_ratio_shift"])
    fcf_shift = float(adj["fcf_cftd_ratio_shift"])
    nwcr_shift = float(adj["nwcr_ratio_shift"])
    debt_shift = float(adj["debt_ratio_shift"])

    df_mod["current_ratio"] = (df_mod["current_ratio"] * liq_mult).clip(0.05, 5.0)
    df_mod["quick_ratio"] = np.minimum((df_mod["quick_ratio"] * liq_mult).clip(0.02, 3.5), df_mod["current_ratio"])
    df_mod["cash_ratio"] = np.minimum((df_mod["cash_ratio"] * liq_mult).clip(0.005, 2.5), df_mod["quick_ratio"])
    df_mod["NWCR_ratio"] = (df_mod["NWCR_ratio"] + nwcr_shift).clip(-0.5, 0.6)

    df_mod["OCF_ratio"] = (df_mod["OCF_ratio"] + ocf_shift).clip(-1.0, 1.5)
    df_mod["CFTD_ratio"] = (df_mod["CFTD_ratio"] + fcf_shift).clip(-1.5, 2.0)
    df_mod["FCFTD_ratio"] = np.minimum((df_mod["FCFTD_ratio"] + fcf_shift).clip(-1.5, 2.0), df_mod["CFTD_ratio"])
    df_mod["Debt_to_liabilities_ratio"] = (df_mod["Debt_to_liabilities_ratio"] + debt_shift).clip(0.01, 0.99)

    neg_ocf_pre = df_endo["OCF_ratio"] <= 0
    neg_ocf_post = df_mod["OCF_ratio"] <= 0
    invalid_nd_mask = neg_ocf_pre | neg_ocf_post

    if ocf_shift < 0:
        df_mod.loc[~invalid_nd_mask, "Net_debt_to_OCF_ratio"] = (
            df_mod.loc[~invalid_nd_mask, "Net_debt_to_OCF_ratio"] + abs(ocf_shift) * 60.0
        ).clip(-25.0, 25.0)
        df_mod.loc[invalid_nd_mask, "Net_debt_to_OCF_ratio"] = 25.0
    elif ocf_shift > 0:
        df_mod.loc[~invalid_nd_mask, "Net_debt_to_OCF_ratio"] = (
            df_mod.loc[~invalid_nd_mask, "Net_debt_to_OCF_ratio"] - abs(ocf_shift) * 40.0
        ).clip(-25.0, 25.0)
        df_mod.loc[neg_ocf_post, "Net_debt_to_OCF_ratio"] = 25.0
    else:
        df_mod.loc[neg_ocf_post, "Net_debt_to_OCF_ratio"] = 25.0

    df_mod["OCF_ratio_Delta_QoQ"] = df_mod["OCF_ratio"] - df_mod["OCF_ratio_Lag_1"]
    return df_mod


def compute_exo_macro_score(
    df_in: pd.DataFrame,
    df_exo_hist: pd.DataFrame,
    exo_subweights: dict[str, float],
    logistic_k: float = 0.85,
) -> np.ndarray:
    """Calcola lo score esogeno [0, 1] ancorato sui 22 trimestri storici."""
    score = np.zeros(len(df_in), dtype=float)
    for col, weight in exo_subweights.items():
        sign = EXO_DIRECTION.get(col, +1)
        mu = float(df_exo_hist[col].mean())
        sd = float(df_exo_hist[col].std(ddof=1))
        z_dir = sign * ((df_in[col].to_numpy(dtype=float) - mu) / max(sd, 1e-9))
        prob_stress = 1.0 / (1.0 + np.exp(-logistic_k * np.clip(z_dir, -5.0, 5.0)))
        score += float(weight) * prob_stress
    return np.clip(score, 0.0, 1.0)


def apply_exo_scenario(
    df_exo: pd.DataFrame,
    df_exo_hist: pd.DataFrame,
    exo_cols: list[str],
    exo_subweights: dict[str, float],
    scenario_key: str,
) -> pd.DataFrame:
    """
    Applica uno shock macro esplicito (Alternativa 1) mantenendo tutte le 4.000 righe
    e preservando la dispersione intra-orizzonte e i limiti storici [min, max].
    """
    df_mod = df_exo.copy()
    if scenario_key == "Storico medio" or scenario_key not in EXO_SCENARIOS:
        return df_mod

    df_q = df_exo_hist.copy()
    df_q["_exo_score"] = compute_exo_macro_score(df_exo_hist, df_exo_hist, exo_subweights)
    df_q["_stress"] = (df_q["BLS_Credit_Tightening"] > 5.0) | (df_q["Spread_BTP_Bund_bps"] > 150.0)

    if scenario_key == "Favorevole":
        target = df_q.loc[df_q["_exo_score"] <= df_q["_exo_score"].quantile(0.25), exo_cols].mean()
    elif scenario_key == "Stress moderato":
        target = df_q.loc[df_q["_stress"], exo_cols].mean()
    elif scenario_key == "Crisi 2022":
        target = df_q.loc[df_q["Date"].dt.year == 2022, exo_cols].mean()
    else:
        return df_mod

    delta = target - df_q[exo_cols].mean()
    for col in exo_cols:
        lo = float(df_exo_hist[col].min())
        hi = float(df_exo_hist[col].max())
        df_mod[col] = (df_mod[col] + float(delta[col])).clip(lo, hi)
    return df_mod


def assign_traffic_light(scores: np.ndarray, t_yellow: float, t_red: float) -> np.ndarray:
    return np.select([scores < t_yellow, scores < t_red], ["Verde", "Giallo"], default="Rosso")


def score_dual_ews(
    df_dual: pd.DataFrame,
    *,
    ridge_model: Any,
    xgb_model: Any,
    iso_forest: Any,
    anom_scaler: Any,
    df_exo_hist: pd.DataFrame,
    model_meta: dict[str, Any],
    ews_cfg: dict[str, Any],
    sentiment_score_val: float = 0.0,
    w_endo: float = 0.65,
    w_exo: float = 0.35,
    w_sent: float = 0.0,
    t_yellow: float = 0.40,
    t_red: float = 0.62,
    compute_shap_matrix: bool = False,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Esegue l'inferenza completa Dual EWS coerente con 07_dual_ews.ipynb.

    Nota: quando `w_sent > 0`, l'alert esogeno applica l'overlay statico FinBERT demo
    presente in `ews_cfg["finbert_sentiment_overlay"]`; `sentiment_score_val` alimenta
    il flag `extreme_shock_clipped_flag` (`|score| > 1.0`).
    """
    df = df_dual.copy()
    feat_cols = model_meta["feature_list"]
    rmse_oof = float(ews_cfg["validation_reference"]["gkf_rmse_oof"])
    alert_ocf_thr = float(ews_cfg["thresholds"]["alert_ocf_threshold"])
    z80 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci80"])
    z90 = float(ews_cfg["thresholds"]["ci_multipliers"]["ci90"])
    clip_lo, clip_hi = ews_cfg["thresholds"]["display_clip_range"]
    anom_cols = ews_cfg["anomaly_detection"]["input_cols"]
    anom_lo = float(ews_cfg["anomaly_detection"]["raw_score_p01"])
    anom_hi = float(ews_cfg["anomaly_detection"]["raw_score_p99"])
    endo_subw = ews_cfg["weights"]["endo_subweights"]
    exo_subw = ews_cfg["weights"]["exo_subweights"]
    sent_risk_demo = float(ews_cfg["finbert_sentiment_overlay"]["sentiment_risk_score"])

    # Previsioni Ridge (primario) e XGBoost (vista non-lineare)
    pred_ridge_raw = ridge_model.predict(df[feat_cols])
    pred_ridge = np.clip(pred_ridge_raw, clip_lo, clip_hi)
    pred_xgb = np.clip(xgb_model.predict(df[feat_cols]), clip_lo, clip_hi)

    df["pred_ocf_ridge_raw"] = pred_ridge_raw
    df["pred_ocf_ridge"] = pred_ridge
    df["pred_ocf_xgb"] = pred_xgb
    df["xgb_minus_ridge_gap"] = pred_xgb - pred_ridge

    df["ci80_low"] = np.clip(pred_ridge - z80 * rmse_oof, clip_lo, clip_hi)
    df["ci80_high"] = np.clip(pred_ridge + z80 * rmse_oof, clip_lo, clip_hi)
    df["ci90_low"] = np.clip(pred_ridge - z90 * rmse_oof, clip_lo, clip_hi)
    df["ci90_high"] = np.clip(pred_ridge + z90 * rmse_oof, clip_lo, clip_hi)
    df["prob_below_alert_ridge"] = norm.cdf((alert_ocf_thr - pred_ridge) / rmse_oof)

    df["ocf_non_positive_flag"] = (df["OCF_ratio"] <= 0).astype(int)
    df["extreme_shock_clipped_flag"] = int(abs(sentiment_score_val) > 1.0)
    df["credit_crunch_flag"] = (
        (df["quick_ratio"] < 0.65)
        & (df["Debt_to_liabilities_ratio"] > 0.52)
        & (df["BLS_Credit_Tightening"] > 5.0)
    ).astype(int)

    # Exact TreeSHAP nativo XGBoost
    shap_values = None
    if compute_shap_matrix:
        dmat = xgb.DMatrix(df[feat_cols])
        contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)
        shap_values = contribs[:, :-1]
        worst_idx = np.argmin(shap_values, axis=1)
        df["top_risk_driver_shap"] = [feat_cols[i] for i in worst_idx]
        df["top_risk_shap_value"] = shap_values[np.arange(len(df)), worst_idx]

    # Isolation Forest anomaly score
    X_anom = anom_scaler.transform(df[anom_cols])
    raw_anom = -iso_forest.decision_function(X_anom)
    df["endo_anomaly_score"] = np.clip((raw_anom - anom_lo) / (anom_hi - anom_lo + 1e-12), 0.0, 1.0)
    df["endo_anomaly_flag"] = (iso_forest.predict(X_anom) == -1).astype(int)

    # Stress contabile + XGBoost crunch -> endo_risk_score
    quick_stress = np.clip((0.90 - df["quick_ratio"]) / 0.70, 0.0, 1.0)
    debt_stress = np.clip((df["Debt_to_liabilities_ratio"] - 0.30) / 0.55, 0.0, 1.0)
    nd_ocf_stress = np.clip(df["Net_debt_to_OCF_ratio"] / 25.0, 0.0, 1.0)
    df["endo_accounting_stress"] = np.clip(
        0.30 * quick_stress + 0.25 * debt_stress + 0.25 * nd_ocf_stress + 0.20 * df["ocf_non_positive_flag"],
        0.0, 1.0,
    )
    xgb_prob_alert = norm.cdf((alert_ocf_thr - pred_xgb) / rmse_oof)
    df["endo_xgb_crunch_score"] = np.clip(0.60 * xgb_prob_alert + 0.40 * df["credit_crunch_flag"], 0.0, 1.0)
    df["endo_risk_score"] = np.clip(
        endo_subw["ridge_prob_below_002"] * df["prob_below_alert_ridge"]
        + endo_subw["accounting_stress"] * df["endo_accounting_stress"]
        + endo_subw["xgb_crunch"] * df["endo_xgb_crunch_score"]
        + endo_subw["isolation_forest_anomaly"] * df["endo_anomaly_score"],
        0.0, 1.0,
    )

    # Alert Esogeno + overlay FinBERT opzionale
    df["exo_macro_score"] = compute_exo_macro_score(df, df_exo_hist, exo_subw)
    df["exo_risk_score"] = np.clip((1.0 - w_sent) * df["exo_macro_score"] + w_sent * sent_risk_demo, 0.0, 1.0)

    # Normalizzazione difensiva dei pesi combinati
    w_sum = max(w_endo + w_exo, 1e-9)
    df["combined_risk_score"] = np.clip((w_endo / w_sum) * df["endo_risk_score"] + (w_exo / w_sum) * df["exo_risk_score"], 0.0, 1.0)
    df["ews_semaphore"] = assign_traffic_light(df["combined_risk_score"].to_numpy(), t_yellow, t_red)
    df["macro_stress_regime"] = np.where(
        (df["BLS_Credit_Tightening"] > 5.0) | (df["Spread_BTP_Bund_bps"] > 150.0),
        "Stress Macro", "Normale",
    )
    return df, shap_values
