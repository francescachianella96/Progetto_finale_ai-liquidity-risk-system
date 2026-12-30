# AI-Driven Liquidity Risk Forecasting & Dual Early Warning System

Sistema end-to-end di previsione trimestrale della liquidità aziendale e *Dual Early Warning* per società industriali italiane, sviluppato come progetto finale di Master in AI & Data Science.

Il sistema integra **fattori endogeni** (indici di bilancio simulati via Gaussian Copula da dati reali FTSE-MIB), **fattori esogeni** (serie storiche macroeconomiche BCE/Eurostat e di mercato) e **simulazioni *what-if*** guidate sia da commenti testuali in italiano (NLP con gestione delle negazioni) sia dalla selezione esplicita del contesto macroeconomico.

---

## Obiettivo e architettura

```text
Data_raw.csv (yfinance)              BCE / Eurostat / yfinance
         │                                     │
         ▼                                     ▼
01_data_processing.ipynb            03_exogenous_pipeline.ipynb
(Dataset_analysis.csv, 61×16)       (Dataset_exogenous_clean.csv, 22×15)
         │                                     │
         ▼                                     │
02_simulation_layer.ipynb                      │   04_user_input_ML.ipynb
(Gaussian Copula → 4.000×13)                   │   (TF-IDF + LogReg + negazioni)
         │                                     │                │
         └──────────────┬──────────────────────┴────────────────┘
                        ▼
             05_merge_and_stress.ipynb
             (4.000×33 · canali cross-domain · shock latenti anti-circularity)
                        │
                        ▼
             06_predictive_model.ipynb
             (GroupKFold(5) su Date · Ridge primario + benchmark)
                        │
                        ▼
             07_dual_ews.ipynb
             (Alert endogeno + esogeno + Isolation Forest + TreeSHAP)
                        │
                        ▼
             app.py + src/ews_engine.py
             (Dashboard interattiva guidata in 4 step — Streamlit + Plotly)
```

---

## Struttura del repository

```text
Progetto_finale_ai-liquidity-risk-system/
├── app.py                              # Dashboard Streamlit a 4 step (Fase 5)
├── requirements.txt                    # Dipendenze Python
├── .streamlit/config.toml              # Tema grafico nativo della dashboard
├── src/
│   ├── ews_engine.py                   # Motore di inferenza live (NLP, shock macro, Dual EWS)
│   ├── saved_models_manifest.json      # Manifest con SHA-256 e metadati dei modelli in src/
│   ├── gaussian_copula_simulation.joblib
│   ├── ar2_baseline_model.joblib
│   ├── ols_30feat_model.joblib
│   ├── xgb_endogenous_model.joblib
│   └── histgbr_30feat_model.joblib
├── models/
│   ├── user_comment_classifier.joblib        # TF-IDF + LogisticRegression (Fase 2.3)
│   ├── cashflow_forecast_best_model.joblib   # RidgeCV 30 feature — modello primario (Fase 3)
│   ├── cashflow_forecast_metadata.json       # Metriche, feature list, iperparametri, SHA-256
│   ├── cashflow_xgb_shap_aux.joblib          # XGBoost Duale per exact TreeSHAP (Fase 4)
│   ├── ews_isolation_forest.joblib           # Isolation Forest anomaly detection (Fase 4)
│   └── ews_anomaly_scaler.joblib             # StandardScaler per Isolation Forest (Fase 4)
├── notebooks/
│   ├── 01_data_processing.ipynb        # Pulizia bilanci, valuta, RobustScaler+KNNImputer, ratio
│   ├── 02_simulation_layer.ipynb       # Gaussian Copula a incrementi positivi/logit + KS test
│   ├── 03_exogenous_pipeline.ipynb     # Ingestion/cache BCE, Eurostat e mercato (22 trimestri)
│   ├── 04_user_input_ML.ipynb          # Classificatore NLP italiano con guardrail negazioni
│   ├── 05_merge_and_stress.ipynb       # Merge controfattuale, shock latenti e dataset training
│   ├── 06_predictive_model.ipynb       # Validazione doppia, confronto modelli e feature importance
│   └── 07_dual_ews.ipynb               # Scoring Dual Early Warning, semafori e export finali
├── data/
│   ├── raw/                            # Data_raw.csv e cache esogena (ECB / Eurostat / yfinance)
│   └── processed/                      # Dataset processati, validazione KS e JSON configurazione
└── data_exploration/                   # Archivio diagnostico/esplorativo fonti dati (non in pipeline)
```

---

## Installazione e avvio rapido

### 1. Ambiente virtuale e dipendenze

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

*(Nota: la dashboard usa API recenti di Streamlit; è richiesta la versione `streamlit>=1.60.0`. Per l'overlay opzionale online **FinBERT** con `transformers>=5.0` è richiesto `torch>=2.6.0`.)*

### 2. Avvio della dashboard Streamlit

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Apri quindi `http://localhost:8501`.

### 3. Riproduzione della pipeline completa (opzionale)

Tutti i dataset processati e i modelli addestrati sono già inclusi nel repository. Per rieseguire l'intera pipeline da zero, aprire ed eseguire i notebook in ordine strettamente sequenziale:

1. `notebooks/01_data_processing.ipynb` → `Dataset_analysis.csv` (`61×16`, `PST.MI` esclusa)
2. `notebooks/02_simulation_layer.ipynb` → `Dataset_synthetic_baseline.csv` (`4.000×13`) e `copula_ks_validation.csv`
3. `notebooks/03_exogenous_pipeline.ipynb` → `Dataset_exogenous_clean.csv` (`22×15`, usa cache locale in `data/raw/exogenous_cache/`)
4. `notebooks/04_user_input_ML.ipynb` → `user_comment_classifier.joblib` e `user_scenario_shock.json`
5. `notebooks/05_merge_and_stress.ipynb` → `Dataset_dual_training_4000.csv` e `Dataset_dual_user_scenario_4000.csv` (`4.000×33`)
6. `notebooks/06_predictive_model.ipynb` → `cashflow_forecast_best_model.joblib` e `cashflow_forecast_metadata.json`
7. `notebooks/07_dual_ews.ipynb` → dataset EWS (`4.000×43`), `ews_config_and_metrics.json` e modelli ausiliari

---

## Metriche principali (Fase 3 — validazione `GroupKFold(5)` su `Date`)

Target: `Target_OCF_ratio_NextQ` (flusso di cassa operativo su passività correnti al trimestre `t+1`).

| Modello | `GKF R²` | `GKF RMSE` | `GKF MAE` | `Chrono R²` (17→5 trim.) | Lift `GKF R²` vs `AR(2)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `AR(2) Baseline` | `0.4820` | `0.1403` | `0.1064` | `0.4485` | `0.0000` |
| `XGBoost (Solo Endogene)` | `0.5136` | `0.1360` | `0.1047` | `0.3484` | `+0.0316` |
| `HistGBR (30 feat, LGBM-eq)` | `0.6400` | `0.1170` | `0.0904` | `0.5637` | `+0.1581` |
| `XGBoost (Duale, 30 feat)` | `0.6521` | `0.1150` | `0.0898` | `0.5792` | `+0.1701` |
| `OLS (30 feat)` | `0.6579` | `0.1140` | `0.0891` | `0.5311` | `+0.1759` |
| **`Ridge (30 feat)` ★ primario** | **`0.6650`** | **`0.1129`** | **`0.0881`** | **`0.6055`** | **`+0.1830`** |

- **Early Warning derivato out-of-fold (`Ridge`):** `ROC-AUC = 0.8399`, `F1 = 0.7641`, `Precision = 0.7598`, `Recall = 0.7685`.
- **Quota explainability (exact TreeSHAP su `XGBoost Duale`):** Endogene `69.3%`, Cross-Domain `17.2%`, Esogene `13.5%`.
- **Validazione Gaussian Copula (`02_simulation_layer.ipynb`):** `13/13` test KS superati (`p = 0.0885–0.8295`), MAE drift correlazioni di Spearman `0.053`.

---

## Dashboard interattiva (`app.py`) — percorso in 4 step

1. **Contesto e perimetro:** portafoglio sintetico fisso da `4.000` profili sull'intero arco dei `22` trimestri storici (`2021-06-30 → 2026-09-30`).
2. **Scenario what-if:**
   - **Canale aziendale (endogeno):** baseline neutra o testo libero in italiano tradotto dal classificatore NLP (con riconoscimento negazioni).
   - **Canale macroeconomico (esogeno):** selettore esplicito tra 4 contesti ancorati alla storia reale (`Favorevole`, `Storico medio`, `Stress moderato`, `Crisi 2022`), che ricalcola i canali cross-domain, `Ridge`, `XGBoost` e `Alert esogeno`.
3. **Previsioni cash flow:** KPI strip `2×2`, serie trimestrale con bande di incertezza (`±1.28×RMSE` 80%, `±1.64×RMSE` 90%) e istogramma `Δ` per regime macro.
4. **Dual early warning:**
   - Semaforo grafico verticale (**Verde / Giallo / Rosso**) calcolato sulla **quota di osservazioni in fascia Rosso** (soglie individuali invariate `0.40 / 0.62`; regola portafoglio: **Verde `< 10%`**, **Giallo `10–25%`**, **Rosso `≥ 25%`**).
   - **4.1 Cruscotto semafori:** 3 gauge medi (`Alert endogeno`, `Alert esogeno`, `Risk combinato`), distribuzione Baseline vs What-if e matrice di transizione.
   - **4.2 Explainability (SHAP):** grafico orizzontale exact TreeSHAP con etichette italiane leggibili e ripartizione percentuale per gruppo.

---

## Limiti metodologici noti

- **Stress-test controfattuale (non serie storica congiunta):** i bilanci reali coprono `1,5` anni (`2025-06-30 → 2026-09-30`, `61` osservazioni post-lag su `13` aziende), mentre le serie esogene coprono `5,5` anni (`22` trimestri, incluso lo shock 2022).
- **Copula fittata sull'intero campione reale:** la `GaussianMultivariate` in Fase 2.1 è stimata sulle 61 righe reali prima degli split di Fase 3 (limite intrinseco dovuto alla ridotta numerosità reale). Lo split `GroupKFold(5)` su `Date` previene comunque il leakage macroeconomico.
- **Valuta mista in Fase 1:** `STMMI.MI` e `TEN.MI` riportano in USD (quotati in EUR). I ratio adimensionali restano invarianti al cambio entro ciascuna riga; i valori nominali intermedi (`/ 1e9`) non sono convertiti FX.
- **Saturazione `OCF_ratio ≤ 0 → Net_debt_to_OCF_ratio = +25.0`:** applicata uniformemente nei 4 dataset finali (`training`, `user_scenario`, `ews_output`, `ews_user_scenario`) e in `app.py`; i dataset intermedi `Dataset_analysis.csv` e `Dataset_synthetic_baseline.csv` conservano i valori pre-saturazione.
- **Overlay FinBERT offline:** disattivato di default (`w_sent = 0.00`). Se abilitato senza accesso Hugging Face o con `torch < 2.6`, il notebook `07` ricade in modo trasparente su un fallback lessicale dimostrativo (nessuna serie storica fittizia di news viene inventata).
- **Librerie sostituite:** `lightgbm` e `shap` non sono installati nell'ambiente standard; al loro posto si usano rispettivamente `HistGradientBoostingRegressor` (`scikit-learn`) e il TreeSHAP nativo esatto di `xgboost` (`pred_contribs=True`).
