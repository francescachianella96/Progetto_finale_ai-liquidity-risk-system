# Data Exploration Log

Registro delle fonti dati testate per il progetto, con esito della verifica (`ok` / `problema` / `scartato`) e note su formato, frequenza e copertura.

## Fonti testate

| Fonte / Ticker | Script di test | Esito | Formato / Frequenza | Note |
|---|---|---|---|---|
| `^FTSEMIB` (Yahoo Finance / `yfinance`) | `test_macro_quick.py` | `problema` | Daily -> `QE` (atteso) | `HTTP Error 404: Quote not found for symbol: ^FTSEMIB` (`possibly delisted; no timezone found`). 13/13 valori `NaN` su finestra 3 anni. |
| `FTSEMIB.MI` (Yahoo Finance / `yfinance`) | `test_macro_quick.py` | `ok` | Daily -> `QE` (`QE-DEC`, `float64`) | Ticker funzionante su Yahoo Finance per l'indice FTSE MIB (759 righe giornaliere, 13 trimestri `2023-12-31` – `2026-12-31`, 0 valori nulli). |
| `^TNX` (Yahoo Finance / `yfinance`) | `test_macro_quick.py` | `ok` | Daily -> `QE` (`QE-DEC`, `float64`) | Rendimento US Treasury 10Y (13 trimestri `2023-12-31` – `2026-12-31`, 0 valori nulli). |

## Dettagli e osservazioni

### 2026-12-02 — Test rapido macro (`test_macro_quick.py`)
- **Ambiente**: `venv` Python 3.12.10, `yfinance 1.7.0`, `pandas 2.3.3` (resample trimestrale con `QE`, `last()`).
- **Risultato**:
  - `^FTSEMIB` non è risolto da Yahoo Finance (404 Not Found), quindi va sostituito con `FTSEMIB.MI` (verificato anche il funzionamento di proxy alternativi come `EWI` e `^STOXX50E`).
  - `FTSEMIB.MI` e `^TNX` producono un `DataFrame` con `DatetimeIndex` di 13 osservazioni trimestrali (`2023-12-31` – `2026-12-31`, `Freq: QE-DEC`) e `0` valori nulli dopo `resample("QE").last()`.
