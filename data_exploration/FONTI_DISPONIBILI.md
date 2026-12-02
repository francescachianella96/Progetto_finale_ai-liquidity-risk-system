# Mappatura Fonti Esogene — Dual Early Warning System (Rischio di Liquidità Aziendale in Italia)

Report di scouting delle fonti esogene **reali e gratuite** (API pubbliche, portali statistici ufficiali, PDF istituzionali e feed di mercato) a supporto dell'architettura **Dual Early Warning System** per il rischio di liquidità delle imprese italiane.

> **Allineamento con i dati endogeni (Fasi 1 e 2.1):**
> Il dataset endogeno osservato in `data/raw/Dataset_analysis.csv` copre **13 società quotate italiane** con cadenza **trimestrale** (`2025-03-31` – `2026-09-30`) e indicatori quali `OCF_ratio`, `FCFTD_ratio`, `CFTD_ratio`, `current_ratio`, `quick_ratio`, `NWCR_ratio`, `Debt_to_liabilities_ratio`, `Net_debt_to_OFC_ratio`. Tutte le fonti esogene giornaliere o mensili sotto elencate sono aggregabili a fine trimestre (`QE`) o media trimestrale per il join temporale e per la costruzione degli scenari di stress.

---

## 1. Fonti Macro & Tassi (Quantitative)

### 1.1 Tassi di Policy BCE (MRO e DFR)
- **Nome Fonte e Ente di origine:** ECB Data Portal — Dataset `FM` (*Financial Market Data*), Banca Centrale Europea (BCE).
- **Variabile/Indicatore specifico:**
  - *Main Refinancing Operations (MRO)*: `FM.D.U2.EUR.4F.KR.MRR_FR.LEV`
  - *Deposit Facility Rate (DFR)*: `FM.D.U2.EUR.4F.KR.DFR.LEV`
- **Frequenza:** Giornaliera (`D`, per data di entrata in vigore) — aggregabile a `QE` (valore di fine trimestre o media trimestrale).
- **Metodo di estrazione consigliato:** API REST SDMX 2.1 della BCE con Python `requests` + `pandas` (senza autenticazione):
  - `https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV?format=csvdata` *(verificato HTTP 200)*
  - `https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.MRR_FR.LEV?format=csvdata`
- **Perché è rilevante per il Rischio di Liquidità:** Rappresentano il tasso base della politica monetaria nell'Area Euro; guidano il repricing delle linee di credito a breve termine, l'onere per interessi passivi sul debito bancario e il costo opportunità della liquidità detenuta in cassa.

### 1.2 Rendimento BTP 10 Anni, Bund 10 Anni e Spread BTP-Bund
- **Nome Fonte e Ente di origine:**
  - ECB Data Portal — Dataset `IRS` (*Interest Rate Statistics*), Banca Centrale Europea (BCE).
  - Base Dati Statistica (BDS / *Infostat*), Banca d'Italia.
- **Variabile/Indicatore specifico:**
  - Rendimento benchmark titoli di Stato a 10 anni Italia (`M.IT.L.L40.CI.0000.EUR.N.Z`) e Germania (`M.DE.L.L40.CI.0000.EUR.N.Z`).
  - **Spread BTP-Bund 10Y** calcolato in punti base come `(BTP_10Y - BUND_10Y) * 100`.
- **Frequenza:** Mensile (`M`) su `IRS` (o giornaliera su portali/Infostat Banca d'Italia) — facilmente allineabile a frequenza trimestrale (`QE`).
- **Metodo di estrazione consigliato:**
  - **Primario (API REST BCE):** `https://data-api.ecb.europa.eu/service/data/IRS/M.DE+IT.L.L40.CI.0000.EUR.N.Z?format=csvdata` *(verificato HTTP 200)*.
  - **Alternativo (Banca d'Italia A2A/Infostat):** Portale `https://infostat.bancaditalia.it/inquiry/` ed endpoint REST A2A `https://a2a.bancaditalia.it/infostat/dataservices/...` (output `.zip`/CSV).
- **Perché è rilevante per il Rischio di Liquidità:** Il rendimento BTP 10Y e lo Spread BTP-Bund misurano il rischio sovrano italiano, che si trasmette direttamente al costo del funding bancario nazionale, agli spread applicati alle emissioni obbligazionarie corporate e alle condizioni di rifinanziamento del debito a medio-lungo termine (`Long Term Debt` / `Debt_to_liabilities_ratio`).

### 1.3 Tassi Interbancari Euribor (3M e 6M)
- **Nome Fonte e Ente di origine:** ECB Data Portal — Dataset `FM` (*Financial Market Data*), Banca Centrale Europea (BCE).
- **Variabile/Indicatore specifico:**
  - *Euribor 3-month*: `FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA` (e analoga serie 6M `EURIBOR6MD_`).
- **Frequenza:** Mensile (`M`, medie mensili ufficiali; serie giornaliere disponibili per aggregazione).
- **Metodo di estrazione consigliato:** API REST SDMX 2.1 BCE tramite `requests` + `pandas`:
  - `https://data-api.ecb.europa.eu/service/data/FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA?format=csvdata` *(verificato HTTP 200)*.
- **Perché è rilevante per il Rischio di Liquidità:** Gran parte dei finanziamenti bancari, dei mutui corporate e degli affidamenti rotativi delle imprese italiane è indicizzata a Euribor 3M/6M; aumenti dell'Euribor comprimono immediatamente il Free Cash Flow (`FCFTD_ratio`) tramite maggiori uscite per interessi (`Interest Coverage` e servizio del debito a breve `Current Debt`).

### 1.4 Tassi Bancari sui Nuovi Prestiti alle Imprese Non Finanziarie in Italia (MIR)
- **Nome Fonte e Ente di origine:** ECB Data Portal — Dataset `MIR` (*MFI Interest Rate Statistics*), BCE / Banca d'Italia.
- **Variabile/Indicatore specifico:** Tassi di interesse effettivi sui **nuovi prestiti bancari alle società non finanziarie (S.11) in Italia**, segmentati per fascia d'importo (es. fino a 1 milione EUR — proxy PMI — vs oltre 1 milione EUR — proxy grandi imprese) e fissazione iniziale del tasso (es. `MIR.M.IT.B.A2A.A.R.A.2240.EUR.P` / serie analoghe su Data Portal `MIR.M.IT.B.A2A`).
- **Frequenza:** Mensile (`M`) — aggregabile a media o valore di fine trimestre (`QE`).
- **Metodo di estrazione consigliato:** API REST SDMX 2.1 BCE (`https://data-api.ecb.europa.eu/service/data/MIR/...?format=csvdata`) oppure Infostat Banca d'Italia (`https://infostat.bancaditalia.it/inquiry/`).
- **Perché è rilevante per il Rischio di Liquidità:** A differenza del solo tasso di policy, misura il **costo reale e diretto del credito bancario pagato dalle imprese italiane**, catturando il pass-through bancario effettivo sul costo del debito e l'erosione della cassa disponibile per il servizio del passivo corrente.

### 1.5 Inflazione Armonizzata Italia & Area Euro (HICP / IPCA) e Indici ISTAT (NIC / FOI)
- **Nome Fonte e Ente di origine:**
  - Eurostat (*API Statistics / JSON-stat 2.0*), Commissione Europea.
  - IstatData (`SDMXWS`), ISTAT.
- **Variabile/Indicatore specifico:**
  - Eurostat: `prc_hicp_minr` — *HICP monthly data (annual rate of change / index)* per `geo=IT` e `geo=EA`, `coicop18=TOTAL` *(nota: il vecchio dataset `prc_hicp_midx` è stato dismesso e sostituito da `prc_hicp_minr`)*.
  - ISTAT: Indici nazionali `NIC`, `FOI`, `IPCA` (es. dataflow `167_744` / rami `DCSP_NIC*`, `DCSP_FOI*`).
- **Frequenza:** Mensile (`M`) — aggregabile a variazione tendenziale o media trimestrale.
- **Metodo di estrazione consigliato:**
  - **Primario (Eurostat REST JSON-stat):** `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr?geo=IT&freq=M&unit=RCH_A&coicop18=TOTAL` *(verificato HTTP 200)*.
  - **Alternativo (ISTAT SDMX REST):** `https://esploradati.istat.it/SDMXWS/rest/data/{dataflow}/{key}` con header `Accept: application/vnd.sdmx.data+csv;version=1.0.0`. **Attenzione:** ISTAT applica un rate limit rigido di **max 5 query/minuto per IP** (pena blocco temporaneo 1–2 giorni), per cui è indispensabile salvare i dati in cache locale.
- **Perché è rilevante per il Rischio di Liquidità:** L'inflazione influenza direttamente il fabbisogno di **Capitale Circolante Netto (`Working Capital` / `NWCR_ratio`)** (gonfiando il valore nominale di magazzino e crediti/debiti commerciali) e i costi operativi (lavoro, servizi), comprimendo l'Operating Cash Flow (`OCF_ratio`) se l'impresa non riesce a ribaltare i rincari sui prezzi di vendita.

### 1.6 Indice dei Prezzi alla Produzione dell'Industria — Componente Energia (PPI Energy Italy)
- **Nome Fonte e Ente di origine:** Eurostat, Commissione Europea.
- **Variabile/Indicatore specifico:** Dataset `sts_inpp_m` (mercato totale) e `sts_inppd_m` (mercato interno) per `geo=IT`, `nace_r2=MIG_NRG` (Energy) e `nace_r2=D35` (Electricity, gas, steam and air conditioning supply).
- **Frequenza:** Mensile (`M`) — aggregabile a media o variazione trimestrale.
- **Metodo di estrazione consigliato:** API Eurostat REST (`https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inppd_m?geo=IT&nace_r2=MIG_NRG&freq=M&format=JSON`) o SDMX 2.1 CSV tramite Python `requests`.
- **Perché è rilevante per il Rischio di Liquidità:** Misura la pressione diretta dei costi energetici sulle imprese industriali italiane (es. Prysmian, Leonardo, Ferrari, utility/multi-utility), impattando i margini operativi, il fabbisogno di liquidità per anticipi fornitori e la tenuta dell'Operating Cash Flow (`OCF_Growth_QoQ`).

---

## 2. Fonti Condizioni Credito (Qualitative / NLP e Indicatori di Sintesi)

> Questa categoria alimenta il ramo **NLP / Qualitativo** del Dual Early Warning System (estraendo sentiment, tono di restrizione creditizia, keyword su default/collateral/covenant tramite `pymupdf` / `pdfplumber` e modelli Transformer) e fornisce indicatori quantitativi anticipatori sull'offerta di credito.

### 2.1 Euro Area Bank Lending Survey (BLS) — Report BCE
- **Nome Fonte e Ente di origine:** Banca Centrale Europea (BCE) — *Euro Area Bank Lending Survey*.
- **Variabile/Indicatore specifico:**
  - **Testo qualitativo (PDF):** Sezioni su *Loans or credit lines to enterprises* — criteri di offerta (*credit standards*), termini e condizioni (*terms and conditions*: margini, garanzie/collateral, scadenze), fattori determinanti (*risk perceptions*, *cost of funds*) e domanda di prestiti delle imprese (*fixed investment*, *inventories and working capital*, *debt refinancing/restructuring*).
  - **Serie numerica associata (SDMX):** Dataset `BLS` su ECB Data Portal (es. `BLS.Q.IT.ALL.*.E.*.B3.ST.*.*`, percentuali nette di irrigidimento per imprese in Italia `IT` e Area Euro `U2`).
- **Frequenza:** **Trimestrale** (pubblicazioni a **gennaio, aprile, luglio e ottobre**).
- **Metodo di estrazione consigliato:**
  - **PDF / NLP:** Download da `https://www.ecb.europa.eu/stats/ecb_surveys/bank_lending_survey/html/index.en.html` + estrazione testo/tabelle con `pymupdf` (`fitz`) e `pdfplumber` per pipeline NLP.
  - **Serie quantitativa:** API REST BCE sul dataflow `BLS` (`format=csvdata`).
- **Perché è rilevante per il Rischio di Liquidità:** È il principale indicatore anticipatore (*leading indicator*) del **credit crunch** bancario: un irrigidimento dei criteri di offerta o delle garanzie richieste riduce la disponibilità di nuove linee di credito e aumenta il rischio di mancato rollover del debito a breve (`Current Debt` / `Cash_Lag_1`).

### 2.2 Indagine sul Credito Bancario (BLS Italia) e Indagine Regionale (RBLS)
- **Nome Fonte e Ente di origine:** Banca d'Italia (*Portale Statistico / Indagini sul credito*).
- **Variabile/Indicatore specifico:**
  - *Indagine sul credito bancario nell'area dell'euro (risultati per le banche italiane)*: criteri di concessione e domanda di credito per imprese non finanziarie italiane (distinzione PMI vs grandi imprese e finalità, tra cui **scorte e capitale circolante**).
  - *Indagine Regionale sul Credito Bancario (RBLS)*: approfondimento territoriale e settoriale dell'offerta di credito alle imprese in Italia.
- **Frequenza:** **Trimestrale** (BLS Italia in gennaio, aprile, luglio, ottobre) / periodica semestrale-annuale (RBLS).
- **Metodo di estrazione consigliato:** Scraping leggero / download manuale dei PDF da `https://www.bancaditalia.it` (sezione *Statistiche → Prestiti e qualità del credito* / `statistiche.bancaditalia.it`) e parsing con `pymupdf` / `pdfplumber`.
- **Perché è rilevante per il Rischio di Liquidità:** Isola la dinamica specifica delle **banche italiane** rispetto alla media Eurozona, catturando strette creditizie domestiche su fidi di cassa, anticipo fatture e finanziamento del capitale circolante (`NWCR_ratio`).

### 2.3 Economic Bulletin della BCE (*Bollettino Economico*)
- **Nome Fonte e Ente di origine:** Banca Centrale Europea (BCE) — *Economic Bulletin*.
- **Variabile/Indicatore specifico:** Testo e box analitici delle sezioni **Financing conditions** / **Monetary and financial developments** (costo della raccolta bancaria, rendimenti obbligazionari corporate, condizioni di liquidità delle imprese non finanziarie, dinamiche dei prestiti bancari e rischio di credito).
- **Frequenza:** **8 uscite all'anno** (circa ogni 6 settimane, in seguito alle riunioni di politica monetaria del Consiglio direttivo; aggregabile per finestra trimestrale).
- **Metodo di estrazione consigliato:** Download dei PDF ufficiali da `https://www.ecb.europa.eu/press/economic-bulletin/html/index.en.html` e parsing mirato per sezione con `pymupdf` + classificazione/sentiment NLP.
- **Perché è rilevante per il Rischio di Liquidità:** Fornisce una lettura ad alta frequenza (infra-trimestrale) del tono di politica monetaria (*hawkish* vs *dovish*) e dei rischi sistemici sul finanziamento corporate, utile come segnale di allerta precoce prima della pubblicazione dei bilanci trimestrali.

### 2.4 Survey on the Access to Finance of Enterprises (SAFE)
- **Nome Fonte e Ente di origine:** Banca Centrale Europea (BCE) e Commissione Europea.
- **Variabile/Indicatore specifico:** Indicatori qualitativi e percentuali nette su *availability of bank loans*, *credit lines/overdrafts*, *need for external financing*, pressione su margini/costi e difficoltà di accesso al credito per imprese dell'Area Euro e per singolo Paese (Italia inclusa).
- **Frequenza:** **Trimestrale** (passata a cadenza trimestrale a partire dal 2024).
- **Metodo di estrazione consigliato:** Download PDF/tabelle trimestrali da `https://www.ecb.europa.eu/stats/ecb_surveys/safe/html/index.en.html` + estrazione testo con `pymupdf` / `pdfplumber` (disponibili anche microdati anonimizzati).
- **Perché è rilevante per il Rischio di Liquidità:** A differenza del BLS (lato offerta delle banche), il SAFE riflette la **percezione dal lato delle imprese** su scoperti di conto, linee di credito, fabbisogno di liquidità per capitale circolante e pressione sugli oneri finanziari.

### 2.5 Bollettino Statistico "Banche e istituzioni finanziarie: condizioni e rischiosità del credito"
- **Nome Fonte e Ente di origine:** Banca d'Italia (basato su **Centrale dei Rischi** e segnalazioni statistiche).
- **Variabile/Indicatore specifico:** Tassi di deterioramento del credito alle società non finanziarie, sofferenze/NPL per settore economico e area geografica, utilizzo delle linee di credito accordate (*drawdown* su fidi a revoca e a scadenza), garanzie reali/personali.
- **Frequenza:** **Trimestrale** (PDF + dataset correlati sul Portale Statistico).
- **Metodo di estrazione consigliato:** Download PDF/CSV da `https://statistiche.bancaditalia.it` (sezione *Prestiti e qualità del credito*), parsing tabelle PDF con `pdfplumber` o acquisizione diretta tramite BDS/Infostat.
- **Perché è rilevante per il Rischio di Liquidità:** Fornisce evidenza empirica diretta della **rischiosità creditizia realizzata** in Italia e del grado di utilizzo dei margini disponibili sulle linee di credito (*credit line utilization*), parametro chiave nello stress testing di liquidità.

---

## 3. Fonti di Mercato & Settore (Quantitative)

### 3.1 Indice Azionario Italiano FTSE MIB (`FTSEMIB.MI`) e Proxy Mercato Italia (`EWI`)
- **Nome Fonte e Ente di origine:** Borsa Italiana / FTSE Russell (via Yahoo Finance).
- **Variabile/Indicatore specifico:**
  - `FTSEMIB.MI` (Prezzo di chiusura, rendimento trimestrale e volatilità realizzata a 60/90 giorni dell'indice FTSE MIB).
  - `EWI` (*iShares MSCI Italy ETF*, proxy USD/mercato internazionale sull'azionario italiano).
  - *Nota tecnica verificata:* Il simbolo `^FTSEMIB` su `yfinance` restituisce `HTTP 404` (`possibly delisted`); utilizzare **`FTSEMIB.MI`** (verificate 759 osservazioni giornaliere negli ultimi 3 anni).
- **Frequenza:** Giornaliera — aggregabile a frequenza trimestrale (`QE`: rendimento trimestrale, drawdown massimo nel trimestre, volatilità realizzata).
- **Metodo di estrazione consigliato:** Libreria Python `yfinance` (`yf.download("FTSEMIB.MI", ...)`).
- **Perché è rilevante per il Rischio di Liquidità:** Crolli dell'equity market e picchi di volatilità comprimono la capitalizzazione e la capacità delle imprese quotate italiane di raccogliere capitale di rischio o rifinanziarsi sul mercato dei capitali, aumentando la probabilità di tensioni di cassa.

### 3.2 Indici Settoriali Industriali (STOXX Europe 600 Industrial Goods & Services / FTSE Italia Industrials)
- **Nome Fonte e Ente di origine:**
  - STOXX Ltd. / BlackRock iShares (via Yahoo Finance): ETF replicante **`EXH4.DE`** (*iShares STOXX Europe 600 Industrial Goods & Services UCITS ETF (DE)*).
  - Borsa Italiana / FTSE Russell (via Investing.com): **FTSE Italia All-Share Industrials** (codice `FTITLMS5020`).
  - Benchmark ampio Area Euro: **`^STOXX50E`** (*EURO STOXX 50*).
- **Variabile/Indicatore specifico:** Prezzo di chiusura, rendimento trimestrale settoriale industriale e volatilità settoriale (`EXH4.DE` verificato su `yfinance` con 760 osservazioni giornaliere).
- **Frequenza:** Giornaliera — aggregabile a `QE` (rendimento settoriale, momentum, drawdown trimestrale).
- **Metodo di estrazione consigliato:**
  - **Primario (stabile e automatizzabile):** Python `yfinance` su `EXH4.DE` e `^STOXX50E`.
  - **Alternativo (specifico Italia):** Download storico CSV manuale o scraping controllato di `FTITLMS5020` (*FTSE Italia All-Share Industrials*) da Investing.com (non disponibile su `yfinance`).
- **Perché è rilevante per il Rischio di Liquidità:** Permette di distinguere gli shock macroeconomici generali dagli **shock settoriali industriali** (domanda manifatturiera, ordini, difesa/aerospazio, infrastrutture), spiegando variazioni dei ricavi e dell'Operating Cash Flow (`OCF_ratio`) per titoli industriali italiani (es. Leonardo, Prysmian, Ferrari).

### 3.3 Prezzi Energia — Gas Naturale Europeo (`TTF=F`) e Petrolio Brent (`BZ=F`)
- **Nome Fonte e Ente di origine:** ICE / NYMEX (via Yahoo Finance).
- **Variabile/Indicatore specifico:**
  - **`TTF=F`**: *Dutch TTF Natural Gas Futures* (benchmark europeo del gas naturale).
  - **`BZ=F`**: *Brent Crude Oil Last Day Finance Futures* (benchmark petrolifero europeo).
  - *(Entrambi verificati su `yfinance`: 753 e 754 osservazioni giornaliere negli ultimi 3 anni).*
- **Frequenza:** Giornaliera — aggregabile a `QE` (media trimestrale, variazione QoQ/YoY, picco trimestrale).
- **Metodo di estrazione consigliato:** Python `yfinance` (`yf.download(["TTF=F", "BZ=F"], ...)`).
- **Perché è rilevante per il Rischio di Liquidità:** L'Italia presenta un'elevata dipendenza industriale ed elettrica dal gas naturale (TTF). Shock sui prezzi energetici aumentano rapidamente i costi operativi (OPEX), riducono i margini EBITDA/OCF (`OCF_Growth_QoQ`) e richiedono maggiore capitale circolante (`Working Capital`) per scorte e garanzie di fornitura, oltre a impattare direttamente il profilo di cassa di utility e energy italiane (Enel, Eni, Snam, Italgas).

### 3.4 Materie Prime Industriali — Rame (`HG=F`)
- **Nome Fonte e Ente di origine:** COMEX / CME Group (via Yahoo Finance).
- **Variabile/Indicatore specifico:** **`HG=F`** (*Copper Futures*, indicatore ciclico globale della manifattura e input diretto per cavi/elettrificazione/impiantistica; verificate 754 osservazioni giornaliere).
- **Frequenza:** Giornaliera — aggregabile a `QE` (media trimestrale e variazione percentuale).
- **Metodo di estrazione consigliato:** Python `yfinance` (`yf.download("HG=F", ...)`).
- **Perché è rilevante per il Rischio di Liquidità:** Agisce sia come proxy anticipatore del ciclo industriale globale sia come fattore diretto di costo delle materie prime (*Working Capital* / valore delle rimanenze e dei debiti verso fornitori) per aziende manifatturiere e dell'elettrificazione (es. Prysmian).

### 3.5 Indice di Volatilità Finanziaria (`^VIX`)
- **Nome Fonte e Ente di origine:** CBOE (via Yahoo Finance).
- **Variabile/Indicatore specifico:** **`^VIX`** (*CBOE Volatility Index*, livello di fine trimestre e media/massimo trimestrale; verificate 755 osservazioni giornaliere).
  - *Nota tecnica verificata:* L'analogo europeo `^V2TX` (VSTOXX) su `yfinance` restituisce `HTTP 404` (*symbol may be delisted*), quindi `^VIX` è la proxy giornaliera gratuita più affidabile via API.
- **Frequenza:** Giornaliera — aggregabile a `QE` (valore di fine trimestre, media trimestrale o picco di stress).
- **Metodo di estrazione consigliato:** Python `yfinance` (`yf.download("^VIX", ...)`).
- **Perché è rilevante per il Rischio di Liquidità:** Cattura l'avversione al rischio globale (*risk-off*): picchi di volatilità si associano a un immediato allargamento degli credit spread corporate e a una contrazione della liquidità interbancaria e di mercato (*flight-to-liquidity*).

---

## 4. Riepilogo Tecnico Rapido (Affidabilità Verificata)

| Categoria | Fonte / Codice | Frequenza nativa | Stato verifica tecnica | Note operative |
|---|---|---|---|---|
| Macro & Tassi | BCE `FM` (DFR/MRO, Euribor 3M) | Giornaliera / Mensile | Verificato (`HTTP 200`) | API REST CSV diretta, zero API key |
| Macro & Tassi | BCE `IRS` (BTP 10Y, Bund 10Y) | Mensile | Verificato (`HTTP 200`) | Spread calcolabile in 1 riga |
| Macro & Tassi | BCE `MIR` (Tassi prestiti NFC IT) | Mensile | Documentato (ECB SDMX) | Ottimo per costo debito PMI/Corporate |
| Macro & Tassi | Eurostat `prc_hicp_minr` / `sts_inpp_m` | Mensile | `prc_hicp_minr` verificato (`HTTP 200`) | Sostituisce `prc_hicp_midx` (dismesso) |
| Macro & Tassi | ISTAT `SDMXWS` / BDS Banca d'Italia | Mensile / Trimestrale | Documentato | ISTAT max 5 req/min per IP (usare cache) |
| Credito (NLP) | BCE `BLS` (PDF + SDMX) & SAFE | Trimestrale | Documentato (portali ufficiali) | Perfetti per dual-branch NLP + score netto |
| Credito (NLP) | Banca d'Italia BLS / RBLS / CR & ECB Economic Bulletin | Trimestrale / 8x anno | Documentato (portali ufficiali) | Focus Italia + tono politica monetaria |
| Mercato & Settore | `FTSEMIB.MI`, `EXH4.DE`, `TTF=F`, `BZ=F`, `HG=F`, `^VIX` | Giornaliera | Verificato su `yfinance` (750–760 righe) | Evitare `^FTSEMIB` e `^V2TX` (404 su `yfinance`) |
