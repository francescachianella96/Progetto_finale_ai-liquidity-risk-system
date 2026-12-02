"""Quick exploration script for downloading and resampling macro/market series via yfinance."""

from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf


TICKERS = {
    "FTSEMIB": "^FTSEMIB",
    "FTSEMIB_MI": "FTSEMIB.MI",
    "US_10Y_YIELD": "^TNX",
}


def fetch_quarterly_series(tickers: dict[str, str], years: int = 3) -> pd.DataFrame:
    """Download daily close prices for the given tickers and resample to quarterly end ('QE')."""
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * years)

    series_dict: dict[str, pd.Series] = {}
    for label, symbol in tickers.items():
        df = yf.download(
            symbol,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            print(f"[WARN] Nessun dato restituito per {label} ({symbol})")
            series_dict[label] = pd.Series(
                dtype=float,
                index=pd.DatetimeIndex([], name="Date"),
                name=label,
            )
            continue

        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.index = pd.to_datetime(close.index)
        series_dict[label] = close.rename(label)

    daily_df = pd.DataFrame(series_dict)
    quarterly_df = daily_df.resample("QE").last()
    return quarterly_df


def main() -> None:
    """Run quick macro download check and print info, head, and null counts."""
    quarterly_df = fetch_quarterly_series(TICKERS, years=3)

    print("=== DataFrame .info() ===")
    quarterly_df.info()

    print("\n=== Prime 5 righe (.head()) ===")
    print(quarterly_df.head(5))

    print("\n=== Valori nulli (.isna().sum()) ===")
    print(quarterly_df.isna().sum())


if __name__ == "__main__":
    main()
