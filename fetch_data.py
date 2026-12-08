# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Download and cache hourly bars for a basket of liquid US tickers.

Cached to data/hourly/<TICKER>.csv so every later run is reproducible and we
stop re-hammering Yahoo. Kronos column convention: timestamps/open/high/low/
close/volume/amount.
"""
import os
import sys

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "hourly")

BASKET = [
    # broad index / style
    "SPY", "QQQ", "IWM", "DIA", "MDY", "RSP", "VTI", "EFA", "EEM",
    # sectors
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    # industry / thematic
    "SMH", "SOXX", "IBB", "XBI", "KRE", "ITB", "ARKK", "VNQ",
    # commodities / rates / credit
    "GLD", "SLV", "TLT", "IEF", "HYG", "LQD", "USO",
    # mega-cap single names
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "JNJ", "WMT",
]


def fetch(ticker, period="730d"):
    df = yf.download(ticker, period=period, interval="1h",
                     progress=False, auto_adjust=False, threads=False)
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.tz_convert("America/New_York").reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"datetime": "timestamps", "index": "timestamps", "date": "timestamps"})
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["volume"] > 0]
    # Yahoo gives no turnover for equities; typical price * volume is the standard proxy.
    df["amount"] = df["volume"] * (df["high"] + df["low"] + df["close"]) / 3
    df["timestamps"] = df["timestamps"].dt.tz_localize(None)
    return df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else BASKET
    ok, bad = [], []
    for i, t in enumerate(only, 1):
        path = os.path.join(CACHE, f"{t}.csv")
        try:
            df = fetch(t)
            if df is None or len(df) < 500:
                bad.append((t, "too few bars" if df is not None else "empty"))
                continue
            df.to_csv(path, index=False)
            ok.append((t, len(df), df.timestamps.iloc[0], df.timestamps.iloc[-1]))
            print(f"[{i:>2}/{len(only)}] {t:<6} {len(df):>6} bars  "
                  f"{df.timestamps.iloc[0]} -> {df.timestamps.iloc[-1]}", flush=True)
        except Exception as e:
            bad.append((t, str(e)[:60]))
            print(f"[{i:>2}/{len(only)}] {t:<6} FAILED {e}", flush=True)

    tot = sum(r[1] for r in ok)
    print(f"\ncached {len(ok)} tickers, {tot:,} total bars -> {CACHE}")
    if bad:
        print("failed:", bad)
