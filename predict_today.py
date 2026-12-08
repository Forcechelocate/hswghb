"""
Run the Kronos foundation model on live market data and forecast the day ahead.

Two targets:
  * BTC/USDT  -- hourly bars from Binance, next 24 hours (matches the repo demo).
  * SPY       -- hourly bars from Yahoo, today's US cash session (9:30-16:00 ET).

Each forecast is an ensemble: the same context is fed to the model N times, so the
spread between paths is the model's own uncertainty, not a confidence interval.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import requests
import torch

warnings.filterwarnings("ignore")
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Kronos"))

from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

LOOKBACK = 400
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


# ---------------------------------------------------------------- data loaders
def load_btc(lookback=LOOKBACK):
    """Closed hourly BTC/USDT candles from Binance (UTC)."""
    rows = []
    end = None
    while len(rows) < lookback + 5:
        url = ("https://api.binance.com/api/v3/klines"
               f"?symbol=BTCUSDT&interval=1h&limit=1000")
        if end:
            url += f"&endTime={end}"
        batch = requests.get(url, timeout=30).json()
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "amount", "trades", "tb_base", "tb_quote", "ignore"])
    df["timestamps"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = df[c].astype(float)
    now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    df = df[df["close_time"] < now_ms]          # drop the still-forming bar
    df = df.drop_duplicates("open_time").sort_values("open_time")
    return df[["timestamps", "open", "high", "low", "close", "volume", "amount"]].tail(lookback).reset_index(drop=True)


def load_spy(lookback=LOOKBACK):
    """Hourly SPY bars from Yahoo, timestamps in US/Eastern."""
    import yfinance as yf
    df = yf.download("SPY", period="730d", interval="1h",
                     progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.tz_convert("America/New_York").reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"datetime": "timestamps", "index": "timestamps"})
    df["amount"] = df["volume"] * (df["high"] + df["low"] + df["close"]) / 3
    df["timestamps"] = df["timestamps"].dt.tz_localize(None)
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[["timestamps", "open", "high", "low", "close", "volume", "amount"]].tail(lookback).reset_index(drop=True)


def future_hours(last_ts, n):
    return pd.Series(pd.date_range(last_ts + pd.Timedelta(hours=1), periods=n, freq="1h"))


def spy_session_hours(last_ts):
    """The 9:30, 10:30 ... 15:30 ET bars of the next trading day after last_ts."""
    day = (last_ts + pd.Timedelta(days=1)).normalize()
    while day.weekday() >= 5:
        day += pd.Timedelta(days=1)
    starts = [day + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=i) for i in range(7)]
    return pd.Series(starts)


# ------------------------------------------------------------------- forecast
def ensemble(predictor, x_df, x_ts, y_ts, n_paths, T, top_p, seed=0):
    """n_paths independent sampled futures for one context, via one batched call."""
    torch.manual_seed(seed)
    pred_len = len(y_ts)
    dfs = predictor.predict_batch(
        df_list=[x_df] * n_paths,
        x_timestamp_list=[x_ts] * n_paths,
        y_timestamp_list=[y_ts] * n_paths,
        pred_len=pred_len, T=T, top_p=top_p, sample_count=1, verbose=True)
    close = np.stack([d["close"].values for d in dfs])          # (n_paths, pred_len)
    high = np.stack([d["high"].values for d in dfs])
    low = np.stack([d["low"].values for d in dfs])
    return close, high, low, dfs


def report(name, last_close, y_ts, close, high, low):
    med = np.median(close, axis=0)
    q = lambda p: np.percentile(close, p, axis=0)  # noqa: E731
    term = close[:, -1]
    ret = (term / last_close - 1) * 100
    lines = []
    lines.append(f"\n{'='*72}\n{name}   last close = {last_close:,.2f}\n{'='*72}")
    lines.append(f"{'bar (local)':<22}{'p10':>12}{'median':>12}{'p90':>12}{'vs now':>10}")
    for i, t in enumerate(y_ts):
        lines.append(f"{str(t):<22}{q(10)[i]:>12,.2f}{med[i]:>12,.2f}{q(90)[i]:>12,.2f}"
                     f"{(med[i]/last_close-1)*100:>9.2f}%")
    lines.append("-" * 72)
    lines.append(f"end-of-horizon return: median {np.median(ret):+.2f}%   "
                 f"p10 {np.percentile(ret,10):+.2f}%   p90 {np.percentile(ret,90):+.2f}%")
    lines.append(f"P(close higher than now) = {(term > last_close).mean()*100:.0f}%   "
                 f"[{len(term)} sampled paths]")
    lines.append(f"path high (median) {np.median(high.max(axis=1)):,.2f}   "
                 f"path low (median) {np.median(low.min(axis=1)):,.2f}")
    out = "\n".join(lines)
    print(out)
    return out


def plot(name, hist, y_ts, close, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    h = hist.tail(120)
    ax.plot(h["timestamps"], h["close"], color="#1f77b4", lw=1.4, label="history")
    ts = pd.to_datetime(pd.Series(list(y_ts)))
    anchor_t, anchor_v = h["timestamps"].iloc[-1], h["close"].iloc[-1]
    tt = pd.concat([pd.Series([anchor_t]), ts])
    for p in close:
        ax.plot(tt, np.concatenate([[anchor_v], p]), color="red", alpha=0.08, lw=0.8)
    ax.plot(tt, np.concatenate([[anchor_v], np.median(close, axis=0)]),
            color="red", lw=2, label="median forecast")
    ax.fill_between(tt,
                    np.concatenate([[anchor_v], np.percentile(close, 10, axis=0)]),
                    np.concatenate([[anchor_v], np.percentile(close, 90, axis=0)]),
                    color="red", alpha=0.15, label="p10-p90")
    ax.set_title(f"Kronos-{MODEL_SIZE} forecast: {name}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"chart -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", choices=["mini", "small", "base"])
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--targets", default="btc,spy")
    args = ap.parse_args()

    MODEL_SIZE = args.model

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_name = "NeoQuasar/Kronos-Tokenizer-2k" if args.model == "mini" else "NeoQuasar/Kronos-Tokenizer-base"
    max_ctx = 2048 if args.model == "mini" else 512
    print(f"loading Kronos-{args.model} on {device} ...")
    tokenizer = KronosTokenizer.from_pretrained(tok_name)
    model = Kronos.from_pretrained(f"NeoQuasar/Kronos-{args.model}")
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_ctx)

    os.makedirs(OUT_DIR, exist_ok=True)
    summaries = []
    targets = args.targets.split(",")

    if "btc" in targets:
        hist = load_btc()
        x_df = hist[["open", "high", "low", "close", "volume", "amount"]]
        y_ts = future_hours(hist["timestamps"].iloc[-1], 24)
        c, h, l, _ = ensemble(predictor, x_df, hist["timestamps"], y_ts,
                              args.paths, args.T, args.top_p, seed=1)
        summaries.append(report(f"BTC/USDT  next 24h (UTC bars, context {len(hist)}h)",
                                hist["close"].iloc[-1], y_ts, c, h, l))
        plot("BTC/USDT next 24h", hist, y_ts, c, os.path.join(OUT_DIR, "btc_forecast.png"))
        pd.DataFrame(c, columns=[str(t) for t in y_ts]).to_csv(
            os.path.join(OUT_DIR, "btc_paths.csv"), index=False)

    if "spy" in targets:
        hist = load_spy()
        x_df = hist[["open", "high", "low", "close", "volume", "amount"]]
        y_ts = spy_session_hours(hist["timestamps"].iloc[-1])
        c, h, l, _ = ensemble(predictor, x_df, hist["timestamps"], y_ts,
                              args.paths, args.T, args.top_p, seed=2)
        summaries.append(report(f"SPY  next session (ET bars, context {len(hist)} bars)",
                                hist["close"].iloc[-1], y_ts, c, h, l))
        plot("SPY next session", hist, y_ts, c, os.path.join(OUT_DIR, "spy_forecast.png"))
        pd.DataFrame(c, columns=[str(t) for t in y_ts]).to_csv(
            os.path.join(OUT_DIR, "spy_paths.csv"), index=False)

    with open(os.path.join(OUT_DIR, "forecast_report.txt"), "w") as f:
        f.write(f"generated {pd.Timestamp.now()}  model=Kronos-{args.model} "
                f"paths={args.paths} T={args.T} top_p={args.top_p}\n")
        f.write("\n".join(summaries) + "\n")
