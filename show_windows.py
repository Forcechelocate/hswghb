"""
Show Kronos forecasts next to what actually happened.

Picks the N most recent COMPLETED windows (so the truth exists), forecasts each
from context that ends strictly before the window, and renders a grid of
prediction-vs-actual panels plus a per-window table and a tidy CSV.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "Kronos"))

from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402
import predict_today as P  # noqa: E402
from backtest import session_origins, build_origins  # noqa: E402

OUT = os.path.join(HERE, "output")
COLS = ["open", "high", "low", "close", "volume", "amount"]


def forecast_windows(predictor, df, origins, lookback, pred_len, n_paths, T, top_p, chunk=192):
    jobs = []
    for s in origins:
        jobs += [(df.iloc[s - lookback:s][COLS].reset_index(drop=True),
                  df["timestamps"].iloc[s - lookback:s].reset_index(drop=True),
                  df["timestamps"].iloc[s:s + pred_len].reset_index(drop=True))] * n_paths
    out = []
    for i in range(0, len(jobs), chunk):
        p = jobs[i:i + chunk]
        dfs = predictor.predict_batch([j[0] for j in p], [j[1] for j in p], [j[2] for j in p],
                                      pred_len=pred_len, T=T, top_p=top_p,
                                      sample_count=1, verbose=False)
        out += [d["close"].values for d in dfs]
        print(f"  {min(i+chunk, len(jobs))}/{len(jobs)}", flush=True)
    return np.array(out).reshape(len(origins), n_paths, pred_len)


def table(name, df, origins, preds, pred_len):
    anchor = df["close"].values[np.array(origins) - 1]
    actual = np.stack([df["close"].values[s:s + pred_len] for s in origins])
    med = np.median(preds, axis=1)
    lo, hi = np.percentile(preds, 10, axis=1), np.percentile(preds, 90, axis=1)
    rows = []
    print(f"\n{'='*104}\n{name} -- terminal bar of each window\n{'='*104}")
    print(f"{'window start':<21}{'last seen':>11}{'predicted':>11}{'ACTUAL':>11}"
          f"{'pred %':>9}{'act %':>9}{'err %':>9}{'dir':>5}{'in band':>9}")
    for i, s in enumerate(origins):
        pr, ar = med[i, -1] / anchor[i] - 1, actual[i, -1] / anchor[i] - 1
        ok = "hit" if np.sign(pr) == np.sign(ar) else "MISS"
        band = "yes" if lo[i, -1] <= actual[i, -1] <= hi[i, -1] else "no"
        print(f"{str(df['timestamps'].iloc[s]):<21}{anchor[i]:>11,.2f}{med[i,-1]:>11,.2f}"
              f"{actual[i,-1]:>11,.2f}{pr*100:>8.2f}%{ar*100:>8.2f}%"
              f"{(med[i,-1]/actual[i,-1]-1)*100:>8.2f}%{ok:>5}{band:>9}")
        for h in range(pred_len):
            rows.append(dict(window=i, bar_time=df["timestamps"].iloc[s + h],
                             last_seen_close=anchor[i], pred_p10=lo[i, h],
                             pred_median=med[i, h], pred_p90=hi[i, h],
                             actual_close=actual[i, h],
                             err=med[i, h] - actual[i, h]))
    hits = (np.sign(med[:, -1] - anchor) == np.sign(actual[:, -1] - anchor)).mean()
    cov = ((actual >= lo) & (actual <= hi)).mean()
    print("-" * 104)
    print(f"direction hit {hits:.0%} of {len(origins)} windows | "
          f"truth inside p10-p90 on {cov:.0%} of all bars (ideal 80%) | "
          f"median |err| at terminal bar {np.median(np.abs(med[:,-1]/actual[:,-1]-1))*100:.2f}%")
    return pd.DataFrame(rows), anchor, actual, med, lo, hi


def grid(name, df, origins, actual, med, lo, hi, preds, path, unit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(origins)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
    for i, s in enumerate(origins):
        ax = axes[i // ncol][i % ncol]
        x = np.arange(1, actual.shape[1] + 1)
        for p in preds[i]:
            ax.plot(x, p, color="red", alpha=.10, lw=.7)
        ax.fill_between(x, lo[i], hi[i], color="red", alpha=.15)
        ax.plot(x, med[i], color="red", lw=1.8, label="Kronos median")
        ax.plot(x, actual[i], color="black", lw=1.8, label="actual")
        ax.axhline(df["close"].values[s - 1], color="gray", ls=":", lw=1, label="last seen")
        ax.set_title(str(df["timestamps"].iloc[s]), fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.25)
        if i == 0:
            ax.legend(fontsize=6.5, loc="best")
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(f"{name}: Kronos-base forecast vs actual ({unit})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=120)
    print(f"chart -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="btc", choices=["btc", "spy"])
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--paths", type=int, default=24)
    ap.add_argument("--lookback", type=int, default=400)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    a = ap.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    mdl = Kronos.from_pretrained("NeoQuasar/Kronos-base")
    predictor = KronosPredictor(mdl, tok, device=dev, max_context=512)
    torch.manual_seed(11)
    os.makedirs(OUT, exist_ok=True)

    if a.target == "btc":
        pred_len, unit = 24, "24 hourly bars ahead"
        df = P.load_btc(a.lookback + a.windows * pred_len + pred_len)
        origins = build_origins(df, a.lookback, pred_len, a.windows, pred_len)
        name = "BTC/USDT"
    else:
        pred_len, unit = 7, "one full session ahead"
        df = P.load_spy(a.lookback + a.windows * 7 + 30)
        origins = session_origins(df, a.lookback, a.windows, 7)
        name = "SPY"

    print(f"{name}: {len(df)} bars, {len(origins)} completed windows, "
          f"{a.paths} paths each, on {dev}")
    preds = forecast_windows(predictor, df, origins, a.lookback, pred_len,
                             a.paths, a.T, a.top_p)
    tidy, anchor, actual, med, lo, hi = table(name, df, origins, preds, pred_len)
    csv = os.path.join(OUT, f"{a.target}_pred_vs_actual.csv")
    tidy.to_csv(csv, index=False)
    print(f"csv   -> {csv}")
    grid(name, df, origins, actual, med, lo, hi, preds,
         os.path.join(OUT, f"{a.target}_pred_vs_actual.png"), unit)
