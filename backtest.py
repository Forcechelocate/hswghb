# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Walk-forward backtest of Kronos on live-fetched data.

At each origin the model sees only the LOOKBACK bars strictly before the forecast
window, samples N paths, and is scored against what actually happened. Scored on:

  accuracy   -- MAE/RMSE of the median path vs a random-walk (last close) baseline
  direction  -- terminal-return sign hit rate, with a binomial p-value vs 50%
  calibration-- how often the truth lands inside the p10-p90 band (should be ~80%)
  economics  -- a naive long/short-on-signal sim vs buy & hold, after costs

The random-walk baseline is the one that matters: on financial data, "predicts the
last price back to you" is already very hard to beat.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "Kronos"))

from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402
import predict_today as P  # noqa: E402

OUT_DIR = os.path.join(HERE, "output")


def binom_p(k, n, p=0.5):
    """Two-sided binomial p-value, exact, no scipy."""
    from math import comb
    pmf = [comb(n, i) * p**i * (1 - p)**(n - i) for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(v for v in pmf if v <= obs * (1 + 1e-9)))


def build_origins(df, lookback, pred_len, n_origins, step):
    """Index positions where a forecast window starts. Latest windows first."""
    last = len(df) - pred_len
    starts = list(range(last, lookback - 1, -step))[:n_origins]
    return sorted(starts)


def session_origins(df, lookback, n_origins, bars=7):
    """SPY: first bar of each full trading day, so a window == exactly one session.

    Derived from the dates themselves rather than a fixed stride, so half-days
    (fewer than `bars` bars) are skipped instead of silently shifting every
    later window off the open.
    """
    day = df["timestamps"].dt.date
    firsts = df.index[day != day.shift(1)].tolist()
    ok = [i for i in firsts
          if i >= lookback and i + bars <= len(df) and (day.iloc[i:i + bars] == day.iloc[i]).all()]
    return ok[-n_origins:]


def run(predictor, df, lookback, pred_len, origins, n_paths, T, top_p, chunk=192):
    """Returns (n_origins, n_paths, pred_len) close forecasts, batched across GPU."""
    cols = ["open", "high", "low", "close", "volume", "amount"]
    jobs = []
    for s in origins:
        x = df.iloc[s - lookback:s][cols].reset_index(drop=True)
        xt = df["timestamps"].iloc[s - lookback:s].reset_index(drop=True)
        yt = df["timestamps"].iloc[s:s + pred_len].reset_index(drop=True)
        jobs += [(x, xt, yt)] * n_paths

    out, t0 = [], time.time()
    for i in range(0, len(jobs), chunk):
        part = jobs[i:i + chunk]
        dfs = predictor.predict_batch(
            df_list=[j[0] for j in part], x_timestamp_list=[j[1] for j in part],
            y_timestamp_list=[j[2] for j in part], pred_len=pred_len,
            T=T, top_p=top_p, sample_count=1, verbose=False)
        out += [d["close"].values for d in dfs]
        done = min(i + chunk, len(jobs))
        el = time.time() - t0
        print(f"  {done}/{len(jobs)} seqs  {el:.0f}s elapsed  "
              f"~{el / done * (len(jobs) - done):.0f}s left", flush=True)
    return np.array(out).reshape(len(origins), n_paths, pred_len)


def score(name, df, origins, preds, pred_len, cost_bps=0.0):
    anchor = df["close"].values[np.array(origins) - 1]                 # last seen close
    actual = np.stack([df["close"].values[s:s + pred_len] for s in origins])
    med = np.median(preds, axis=1)                                     # (n_org, pred_len)
    lo, hi = np.percentile(preds, 10, axis=1), np.percentile(preds, 90, axis=1)
    rw = np.repeat(anchor[:, None], pred_len, axis=1)                  # random walk

    L = []
    a = L.append
    a(f"\n{'='*78}\n{name}   {len(origins)} origins x {preds.shape[1]} paths, "
      f"horizon {pred_len} bars\n{'='*78}")

    # ---- point accuracy vs random walk, per horizon step
    a(f"{'step':>5}{'MAE Kronos':>13}{'MAE rand-walk':>15}{'skill':>9}"
      f"{'p10-p90 cov':>13}{'dir acc':>9}")
    for h in [0, pred_len // 4, pred_len // 2, pred_len - 1]:
        mk, mr = np.abs(med[:, h] - actual[:, h]).mean(), np.abs(rw[:, h] - actual[:, h]).mean()
        cov = ((actual[:, h] >= lo[:, h]) & (actual[:, h] <= hi[:, h])).mean()
        d = (np.sign(med[:, h] - anchor) == np.sign(actual[:, h] - anchor)).mean()
        a(f"{h+1:>5}{mk:>13.2f}{mr:>15.2f}{1-mk/mr:>8.1%}{cov:>13.0%}{d:>9.0%}")

    # ---- terminal-horizon direction
    pred_r = med[:, -1] / anchor - 1
    act_r = actual[:, -1] / anchor - 1
    up_frac = (preds[:, :, -1] > anchor[:, None]).mean(axis=1)         # ensemble P(up)
    hit = np.sign(pred_r) == np.sign(act_r)
    n, k = len(hit), int(hit.sum())
    base = max((act_r > 0).mean(), (act_r <= 0).mean())
    a("-" * 78)
    a(f"terminal direction hit rate : {k}/{n} = {k/n:.1%}   "
      f"(binomial p vs 50% = {binom_p(k, n):.3f})")
    a(f"always-guess-majority baseline: {base:.1%}  "
      f"[actual up {(act_r>0).mean():.0%} of windows]")
    corr = np.corrcoef(pred_r, act_r)[0, 1]
    a(f"corr(predicted return, actual return) = {corr:+.3f}")
    a(f"predicted return: mean {pred_r.mean():+.3%} sd {pred_r.std():.3%} | "
      f"actual: mean {act_r.mean():+.3%} sd {act_r.std():.3%}")

    # ---- naive economics: full long/short on the ensemble's directional vote
    sig = np.where(up_frac > 0.5, 1.0, -1.0)
    pnl = sig * act_r - cost_bps / 1e4
    bh = act_r
    a("-" * 78)
    a(f"long/short on P(up)>50%, {cost_bps:.0f}bps cost, non-overlapping windows:")
    a(f"  strategy total {pnl.sum():+.2%}  mean/trade {pnl.mean():+.3%}  "
      f"hit {(pnl>0).mean():.0%}  sharpe-ish {pnl.mean()/(pnl.std()+1e-12):.2f}")
    a(f"  buy & hold     {bh.sum():+.2%}  mean/window {bh.mean():+.3%}")
    a(f"  ensemble was net-long {(sig>0).mean():.0%} of the time")

    out = "\n".join(L)
    print(out)
    return out, dict(anchor=anchor, actual=actual, med=med, lo=lo, hi=hi,
                     pred_r=pred_r, act_r=act_r, up_frac=up_frac)


def plot_scatter(name, d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(d["pred_r"] * 100, d["act_r"] * 100, s=22, alpha=.7, color="#1f77b4")
    lim = max(np.abs(np.r_[d["pred_r"], d["act_r"]]).max() * 100, 1e-9) * 1.1
    ax1.axhline(0, c="k", lw=.6); ax1.axvline(0, c="k", lw=.6)
    ax1.plot([-lim, lim], [-lim, lim], "r--", lw=.8, label="perfect")
    ax1.set_xlabel("predicted terminal return %"); ax1.set_ylabel("actual %")
    ax1.set_title(f"{name}: predicted vs actual"); ax1.grid(alpha=.3); ax1.legend()
    eq = np.cumsum(np.where(d["up_frac"] > .5, 1, -1) * d["act_r"]) * 100
    ax2.plot(eq, label="Kronos long/short", color="red")
    ax2.plot(np.cumsum(d["act_r"]) * 100, label="buy & hold", color="gray")
    ax2.axhline(0, c="k", lw=.6)
    ax2.set_xlabel("window #"); ax2.set_ylabel("cumulative return %")
    ax2.set_title(f"{name}: naive strategy"); ax2.grid(alpha=.3); ax2.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130)
    print(f"chart -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--paths", type=int, default=16)
    ap.add_argument("--lookback", type=int, default=400)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--btc_origins", type=int, default=100)
    ap.add_argument("--btc_step", type=int, default=24)   # = horizon, so windows never overlap
    ap.add_argument("--spy_origins", type=int, default=60)
    ap.add_argument("--targets", default="btc,spy")
    args = ap.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"loading Kronos-{args.model} on {dev}")
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    mdl = Kronos.from_pretrained(f"NeoQuasar/Kronos-{args.model}")
    predictor = KronosPredictor(mdl, tok, device=dev, max_context=512)
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(7)
    reports = []

    if "btc" in args.targets:
        need = args.lookback + args.btc_origins * args.btc_step + 24
        df = P.load_btc(need)
        org = build_origins(df, args.lookback, 24, args.btc_origins, args.btc_step)
        print(f"BTC: {len(df)} bars {df.timestamps.iloc[0]} -> {df.timestamps.iloc[-1]}, "
              f"{len(org)} origins")
        pr = run(predictor, df, args.lookback, 24, org, args.paths, args.T, args.top_p)
        r, d = score(f"BTC/USDT 24h ahead  [{df.timestamps.iloc[org[0]]} .. "
                     f"{df.timestamps.iloc[org[-1]]}]", df, org, pr, 24, cost_bps=10)
        reports.append(r)
        plot_scatter("BTC 24h", d, os.path.join(OUT_DIR, "btc_backtest.png"))
        np.save(os.path.join(OUT_DIR, "btc_backtest_paths.npy"), pr)

    if "spy" in args.targets:
        need = args.lookback + args.spy_origins * 7 + 30
        df = P.load_spy(need)
        org = session_origins(df, args.lookback, args.spy_origins, 7)
        print(f"SPY: {len(df)} bars {df.timestamps.iloc[0]} -> {df.timestamps.iloc[-1]}, "
              f"{len(org)} origins")
        pr = run(predictor, df, args.lookback, 7, org, args.paths, args.T, args.top_p)
        r, d = score(f"SPY 1 session ahead  [{df.timestamps.iloc[org[0]]} .. "
                     f"{df.timestamps.iloc[org[-1]]}]", df, org, pr, 7, cost_bps=2)
        reports.append(r)
        plot_scatter("SPY 1 session", d, os.path.join(OUT_DIR, "spy_backtest.png"))
        np.save(os.path.join(OUT_DIR, "spy_backtest_paths.npy"), pr)

    with open(os.path.join(OUT_DIR, "backtest_report.txt"), "w") as f:
        f.write(f"generated {pd.Timestamp.now()} model=Kronos-{args.model} "
                f"paths={args.paths} lookback={args.lookback} T={args.T} "
                f"top_p={args.top_p}\n" + "\n".join(reports) + "\n")
    print(f"\nreport -> {os.path.join(OUT_DIR, 'backtest_report.txt')}")
