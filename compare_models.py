# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Head-to-head: pretrained Kronos vs fine-tuned variants, on identical SPY windows.

Every model forecasts the same 21 held-out sessions from the same contexts, so
differences are attributable to the weights and nothing else. The random-walk
baseline (repeat the last close) is the bar that matters.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "Kronos"))
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402
from backtest import binom_p  # noqa: E402

CACHE = os.path.join(HERE, "data", "hourly")
OUT = os.path.join(HERE, "output")
COLS = ["open", "high", "low", "close", "volume", "amount"]


def test_windows(ticker, n_sessions, bars=7):
    df = pd.read_csv(os.path.join(CACHE, f"{ticker}.csv"), parse_dates=["timestamps"])
    d = df["timestamps"].dt.date
    firsts = df.index[d != d.shift(1)].tolist()
    full = [i for i in firsts if i + bars <= len(df) and (d.iloc[i:i + bars] == d.iloc[i]).all()]
    return df, full[-n_sessions:]


def forecast(predictor, df, origins, lookback, pred_len, n_paths, T, top_p, chunk=168):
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
    return np.array(out).reshape(len(origins), n_paths, pred_len)


def metrics(label, df, origins, preds, pred_len):
    anchor = df["close"].values[np.array(origins) - 1]
    actual = np.stack([df["close"].values[s:s + pred_len] for s in origins])
    med = np.median(preds, axis=1)
    lo, hi = np.percentile(preds, 10, axis=1), np.percentile(preds, 90, axis=1)
    rw = np.repeat(anchor[:, None], pred_len, axis=1)

    mk = np.abs(med - actual).mean()
    mr = np.abs(rw - actual).mean()
    mk_t = np.abs(med[:, -1] - actual[:, -1]).mean()
    mr_t = np.abs(rw[:, -1] - actual[:, -1]).mean()
    pr, ar = med[:, -1] / anchor - 1, actual[:, -1] / anchor - 1
    hits = int((np.sign(pr) == np.sign(ar)).sum())
    n = len(origins)
    cov = ((actual >= lo) & (actual <= hi)).mean()
    corr = np.corrcoef(pr, ar)[0, 1] if np.std(pr) > 0 else np.nan
    sig = np.where((preds[:, :, -1] > anchor[:, None]).mean(axis=1) > .5, 1.0, -1.0)
    return dict(model=label, mae_all=mk, mae_all_rw=mr, skill_all=1 - mk / mr,
                mae_term=mk_t, mae_term_rw=mr_t, skill_term=1 - mk_t / mr_t,
                dir_hits=hits, n=n, dir_acc=hits / n, dir_p=binom_p(hits, n),
                coverage=cov, corr=corr, pnl=float((sig * ar).sum()),
                bh=float(ar.sum()), pred_sd=float(np.std(pr)), act_sd=float(np.std(ar)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="SPY")
    ap.add_argument("--sessions", type=int, default=21)
    ap.add_argument("--lookback", type=int, default=128)
    ap.add_argument("--pred_len", type=int, default=7)
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    a = ap.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    df, origins = test_windows(a.ticker, a.sessions, a.pred_len)
    print(f"{a.ticker}: {len(origins)} test sessions, "
          f"{df['timestamps'].iloc[origins[0]]} -> {df['timestamps'].iloc[origins[-1]]}, "
          f"lookback {a.lookback}, {a.paths} paths\n")

    variants = [("Kronos-base (pretrained)", "NeoQuasar/Kronos-base")]
    for nm in ["ft_2mo", "ft_3yr"]:
        p = os.path.join(HERE, "finetuned", nm)
        if os.path.isdir(p):
            variants.append((f"fine-tuned {nm}", p))

    rows, store = [], {}
    for label, path in variants:
        torch.manual_seed(23)                       # same sampling noise for every model
        mdl = Kronos.from_pretrained(path)
        pr = KronosPredictor(mdl, tokenizer, device=dev, max_context=512)
        preds = forecast(pr, df, origins, a.lookback, a.pred_len, a.paths, a.T, a.top_p)
        m = metrics(label, df, origins, preds, a.pred_len)
        rows.append(m)
        store[label] = preds
        print(f"  done: {label}", flush=True)
        del mdl, pr
        torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    hdr = (f"\n{'='*100}\n{a.ticker}: {len(origins)} held-out sessions "
           f"({df['timestamps'].iloc[origins[0]].date()} -> "
           f"{df['timestamps'].iloc[origins[-1]].date()}), 1 session ahead\n"
           f"random-walk MAE = {rows[0]['mae_all_rw']:.3f} (all bars), "
           f"{rows[0]['mae_term_rw']:.3f} (session close)\n{'='*100}")
    lines = [hdr, f"{'model':<28}{'MAE':>9}{'skill':>9}{'MAE close':>11}{'skill':>9}"
                  f"{'dir':>10}{'p':>7}{'cov':>7}{'corr':>8}"]
    for r in rows:
        lines.append(f"{r['model']:<28}{r['mae_all']:>9.3f}{r['skill_all']:>8.1%}"
                     f"{r['mae_term']:>11.3f}{r['skill_term']:>8.1%}"
                     f"{r['dir_hits']:>7}/{r['n']:<2}{r['dir_p']:>7.2f}"
                     f"{r['coverage']:>7.0%}{r['corr']:>+8.3f}")
    lines.append("-" * 100)
    lines.append("skill = 1 - MAE/MAE_randomwalk. Positive beats the baseline; "
                 "negative is worse than repeating the last price.")
    lines.append(f"cov = share of bars inside the model's own p10-p90 band (ideal 80%).")
    for r in rows:
        lines.append(f"  {r['model']:<28} long/short {r['pnl']:+.2%}  "
                     f"(buy&hold {r['bh']:+.2%})  predicted sd {r['pred_sd']:.3%} "
                     f"vs actual sd {r['act_sd']:.3%}")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(OUT, exist_ok=True)
    res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    with open(os.path.join(OUT, "model_comparison.txt"), "w") as f:
        f.write(txt + "\n")
    np.savez(os.path.join(OUT, "model_comparison_paths.npz"),
             **{k.replace(" ", "_"): v for k, v in store.items()},
             origins=np.array(origins))
    print(f"\n-> {os.path.join(OUT, 'model_comparison.txt')}")
