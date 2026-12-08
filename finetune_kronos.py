"""
Fine-tune the Kronos predictor on cached hourly bars.

Follows the repo's recipe (per-window normalization, frozen tokenizer ->
two token streams via encode(half=True), next-token cross-entropy through
head.compute_loss) but with a dataset that respects TICKER BOUNDARIES: the
repo slides its window over one concatenated CSV, which would manufacture
training samples that straddle two different instruments.

The tokenizer stays frozen. Adapting a 1024x1024 discrete codebook on a few
thousand windows would do more damage than good, and the repo's own predictor
LR (1e-6) implies gentle adaptation of the transformer only.

Strict time discipline: --cutoff is exclusive, so no bar at or after the first
test target ever enters training or validation.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "Kronos"))
from model import Kronos, KronosTokenizer  # noqa: E402
from model.kronos import calc_time_stamps  # noqa: E402

CACHE = os.path.join(HERE, "data", "hourly")
FEATS = ["open", "high", "low", "close", "volume", "amount"]
TIME_FEATS = ["minute", "hour", "weekday", "day", "month"]


class BasketWindows(Dataset):
    """All length-`window` slices that lie wholly inside a single ticker."""

    def __init__(self, tickers, cutoff, window, start=None, clip=5.0,
                 val_frac=0.1, split="train"):
        self.window, self.clip = window, clip
        self.series, self.index = [], []
        kept = 0
        for t in tickers:
            df = pd.read_csv(os.path.join(CACHE, f"{t}.csv"),
                             parse_dates=["timestamps"])
            df = df[df["timestamps"] < cutoff]
            if start is not None:
                df = df[df["timestamps"] >= start]
            if len(df) < window + 5:
                continue
            x = df[FEATS].values.astype(np.float32)
            stamp = calc_time_stamps(df["timestamps"]).values.astype(np.float32)
            n_win = len(df) - window + 1
            cut = int(n_win * (1 - val_frac))          # split by TIME, not shuffled
            rng = range(0, cut) if split == "train" else range(cut, n_win)
            si = len(self.series)
            self.series.append((x, stamp))
            self.index += [(si, s) for s in rng]
            kept += 1
        self.n_tickers = kept

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, s = self.index[i]
        x, stamp = self.series[si]
        w = x[s:s + self.window]
        m, sd = w.mean(axis=0), w.std(axis=0)
        w = np.clip((w - m) / (sd + 1e-5), -self.clip, self.clip)
        return torch.from_numpy(w.copy()), torch.from_numpy(stamp[s:s + self.window].copy())


def evaluate(model, tokenizer, loader, device, max_batches=60):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i, (x, st) in enumerate(loader):
            if i >= max_batches:
                break
            x, st = x.to(device), st.to(device)
            t0, t1 = tokenizer.encode(x, half=True)
            logits = model(t0[:, :-1], t1[:, :-1], st[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1],
                                                 t0[:, 1:], t1[:, 1:])
            tot += loss.item()
            n += 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cutoff", required=True, help="exclusive; no training bar at/after this")
    ap.add_argument("--start", default=None, help="optional training-window start")
    ap.add_argument("--lookback", type=int, default=128)
    ap.add_argument("--pred_len", type=int, default=7)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps_per_epoch", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    window = a.lookback + a.pred_len
    cutoff = pd.Timestamp(a.cutoff)
    start = pd.Timestamp(a.start) if a.start else None
    tickers = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, "*.csv")))

    tr = BasketWindows(tickers, cutoff, window, start, split="train")
    va = BasketWindows(tickers, cutoff, window, start, split="val")
    print(f"[{a.name}] {tr.n_tickers} tickers | train {len(tr):,} windows | "
          f"val {len(va):,} | window {window} | data < {cutoff}"
          + (f" and >= {start}" if start else ""), flush=True)
    if len(tr) < a.batch:
        sys.exit("not enough training windows")

    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=4, drop_last=True)
    dl_va = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=2)

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(dev).eval()
    for p in tokenizer.parameters():
        p.requires_grad = False
    model = Kronos.from_pretrained("NeoQuasar/Kronos-base").to(dev).train()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total,
                                                pct_start=0.1)

    out = os.path.join(HERE, "finetuned", a.name)
    os.makedirs(out, exist_ok=True)
    base_val = evaluate(model, tokenizer, dl_va, dev)
    print(f"[{a.name}] val loss BEFORE finetuning: {base_val:.4f}", flush=True)

    best, hist, step, t0 = base_val, [], 0, time.time()
    it = iter(dl_tr)
    for ep in range(1, a.epochs + 1):
        run = 0.0
        for k in range(a.steps_per_epoch):
            try:
                x, st = next(it)
            except StopIteration:
                it = iter(dl_tr)
                x, st = next(it)
            x, st = x.to(dev), st.to(dev)
            with torch.no_grad():
                t_0, t_1 = tokenizer.encode(x, half=True)
            logits = model(t_0[:, :-1], t_1[:, :-1], st[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1],
                                                 t_0[:, 1:], t_1[:, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            step += 1
        vl = evaluate(model, tokenizer, dl_va, dev)
        tl = run / a.steps_per_epoch
        hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl))
        flag = ""
        if vl < best:
            best = vl
            model.save_pretrained(out)
            flag = "  <- saved"
        print(f"[{a.name}] epoch {ep}/{a.epochs}  train {tl:.4f}  val {vl:.4f}"
              f"  ({time.time()-t0:.0f}s){flag}", flush=True)

    if best >= base_val:
        # Never saved: fine-tuning only made held-out loss worse. Persist the
        # pretrained weights so the eval still has something to load, and say so.
        print(f"[{a.name}] WARNING: no epoch beat the pre-finetune val loss "
              f"({base_val:.4f}); saving pretrained weights unchanged.", flush=True)
        Kronos.from_pretrained("NeoQuasar/Kronos-base").save_pretrained(out)

    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    with open(os.path.join(out, "meta.txt"), "w") as f:
        f.write(f"name={a.name}\ncutoff={cutoff}\nstart={start}\n"
                f"tickers={tr.n_tickers}\ntrain_windows={len(tr)}\nval_windows={len(va)}\n"
                f"lookback={a.lookback}\npred_len={a.pred_len}\nlr={a.lr}\n"
                f"epochs={a.epochs}\nsteps_per_epoch={a.steps_per_epoch}\n"
                f"val_before={base_val:.4f}\nval_best={best:.4f}\n")
    print(f"[{a.name}] done. best val {best:.4f} (was {base_val:.4f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
