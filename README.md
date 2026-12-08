> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# kronos-market-eval

A straightforward evaluation harness for [Kronos](https://github.com/shiyu-coder/Kronos), a decoder-only foundation model for candlestick (K-line) data. It runs the pretrained model on live BTC/USDT and SPY bars, walk-forward backtests it against a random-walk baseline, fine-tunes it on a 45-ticker basket of hourly US equity bars, and scores every variant on the same held-out windows.

**Headline result: on this data, Kronos does not beat "the price stays where it is."**
Full numbers are in [Results](#results). The point of this repo is the measurement, not a trading edge — everything is arranged so you can rerun it and verify.

---

## What's here

| File | What it does |
|---|---|
| `fetch_data.py` | Downloads and caches 2 years of hourly bars for 45 liquid US tickers → `data/hourly/<TICKER>.csv` |
| `predict_today.py` | Forecasts the next day: BTC/USDT next 24h (Binance) and SPY's next cash session (Yahoo) |
| `backtest.py` | Runs a walk-forward backtest with accuracy / direction / calibration / naive-P&L scoring against a random walk |
| `show_windows.py` | Shows a grid of prediction-vs-actual panels for the most recent completed windows |
| `finetune_kronos.py` | Fine-tunes Kronos-base on the cached basket, with strict time-cutoff discipline |
| `compare_models.py` | Compares pretrained and fine-tuned variants head-to-head on identical held-out SPY sessions |

Every script writes to `output/`. Reference outputs from a run on 2026-08-04 are committed.

## Install

```bash
git clone https://github.com/sumit-ai-ml/kronos-market-eval
cd kronos-market-eval
./setup.sh
source .venv/bin/activate
```

`setup.sh` clones the upstream Kronos repository into `Kronos/` (the scripts add that path to `sys.path`; it is not vendored here), creates a venv, and installs `requirements.txt`.

PyTorch is the only dependency that has to match your machine. Install it yourself first, or point `setup.sh` at the correct wheel index:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu130 ./setup.sh   # CUDA 13
```

A GPU is strongly recommended. The backtest samples thousands of sequences; on CPU this takes hours, and on a modern GPU it takes minutes. Model weights (`NeoQuasar/Kronos
N paths, and is scored on what actually happened:

- **accuracy** — MAE of the median path vs a random walk (repeat the last close). Reported as *skill* = `1 − MAE/MAE_randomwalk`; positive beats the baseline.
- **direction** — terminal-return sign hit rate, with an exact binomial p-value vs 50%.
- **calibration** — how often the truth lands inside p10–p90 (should be ~80%).
- **economics** — full long/short on the ensemble's directional vote, after costs, vs buy & hold.

Windows are non-overlapping by construction (BTC step = 24h horizon; SPY origins are the
first bar of each full trading day), so the P&L numbers aren't inflated by reusing the
same move. Writes `output/backtest_report.txt`, `output/{btc,spy}_backtest.png`, and the
raw path array as `.npy`.

### 3. Look at individual windows

```bash
python show_windows.py --target spy --windows 12
python show_windows.py --target btc --windows 12 --paths 24
```

A per-window table (last seen / predicted / actual / hit-or-miss / in-band) plus a grid
of panels showing every sampled path against the truth. Useful for seeing *how* the model
is wrong, not just how much.

### 4. Fine-tune

```bash
python fetch_data.py                                     # 45 tickers, ~26 MB, do this first
python fetch_data.py SPY,QQQ,NVDA                        # or just a few

python finetune_kronos.py --name ft_3yr --cutoff 2026-07-06T09:30:00
python finetune_kronos.py --name ft_2mo --cutoff 2026-07-06T09:30:00 \
                         --start 2026-05-06T09:30:00
```

Follows the upstream recipe — per-window normalization, frozen tokenizer, two token
streams via `encode(half=True)`, next-token cross-entropy through `head.compute_loss` —
with two deliberate deviations:

- **Ticker boundaries are respected.** The upstream loader slides its window over one concatenated CSV, which manufactures training samples that straddle two different instruments. Here every window lies wholly inside one ticker.
- **The tokenizer stays frozen.** Adapting a 1024×1024 discrete codebook on a few thousand windows does more harm than good.

`--cutoff` is exclusive: no bar at or after it enters training or validation, so there is
no leakage into the test sessions. The validation split is by time, not shuffled. Only
epochs that improve held-out loss are saved; if none does, the script says so loudly and
persists the pretrained weights unchanged rather than silently shipping a worse model.

Output goes to `finetuned/<name>/` (weights, `history.csv`, `meta.txt`). These are
gitignored — 400 MB per checkpoint, over GitHub's file limit.

| flag | default | |
|---|---|---|
| `--name` | required | output dir under `finetuned/` |
| `--cutoff` | required | exclusive time cutoff |
| `--start` | none | optional training-window start, to train on recent data only |
| `--lookback` / `--pred_len` | `128` / `7` | context and horizon in bars |
| `--lr` | `1e-5` | AdamW + OneCycle |
| `--epochs` / `--steps_per_epoch` | `6` / `400` | |

### 5. Compare the variants

```bash
python compare_models.py --ticker SPY --sessions 21 --paths 32
```

Loads pretrained Kronos-base plus every directory found under `finetuned/`, and forecasts
the same held-out sessions from the same contexts with the same seed, so differences come
from the weights and nothing else. Writes `output/model_comparison.{txt,csv}` and the raw
paths as `.npz`.

## Results

Run on 2026-08-04, Kronos-base, 400-bar context.

**Walk-forward backtest** (`output/backtest_report.txt`) — skill is vs. random walk,
negative means worse than repeating the last price:

| | horizon | terminal skill | direction | p10–p90 coverage | strategy vs buy & hold |
|---|---|---|---|---|---|
| BTC/USDT, 100 origins | 24h | **−118%** | 50/100 (p = 1.00) | 21% (ideal 80%) | −26.3% vs −19.0% |
| SPY, 60 sessions | 1 session | **−42.5%** | 28/60 (p = 0.70) | 43% (ideal 80%) | −2.4% vs +3.4% |

Three separate failures, and they compound:

1. **Point accuracy is worse than a random walk**, and gets worse with horizon — the median path drifts away from the anchor while the truth mostly doesn't.
2. **Direction is a coin flip.** BTC 50.0%, SPY 46.7%; neither is distinguishable from chance, and the SPY ensemble was net-long only 13% of the time over a period that rose.
3. **The uncertainty band is far too narrow.** 21–43% coverage where 80% is correct. Multiplying the band by ~2–3× would be closer to honest, which also means the p10/p90 in `predict_today.py` should be read as "spread of samples," not "80% interval."

**Fine-tuned vs pretrained** on 21 held-out SPY sessions (`output/model_comparison.txt`),
2026-07-06 → 2026-08-03:

| model | MAE | skill | session-close MAE | skill | direction | coverage | corr |
|---|---|---|---|---|---|---|---|
| Kronos-base (pretrained) | 4.120 | +5.6% | 4.741 | +4.6% | 12/21 | 50% | +0.330 |
| fine-tuned `ft_2mo` | 4.487 | −2.8% | 4.968 | +0.1% | 14/21 (p = 0.19) | 52% | +0.144 |
| fine-tuned `ft_3yr` | 5.177 | −18.6% | 6.205 | −24.8% | 12/21 | 33% | +0.206 |

Fine-tuning improved held-out *token* loss substantially (`ft_2mo`: 2.82 → 1.97) and made
forecast accuracy **worse**. The models learned to predict bigger moves — predicted return
sd rose from 0.265% (pretrained) to 0.762% (`ft_3yr`) against an actual 0.816% — which
looks like better calibration of magnitude while costing real accuracy. Lower
cross-entropy on discrete price tokens is not the same objective as forecasting the next
session, and here the two point in opposite directions.

The one positive number: pretrained Kronos-base beats the random walk on this 21-session
slice (+5.6% skill, corr +0.33). Don't lean on it. n = 21, direction is 12/21 (p = 0.66),
and the same weights score −42.5% skill over the fuller 60-session backtest above.

### Read this before drawing conclusions

- Single vendor, hourly bars, one recent 2-year window, two instruments. This is not a verdict on Kronos in general — the upstream repo reports results on other data and horizons.
- The strategy sim is deliberately naive: full long/short on a majority vote, fixed cost assumption, no sizing, no risk management. It exists to sanity-check the direction signal, not to be a strategy.
- Yahoo's free hourly history is roughly 730 days, so `data/` cannot go back further without another source.
- Sampling is stochastic. Seeds are fixed per script, but changing `--paths`, `--T`, or `--top_p` moves the numbers.

## Repo layout

```
fetch_data.py  predict_today.py  backtest.py
show_windows.py  finetune_kronos.py  compare_models.py
output/          committed results from the 2026-08-04 run
Kronos/          upstream model code (cloned by setup.sh, gitignored)
data/hourly/     cached CSVs (gitignored, regenerate with fetch_data.py)
finetuned/       checkpoints (gitignored, ~400 MB each)
```

## Credits

Model and model code: [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)
([paper](https://arxiv.org/abs/2508.02739)), weights on Hugging Face under `NeoQuasar/`.
This repo only contains the evaluation and fine-tuning harness around it.

## License

MIT — see [LICENSE](LICENSE). Upstream Kronos is MIT-licensed by its own authors and is
not vendored here; `setup.sh` clones it.

**Not financial advice.** Nothing here is a trading system, and the measured results are
an argument against using it as one.


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
