# RateWalk

![tests](https://github.com/tanishhky/RateWalk/actions/workflows/tests.yml/badge.svg)

**Paper, figures and summary:** [tanishkyadav.me/research/ratewalk](https://www.tanishkyadav.me/research/ratewalk)

**A Markov-driven Monte Carlo engine for fixed-income path simulation, risk, and hedging.**

RateWalk learns how the monetary regime moves (policy rate and CPI) as a Markov
process estimated from history, maps each rate state onto a full yield curve,
then runs large Monte Carlo ensembles of a bond-investment strategy (coupons
reinvested across a configurable tenor ladder) with programmable,
regime-realistic jumps (GFC, Covid, SVB). From the simulated distribution it
computes VaR/CVaR, distributional moments and a Gaussian-mixture fit, the best
investment duration by grid search, and the sensitivity of everything to shifts
in the transition probabilities and to coupon delays/defaults. Optional modules
add multi-agent put hedging and a volatility-allocation decision.

It is **multi-sovereign** (US, GB, DE, ... via config), the held instrument
scales from a **single bond to a ladder or portfolio**, and the investment
**horizon is selected dynamically**.

## Quick start

```bash
python3 -m venv .venv && ./.venv/bin/pip install -e ".[api,dev]"
./.venv/bin/python -m ratewalk.cli run            # full pipeline -> runs/report-<hash>.json
./.venv/bin/python -m ratewalk.cli walkforward    # out-of-sample forecast + backtest
./.venv/bin/python -m ratewalk.api.server         # web UI at http://127.0.0.1:8780
./.venv/bin/python -m pytest -q                   # tests (incl. no-lookahead)
```

## Walk-forward validation (the honest part)

`ratewalk walkforward` forecasts next month's change in the policy rate out of
sample (every forecast for month t uses only data public before t), scores it
by log-loss against base rates and a plain chain, runs the shuffle test below,
and gives a live nowcast with a Dirichlet confidence band.

The state is the rate the central bank **sets**: the fed funds target (upper
bound from December 2008), Bank Rate, and the ECB deposit rate. Overnight market
rates (effective fed funds, SONIA) move without any decision: 23 of 84 US
"move" months 2000-2026 on the effective rate had no target change.

### The headline finding (December 2026)

A first-order Markov chain remembers one month. On a monthly grid a hold month
inside a hiking cycle and a hold month in a long pause look the same to it.
Giving it the direction of the **last three months** (fixed in advance: the
shortest window that always contains a scheduled meeting), shrunk toward the
plain chain by empirical Bayes, is the biggest single improvement:

| out-of-sample log-loss | US | UK | Euro area |
|---|---|---|---|
| base rates | 0.848 | 0.728 | 0.617 |
| first-order chain | 0.793 | 0.686 | 0.601 |
| CPI chain, raw | 0.867 | 0.773 | 0.641 |
| CPI chain, shrunk (EB) | 0.788 | 0.679 | 0.581 |
| **memory chain, shrunk (EB)** | **0.704** | **0.634** | **0.509** |
| memory vs chain, Diebold-Mariano p | < 0.001 | < 0.001 | < 0.001 |

US and UK: 323 months, January 2000 to November 2026. Euro area: 215 months
from January 2009. The memory gain holds in both halves of each sample, with a
six-month window, and on a symmetric move grid.

- **The chain reads history.** Shuffle the months 200 times and rerun every
  walk-forward forecast: the chain's edge over base rates turns negative in
  every shuffle, in every economy (permutation p = 0.005, the floor for 200
  shuffles). Its information is the sequence. `order_null()` in
  `walkforward/forecast.py`.
- **Why memory helps.** After a US hold month that follows net tightening over
  the last three months, the Fed hiked the next month 49% of the time; after a
  hold with no net change, 4%.
- **Inflation regimes add little.** Raw CPI conditioning overfits and is worse
  than the plain chain everywhere (significantly in the US and UK). Shrinkage
  repairs it, but the repaired model beats the plain chain only in the euro
  area (p = 0.003; US p = 0.15, UK p = 0.35).
- **Against the curve (US).** A walk-forward-calibrated proxy of market pricing
  (3-month bill minus the target) scores 0.762, the memory chain 0.704. The proxy
  wins 73% of move months, the chain 82% of holds; a no-lookahead blend scores
  0.668 against 0.848 for base rates. The claim is "complements a free proxy of
  market pricing", never "beats the market".
- **Not a trade.** A duration-timing rule on the forecast (10-year bond when a
  cut is expected, else 2-year) earns an excess-return Sharpe of 0.28 against
  0.27 for a constant 2-year bond and 0.28 for a 10-year bond. The edge is in
  calibration.

Never quote top-choice accuracy: always-hold is right 78% of US months.

**What changed from the July 2026 version** (the paper's last section lists it):
the state was the effective rate and SONIA, so "319 decisions" were 319 months;
UK and German CPI came from OECD series with vintages only from 2011 and a 2014
re-basing that produced readings near -10% (now ONS CPI and euro-area HICP);
the claim that shrunk CPI conditioning beats the chain in all three economies is
not supported by Diebold-Mariano tests in the US or UK; the duration backtest
chose each month's bond from the forecast of the month just ended. All fixed.

Every number above and in the paper comes from `scripts/make_paper.py`
(sample end pinned at November 2026), which writes `paper/generated/numbers.tex`
and `paper/generated/results.json`; the paper reads the macros, so no number in
it is typed by hand.

### Real data (FRED / ALFRED)

Put a free [FRED API key](https://fredaccount.stlouisfed.org/apikeys) in `.env`:

```bash
cp .env.example .env        # then edit: FRED_API_KEY=your_key
```

With a key, `source: auto` pulls **real data**: the policy rate (UK Bank Rate
comes from the Bank of England's public database, no key needed), the Treasury
curve, and **point-in-time inflation**: US CPI as first released (ALFRED, dated
by its real publication date), UK CPI from the ONS (never revised), and HICP
from its current vintage on one index base, dated after its release. It is
**multi-sovereign**: `country: US | GB | EA | DE | JP | CA` (US has a full daily
curve; others use the policy rate plus the 10Y yield as curve anchors, which is
all FRED carries for them). With no key, it falls back to a deterministic
**synthetic** generator so the pipeline and tests still run offline.

## What one run produces

```
horizon=5.0y  mean ann return=2.62%  VaR95=-0.0063  best duration=7.0y
```

plus a JSON report with: the estimated transition matrix and its stationary
distribution (and whether it beats a persistence baseline), the dynamic horizon
selection surface, the headline return distribution (mean/median/p5/p95),
VaR/CVaR, distributional moments, a Gaussian-mixture fit when non-Gaussian, the
duration grid surface, transition-probability sensitivity bands (via Dirichlet
resampling), the credit overlay (defaults + single-coupon-miss impact), and
optionally the hedging agents' picks and the vol-policy comparison.

## Configuration

Everything in the model path is in `config/default.yaml` (schema and per-field
docs in `src/ratewalk/config.py`). Pass your own with `--config`. Highlights:

- `state.rate_mode`: `increments` (recommended, stationary) or `levels`
- `data.policy_rate`: `policy` (the rate the central bank sets, default) or `market` (overnight market rate)
- `markov.model`: `rate` | `cpi` | `conditional` (CPI regime modulates the rate chain)
- `instrument.kind`: `single_bond` | `ladder` | `portfolio`
- `sim.jumps`: a stackable list of `scenario_replay` and `jump_diffusion` models
- `sim.mean_reversion`: OU anchor that keeps long-horizon rates realistic
- `credit.enabled`: turn on for corporates / munis / EM sovereigns / debt-ceiling stress
- `hedge.enabled`, `vol.enabled`, `horizon.mode`: optional / dynamic modules

## Layout

```
src/ratewalk/
  config.py  obs.py            config + observability spine
  data/      states/  markov/  point-in-time data, discretization, chain estimation
  curve/                       state -> yield-curve mapping
  instruments/                 generic bond / ladder / portfolio
  sim/                         Monte Carlo engine + pluggable jump models
  credit/                      multi-sovereign default / delay / coupon-miss overlay
  analytics/                   VaR/CVaR, moments, GMM, duration grid, sensitivity
  hedge/  vol/  horizon/       optional: hedge agents, vol policy, dynamic horizon
  api/                         FastAPI + minimal web UI
```

## Writeups

- [`paper/ratewalk.pdf`](./paper/ratewalk.pdf) - the working paper (December
  2026 version; not peer reviewed). Rebuild with `python scripts/make_paper.py`
  then `pdflatex ratewalk.tex` in `paper/`.
- [`notebooks/RateWalk-research.ipynb`](./notebooks/RateWalk-research.ipynb) - the
  July 2026 notebook, kept as a record of the first version. Its numbers use the
  effective rate and are superseded by the paper.

See [DESIGN.md](./DESIGN.md) for the methodology, the modeling decisions, and
the planned extensions. This is research software, not investment advice.
