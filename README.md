<p align="center">
  <a href="https://www.tanishkyadav.me/research/ratewalk"><img src=".github/readme/banner.svg" width="100%" alt="RateWalk. What should a policy-rate forecast remember? Three months of the cycle, shrunk by empirical Bayes, beats the standard Markov chain in the US, UK and euro area."></a>
</p>

<p align="center">
  <a href="https://github.com/tanishhky/RateWalk/actions/workflows/tests.yml"><img src="https://github.com/tanishhky/RateWalk/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/static/v1?label=python&message=3.9%2B&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Python 3.9+">
  <img src="https://img.shields.io/static/v1?label=status&message=working%20paper&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Working paper">
  <img src="https://img.shields.io/static/v1?label=data&message=FRED%20%2B%20ALFRED&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Data: FRED and ALFRED">
  <a href="https://www.tanishkyadav.me/research/ratewalk"><img src="https://img.shields.io/static/v1?label=paper%20page&message=tanishkyadav.me&color=BF8A24&labelColor=0B0A11&style=flat-square" alt="Paper page"></a>
</p>

<p align="center">
  <b><a href="https://www.tanishkyadav.me/research/ratewalk">Paper page</a></b> ·
  <a href="./paper/ratewalk.pdf">Working paper (PDF)</a> ·
  <a href="./DESIGN.md">Design notes</a> ·
  <a href="#quick-start">Quick start</a>
</p>

RateWalk forecasts next month's move in a central bank's policy rate with Markov chains, walk-forward, on US, UK and euro-area data. It then turns those rate paths into a fixed-income Monte Carlo: yield curves, bond ladders, regime jumps, VaR, CVaR and the best duration.

## The finding

A first-order Markov chain remembers one month. On a monthly grid, a hold inside a hiking cycle and a hold in a long pause look the same to it. Giving the chain the direction of the **last three months** (fixed in advance: the shortest window that always contains a scheduled meeting), shrunk toward the plain chain by empirical Bayes, is the biggest single improvement, in all three economies.

<p align="center"><img src=".github/readme/stats.svg" width="100%" alt="Key results: US log-loss falls from 0.793 to 0.704; memory beats the chain in 3 of 3 economies at p below 0.001; shuffle test p = 0.005; duration-timing Sharpe 0.28 vs 0.27."></p>

<p align="center"><img src=".github/readme/logloss.svg" width="100%" alt="Out-of-sample log-loss by economy for base rates, the first-order chain and the shrunk memory chain."></p>

<details>
<summary><b>Full log-loss table</b> (every model, Diebold-Mariano test)</summary>

| out-of-sample log-loss | US | UK | Euro area |
|---|---|---|---|
| base rates | 0.848 | 0.728 | 0.617 |
| first-order chain | 0.793 | 0.686 | 0.601 |
| CPI chain, raw | 0.867 | 0.773 | 0.641 |
| CPI chain, shrunk (EB) | 0.788 | 0.679 | 0.581 |
| **memory chain, shrunk (EB)** | **0.704** | **0.634** | **0.509** |
| memory vs chain, Diebold-Mariano p | < 0.001 | < 0.001 | < 0.001 |

US and UK: 323 months, January 2000 to November 2026. Euro area: 215 months from January 2009. The memory gain holds in both halves of each sample, with a six-month window, and on a symmetric move grid.

</details>

- **The chain reads history.** Shuffle the months 200 times and rerun every walk-forward forecast: the chain's edge over base rates turns negative in every shuffle, in every economy (permutation p = 0.005, the floor for 200 shuffles). Its information is the sequence. See `order_null()` in `walkforward/forecast.py`.
- **Why memory helps.** After a US hold month that follows net tightening over the last three months, the Fed hiked the next month 49% of the time; after a hold with no net change, 4%.
- **Inflation regimes add little.** Raw CPI conditioning overfits and is worse than the plain chain everywhere (significantly in the US and UK). Shrinkage repairs it, but the repaired model beats the plain chain only in the euro area (p = 0.003; US p = 0.15, UK p = 0.35).
- **Against the curve (US).** A walk-forward-calibrated proxy of market pricing (3-month bill minus the target) scores 0.762, the memory chain 0.704. The proxy wins 73% of move months, the chain 82% of holds; a no-lookahead blend scores 0.668 against 0.848 for base rates. The claim is "complements a free proxy of market pricing", never "beats the market".
- **Not a trade.** A duration-timing rule on the forecast (10-year bond when a cut is expected, else 2-year) earns an excess-return Sharpe of 0.28 against 0.27 for a constant 2-year bond and 0.28 for a 10-year bond. The edge is in calibration.

Never quote top-choice accuracy: always-hold is right 78% of US months.

<table>
  <tr>
    <td width="50%"><img src="paper/figs/replication.png" alt="Out-of-sample log-loss by economy and model"></td>
    <td width="50%"><img src="paper/figs/shuffle.png" alt="The chain's edge over base rates in order and in 200 shuffled orders"></td>
  </tr>
  <tr>
    <td><sub>Out-of-sample log-loss by economy. Raw inflation regimes raise it; three months of memory lowers it the most, in all three.</sub></td>
    <td><sub>The chain's edge over base rates with the months in order (red) and in 200 random orders (grey). Shuffled, it never beats base rates.</sub></td>
  </tr>
</table>

## How it works

<p align="center"><img src=".github/readme/pipeline.svg" width="100%" alt="Pipeline: point-in-time data, states, empirically shrunk chain, walk-forward scoring, Monte Carlo. No lookahead: the forecast for month t reads only data published before t."></p>

The state is the rate the central bank **sets**: the fed funds target (upper bound from December 2008), Bank Rate, and the ECB deposit rate. Overnight market rates (effective fed funds, SONIA) move without any decision: 23 of 84 US "move" months in 2000-2026 on the effective rate had no target change.

`ratewalk walkforward` forecasts next month's change out of sample, scores it by log-loss against base rates and a plain chain, runs the shuffle test, and gives a live nowcast with a Dirichlet confidence band. Every number above and in the paper comes from `scripts/make_paper.py` (sample end pinned at November 2026), which writes `paper/generated/numbers.tex` and `paper/generated/results.json`; the paper reads the macros, so no number in it is typed by hand.

## Quick start

```bash
python3 -m venv .venv && ./.venv/bin/pip install -e ".[api,dev]"
./.venv/bin/python -m ratewalk.cli run            # full pipeline -> runs/report-<hash>.json
./.venv/bin/python -m ratewalk.cli walkforward    # out-of-sample forecast + backtest
./.venv/bin/python -m ratewalk.api.server         # web UI at http://127.0.0.1:8780
./.venv/bin/python -m pytest -q                   # tests (incl. no-lookahead)
```

### Real data (FRED and ALFRED)

Put a free [FRED API key](https://fredaccount.stlouisfed.org/apikeys) in `.env`:

```bash
cp .env.example .env        # then edit: FRED_API_KEY=your_key
```

With a key, `source: auto` pulls **real data**: the policy rate (UK Bank Rate comes from the Bank of England's public database, no key needed), the Treasury curve, and **point-in-time inflation**: US CPI as first released (ALFRED, dated by its real publication date), UK CPI from the ONS (never revised), and HICP from its current vintage on one index base, dated after its release. It is **multi-sovereign**: `country: US | GB | EA | DE | JP | CA` (US has a full daily curve; others use the policy rate plus the 10Y yield as curve anchors, which is all FRED carries for them). With no key, it falls back to a deterministic **synthetic** generator so the pipeline and tests still run offline.

## What one run produces

```
horizon=5.0y  mean ann return=2.62%  VaR95=-0.0063  best duration=7.0y
```

plus a JSON report with:

| Section | Contents |
|---|---|
| Chain | estimated transition matrix, stationary distribution, whether it beats a persistence baseline |
| Horizon | the dynamic horizon selection surface |
| Returns | headline distribution (mean, median, p5, p95), VaR and CVaR, moments, a Gaussian-mixture fit when non-Gaussian |
| Duration | the duration grid surface |
| Sensitivity | transition-probability bands via Dirichlet resampling |
| Credit | defaults and single-coupon-miss impact |
| Optional | hedging agents' picks and the vol-policy comparison |

## Configuration

Everything in the model path is in `config/default.yaml` (schema and per-field docs in `src/ratewalk/config.py`). Pass your own with `--config`.

| Key | Options |
|---|---|
| `state.rate_mode` | `increments` (recommended, stationary) or `levels` |
| `data.policy_rate` | `policy` (the rate the central bank sets, default) or `market` (overnight market rate) |
| `markov.model` | `rate`, `cpi`, or `conditional` (CPI regime modulates the rate chain) |
| `instrument.kind` | `single_bond`, `ladder`, or `portfolio` |
| `sim.jumps` | a stackable list of `scenario_replay` and `jump_diffusion` models |
| `sim.mean_reversion` | OU anchor that keeps long-horizon rates realistic |
| `credit.enabled` | corporates, munis, EM sovereigns, debt-ceiling stress |
| `hedge.enabled`, `vol.enabled`, `horizon.mode` | optional and dynamic modules |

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
  walkforward/                 out-of-sample forecasts, market benchmark, backtest
  api/                         FastAPI + minimal web UI
```

## What changed from the July 2026 version

The paper's last section lists it. The state was the effective rate and SONIA, so "319 decisions" were 319 months. UK and German CPI came from OECD series with vintages only from 2011 and a 2014 re-basing that produced readings near -10% (now ONS CPI and euro-area HICP). The claim that shrunk CPI conditioning beats the chain in all three economies is not supported by Diebold-Mariano tests in the US or UK. The duration backtest chose each month's bond from the forecast of the month just ended. All fixed.

## Writeups

- [`paper/ratewalk.pdf`](./paper/ratewalk.pdf): the working paper (December 2026 version; not peer reviewed). Rebuild with `python scripts/make_paper.py`, then `pdflatex ratewalk.tex` in `paper/`.
- [`notebooks/RateWalk-research.ipynb`](./notebooks/RateWalk-research.ipynb): the July 2026 notebook, kept as a record of the first version. Its numbers use the effective rate and are superseded by the paper.
- [DESIGN.md](./DESIGN.md): methodology, modeling decisions and planned extensions.

<br>

<p align="center"><sub>Tanishk Yadav · MS Financial Engineering, New York University · <a href="https://www.tanishkyadav.me">tanishkyadav.me</a><br>Research software, not investment advice.</sub></p>
