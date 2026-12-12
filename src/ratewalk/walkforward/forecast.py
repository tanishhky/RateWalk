"""Walk-forward forecaster of the next policy-rate move.

At each historical month t, using ONLY data public before t, we predict the
probability distribution over the next monthly change in the policy rate
(-50/-25/0/+25/+50/+75 bps), attach a confidence interval, and score it against
the move that happened. The state is the rate the central bank SETS (fed funds
target, Bank Rate, ECB deposit rate), not an overnight market rate, so every
scored "move" is a decision.

No look-ahead is structural: for the prediction at month t we only count
transitions that completed strictly before t, and we condition on information
known at the end of month t-1 (CPI carries its real release date).

How much history the models use:
  * climatology   - none. The marginal frequency of moves.
  * unconditional - one month: P(next move | last month's move). A first-order
                    chain is NOT memoryless; it remembers exactly one step.
  * memory        - P(next | last move, direction of the last k months), with
                    k = 3 fixed in advance (the shortest window that always
                    holds a scheduled meeting of the Fed, the BoE and the ECB).
                    A hold month inside a hiking cycle and a hold month in a
                    long pause look identical to the first-order chain; this
                    model can tell them apart.
  * conditional   - P(next | last move, CPI regime).
Every context model comes raw (its own counts), shrunk toward the first-order
row with a fixed strength tau, or shrunk with tau chosen by empirical Bayes
from past data only.

Order is the signal. ``order_null`` shuffles the months and refits: if the
chain's edge over climatology survives shuffling, it was not reading history.

Unit note: most months are holds, so accuracy is dominated by the hold class
(always-hold is hard to beat on accuracy). The honest tests are log-loss and
the Diebold-Mariano comparison of per-month losses.

Confidence interval: the predicted row is a Dirichlet posterior on the
transition counts; we draw from it, so sparse history yields honestly wide
bands.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .. import obs
from ..states import StateSpace, build_rate_states, build_cpi_states, build_joint_series


def _increment_bps(label: str) -> float:
    m = re.match(r"([+-]?\d+)bps", label)
    return float(m.group(1)) if m else 0.0


@dataclass
class WFSeries:
    """Aligned, no-look-ahead monthly series ready for the walk-forward loop."""
    dates: np.ndarray              # month-end dates
    state: np.ndarray              # increment-state index per month
    regime: np.ndarray             # CPI-regime index per month (public that month)
    rate_space: StateSpace
    cpi_space: StateSpace
    incr_bps: np.ndarray           # bps value per state index


# Decision-cadence resample frequencies. 'monthly' is 12/yr (the default, but
# inflates the hold class with no-meeting months). 'meeting' is a ~46-day grid,
# ~8/yr, matching the FOMC's eight scheduled meetings (an approximation of the
# cadence, not the exact published calendar, which would be a data-ingestion
# refinement). The net rate change in each bucket is snapped to the move grid.
_DECISION_FREQ = {"monthly": "ME", "meeting": "46D"}


def prepare_series(md, cfg, *, decision_freq: str = "monthly") -> WFSeries:
    resample = _DECISION_FREQ.get(decision_freq, decision_freq)
    rs, rate_space = build_rate_states(md.policy_rate, mode="increments",
                                       increment_grid_bps=cfg.state.increment_grid_bps,
                                       resample=resample)
    cs, cpi_space = build_cpi_states(md.cpi_yoy, bins_yoy=cfg.state.cpi_bins_yoy)
    joint = build_joint_series(rs, cs, alignment=cfg.state.alignment)
    rmap = {lab: i for i, lab in enumerate(rate_space.labels)}
    cmap = {lab: i for i, lab in enumerate(cpi_space.labels)}
    state = joint["rate_state"].map(rmap).to_numpy()
    regime = joint["cpi_state"].map(cmap).to_numpy()
    incr_bps = np.array([_increment_bps(l) for l in rate_space.labels])
    return WFSeries(dates=pd.to_datetime(joint["date"]).to_numpy(), state=state,
                    regime=regime, rate_space=rate_space, cpi_space=cpi_space,
                    incr_bps=incr_bps)


def _row_counts(from_arr, to_arr, reg_arr, *, q_from, q_reg, n_states) -> np.ndarray:
    """Transition counts out of state q_from (optionally within regime q_reg),
    using only the transitions passed in (the caller passes past-only slices)."""
    mask = from_arr == q_from
    if q_reg is not None:
        mask = mask & (reg_arr == q_reg)
    return np.bincount(to_arr[mask], minlength=n_states).astype(float)


MEMORY_MONTHS = 3     # fixed a priori: the shortest window holding a scheduled meeting


def memory_context(state: np.ndarray, incr_bps: np.ndarray, months: int = MEMORY_MONTHS) -> np.ndarray:
    """Direction of policy over the last ``months`` months, ending at each month:
    0 = net easing, 1 = no net change, 2 = net tightening. Entry t uses only
    the moves of months t-months+1 .. t, so it is known at the end of month t."""
    mv = incr_bps[np.asarray(state)]
    net = pd.Series(mv).rolling(months, min_periods=1).sum().to_numpy()
    return (np.sign(net) + 1).astype(int)


def _context(s, model: str, memory_months: int):
    if model in ("conditional", "conditional_shrunk", "conditional_eb"):
        return s.regime, s.cpi_space.n
    if model in ("memory", "memory_shrunk", "memory_eb"):
        return memory_context(s.state, s.incr_bps, memory_months), 3
    return None, 0


def _mode(model: str) -> str:
    if model in ("conditional", "memory"):
        return "raw"
    if model in ("conditional_shrunk", "memory_shrunk"):
        return "fixed"
    if model in ("conditional_eb", "memory_eb"):
        return "eb"
    return model


def estimate_eb_tau(from_arr, to_arr, reg_arr, n_states, n_regimes, *,
                    bounds=(1.0, 3000.0)) -> float:
    """Data-driven shrinkage strength by empirical Bayes (type-II MLE).

    The hierarchical model: each (from-state, CPI-regime) transition row is
    Multinomial with a Dirichlet(tau * pooled_prob) prior, where pooled_prob is
    the unconditional row for that from-state. Marginalizing the Multinomial
    gives a Dirichlet-multinomial whose only free parameter is the
    concentration tau. We pick tau to maximize the marginal likelihood of the
    observed regime rows (a Polya / Dirichlet-multinomial concentration
    estimate). Large tau means the regimes look like the pooled chain (little
    extra signal); small tau means the regimes genuinely differ.

    Pass ONLY past transitions so the estimate stays no-look-ahead.
    """
    from scipy.special import gammaln
    from scipy.optimize import minimize_scalar

    rows = []  # (counts_vec, pooled_prob_vec)
    for i in np.unique(from_arr):
        mi = from_arr == i
        pooled = np.bincount(to_arr[mi], minlength=n_states).astype(float)
        if pooled.sum() == 0:
            continue
        pooled_prob = (pooled + 1e-6) / (pooled + 1e-6).sum()
        for r in range(n_regimes):
            c = np.bincount(to_arr[mi & (reg_arr == r)], minlength=n_states).astype(float)
            if c.sum() > 0:
                rows.append((c, pooled_prob))
    if not rows:
        return bounds[0]

    def neg_ll(log_tau):
        tau = float(np.exp(log_tau))
        ll = 0.0
        for c, p in rows:
            n = c.sum()
            a = tau * p
            ll += gammaln(tau) - gammaln(tau + n) + np.sum(gammaln(c + a) - gammaln(a))
        return -ll

    res = minimize_scalar(neg_ll, bounds=(np.log(bounds[0]), np.log(bounds[1])),
                          method="bounded")
    return float(np.clip(np.exp(res.x), bounds[0], bounds[1]))


def walk_forward_forecast(s: WFSeries, *, model: str = "memory_eb",
                          min_train: int = 120, prior: float = 1.0,
                          n_dirichlet: int = 300, ci: float = 0.90,
                          shrink_tau: float = 20.0, eb_refit_every: int = 12,
                          memory_months: int = MEMORY_MONTHS,
                          rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """Return one row per evaluated month with the predicted distribution, its
    confidence band, and the realized outcome.

    Models: climatology, unconditional, and for each context (``conditional``
    = CPI regime, ``memory`` = direction of the last ``memory_months`` months)
    a raw version, a ``_shrunk`` version with fixed ``shrink_tau``, and an
    ``_eb`` version whose tau is estimated by empirical Bayes from past-only
    data, refit every ``eb_refit_every`` steps."""
    rng = rng or np.random.default_rng(0)
    n = len(s.state)
    n_states = s.rate_space.n
    ctx, n_ctx = _context(s, model, memory_months)
    mode = _mode(model)
    if mode not in ("climatology", "unconditional", "raw", "fixed", "eb"):
        raise ValueError(f"unknown model {model!r}")
    # transition arrays: transition k is state[k] -> state[k+1], context known at k
    from_arr = s.state[:-1]
    to_arr = s.state[1:]
    ctx_arr = ctx[:-1] if ctx is not None else None
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    cur_tau = shrink_tau
    eb_taus = []

    rows = []
    for i in range(min_train, n):
        q_from = s.state[i - 1]
        actual = s.state[i]
        # past-only transitions: those completed by month i-1 (k+1 <= i-1)
        end = i - 1
        if mode == "climatology":
            counts = np.bincount(s.state[:i], minlength=n_states).astype(float)
            alpha = counts + prior
        elif mode == "unconditional":
            counts = _row_counts(from_arr[:end], to_arr[:end], None,
                                 q_from=q_from, q_reg=None, n_states=n_states)
            alpha = counts + prior
        else:
            q_ctx = ctx[i - 1]
            own = _row_counts(from_arr[:end], to_arr[:end], ctx_arr[:end],
                              q_from=q_from, q_reg=q_ctx, n_states=n_states)
            counts = own
            if mode == "raw":
                alpha = own + prior
            else:
                # Shrink the sparse context row toward the pooled first-order
                # row: the pooled distribution is a Dirichlet prior worth tau
                # pseudo-counts. tau -> 0 recovers the raw context row; tau ->
                # inf recovers the first-order chain.
                if mode == "eb" and (i - min_train) % eb_refit_every == 0:
                    cur_tau = estimate_eb_tau(from_arr[:end], to_arr[:end], ctx_arr[:end],
                                              n_states, n_ctx)
                    eb_taus.append((str(s.dates[i]), round(cur_tau, 1)))
                pooled = _row_counts(from_arr[:end], to_arr[:end], None,
                                     q_from=q_from, q_reg=None, n_states=n_states)
                pooled_prob = (pooled + prior) / (pooled + prior).sum()
                alpha = own + cur_tau * pooled_prob
        if alpha.sum() <= 0:        # degenerate (e.g. tau=0 with an empty row)
            alpha = np.ones(n_states)
        probs = alpha / alpha.sum()
        draws = rng.dirichlet(alpha, n_dirichlet)
        lo = np.percentile(draws, lo_q, axis=0)
        hi = np.percentile(draws, hi_q, axis=0)
        rows.append({
            "date": s.dates[i], "from_state": int(q_from),
            "regime": int(s.regime[i - 1]), "actual": int(actual),
            "n_support": int(counts.sum()), "probs": probs, "lo": lo, "hi": hi,
        })
    df = pd.DataFrame(rows)
    if eb_taus:
        df.attrs["eb_taus"] = eb_taus
    obs.event(channel="walkforward", kind="forecast", model=model,
              n_eval=len(df), min_train=min_train)
    return df


def log_losses(df: pd.DataFrame) -> np.ndarray:
    """Per-month log-loss of a forecast table (natural log)."""
    p = np.vstack(df["probs"].to_numpy())
    a = df["actual"].to_numpy()
    return -np.log(p[np.arange(len(a)), a] + 1e-12)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 12) -> Dict:
    """Diebold-Mariano test of equal mean loss, Newey-West (Bartlett) variance
    with ``lags`` lags. Negative ``diff`` means model a has the lower loss."""
    from scipy.stats import norm
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    e = d - d.mean()
    v = np.mean(e * e) + 2 * sum((1 - k / (lags + 1)) * np.sum(e[k:] * e[:-k]) / n
                                 for k in range(1, lags + 1))
    t = d.mean() / np.sqrt(v / n)
    return {"diff": float(d.mean()), "t": float(t), "p": float(2 * norm.sf(abs(t))), "n": n}


def order_null(s: WFSeries, *, model: str = "unconditional", n_perm: int = 200,
               min_train: int = 120, seed: int = 0, **kw) -> Dict:
    """Does the model read history? Shuffle the months (move and CPI regime
    together), refit, and compare the model's edge over climatology with the
    real one. A chain that uses the order of moves loses its edge when the
    order is destroyed; one-sided p = (1 + #null edges >= real) / (1 + n_perm)."""
    import dataclasses
    def edge(ss):
        base = log_losses(walk_forward_forecast(ss, model="climatology", min_train=min_train, n_dirichlet=1)).mean()
        m = log_losses(walk_forward_forecast(ss, model=model, min_train=min_train, n_dirichlet=1, **kw)).mean()
        return float(base - m)
    real = edge(s)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(s.state))
        null.append(edge(dataclasses.replace(s, state=s.state[perm], regime=s.regime[perm])))
    null = np.array(null)
    return {"model": model, "real_edge": real, "null_mean": float(null.mean()),
            "null_95": float(np.percentile(null, 95)), "null_max": float(null.max()),
            "p": float((1 + (null >= real).sum()) / (1 + n_perm)), "n_perm": n_perm,
            "null": [float(x) for x in null]}


def score_forecasts(df: pd.DataFrame, n_states: int) -> Dict:
    """Accuracy, mean log-loss, Brier score, and a confidence-vs-accuracy
    calibration table."""
    if df.empty:
        return {"n": 0}
    eps = 1e-12
    probs = np.vstack(df["probs"].to_numpy())
    actual = df["actual"].to_numpy()
    pred = probs.argmax(axis=1)
    onehot = np.eye(n_states)[actual]
    logloss = -np.log(probs[np.arange(len(df)), actual] + eps)
    brier = ((probs - onehot) ** 2).sum(axis=1)
    # calibration: bin by the model's confidence (max prob), compare to accuracy
    conf = probs.max(axis=1)
    correct = (pred == actual).astype(float)
    bins = np.linspace(0, 1, 6)
    cal = []
    for b in range(len(bins) - 1):
        m = (conf >= bins[b]) & (conf < bins[b + 1] if b < len(bins) - 2 else conf <= bins[b + 1])
        if m.sum() > 0:
            cal.append({"conf_bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}",
                        "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 3),
                        "accuracy": round(float(correct[m].mean()), 3)})
    return {
        "n": int(len(df)),
        "accuracy": round(float(correct.mean()), 4),
        "mean_log_loss": round(float(logloss.mean()), 4),
        "brier": round(float(brier.mean()), 4),
        "calibration": cal,
    }


def tau_sweep(s: WFSeries, taus, *, min_train: int = 120, n_dirichlet: int = 1,
              rng: Optional[np.random.Generator] = None) -> List[Dict]:
    """Out-of-sample log-loss of the shrunk conditional model across shrinkage
    strengths. tau=0 is raw conditional; large tau approaches unconditional.
    If an interior tau beats both ends, shrinkage recovered a real CPI signal."""
    rng = rng or np.random.default_rng(0)
    out = []
    for tau in taus:
        df = walk_forward_forecast(s, model="conditional_shrunk", min_train=min_train,
                                   n_dirichlet=n_dirichlet, shrink_tau=float(tau), rng=rng)
        sc = score_forecasts(df, s.rate_space.n)
        out.append({"tau": float(tau), "log_loss": sc["mean_log_loss"],
                    "brier": sc["brier"], "accuracy": sc["accuracy"]})
    return out


def compare_models(s: WFSeries, *, min_train: int = 120, n_dirichlet: int = 200,
                   shrink_tau: float = 50.0, memory_months: int = MEMORY_MONTHS,
                   rng: Optional[np.random.Generator] = None) -> Dict:
    """Run every model over the same evaluation window and score it, with
    Diebold-Mariano tests for the comparisons the paper makes."""
    rng = rng or np.random.default_rng(0)
    models = ("climatology", "unconditional", "conditional", "conditional_shrunk",
              "conditional_eb", "memory", "memory_eb")
    out, L = {}, {}
    for m in models:
        df = walk_forward_forecast(s, model=m, min_train=min_train, n_dirichlet=n_dirichlet,
                                   shrink_tau=shrink_tau, memory_months=memory_months, rng=rng)
        out[m] = score_forecasts(df, s.rate_space.n)
        if df.attrs.get("eb_taus"):
            out[m]["eb_taus"] = df.attrs["eb_taus"]
        L[m] = log_losses(df)
    out["conditional_shrunk"]["shrink_tau"] = shrink_tau
    tests = {
        "chain_vs_climatology": ("unconditional", "climatology"),
        "cpi_raw_vs_chain": ("conditional", "unconditional"),
        "cpi_eb_vs_cpi_raw": ("conditional_eb", "conditional"),
        "cpi_eb_vs_chain": ("conditional_eb", "unconditional"),
        "memory_eb_vs_chain": ("memory_eb", "unconditional"),
        "memory_eb_vs_cpi_eb": ("memory_eb", "conditional_eb"),
        "memory_eb_vs_climatology": ("memory_eb", "climatology"),
    }
    out["dm_tests"] = {k: diebold_mariano(L[a], L[b]) for k, (a, b) in tests.items()}
    out["summary"] = {
        "eval_points": out["unconditional"]["n"],
        "memory_months": memory_months,
        **{f"logloss_{m}": out[m]["mean_log_loss"] for m in models},
    }
    return out


def nowcast(s: WFSeries, *, model: str = "memory_eb", prior: float = 1.0,
            shrink_tau: float = 50.0, memory_months: int = MEMORY_MONTHS,
            n_dirichlet: int = 2000, ci: float = 0.90,
            rng: Optional[np.random.Generator] = None) -> Dict:
    """The live call: the distribution of NEXT month's move from all data
    available now, with a confidence interval. Same estimator as the
    walk-forward loop (the default is the best validated model, memory_eb),
    so the live number is exactly what the backtest scored."""
    import dataclasses
    rng = rng or np.random.default_rng(0)
    # Append a placeholder month and take the last walk-forward row: its
    # forecast uses every completed transition and ignores the placeholder.
    nxt = pd.Timestamp(s.dates[-1]) + pd.offsets.MonthEnd(1)
    s_ext = dataclasses.replace(
        s, dates=np.append(s.dates, np.datetime64(nxt)),
        state=np.append(s.state, s.state[-1]), regime=np.append(s.regime, s.regime[-1]))
    df = walk_forward_forecast(s_ext, model=model, min_train=len(s_ext.state) - 1,
                               prior=prior, n_dirichlet=n_dirichlet, ci=ci,
                               shrink_tau=shrink_tau, memory_months=memory_months, rng=rng)
    row = df.iloc[-1]
    probs, lo, hi = row["probs"], row["lo"], row["hi"]
    ctx, _ = _context(s, model, memory_months)
    return {
        "as_of": str(pd.Timestamp(s.dates[-1]).date()),
        "model": model,
        "current_state": s.rate_space.labels[int(s.state[-1])],
        "cpi_regime": s.cpi_space.labels[int(s.regime[-1])],
        "memory_direction": (["easing", "no net change", "tightening"][int(memory_context(s.state, s.incr_bps, memory_months)[-1])]),
        "n_support": int(row["n_support"]),
        "expected_move_bps": round(float(probs @ s.incr_bps), 1),
        "distribution": [
            {"move": s.rate_space.labels[k],
             "prob": round(float(probs[k]), 4),
             "ci": [round(float(lo[k]), 4), round(float(hi[k]), 4)]}
            for k in range(s.rate_space.n)
        ],
    }
