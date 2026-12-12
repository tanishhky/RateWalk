"""Walk-forward forecaster: correctness + the no-look-ahead guarantee.

The headline invariant: a prediction stamped at month t must not change when
future months are appended to the data. If it does, the walk-forward loop is
leaking the future into the past.
"""
from __future__ import annotations

import numpy as np

from ratewalk import config as cfg
from ratewalk.data import load_macro
from ratewalk.walkforward import (prepare_series, walk_forward_forecast,
                                  score_forecasts, compare_models, nowcast)


def _series(end):
    c = cfg.load()
    md = load_macro(country="US", source="synthetic", start="1990-01-01", end=end)
    return prepare_series(md, c), c


def test_forecast_rows_are_probability_distributions():
    s, _ = _series("2015-01-01")
    df = walk_forward_forecast(s, model="conditional", min_train=60,
                               n_dirichlet=50, rng=np.random.default_rng(0))
    assert len(df) > 0
    for p in df["probs"]:
        assert abs(p.sum() - 1.0) < 1e-9
        assert (p >= 0).all()


def test_walk_forward_is_no_lookahead():
    """A forecast made at a past month must be identical whether or not future
    months exist in the data. Tested by truncating ONE fixed series' arrays
    (so the comparison is not confounded by the data generator), which directly
    exercises the loop's past-only counting."""
    import dataclasses
    s_full, _ = _series("2024-01-01")
    T = len(s_full.state) - 50                      # cut off the last 50 months
    s_trunc = dataclasses.replace(
        s_full, dates=s_full.dates[:T], state=s_full.state[:T], regime=s_full.regime[:T])

    df_full = walk_forward_forecast(s_full, model="conditional", min_train=60,
                                    n_dirichlet=1, rng=np.random.default_rng(0))
    df_trunc = walk_forward_forecast(s_trunc, model="conditional", min_train=60,
                                     n_dirichlet=1, rng=np.random.default_rng(0))
    # every eval point in the truncated run must match the full run exactly:
    # the future 50 months cannot have changed any earlier prediction.
    merged = df_trunc.merge(df_full, on="date", suffixes=("_t", "_f"))
    assert len(merged) > 100
    for _, row in merged.iterrows():
        assert np.allclose(row["probs_t"], row["probs_f"], atol=1e-12), (
            f"future data leaked into the forecast at {row['date']}")


def test_compare_models_and_scoring():
    s, _ = _series("2015-01-01")
    out = compare_models(s, min_train=60, n_dirichlet=50, rng=np.random.default_rng(0))
    for m in ("climatology", "unconditional", "conditional", "conditional_shrunk",
              "conditional_eb", "memory", "memory_eb"):
        assert out[m]["n"] > 0
        assert 0.0 <= out[m]["accuracy"] <= 1.0
        assert out[m]["mean_log_loss"] > 0
    assert "memory_eb_vs_chain" in out["dm_tests"]
    assert 0.0 <= out["dm_tests"]["memory_eb_vs_chain"]["p"] <= 1.0


def test_eb_tau_is_estimated_and_positive():
    """The data-driven shrinkage model runs, scores, and records a tau schedule
    of sensible positive values."""
    from ratewalk.walkforward.forecast import walk_forward_forecast, score_forecasts
    s, _ = _series("2015-01-01")
    df = walk_forward_forecast(s, model="conditional_eb", min_train=60,
                               n_dirichlet=1, rng=np.random.default_rng(0))
    sc = score_forecasts(df, s.rate_space.n)
    assert sc["n"] > 0 and sc["mean_log_loss"] > 0
    taus = df.attrs.get("eb_taus", [])
    assert len(taus) > 0
    assert all(t > 0 for _, t in taus)


def test_meeting_cadence_changes_decision_count():
    """Meeting cadence (~8/yr) yields fewer decisions than monthly (12/yr) over
    the same span, and still produces a valid forecast."""
    from ratewalk.walkforward.forecast import prepare_series, walk_forward_forecast
    c = cfg.load()
    md = load_macro(country="US", source="synthetic", start="1990-01-01", end="2020-01-01")
    s_m = prepare_series(md, c, decision_freq="monthly")
    s_k = prepare_series(md, c, decision_freq="meeting")
    assert len(s_k.state) < len(s_m.state)          # ~8/yr < 12/yr
    df = walk_forward_forecast(s_k, model="conditional_shrunk", min_train=60,
                               n_dirichlet=1, rng=np.random.default_rng(0))
    assert len(df) > 0


def test_shrinkage_interpolates_conditional_to_unconditional():
    """Large shrink_tau must drive the shrunk conditional model to the
    unconditional chain (the pooled prior dominates)."""
    from ratewalk.walkforward.forecast import walk_forward_forecast, score_forecasts
    s, _ = _series("2018-01-01")
    big = walk_forward_forecast(s, model="conditional_shrunk", min_train=60,
                                shrink_tau=1e6, n_dirichlet=1, rng=np.random.default_rng(0))
    unc = walk_forward_forecast(s, model="unconditional", min_train=60,
                                n_dirichlet=1, rng=np.random.default_rng(0))
    # at huge tau the shrunk row is ~ the pooled (unconditional) row
    for a, b in zip(big["probs"], unc["probs"]):
        assert np.allclose(a, b, atol=2e-3)


def test_nowcast_is_a_distribution_with_ci():
    s, _ = _series("2024-01-01")
    nc = nowcast(s, model="conditional", n_dirichlet=500)
    probs = [d["prob"] for d in nc["distribution"]]
    assert abs(sum(probs) - 1.0) < 1e-3        # probs are rounded to 4dp
    for d in nc["distribution"]:
        lo, hi = d["ci"]
        assert 0.0 <= lo <= hi <= 1.0          # a valid, ordered confidence band
        assert 0.0 <= d["prob"] <= 1.0


# ── Memory model (2026-12) ─────────────────────────────────────────────────

def test_memory_context_reads_no_future_month():
    """Context at month t must depend only on months <= t: changing any later
    month leaves every earlier context value unchanged."""
    from ratewalk.walkforward import memory_context
    s, _ = _series("2015-01-01")
    base = memory_context(s.state, s.incr_bps, 3)
    rng = np.random.default_rng(1)
    for t in (50, 120, len(s.state) - 10):
        mutated = s.state.copy()
        mutated[t + 1:] = rng.integers(0, s.rate_space.n, len(mutated) - t - 1)
        assert np.array_equal(memory_context(mutated, s.incr_bps, 3)[:t + 1], base[:t + 1])


def test_memory_context_codes_direction():
    from ratewalk.walkforward import memory_context
    incr = np.array([-25.0, 0.0, 25.0])          # state 0 cut, 1 hold, 2 hike
    st = np.array([2, 1, 1, 1, 0, 1, 1, 1])
    # windows of 3: [2] [2,1] [2,1,1] [1,1,1] [1,1,0] [1,0,1] [0,1,1] [1,1,1]
    assert memory_context(st, incr, 3).tolist() == [2, 2, 2, 1, 0, 0, 0, 1]


def test_memory_eb_is_no_lookahead():
    """Same truncation test as the CPI model, for the memory model."""
    import dataclasses
    s_full, _ = _series("2024-01-01")
    T = len(s_full.state) - 50
    s_trunc = dataclasses.replace(
        s_full, dates=s_full.dates[:T], state=s_full.state[:T], regime=s_full.regime[:T])
    kw = dict(model="memory_eb", min_train=60, n_dirichlet=1)
    df_full = walk_forward_forecast(s_full, rng=np.random.default_rng(0), **kw)
    df_trunc = walk_forward_forecast(s_trunc, rng=np.random.default_rng(0), **kw)
    merged = df_trunc.merge(df_full, on="date", suffixes=("_t", "_f"))
    assert len(merged) > 100
    for _, row in merged.iterrows():
        assert np.allclose(row["probs_t"], row["probs_f"], atol=1e-12)


def test_memory_shrink_limit_is_the_chain():
    """At huge tau the memory model collapses to the first-order chain."""
    s, _ = _series("2018-01-01")
    big = walk_forward_forecast(s, model="memory_shrunk", min_train=60, shrink_tau=1e7,
                                n_dirichlet=1, rng=np.random.default_rng(0))
    unc = walk_forward_forecast(s, model="unconditional", min_train=60,
                                n_dirichlet=1, rng=np.random.default_rng(0))
    for a, b in zip(big["probs"], unc["probs"]):
        assert np.allclose(a, b, atol=2e-3)


def test_nowcast_equals_the_walk_forward_estimator():
    """The live call must be the backtested estimator: nowcasting on data
    through month t gives the same distribution the walk-forward loop gives
    for month t+1."""
    import dataclasses
    s, _ = _series("2020-01-01")
    T = len(s.state) - 1
    s_cut = dataclasses.replace(s, dates=s.dates[:T], state=s.state[:T], regime=s.regime[:T])
    nc = nowcast(s_cut, model="memory_eb", n_dirichlet=10)
    wf = walk_forward_forecast(s, model="memory_eb", min_train=T, n_dirichlet=1)
    got = np.array([d["prob"] for d in nc["distribution"]])
    assert np.allclose(got, wf["probs"].iloc[-1], atol=1e-4)


def test_order_null_runs_and_is_a_probability():
    from ratewalk.walkforward import order_null
    s, _ = _series("2015-01-01")
    o = order_null(s, model="unconditional", n_perm=9, min_train=60)
    assert 0.0 < o["p"] <= 1.0 and o["n_perm"] == 9


def test_diebold_mariano_sign_and_identity():
    from ratewalk.walkforward import diebold_mariano
    rng = np.random.default_rng(0)
    a = rng.exponential(1.0, 500)
    assert diebold_mariano(a, a + 0.5)["diff"] < 0
    assert diebold_mariano(a, a + 0.5)["p"] < 1e-6


def test_backtest_trades_on_next_months_forecast():
    """The bond held over month t+1 must follow the forecast FOR month t+1
    (made at the end of month t), never the forecast of month t."""
    from ratewalk.walkforward import duration_backtest
    c = cfg.load()
    md = load_macro(country="US", source="synthetic", start="1990-01-01", end="2015-01-01")
    s = prepare_series(md, c)
    bt = duration_backtest(s, md.curve, min_train=60, model="unconditional")
    fc = walk_forward_forecast(s, model="unconditional", min_train=60, n_dirichlet=1)
    view = {str(np.datetime64(d, "D")): float(p @ s.incr_bps) for d, p in zip(fc["date"], fc["probs"])}
    dates = [str(np.datetime64(d, "D")) for d in s.dates]
    stale_mismatch = 0
    for d0, tenor in zip(bt["equity_curves"]["dates"], bt["tenors"]):
        k = dates.index(d0)
        assert tenor == (10.0 if view[dates[k + 1]] < 0 else 2.0)
        if dates[k] in view:
            stale_mismatch += tenor != (10.0 if view[dates[k]] < 0 else 2.0)
    assert stale_mismatch > 0          # the old rule would have traded differently
    assert bt["model"] == "unconditional"
