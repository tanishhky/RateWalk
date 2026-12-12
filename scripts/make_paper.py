"""Every number and figure in paper/ratewalk.tex, from the package, on real data.

Writes paper/generated/numbers.tex (LaTeX macros the paper reads, so no number
in the text is typed by hand), paper/generated/results.json, and paper/figs/*.png.

The sample end is pinned (END) so the paper reproduces on any later date.
Run from the repo root (needs FRED_API_KEY in .env; the Bank of England CSV
needs no key):  python scripts/make_paper.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ratewalk import config as cfgmod                                     # noqa: E402
from ratewalk.data import load_macro                                       # noqa: E402
from ratewalk.walkforward import (prepare_series, walk_forward_forecast,   # noqa: E402
                                  log_losses, diebold_mariano, order_null,
                                  memory_context, market_signal, walk_forward_market,
                                  blend_adaptive, duration_backtest, nowcast, MEMORY_MONTHS)

END = "2026-11-30"          # last complete month when the paper was built
MIN_TRAIN = 120
N_PERM = 200
OUT_FIG = ROOT / "paper" / "figs"
OUT_GEN = ROOT / "paper" / "generated"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_GEN.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
BLUE, RED, GREEN, GREY, GOLD = "#1f4e8c", "#b22222", "#2e7d32", "#777777", "#b8860b"

MODELS = [("climatology", "Base rates"), ("unconditional", "First-order chain"),
          ("conditional", "CPI chain, raw"), ("conditional_eb", "CPI chain, shrunk (EB)"),
          ("memory", "Memory chain, raw"), ("memory_eb", "Memory chain, shrunk (EB)")]
TESTS = [("chain_vs_base", "unconditional", "climatology"),
         ("cpiraw_vs_chain", "conditional", "unconditional"),
         ("cpieb_vs_cpiraw", "conditional_eb", "conditional"),
         ("cpieb_vs_chain", "conditional_eb", "unconditional"),
         ("mem_vs_chain", "memory_eb", "unconditional"),
         ("mem_vs_cpieb", "memory_eb", "conditional_eb"),
         ("mem_vs_base", "memory_eb", "climatology")]

macros: dict = {}
results: dict = {"end": END, "min_train": MIN_TRAIN, "memory_months": MEMORY_MONTHS}


def mac(name, value, fmt="{:.3f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value


def pfmt(p):
    """Relation form for prose, used in math mode: $p \\USPMemChain$ -> p < 0.001."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def ptab(p):
    """Table form."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def load(country, which="policy"):
    c = cfgmod.load()
    md = load_macro(country=country, source="fred", start=c.data.start, end=END,
                    cpi_vintage=True, policy_rate=which)
    if md.source != "fred":
        raise SystemExit("refusing to build the paper from synthetic data")
    return md, prepare_series(md, c), c


def evaluate(tag, s):
    L = {m: log_losses(walk_forward_forecast(s, model=m, min_train=MIN_TRAIN, n_dirichlet=1))
         for m, _ in MODELS}
    act = s.incr_bps[s.state[MIN_TRAIN:]]
    r = {"n": int(len(act)), "holds": int((act == 0).sum()), "moves": int((act != 0).sum()),
         "start": str(pd.Timestamp(s.dates[MIN_TRAIN]).date()), "end": str(pd.Timestamp(s.dates[-1]).date()),
         "logloss": {m: float(L[m].mean()) for m, _ in MODELS},
         "dm": {k: diebold_mariano(L[a], L[b]) for k, a, b in TESTS}}
    return r, L


# ── 1. Three countries, policy rates ─────────────────────────────────────────
series = {}
for tag, ctry in (("US", "US"), ("UK", "GB"), ("EA", "EA")):
    md, s, c = load(ctry)
    series[tag] = (md, s, c)
    r, L = evaluate(tag, s)
    # sub-periods: halves of the evaluation window
    d = pd.to_datetime(s.dates[MIN_TRAIN:])
    half = d < d[len(d) // 2]
    r["halves"] = {lab: {"from": str(d[m][0].date()), "to": str(d[m][-1].date()),
                         **diebold_mariano(L["memory_eb"][m], L["unconditional"][m], lags=6)}
                   for lab, m in (("first", half), ("second", ~half))}
    # memory window sensitivity
    r["window"] = {}
    for k in (2, 3, 6):
        lk = log_losses(walk_forward_forecast(s, model="memory_eb", min_train=MIN_TRAIN,
                                              n_dirichlet=1, memory_months=k))
        r["window"][k] = {"logloss": float(lk.mean()), **diebold_mariano(lk, L["unconditional"])}
    # symmetric move grid
    c_sym = dataclasses.replace(c, state=dataclasses.replace(
        c.state, increment_grid_bps=(-100, -75, -50, -25, 0, 25, 50, 75, 100)))
    s_sym = prepare_series(md, c_sym)
    lu = log_losses(walk_forward_forecast(s_sym, model="unconditional", min_train=MIN_TRAIN, n_dirichlet=1))
    lm = log_losses(walk_forward_forecast(s_sym, model="memory_eb", min_train=MIN_TRAIN, n_dirichlet=1))
    r["symmetric_grid"] = {"chain": float(lu.mean()), "memory_eb": float(lm.mean()), **diebold_mariano(lm, lu)}
    # permutation test: shuffle the months, refit, compare
    r["shuffle"] = {m: order_null(s, model=m, n_perm=N_PERM, min_train=MIN_TRAIN, seed=11)
                    for m in ("unconditional", "memory_eb")}
    results[tag] = r
    for m, short in (("climatology", "Base"), ("unconditional", "Chain"), ("conditional", "CpiRaw"),
                     ("conditional_eb", "CpiEB"), ("memory", "MemRaw"), ("memory_eb", "MemEB")):
        mac(f"{tag}{short}", r["logloss"][m])
    for k, _, _ in TESTS:
        key = {"chain_vs_base": "ChainBase", "cpiraw_vs_chain": "CpiRawChain", "cpieb_vs_cpiraw": "CpiEBRaw",
               "cpieb_vs_chain": "CpiEBChain", "mem_vs_chain": "MemChain", "mem_vs_cpieb": "MemCpi",
               "mem_vs_base": "MemBase"}[k]
        mac(f"{tag}P{key}", pfmt(r["dm"][k]["p"]))
        mac(f"{tag}T{key}", ptab(r["dm"][k]["p"]))
        mac(f"{tag}D{key}", r["dm"][k]["diff"])
    mac(f"{tag}N", str(r["n"])); mac(f"{tag}Holds", str(r["holds"])); mac(f"{tag}Moves", str(r["moves"]))
    mac(f"{tag}HoldPct", 100 * r["holds"] / r["n"], "{:.1f}")
    mac(f"{tag}Start", pd.Timestamp(r["start"]).strftime("%B %Y")); mac(f"{tag}End", pd.Timestamp(r["end"]).strftime("%B %Y"))
    mac(f"{tag}ShufP", pfmt(r["shuffle"]["unconditional"]["p"]))
    mac(f"{tag}ShufMemP", pfmt(r["shuffle"]["memory_eb"]["p"]))
    mac(f"{tag}ShufMax", r["shuffle"]["unconditional"]["null_max"], "{:+.3f}")
    mac(f"{tag}ChainEdge", r["shuffle"]["unconditional"]["real_edge"], "{:+.3f}")
    mac(f"{tag}SymChain", r["symmetric_grid"]["chain"]); mac(f"{tag}SymMem", r["symmetric_grid"]["memory_eb"])
    mac(f"{tag}SymP", pfmt(r["symmetric_grid"]["p"]))
    for lab in ("first", "second"):
        mac(f"{tag}Half{lab.capitalize()}P", pfmt(r["halves"][lab]["p"]))
        mac(f"{tag}Half{lab.capitalize()}D", r["halves"][lab]["diff"])
    for k, w in ((2, "Two"), (6, "Six")):
        mac(f"{tag}Win{w}", r["window"][k]["logloss"]); mac(f"{tag}Win{w}P", pfmt(r["window"][k]["p"]))
    mac(f"{tag}MemCut", 100 * (1 - r["logloss"]["memory_eb"] / r["logloss"]["unconditional"]), "{:.0f}")

# ── 2. What the market rate did to the old version (US) ─────────────────────
md_mkt, s_mkt, _ = load("US", "market")
r_mkt, _ = evaluate("USmkt", s_mkt)
results["US_market_rate"] = r_mkt
mac("USmktN", str(r_mkt["n"])); mac("USmktMoves", str(r_mkt["moves"]))
mac("USmktBase", r_mkt["logloss"]["climatology"]); mac("USmktMemEB", r_mkt["logloss"]["memory_eb"])
s_us = series["US"][1]
a = pd.DataFrame({"date": s_mkt.dates, "m": s_mkt.incr_bps[s_mkt.state]})
b = pd.DataFrame({"date": s_us.dates, "t": s_us.incr_bps[s_us.state]})
j = a.merge(b, on="date"); j = j[j["date"] >= pd.Timestamp(results["US"]["start"])]
mac("PhantomMoves", str(int(((j.m != 0) & (j.t == 0)).sum())))
mac("MissedMoves", str(int(((j.m == 0) & (j.t != 0)).sum())))

# ── 3. Market proxy and blend (US; FRED has a bill curve only for the US) ───
md_us, s_us, _ = series["US"]
mk = walk_forward_market(s_us, market_signal(md_us, s_us), min_train=MIN_TRAIN)
mem = walk_forward_forecast(s_us, model="memory_eb", min_train=MIN_TRAIN, n_dirichlet=1)
bl = blend_adaptive(mk, mem, s_us.rate_space.n)
Lm, Le, Lb = log_losses(mk), log_losses(mem), log_losses(bl)
Lbase = log_losses(walk_forward_forecast(s_us, model="climatology", min_train=MIN_TRAIN, n_dirichlet=1))
moved = s_us.incr_bps[mk["actual"].to_numpy()] != 0
results["market"] = {"proxy": float(Lm.mean()), "memory_eb": float(Le.mean()), "blend": float(Lb.mean()),
                     "mem_vs_proxy": diebold_mariano(Le, Lm), "blend_vs_mem": diebold_mariano(Lb, Le),
                     "blend_vs_base": diebold_mariano(Lb, Lbase),
                     "proxy_wins_moves": float((Lm[moved] < Le[moved]).mean()),
                     "mem_wins_holds": float((Le[~moved] < Lm[~moved]).mean())}
mr = results["market"]
mac("MktProxy", mr["proxy"]); mac("MktMem", mr["memory_eb"]); mac("MktBlend", mr["blend"])
mac("MktMemProxyP", pfmt(mr["mem_vs_proxy"]["p"])); mac("MktBlendMemP", pfmt(mr["blend_vs_mem"]["p"]))
mac("MktBlendBaseP", pfmt(mr["blend_vs_base"]["p"]))
mac("MktProxyWinsMoves", 100 * mr["proxy_wins_moves"], "{:.0f}"); mac("MktMemWinsHolds", 100 * mr["mem_wins_holds"], "{:.0f}")

# ── 4. Duration backtest (US) ───────────────────────────────────────────────
bt = duration_backtest(s_us, md_us.curve, min_train=MIN_TRAIN, model="memory_eb")
results["backtest"] = {k: v for k, v in bt.items() if k != "equity_curves"}
mac("BtStrat", bt["strategy"]["sharpe"], "{:.2f}"); mac("BtTwo", bt["benchmarks"]["2.0y"]["sharpe"], "{:.2f}")
mac("BtTen", bt["benchmarks"]["10.0y"]["sharpe"], "{:.2f}"); mac("BtLong", 100 * bt["pct_long"], "{:.0f}")
mac("BtStart", pd.Timestamp(bt["eval_start"]).strftime("%B %Y")); mac("BtMonths", str(bt["n_months"]))

# ── 5. Nowcast at the pinned end ─────────────────────────────────────────────
nc = nowcast(s_us, model="memory_eb")
results["nowcast"] = nc
ph = [d for d in nc["distribution"] if d["move"] == "+0bps"][0]
mac("NowAsOf", pd.Timestamp(nc["as_of"]).strftime("%B %Y")); mac("NowHold", 100 * ph["prob"], "{:.0f}")
mac("NowExp", nc["expected_move_bps"], "{:+.1f}")


# ── 5b. Euro-area HICP: how far is the current vintage from first release? ──
def hicp_revision_check(series_id="CP0000EZ19M086NEST"):
    import json as _j, os, urllib.parse, urllib.request
    from ratewalk.data.sources import _load_dotenv, _FRED_BASE
    _load_dotenv()
    qs = urllib.parse.urlencode({"series_id": series_id, "api_key": os.environ["FRED_API_KEY"],
                                 "file_type": "json", "output_type": 1,
                                 "realtime_start": "1776-07-04", "realtime_end": "9999-12-31"})
    with urllib.request.urlopen(f"{_FRED_BASE}?{qs}", timeout=60) as r:
        rows = pd.DataFrame(_j.loads(r.read().decode())["observations"])
    rows["date"] = pd.to_datetime(rows["date"]); rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
    rows["rs"] = pd.to_datetime(rows["realtime_start"])
    rows["re"] = pd.to_datetime(rows["realtime_end"].replace("9999-12-31", "2262-01-01"))
    rows = rows.dropna(subset=["value"])
    first_vintage = rows["rs"].min()
    cur = rows[rows["re"] == rows["re"].max()].set_index("date")["value"]
    out = []
    for t, grp in rows.groupby("date"):
        r0 = grp["rs"].min()
        if r0 <= first_vintage or t - pd.DateOffset(years=1) not in cur.index:
            continue                                  # first release predates ALFRED's vintages
        prev = rows[(rows["date"] == t - pd.DateOffset(years=1)) & (rows["rs"] <= r0) & (rows["re"] >= r0)]
        if prev.empty:
            continue
        v0 = grp.loc[grp["rs"] == r0, "value"].iloc[0]
        first = (v0 / prev["value"].iloc[0] - 1) * 100
        now = (cur[t] / cur[t - pd.DateOffset(years=1)] - 1) * 100
        out.append((t, first, now))
    df = pd.DataFrame(out, columns=["date", "first", "now"])
    bins = np.asarray(cfgmod.load().state.cpi_bins_yoy, float)
    df["moved_regime"] = np.digitize(df["first"], bins) != np.digitize(df["now"], bins)
    return df


rev = hicp_revision_check()
results["hicp_revision"] = {"n": int(len(rev)), "from": str(rev["date"].min().date()),
                            "max_abs_pp": float((rev["first"] - rev["now"]).abs().max()),
                            "regime_changes": int(rev["moved_regime"].sum())}
mac("HicpRevN", str(len(rev))); mac("HicpRevFrom", rev["date"].min().strftime("%B %Y"))
mac("HicpRevMax", results["hicp_revision"]["max_abs_pp"], "{:.2f}")
mac("HicpRevRegimes", str(results["hicp_revision"]["regime_changes"]))

# ── 6. The mechanism, descriptively: P(move next month | hold this month) ───
mech = {}
for tag in ("US", "UK", "EA"):
    s = series[tag][1]
    ctx = memory_context(s.state, s.incr_bps)
    hold = int(np.argmin(np.abs(s.incr_bps)))
    st = s.state
    rows = {}
    for code, lab in ((2, "tightening"), (1, "no net change"), (0, "easing")):
        m = (st[:-1] == hold) & (ctx[:-1] == code)
        nxt = s.incr_bps[st[1:][m]]
        rows[lab] = {"n": int(m.sum()), "p_hike": float((nxt > 0).mean()) if m.any() else np.nan,
                     "p_cut": float((nxt < 0).mean()) if m.any() else np.nan}
    mech[tag] = rows
results["mechanism"] = mech
mac("MechUSHikeAfterTight", 100 * mech["US"]["tightening"]["p_hike"], "{:.0f}")
mac("MechUSHikeAfterFlat", 100 * mech["US"]["no net change"]["p_hike"], "{:.0f}")
mac("MechUSCutAfterEase", 100 * mech["US"]["easing"]["p_cut"], "{:.0f}")
mac("MechUSCutAfterFlat", 100 * mech["US"]["no net change"]["p_cut"], "{:.0f}")

# ── Figures ─────────────────────────────────────────────────────────────────
# data: policy rates and inflation
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), sharey=False)
for ax, tag, title in zip(axes, ("US", "UK", "EA"), ("Fed funds target (upper bound)", "Bank Rate", "ECB deposit rate")):
    md = series[tag][0]
    p = md.policy_rate.copy(); p["date"] = pd.to_datetime(p["date"])
    ax.plot(p["date"], p["rate"], color=BLUE, lw=1.2, label="policy rate")
    cp = md.cpi_yoy.copy(); cp["date"] = pd.to_datetime(cp["date"])
    ax.plot(cp["date"], cp["cpi_yoy"], color=GOLD, lw=0.9, label="inflation y/y, as published")
    ax.set_title(title); ax.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp(END))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(8))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
axes[0].legend(frameon=False, loc="upper right"); axes[0].set_ylabel("percent")
fig.tight_layout(); fig.savefig(OUT_FIG / "data.png"); plt.close(fig)

# mechanism
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6), sharey=True)
for ax, tag, title in zip(axes, ("US", "UK", "EA"), ("United States", "United Kingdom", "Euro area")):
    rows = mech[tag]; labs = list(rows)
    x = np.arange(len(labs))
    ax.bar(x - 0.18, [rows[l]["p_hike"] for l in labs], 0.36, color=RED, label="hike next month")
    ax.bar(x + 0.18, [rows[l]["p_cut"] for l in labs], 0.36, color=BLUE, label="cut next month")
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n(n={rows[l]['n']})" for l in labs], fontsize=7.5)
    ax.set_title(title)
axes[0].set_ylabel("share of hold months"); axes[0].legend(frameon=False, fontsize=7.5)
fig.suptitle("After a hold month: what came next, by the direction of the last three months", fontsize=9)
fig.tight_layout(); fig.savefig(OUT_FIG / "mechanism.png"); plt.close(fig)

# replication
fig, ax = plt.subplots(figsize=(7.2, 3.0))
tags = ("US", "UK", "EA"); names = ("United States", "United Kingdom", "Euro area")
cols = [GREY, BLUE, "#c77", RED, "#8bb", GREEN]
w = 0.13
for k, (m, lab) in enumerate(MODELS):
    ax.bar(np.arange(3) + (k - 2.5) * w, [results[t]["logloss"][m] for t in tags], w, label=lab, color=cols[k])
ax.set_xticks(np.arange(3)); ax.set_xticklabels(names); ax.set_ylabel("out-of-sample log-loss (lower is better)")
ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper right"); ax.set_ylim(0.3, None)
fig.tight_layout(); fig.savefig(OUT_FIG / "replication.png"); plt.close(fig)

# shuffle null (the same draws the permutation test used)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
for ax, tag, name in zip(axes, tags, names):
    o = results[tag]["shuffle"]["unconditional"]
    ax.hist(o["null"], bins=25, color=GREY, alpha=0.8, label="months shuffled")
    ax.axvline(o["real_edge"], color=RED, lw=1.6, label="months in order")
    ax.axvline(0, color="black", lw=0.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.set_title(name); ax.set_xlabel("chain's log-loss edge over base rates")
axes[0].set_ylabel("shuffles"); axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(OUT_FIG / "shuffle.png"); plt.close(fig)

# market
dates = pd.to_datetime(mk["date"])
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for L_, lab, col in ((Lm, "curve proxy", RED), (Le, "memory chain", BLUE), (Lb, "adaptive blend", GREEN)):
    ax.plot(dates, np.cumsum(L_), color=col, lw=1.4, label=f"{lab} ({L_.mean():.3f} per month)")
ax.set_ylabel("cumulative log-loss"); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT_FIG / "market_cumll.png"); plt.close(fig)

# backtest
eq = bt["equity_curves"]; d = pd.to_datetime(eq["dates"])
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(d, eq["strategy"], color=BLUE, lw=1.4, label=f"timing strategy (Sharpe {bt['strategy']['sharpe']:.2f})")
ax.plot(d, eq["2.0y"], color=GREY, lw=1.2, label=f"constant 2-year (Sharpe {bt['benchmarks']['2.0y']['sharpe']:.2f})")
ax.plot(d, eq["10.0y"], color=GOLD, lw=1.2, label=f"constant 10-year (Sharpe {bt['benchmarks']['10.0y']['sharpe']:.2f})")
ax.set_ylabel("growth of $1"); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT_FIG / "backtest.png"); plt.close(fig)

# ── Write ────────────────────────────────────────────────────────────────────
with open(OUT_GEN / "numbers.tex", "w") as fh:
    fh.write("% Generated by scripts/make_paper.py. Do not edit by hand.\n")
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open(OUT_GEN / "results.json", "w") as fh:
    json.dump(results, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"wrote {len(macros)} macros, results.json and figures (sample end {END})")
for tag in ("US", "UK", "EA"):
    r = results[tag]
    print(tag, r["n"], {k: round(v, 4) for k, v in r["logloss"].items()},
          "mem vs chain p", round(r["dm"]["mem_vs_chain"]["p"], 4), "shuffle p", r["shuffle"]["unconditional"]["p"])
print("market", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results["market"].items() if not isinstance(v, dict)})
print("backtest", results["backtest"]["strategy"], results["backtest"]["benchmarks"])
