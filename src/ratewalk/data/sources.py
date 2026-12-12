"""Point-in-time macro and curve data.

Two providers behind one interface:
  * ``fred``      : live pull from FRED/ALFRED (needs FRED_API_KEY). ALFRED
                    vintages are used for CPI so revisions never leak (CPI is
                    revised; using the latest print would be look-ahead).
  * ``synthetic`` : a deterministic, seed-based generator so the whole
                    pipeline runs and tests offline with realistic-looking
                    policy-rate cycles, CPI, and a curve. Default fallback.

Every accessor takes an explicit ``as_of_ts`` and returns ONLY rows whose
release/observation date is on or before it. This is the no-look-ahead
guarantee at the data boundary.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import obs


@dataclass
class MacroData:
    """Bundle of point-in-time series, all indexed by date (UTC, tz-naive).

    policy_rate : daily Fed-funds-style policy rate (percent).
    cpi_yoy     : monthly CPI year-over-year (percent), with a `release_date`
                  column so we can respect the publication lag and vintages.
    curve       : daily par yields per tenor (percent); columns are tenors in
                  years as strings.
    """
    policy_rate: pd.DataFrame      # columns: [date, rate]
    cpi_yoy: pd.DataFrame          # columns: [date, cpi_yoy, release_date]
    curve: pd.DataFrame            # columns: [date, <tenor>, ...]
    source: str = "synthetic"

    # ── Point-in-time accessors ──────────────────────────────────────────
    def policy_asof(self, as_of_ts: str) -> pd.DataFrame:
        cut = _parse(as_of_ts)
        return self.policy_rate[self.policy_rate["date"] <= cut].copy()

    def cpi_asof(self, as_of_ts: str) -> pd.DataFrame:
        """CPI public as of `as_of_ts`: filter on RELEASE date, not the
        observation month, so the publication lag is honored."""
        cut = _parse(as_of_ts)
        return self.cpi_yoy[self.cpi_yoy["release_date"] <= cut].copy()

    def curve_asof(self, as_of_ts: str) -> pd.DataFrame:
        cut = _parse(as_of_ts)
        return self.curve[self.curve["date"] <= cut].copy()


def _parse(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_localize(None) if pd.Timestamp(ts).tzinfo is None \
        else pd.Timestamp(ts).tz_convert("UTC").tz_localize(None)


# ── Public entry point ───────────────────────────────────────────────────

def load_macro(country: str = "US", source: str = "auto",
               start: str = "1990-01-01", end: Optional[str] = None,
               seed: int = 7, cpi_vintage: bool = True,
               policy_rate: str = "policy") -> MacroData:
    """Load macro data for a country. ``source='auto'`` tries FRED then falls
    back to synthetic so the pipeline always runs. ``cpi_vintage`` uses ALFRED
    point-in-time CPI (initial release + real release date). ``policy_rate``
    is "policy" (the rate the central bank sets, the default) or "market" (an
    overnight market rate, the pre-2026-12 behaviour)."""
    end = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if source in ("fred", "auto"):
        try:
            md = _load_fred(country, start, end, cpi_vintage=cpi_vintage,
                            policy_rate=policy_rate)
            obs.event(channel="data", kind="load.fred", country=country,
                      n_policy=len(md.policy_rate), n_cpi=len(md.cpi_yoy))
            return md
        except Exception as exc:  # noqa: BLE001
            if source == "fred":
                raise
            obs.event(channel="data", kind="load.fred_unavailable",
                      level="WARNING", err=str(exc))
    md = _load_synthetic(country, start, end, seed=seed)
    obs.event(channel="data", kind="load.synthetic", country=country,
              n_policy=len(md.policy_rate), n_cpi=len(md.cpi_yoy))
    return md


# ── FRED / ALFRED provider ─────────────────────────────────────────────────

# Per-country FRED series ids (verified live). Extend this map to add
# sovereigns. US has a full daily Treasury curve; FRED only carries a 10Y
# long-term yield for most other sovereigns, so for them the curve is anchored
# by the policy rate (short end) plus the 10Y (long end) and interpolated.
#
# Two policy-rate series per country:
#   "policy"  : the rate the central bank SETS (its decision). This is what the
#               walk-forward forecaster scores. US: fed funds target, spliced to
#               the upper bound of the target range from 2008-12-16. UK: Bank
#               Rate (Bank of England database, series IUDBEDR; FRED's copy ends
#               in 2017). Euro area: ECB deposit facility rate.
#   "market"  : an overnight MARKET rate (US effective fed funds, UK SONIA). It
#               drifts without any decision (month-end effects, the floor
#               system), so month-end changes include moves nobody decided:
#               23 of 83 US "move" months 2000-2026 had no target change.
# CPI specs. Inflation must be the number as it was known at the time and must
# be read on one consistent index base:
#   "SERIES"             : ALFRED initial releases with real release dates (US
#                          CPIAUCSL, never re-based). Not for OECD MEI series:
#                          their vintages start in 2011 and the 2014 re-basing
#                          makes cross-vintage year-over-year ratios fall ~10%.
#   ("ons", CDID)        : the Office for National Statistics' published CPI
#                          12-month rate. ONS does not revise CPI, so today's
#                          series is the series as first published.
#   ("fred_index", ID)   : an index from its current vintage, year over year
#                          within that vintage (one base). Used for HICP, whose
#                          annual rates are revised by at most a tenth or so.
# Non-ALFRED prints are dated the 28th of the following month, later than the
# ONS and Eurostat release days, so no regime is known before it was public.
_FRED_SERIES = {
    "US": {"policy": ("fred_splice", ("DFEDTAR", "DFEDTARU")), "market": "DFF",
           "cpi": "CPIAUCSL",
           "curve": {"0.25": "DGS3MO", "1": "DGS1", "2": "DGS2", "3": "DGS3",
                     "5": "DGS5", "7": "DGS7", "10": "DGS10", "20": "DGS20",
                     "30": "DGS30"}},
    "GB": {"policy": ("boe", "IUDBEDR"), "market": "IUDSOIA", "cpi": ("ons", "D7G7"),
           "curve": {"10": "IRLTLT01GBM156N"}},          # Bank Rate + 10Y gilt
    "EA": {"policy": "ECBDFR", "market": "ECBDFR", "cpi": ("fred_index", "CP0000EZ19M086NEST"),
           "curve": {"10": "IRLTLT01DEM156N"}},          # ECB DFR + euro-area HICP + 10Y bund
    "DE": {"policy": "ECBDFR", "market": "ECBDFR", "cpi": ("fred_index", "CP0000DEM086NEST"),
           "curve": {"10": "IRLTLT01DEM156N"}},          # ECB DFR + German HICP + 10Y bund
    "JP": {"policy": "IRSTCI01JPM156N", "market": "IRSTCI01JPM156N",
           "cpi": ("fred_index", "JPNCPIALLMINMEI"),
           "curve": {"10": "IRLTLT01JPM156N"}},          # call rate + 10Y JGB
    "CA": {"policy": "IRSTCB01CAM156N", "market": "IRSTCB01CAM156N",
           "cpi": ("fred_index", "CANCPIALLMINMEI"),
           "curve": {"10": "IRLTLT01CAM156N"}},          # policy + 10Y GoC
}


def splice_policy(parts) -> pd.DataFrame:
    """Join consecutive policy-rate series into one [date, rate] frame. Where
    two series overlap the LATER one wins, so the fed funds target hands over
    to the target-range upper bound on its first day."""
    frames = []
    for k, df in enumerate(parts):
        f = df.rename(columns={"value": "rate"})[["date", "rate"]].copy()
        f["date"] = pd.to_datetime(f["date"])
        f["_order"] = k
        frames.append(f)
    out = pd.concat(frames).sort_values(["date", "_order"])
    out = out.drop_duplicates("date", keep="last").drop(columns="_order")
    return out.reset_index(drop=True)


_BOE_CSV = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
            "?csv.x=yes&Datefrom={start}&Dateto={end}&SeriesCodes={code}"
            "&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")


def _boe_obs(code: str, start: str, end: str) -> pd.DataFrame:
    """One Bank of England database series as [date, value] (public CSV)."""
    import io
    import urllib.request
    fmt = lambda d: pd.Timestamp(d).strftime("%d/%b/%Y")  # noqa: E731
    url = _BOE_CSV.format(start=fmt(start), end=fmt(end), code=code)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ratewalk research)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode()
    df = pd.read_csv(io.StringIO(raw))
    if code not in df.columns:
        raise RuntimeError(f"BoE database returned no column {code}")
    df = df.rename(columns={"DATE": "date", code: "value"})
    df["date"] = pd.to_datetime(df["date"], format="%d %b %Y")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"])[["date", "value"]].reset_index(drop=True)


def _policy_obs(spec, key: str, start: str, end: str) -> pd.DataFrame:
    """Resolve a policy-rate spec from _FRED_SERIES to a [date, rate] frame."""
    if isinstance(spec, str):
        return _fred_obs(spec, key, start, end).rename(columns={"value": "rate"})
    kind, arg = spec
    if kind == "fred_splice":
        return splice_policy([_fred_obs(sid, key, start, end) for sid in arg])
    if kind == "boe":
        return _boe_obs(arg, start, end).rename(columns={"value": "rate"})
    raise ValueError(f"unknown policy spec {spec!r}")


_ONS_CSV = ("https://www.ons.gov.uk/generator?format=csv"
            "&uri=/economy/inflationandpriceindices/timeseries/{cdid}/mm23")


def release_after(month_start) -> pd.Series:
    """Conservative publication date for a monthly print: the 28th of the
    following month (ONS and Eurostat publish earlier in the month)."""
    d = pd.to_datetime(month_start)
    return d + pd.offsets.MonthBegin(1) + pd.Timedelta(days=27)


def parse_ons_csv(text: str) -> pd.DataFrame:
    """Monthly rows ("2026 OCT","3.6") of an ONS time-series CSV as [date, value]."""
    import csv
    import io
    rows = []
    for rec in csv.reader(io.StringIO(text)):
        if len(rec) == 2 and len(rec[0]) == 8 and rec[0][:4].isdigit() and rec[0][5:].isalpha():
            try:
                rows.append((pd.to_datetime(rec[0], format="%Y %b"), float(rec[1])))
            except ValueError:
                continue
    if not rows:
        raise RuntimeError("ONS CSV had no monthly rows")
    return pd.DataFrame(rows, columns=["date", "value"]).sort_values("date").reset_index(drop=True)


def _ons_obs(cdid: str) -> pd.DataFrame:
    import urllib.request
    req = urllib.request.Request(_ONS_CSV.format(cdid=cdid.lower()),
                                 headers={"User-Agent": "Mozilla/5.0 (ratewalk research)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return parse_ons_csv(resp.read().decode("utf-8", "replace"))


def yoy_within_vintage(index: pd.DataFrame) -> pd.DataFrame:
    """[date, value] index from ONE vintage -> [date, cpi_yoy, release_date]."""
    x = index.sort_values("date").set_index("date")["value"]
    x = x.asfreq("MS")
    yoy = (x / x.shift(12) - 1.0) * 100.0
    out = yoy.dropna().rename("cpi_yoy").reset_index()
    out["release_date"] = release_after(out["date"])
    return out


def _cpi_obs(spec, key: str, start: str, end: str, cpi_vintage: bool):
    """Resolve a CPI spec to ([date, cpi_yoy, release_date], mode)."""
    if isinstance(spec, tuple):
        kind, arg = spec
        if kind == "ons":
            df = _ons_obs(arg)
            df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
            df = df.rename(columns={"value": "cpi_yoy"}).reset_index(drop=True)
            df["release_date"] = release_after(df["date"])
            return df[["date", "cpi_yoy", "release_date"]], "ons_published_rate"
        if kind == "fred_index":
            return yoy_within_vintage(_fred_obs(arg, key, start, end)), "current_vintage_lagged"
        raise ValueError(f"unknown cpi spec {spec!r}")
    if cpi_vintage:
        try:
            raw = _fred_obs_vintage(spec, key, start, end).sort_values("date").reset_index(drop=True)
            raw["cpi_yoy"] = (raw["value"] / raw["value"].shift(12) - 1.0) * 100.0
            df = raw.dropna(subset=["cpi_yoy"])[["date", "cpi_yoy", "release_date"]].reset_index(drop=True)
            return df, "alfred_vintage"
        except Exception as exc:  # noqa: BLE001
            obs.event(channel="data", kind="fred.vintage_fallback", level="WARNING", err=str(exc))
    return yoy_within_vintage(_fred_obs(spec, key, start, end)), "current_vintage_lagged"


_FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from a local .env (repo root) into os.environ if
    not already set. Lets RateWalk pick up FRED_API_KEY the same way the other
    repos do, without exporting it globally."""
    import os
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:                       # skip empty placeholders (don't shadow real env)
            os.environ.setdefault(k.strip(), v)


def _fred_obs(series_id: str, key: str, start: str, end: str) -> pd.DataFrame:
    """Fetch one FRED series as a [date, value] DataFrame. Missing values ('.')
    are dropped. Raises on HTTP / key errors so callers can fall back."""
    import json
    import urllib.parse
    import urllib.request
    qs = urllib.parse.urlencode({
        "series_id": series_id, "api_key": key, "file_type": "json",
        "observation_start": start, "observation_end": end,
    })
    with urllib.request.urlopen(f"{_FRED_BASE}?{qs}", timeout=30) as resp:
        payload = json.loads(resp.read().decode())
    obs_rows = payload.get("observations", [])
    if not obs_rows:
        raise RuntimeError(f"FRED returned no observations for {series_id}")
    df = pd.DataFrame(obs_rows)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"]).reset_index(drop=True)


def _fred_obs_vintage(series_id: str, key: str, start: str, end: str) -> pd.DataFrame:
    """ALFRED point-in-time fetch: each observation's INITIAL release value and
    its real first-publication date.

    Uses output_type=4 (initial release only) over the full realtime window, so
    `realtime_start` is the date the value was first published. This is the
    rigorous no-look-ahead CPI: it uses the number as it was known then, before
    any revision, dated by its actual release. Raises on failure so the caller
    can fall back to the revised series with an approximate release lag.
    """
    import json
    import urllib.parse
    import urllib.request
    qs = urllib.parse.urlencode({
        "series_id": series_id, "api_key": key, "file_type": "json",
        "output_type": 4, "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
        "observation_start": start, "observation_end": end,
    })
    with urllib.request.urlopen(f"{_FRED_BASE}?{qs}", timeout=40) as resp:
        payload = json.loads(resp.read().decode())
    rows = payload.get("observations", [])
    if not rows:
        raise RuntimeError(f"ALFRED returned no vintage observations for {series_id}")
    df = pd.DataFrame(rows)[["date", "value", "realtime_start"]]
    df["date"] = pd.to_datetime(df["date"])
    df["release_date"] = pd.to_datetime(df["realtime_start"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"]).drop(columns=["realtime_start"])
    # Keep the earliest (initial) release per observation date.
    return df.sort_values("release_date").drop_duplicates("date", keep="first").reset_index(drop=True)


def _load_fred(country: str, start: str, end: str, cpi_vintage: bool = True,
               policy_rate: str = "policy") -> MacroData:
    """Live FRED pull. Raises if no key / no network / unmapped country so
    callers can fall back to synthetic.

    Point-in-time note: every CPI print carries the date it became public, and
    regimes are aligned on that date, so no forecast uses a print before its
    release. US CPI is the ALFRED first release; UK CPI is the ONS published
    rate (never revised); HICP comes from its current vintage, year over year
    within that vintage.
    """
    import os
    _load_dotenv()
    key = os.getenv("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not set")
    if country not in _FRED_SERIES:
        raise RuntimeError(f"no FRED series map for country={country}")
    smap = _FRED_SERIES[country]

    # Policy rate (daily): the rate the central bank sets, or a market rate.
    if policy_rate not in ("policy", "market"):
        raise ValueError(f"policy_rate must be 'policy' or 'market', got {policy_rate!r}")
    policy = _policy_obs(smap[policy_rate], key, start, end)
    policy = policy[policy["date"] <= pd.Timestamp(end)].reset_index(drop=True)
    obs.event(channel="data", kind="fred.policy", series=str(smap[policy_rate]),
              which=policy_rate, n=len(policy))

    # CPI year over year, as known at the time, on one index base (see the
    # spec notes above _FRED_SERIES).
    cpi_df, cpi_mode = _cpi_obs(smap["cpi"], key, start, end, cpi_vintage)
    obs.event(channel="data", kind="fred.cpi", mode=cpi_mode, n=len(cpi_df))

    # Yield curve: pull each available tenor, merge on date. Missing series are
    # skipped (non-US sovereigns may not have every tenor on FRED).
    curve = None
    for tenor, sid in smap.get("curve", {}).items():
        try:
            s = _fred_obs(sid, key, start, end).rename(columns={"value": tenor})
        except Exception as exc:  # noqa: BLE001
            obs.event(channel="data", kind="fred.curve_skip", level="WARNING",
                      tenor=tenor, series=sid, err=str(exc))
            continue
        curve = s if curve is None else pd.merge(curve, s, on="date", how="outer")

    # Ensure a short-end anchor: if the curve has no sub-1y tenor (true for
    # non-US, where FRED only carries a 10Y yield), use the policy rate as the
    # short anchor so the curve mapping has at least two points to interpolate.
    have_short = curve is not None and any(float(c) <= 0.5 for c in curve.columns if c != "date")
    if not have_short:
        short = policy.rename(columns={"rate": "0.25"})
        curve = short if curve is None else pd.merge(short, curve, on="date", how="outer")

    if curve is None or curve.shape[1] < 3:
        raise RuntimeError(f"insufficient curve data for {country} "
                           f"(need >=2 tenors; FRED non-US coverage is sparse)")
    curve = curve.sort_values("date").ffill().dropna().reset_index(drop=True)
    obs.event(channel="data", kind="fred.curve",
              tenors=[c for c in curve.columns if c != "date"], n=len(curve))

    return MacroData(policy_rate=policy, cpi_yoy=cpi_df, curve=curve, source="fred")


# ── Synthetic provider (deterministic, offline) ────────────────────────────

def _country_offset(country: str) -> int:
    """Deterministic per-country seed offset (built-in hash() is randomized
    across processes, which would break reproducibility)."""
    h = hashlib.sha256(country.encode()).hexdigest()
    return int(h[:6], 16) % 10000


def _load_synthetic(country: str, start: str, end: str, seed: int) -> MacroData:
    """Generate realistic-looking policy-rate cycles, CPI, and a curve.

    The policy rate follows hiking/cutting *cycles* (persistent runs) rather
    than i.i.d. noise, so the estimated Markov chain has the momentum a real
    rate series has. It mean-reverts toward a neutral level so it never gets
    stuck at the zero floor. CPI co-moves with the rate with a lag. The curve
    is the policy rate plus a term premium plus level/slope wiggle.
    """
    rng = np.random.default_rng(seed + _country_offset(country))
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    # Policy rate: regime-switching cycles around a neutral level. Direction
    # persists; the central bank moves in 25 bps steps at ~monthly cadence,
    # with a gentle pull back toward neutral so it cycles instead of drifting.
    neutral = 3.5
    rate = np.zeros(n)
    level = 4.0
    direction = 1           # -1 cut, 0 hold, +1 hike
    steps_to_next_move = 21
    for i in range(n):
        if i and steps_to_next_move <= 0:
            # Bias the regime toward closing the gap to neutral (mean reversion).
            gap = level - neutral
            p_hike = float(np.clip(0.45 - 0.06 * gap, 0.1, 0.8))
            p_cut = float(np.clip(0.45 + 0.06 * gap, 0.1, 0.8))
            p_hold = max(1.0 - p_hike - p_cut, 0.05)
            tot = p_hike + p_cut + p_hold
            direction = rng.choice([1, -1, 0], p=[p_hike / tot, p_cut / tot, p_hold / tot])
            move = direction * rng.choice([0, 25, 25, 50]) / 100.0
            level = float(np.clip(level + move, 0.25, 9.0))
            steps_to_next_move = int(rng.integers(15, 35))
        steps_to_next_move -= 1
        rate[i] = level
    policy = pd.DataFrame({"date": dates, "rate": rate})

    # CPI YoY: mean-reverting around 2.5%, pushed by lagged rate gaps and
    # occasional inflation surges. Monthly. Released ~2 weeks after month end.
    months = pd.date_range(start=start, end=end, freq="ME")
    m = len(months)
    cpi = np.zeros(m)
    c = 2.5
    for j in range(m):
        rate_at = rate[min(int(j * n / max(m, 1)), n - 1)]
        pull = 0.05 * (rate_at - 4.0)
        shock = rng.standard_t(4) * 0.4
        surge = 3.0 if rng.random() < 0.01 else 0.0
        c = float(np.clip(0.9 * c + 0.1 * (2.5 - pull) + shock + surge, -2.0, 12.0))
        cpi[j] = c
    release = months + pd.Timedelta(days=14)   # publication lag
    cpi_df = pd.DataFrame({"date": months, "cpi_yoy": cpi, "release_date": release})

    # Curve: par yields = policy rate + term premium(tenor) + slope wiggle.
    tenors = [0.25, 1, 2, 3, 5, 7, 10, 20, 30]
    term_premium = {t: 0.15 * np.log1p(t) for t in tenors}
    curve = {"date": dates}
    slope_noise = np.cumsum(rng.standard_normal(n)) * 0.01
    for t in tenors:
        tp = term_premium[t]
        curve[str(t)] = rate + tp + slope_noise * (t / 10.0) \
            + rng.standard_normal(n) * 0.02
    curve_df = pd.DataFrame(curve)

    return MacroData(policy_rate=policy, cpi_yoy=cpi_df, curve=curve_df,
                     source="synthetic")
