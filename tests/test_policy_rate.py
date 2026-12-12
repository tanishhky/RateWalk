"""The policy-rate series is the rate the central bank sets, spliced correctly."""
import pandas as pd

from ratewalk.data.sources import splice_policy, _FRED_SERIES


def test_target_splice_hands_over_on_the_first_range_day():
    old = pd.DataFrame({"date": pd.to_datetime(["2008-12-14", "2008-12-15", "2008-12-16"]),
                        "value": [1.0, 1.0, 1.0]})        # DFEDTAR (discontinued after 12-15)
    new = pd.DataFrame({"date": pd.to_datetime(["2008-12-16", "2008-12-17"]),
                        "value": [0.25, 0.25]})           # DFEDTARU from 12-16
    out = splice_policy([old, new])
    assert out["date"].is_monotonic_increasing and out["date"].is_unique
    assert out.set_index("date").loc["2008-12-15", "rate"] == 1.0
    assert out.set_index("date").loc["2008-12-16", "rate"] == 0.25   # later series wins


def test_default_policy_series_are_decisions_not_market_rates():
    assert _FRED_SERIES["US"]["policy"] == ("fred_splice", ("DFEDTAR", "DFEDTARU"))
    assert _FRED_SERIES["GB"]["policy"] == ("boe", "IUDBEDR")
    assert _FRED_SERIES["DE"]["policy"] == "ECBDFR"
    assert _FRED_SERIES["US"]["market"] == "DFF"


def test_cpi_specs_avoid_cross_vintage_rebasing():
    """OECD MEI vintages start in 2011 and were re-based in 2014, so
    cross-vintage year-over-year ratios fell ~10%. UK and euro-area CPI must
    come from a single-base source."""
    from ratewalk.data.sources import _FRED_SERIES
    assert _FRED_SERIES["GB"]["cpi"] == ("ons", "D7G7")
    assert _FRED_SERIES["EA"]["cpi"][0] == "fred_index"
    assert _FRED_SERIES["US"]["cpi"] == "CPIAUCSL"


def test_yoy_within_vintage_is_base_invariant_and_lagged():
    import numpy as np
    import pandas as pd
    from ratewalk.data.sources import yoy_within_vintage
    d = pd.date_range("2010-01-01", periods=36, freq="MS")
    idx = pd.DataFrame({"date": d, "value": 100 * 1.02 ** (np.arange(36) / 12)})
    a = yoy_within_vintage(idx)
    b = yoy_within_vintage(idx.assign(value=idx["value"] * 0.87))   # same data, new base
    assert np.allclose(a["cpi_yoy"], 2.0) and np.allclose(a["cpi_yoy"], b["cpi_yoy"])
    first = a.iloc[0]
    assert first["date"] == pd.Timestamp("2011-01-01")
    assert first["release_date"] == pd.Timestamp("2011-02-28")      # 28th of the next month


def test_parse_ons_csv_reads_monthly_rows_only():
    from ratewalk.data.sources import parse_ons_csv
    text = ('"Title","CPI ANNUAL RATE"\n"CDID","D7G7"\n"1989","5.2"\n'
            '"1989 Q1","4.9"\n"2026 SEP","3.5"\n"2026 OCT","3.6"\n')
    df = parse_ons_csv(text)
    assert list(df["value"]) == [3.5, 3.6]
    assert str(df["date"].iloc[-1].date()) == "2026-10-01"
