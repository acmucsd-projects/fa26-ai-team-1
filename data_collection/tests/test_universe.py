import pandas as pd

from src.universe import apply_gics_overrides, in_spells, it_spells


def test_in_spells_keeps_only_events_inside_a_spell_of_the_same_cik():
    spells = pd.DataFrame({"cik": [1, 1, 2],
                           "start_date": pd.to_datetime(["2015-01-01", "2020-01-01", "2015-01-01"]),
                           "end_date": pd.to_datetime(["2018-09-21", "2024-12-31", "2023-03-17"])})
    events = pd.DataFrame({
        "cik": [1, 1, 1, 2, 2, 3],
        # 2019 falls in the gap between the two spells of cik 1 (e.g. left IT, came back)
        "accepted_et": ["2016-05-01 16:05:00-04:00", "2019-05-01 16:05:00-04:00", "2021-05-01 16:05:00-04:00",
                        "2023-03-17 16:30:00-04:00", "2023-04-20 16:30:00-04:00", "2016-05-01 16:05:00-04:00"],
    })
    kept = in_spells(events, spells)
    assert list(kept["accepted_et"].str[:10]) == ["2016-05-01", "2021-05-01", "2023-03-17"]


def test_it_spells_parses_cik_and_dates():
    class FakeDB:
        def raw_sql(self, q, params):
            assert params["sector"] == "45"
            return pd.DataFrame({"permno": [14593], "gvkey": ["001690"], "cik": ["0000320193"],
                                 "company": ["APPLE INC"], "start_date": ["2015-01-01"],
                                 "end_date": ["2024-12-31"]})

    sp = it_spells(FakeDB(), "2015-01-01", "2024-12-31")
    assert sp["cik"].iloc[0] == 320193
    assert sp["start_date"].iloc[0] == pd.Timestamp("2015-01-01")


def test_gics_override_clips_end_and_drops_later_spells():
    spells = pd.DataFrame({
        "ticker": ["V", "V", "AAPL"],
        "start_date": pd.to_datetime(["2022-12-10", "2023-03-25", "2022-12-10"]),
        "end_date": pd.to_datetime(["2023-04-07", "2023-04-07", "2023-04-07"]),
    })
    sp = apply_gics_overrides(spells, {"V": "2023-03-17"})
    assert list(sp["ticker"]) == ["V", "AAPL"]
    assert list(sp["end_date"]) == [pd.Timestamp("2023-03-17"), pd.Timestamp("2023-04-07")]
