"""Runs the whole analysis on a small made-up country, so no download is needed."""
import json

import numpy as np
import pandas as pd
import pytest

import risk_score as rs


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 2400
    county = np.repeat(np.arange(1, 61), 40)
    fips = [f"{1 + c % 12:02d}{c:03d}{100 + i % 40:06d}" for i, c in enumerate(county)]
    need = rng.normal(size=n)
    svi = pd.DataFrame({"FIPS": [f.lstrip("0") for f in fips], "ST_ABBR": [f"S{f[:2]}" for f in fips], "COUNTY": county, "E_TOTPOP": rng.integers(500, 8000, n),
                        "RPL_THEMES": pd.Series(need + rng.normal(size=n)).rank(pct=True)})
    for i, c in enumerate(rs.SOCIAL):
        sign = -1 if c == "E_PCI" else 1
        svi[c] = 20 + sign * need * (4 if i < 5 else 0.5) + rng.normal(size=n) * 3
    svi.loc[5, "EP_POV"] = -999
    svi.loc[7, "E_TOTPOP"] = 0
    places = pd.DataFrame({"TractFIPS": fips})
    for c in rs.CARE:
        places[f"{c}_CrudePrev"] = 40 + need * 3 + rng.normal(size=n) * 2
    life = pd.DataFrame({"Tract ID": fips, "e(0)": 78 - 3 * need + rng.normal(size=n), "se(e(0))": 1.2})
    data = tmp_path / "data"
    data.mkdir()
    svi.to_csv(data / "svi.csv", index=False)
    places.to_csv(data / "places.csv", index=False)
    life.iloc[:2000].to_csv(data / "life_us.csv", index=False)
    life.iloc[2000:2200].to_csv(data / "life_me.csv", index=False)
    life.iloc[2200:2300].to_csv(data / "life_wi.csv", index=False)
    monkeypatch.setattr(rs, "HERE", tmp_path)
    return tmp_path


def test_tract_codes_keep_their_leading_zero():
    assert rs.tract_code(pd.Series(["1001020100", "06001400100", 1001020100.0])).tolist() == ["01001020100", "06001400100", "01001020100"]


def test_join_drops_empty_tracts_and_blanks_missing_values(tiny):
    table = rs.load()
    assert len(table) == 2399
    assert table["EP_POV"].isna().sum() == 1
    assert table["life"].notna().sum() == 2299


def test_no_county_is_in_both_train_and_test(tiny):
    table = rs.load()
    county = table["fips"].str[:5]
    for train, test in rs.GroupKFold(5).split(table, groups=county):
        assert not set(county.iloc[train]) & set(county.iloc[test])


def test_whole_run(tiny):
    rs.main()
    result = json.loads((tiny / "results/results.json").read_text())
    scores = result["test_on_unseen_counties"]
    assert abs(scores["Same guess for everyone"]["r2"]) < 0.05
    assert scores["Gradient boosting, social and care data"]["r2"] > 0.6
    assert result["life_by_risk_tenth"][0] > result["life_by_risk_tenth"][-1] + 5
    assert result["reach"][-1]["model_%"] >= result["reach"][0]["model_%"]
    risks = [g["risk"] for g in result["clusters"]["groups"]]
    assert risks == sorted(risks, reverse=True)
    scored = pd.read_csv(tiny / "results/tract_scores.csv", dtype={"fips": str})
    assert scored["risk"].between(0, 100).all() and scored["fips"].str.len().eq(11).all()
