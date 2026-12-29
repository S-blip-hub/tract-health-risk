"""Score health risk for every US census tract, then check the score against real life expectancy.

    python risk_score.py            # downloads about 100 MB from CDC, runs in a few minutes

Steps
1. Join three public CDC datasets on the census tract code.
2. Predict life expectancy from social and healthcare-access data, testing only on counties
   the model has never seen.
3. Turn the prediction into a 0-100 risk score.
4. Group tracts with k-means, find unusual ones with DBSCAN and describe each group.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SOURCES = {
    # The national file leaves out Maine and Wisconsin, which CDC publishes separately.
    "life_us": ["https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NVSS/USALEEP/CSV/US_A.CSV"],
    "life_me": ["https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NVSS/USALEEP/CSV/ME_A.CSV"],
    "life_wi": ["https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NVSS/USALEEP/CSV/WI_A.CSV"],
    "places": ["https://data.cdc.gov/api/views/shc3-fzig/rows.csv?accessType=DOWNLOAD"],
    "svi": ["https://svi.cdc.gov/Documents/Data/2018/csv/states/SVI_2018_US.csv",
            "https://svi.cdc.gov/Documents/Data/2018_SVI_Data/CSV/SVI2018_US.csv"],
}
SOCIAL = {
    "EP_POV": "Poverty", "EP_UNEMP": "Unemployment", "E_PCI": "Income per person", "EP_NOHSDP": "No high school diploma",
    "EP_AGE65": "Aged 65 or over", "EP_AGE17": "Aged 17 or under", "EP_DISABL": "Disability", "EP_SNGPNT": "Single-parent homes",
    "EP_LIMENG": "Limited English", "EP_MUNIT": "Large apartment blocks", "EP_MOBILE": "Mobile homes", "EP_CROWD": "Crowded homes",
    "EP_NOVEH": "No vehicle", "EP_GROUPQ": "Group housing", "EP_UNINSUR": "No health insurance",
}
CARE = {
    "CHECKUP": "Yearly check-up", "DENTAL": "Dental visit", "CHOLSCREEN": "Cholesterol screening",
    "MAMMOUSE": "Mammogram", "COLON_SCREEN": "Colon cancer screening", "CSMOKING": "Smoking",
    "BINGE": "Binge drinking", "LPA": "No physical activity", "SLEEP": "Short sleep",
}


def fetch(name: str) -> pd.DataFrame:
    """Download one source, trying each address in turn, and keep a local copy."""
    cached = HERE / "data" / f"{name}.csv"
    if not cached.exists():
        cached.parent.mkdir(exist_ok=True)
        problem = None
        for url in SOURCES[name]:
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                cached.write_bytes(urllib.request.urlopen(request, timeout=600).read())
                break
            except Exception as error:  # noqa: BLE001 - try the next address
                problem = error
        else:
            raise SystemExit(f"could not download {name}: {problem}")
    return pd.read_csv(cached, dtype=str, low_memory=False)


def tract_code(values: pd.Series) -> pd.Series:
    """Census tract codes have 11 digits; spreadsheets often drop the first zero."""
    return values.astype(str).str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True).str.zfill(11)


def life_table() -> pd.DataFrame:
    """Life expectancy at birth (2010-2015) and its standard error for each tract."""
    raw = pd.concat([fetch(n) for n in ("life_us", "life_me", "life_wi")])
    raw.columns = [c.strip() for c in raw.columns]
    out = pd.DataFrame({"fips": tract_code(raw["Tract ID"]), "life": pd.to_numeric(raw["e(0)"], errors="coerce"),
                        "se": pd.to_numeric(raw["se(e(0))"], errors="coerce")})
    return out.dropna(subset=["life"]).drop_duplicates("fips")


def load() -> pd.DataFrame:
    svi, places = fetch("svi"), fetch("places")
    svi["fips"] = tract_code(svi["FIPS"])
    social = svi[["fips", "ST_ABBR", "COUNTY", "E_TOTPOP", "RPL_THEMES", *SOCIAL]].copy()
    for c in ["E_TOTPOP", "RPL_THEMES", *SOCIAL]:
        social[c] = pd.to_numeric(social[c], errors="coerce").replace(-999, np.nan)
    places = places.rename(columns=str.lower)
    care = pd.DataFrame({"fips": tract_code(places["tractfips"])})
    for c in CARE:
        care[c] = pd.to_numeric(places[f"{c.lower()}_crudeprev"], errors="coerce")
    table = social.merge(care, on="fips", how="left").merge(life_table(), on="fips", how="left")
    return table[table["E_TOTPOP"] > 0].reset_index(drop=True)


def test_by_county(table: pd.DataFrame, features: list[str]) -> dict:
    """Five-fold test where every fold holds out whole counties, so neighbours cannot leak."""
    known = table[table["life"].notna()].reset_index(drop=True)
    X, y, groups = known[features], known["life"].to_numpy(), known["fips"].str[:5]
    social_only = [f for f in features if f in SOCIAL]
    models = {
        "Same guess for everyone": None,
        "CDC vulnerability index alone": ("RPL_THEMES", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV())),
        "Linear model": (features, make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))),
        "Gradient boosting, social data only": (social_only, booster()),
        "Gradient boosting, social and care data": (features, booster()),
    }
    scores, best = {}, None
    for name, spec in models.items():
        out = np.zeros(len(y))
        for train, test in GroupKFold(5).split(X, y, groups):
            if spec is None:
                out[test] = y[train].mean()
                continue
            cols, model = spec
            cols = [cols] if isinstance(cols, str) else cols
            model.fit(known.loc[train, cols], y[train])
            out[test] = model.predict(known.loc[test, cols])
        scores[name] = {"r2": round(r2_score(y, out), 3), "mae_years": round(mean_absolute_error(y, out), 2),
                        "rank_correlation": None if spec is None else round(float(pd.Series(out).corr(pd.Series(y), method="spearman")), 3)}
        best = out
    return {"scores": scores, "known": known, "held_out": best}


def booster() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60,
                                         l2_regularization=1.0, random_state=0)


def reach(known: pd.DataFrame, held_out: np.ndarray) -> list[dict]:
    """If a programme can only visit the riskiest x% of tracts, how many of the shortest-lived fifth does it reach?"""
    worst = known["life"] <= known["life"].quantile(0.2)
    order_model = np.argsort(held_out)
    order_svi = np.argsort(-known["RPL_THEMES"].fillna(0).to_numpy())
    rows = []
    for share in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        n = int(share * len(known))
        rows.append({"visited_%": round(100 * share), "model_%": round(100 * worst.iloc[order_model[:n]].sum() / worst.sum(), 1),
                     "svi_%": round(100 * worst.iloc[order_svi[:n]].sum() / worst.sum(), 1)})
    return rows


def groups(table: pd.DataFrame, features: list[str]) -> tuple[dict, np.ndarray]:
    """K-means groups on the main components, plus DBSCAN to flag tracts that fit no group."""
    Z = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(table[features].clip(
        lower=table[features].quantile(0.005), upper=table[features].quantile(0.995), axis=1))
    pca = PCA(0.8, random_state=0).fit(Z)
    P = pca.transform(Z)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(P), min(8000, len(P)), replace=False)
    tried = {}
    for k in range(3, 9):
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(P)
        tried[k] = round(float(silhouette_score(P[sample], labels[sample])), 3)
    k = max((k for k in tried if k >= 4), key=tried.get)
    labels = KMeans(k, n_init=20, random_state=0).fit_predict(P)
    near = NearestNeighbors(n_neighbors=20).fit(P[sample]).kneighbors(P[sample])[0][:, -1]
    eps = float(np.quantile(near, 0.97))
    noise = DBSCAN(eps=eps, min_samples=20).fit_predict(P[sample]) == -1
    profile = []
    for g in range(k):
        rows = table[labels == g]
        z = Z[labels == g].mean(0)
        top = np.argsort(-np.abs(z))[:4]
        names = {**SOCIAL, **CARE}
        profile.append({"tracts": int(len(rows)), "people_m": round(float(rows["E_TOTPOP"].sum()) / 1e6, 1),
                        "risk": round(float(rows["risk"].mean()), 1), "life": round(float(rows["life"].mean()), 1),
                        "stands_out": [f"{names[features[i]]} {'high' if z[i] > 0 else 'low'} ({z[i]:+.1f})" for i in top]})
    order = np.argsort([-p["risk"] for p in profile])
    relabel = {int(old): new for new, old in enumerate(order)}
    return ({"k": k, "silhouette": tried, "components": int(pca.n_components_),
             "variance_kept_%": round(100 * float(pca.explained_variance_ratio_.sum()), 1),
             "groups": [profile[i] for i in order], "unusual_share_%": round(100 * float(noise.mean()), 1)},
            np.array([relabel[int(x)] for x in labels]))


def main() -> None:
    start = time.time()
    table = load()
    features = [*SOCIAL, *CARE]
    tested = test_by_county(table, features)
    known = tested["known"]
    print(json.dumps(tested["scores"], indent=1), flush=True)

    model = booster().fit(known[features], known["life"])
    table["predicted_life"] = model.predict(table[features])
    table["risk"] = 100 * (1 - table["predicted_life"].rank(pct=True))
    sample = known.sample(min(8000, len(known)), random_state=0)
    weight = permutation_importance(model, sample[features], sample["life"], n_repeats=5, random_state=0)
    names = {**SOCIAL, **CARE}
    drivers = sorted(({"feature": names[f], "importance": round(float(v), 4),
                       "direction": "shorter" if known[f].corr(known["life"]) < 0 else "longer"}
                      for f, v in zip(features, weight.importances_mean)), key=lambda d: -d["importance"])

    clusters, table["group"] = groups(table, features)
    held = pd.DataFrame({"risk": 100 * (1 - pd.Series(tested["held_out"]).rank(pct=True)), "life": known["life"]})
    deciles = held.groupby(np.minimum((held["risk"] // 10).astype(int), 9))["life"].mean().round(2).tolist()
    states = table.groupby("ST_ABBR").apply(lambda d: pd.Series({
        "risk": np.average(d["risk"], weights=d["E_TOTPOP"]), "people_m": d["E_TOTPOP"].sum() / 1e6}), include_groups=False).sort_values("risk", ascending=False)

    result = {
        "tracts": int(len(table)), "people_m": round(float(table["E_TOTPOP"].sum()) / 1e6, 1), "states": int(table["ST_ABBR"].nunique()),
        "tracts_with_life_expectancy": int(len(known)), "counties": int(known["fips"].str[:5].nunique()),
        "life_expectancy_range": [round(float(known["life"].quantile(q)), 1) for q in (0.01, 0.5, 0.99)],
        "typical_measurement_error_years": round(float(known["se"].median()), 2),
        "test_on_unseen_counties": tested["scores"], "life_by_risk_tenth": deciles, "reach": reach(known, tested["held_out"]),
        "drivers": drivers, "clusters": clusters,
        "states_highest": [[s, round(r.risk, 1)] for s, r in states.head(8).iterrows()],
        "states_lowest": [[s, round(r.risk, 1)] for s, r in states.tail(8).iterrows()],
        "minutes": round((time.time() - start) / 60, 1),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2), "utf-8")
    table[["fips", "ST_ABBR", "COUNTY", "E_TOTPOP", "risk", "predicted_life", "life", "group"]].round(2).to_csv(out / "tract_scores.csv", index=False)
    print("RESULT_START" + json.dumps(result, separators=(",", ":")) + "RESULT_END", flush=True)


if __name__ == "__main__":
    sys.exit(main())
