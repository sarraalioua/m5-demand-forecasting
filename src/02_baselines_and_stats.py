"""
Step 2 - simple baselines + "classic" statistical models, for each backtest fold.

Baselines (if a fancy model can't beat these, it's useless):
  - naive          : the last observed day repeated 28 times
  - seasonal naive : the last observed week repeated 4 times
  - ma28           : average of the last 28 days
Stats models (statsforecast library, one model fitted per item):
  - AutoETS        : exponential smoothing with weekly seasonality
  - CrostonSBA     : made for intermittent demand (forecasts size of a sale and
                     the interval between sales separately)

Output: data/processed/fc_baselines.parquet
"""
import time
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, CrostonSBA
from config import PROC, FOLDS, HORIZON

df = pd.read_parquet(PROC / "ca1_long.parquet")
df["item_id"] = df["item_id"].astype(str)

all_fc = []
for F in FOLDS:
    t0 = time.time()
    train = df[df.d_num < F]
    test = df[(df.d_num >= F) & (df.d_num < F + HORIZON)][["item_id", "d_num", "sales"]]

    # ---- simple baselines (vectorised with a pivot table: items x days)
    wide = train.pivot(index="item_id", columns="d_num", values="sales")
    last_day = wide.iloc[:, -1]
    last_week = wide.iloc[:, -7:]
    ma28 = wide.iloc[:, -28:].mean(axis=1)

    rows = []
    for h in range(HORIZON):
        d = F + h
        rows.append(pd.DataFrame({
            "item_id": wide.index, "d_num": d,
            "naive": last_day.values,
            # day F+h has the same weekday as day F+h-7*k -> take it from the last week
            "snaive": last_week.iloc[:, h % 7].values,
            "ma28": ma28.values,
        }))
    base = pd.concat(rows)

    # ---- statsforecast models. ds is just the day number (no real dates needed)
    sf_train = train[["item_id", "d_num", "sales"]].rename(
        columns={"item_id": "unique_id", "d_num": "ds", "sales": "y"})
    # items with very little history: AutoETS can't fit them, they keep the ma28 forecast
    n_obs = sf_train.groupby("unique_id").size()
    ok = n_obs[n_obs >= 56].index
    sf = StatsForecast(models=[AutoETS(season_length=7), CrostonSBA()], freq=1, n_jobs=2)
    stat = sf.forecast(df=sf_train[sf_train.unique_id.isin(ok)], h=HORIZON)
    stat = stat.rename(columns={"unique_id": "item_id", "ds": "d_num"})
    stat.columns = [c if c in ("item_id", "d_num") else c.lower() for c in stat.columns]

    fc = test.merge(base, on=["item_id", "d_num"], how="left") \
             .merge(stat, on=["item_id", "d_num"], how="left")
    for c in ["autoets", "crostonsba"]:
        fc[c] = fc[c].fillna(fc["ma28"]).clip(lower=0)   # negative sales make no sense
    fc["fold"] = F
    all_fc.append(fc)
    print(f"fold {F}: done in {time.time() - t0:.0f}s, {len(fc)} rows")

out = pd.concat(all_fc, ignore_index=True)
out.to_parquet(PROC / "fc_baselines.parquet", index=False)
print(out.head())
