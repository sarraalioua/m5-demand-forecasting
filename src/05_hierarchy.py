"""
Step 5 - hierarchy: item -> department -> category -> store.

The store manager doesn't only need item forecasts. Purchasing works by
department, finance wants the store total. Two options:

  bottom-up : forecast every item, then sum. Always "coherent" (the dept numbers
              add up to the store number), but item noise adds up too.
  direct    : fit a model directly on the aggregated series (dept total, store total).
              Aggregated series are smooth, so classic models do well, but the levels
              don't add up anymore -> two teams get two different numbers.

Question: how much accuracy do we lose with bottom-up LightGBM vs direct AutoETS?
Output: reports/hierarchy_rmsse.csv
"""
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS
from config import PROC, OUT, FOLDS, HORIZON

df = pd.read_parquet(PROC / "ca1_long.parquet")
df["item_id"] = df["item_id"].astype(str)
items = df[["item_id", "dept_id", "cat_id"]].drop_duplicates().astype(str)
fc = pd.read_parquet(PROC / "forecasts_all.parquet").merge(items, on="item_id")

LEVELS = {"store": None, "category": "cat_id", "department": "dept_id"}


def agg(d, col, value_cols):
    key = ["d_num"] if col is None else [col, "d_num"]
    a = d.groupby(key, observed=True)[value_cols].sum().reset_index()
    a["series"] = "CA_1" if col is None else a[col].astype(str)
    return a


def rmsse(actual, pred, train_series):
    scale = np.sqrt(np.mean(np.diff(train_series) ** 2))
    return np.sqrt(np.mean((pred - actual) ** 2)) / scale


rows, coherence = [], []
for F in FOLDS:
    train = df[df.d_num < F]
    f = fc[fc.fold == F]
    direct_store = None
    for level, col in LEVELS.items():
        tr = agg(train, col, ["sales"])
        bu = agg(f, col, ["sales", "lgbm", "autoets"])        # bottom-up sums

        sf = StatsForecast(models=[AutoETS(season_length=7)], freq=1)
        d = sf.forecast(df=tr.rename(columns={"series": "unique_id", "d_num": "ds", "sales": "y"})
                        [["unique_id", "ds", "y"]], h=HORIZON)
        d = d.rename(columns={"unique_id": "series", "ds": "d_num", "AutoETS": "direct_ets"})
        bu = bu.merge(d, on=["series", "d_num"])

        for s, g in bu.groupby("series"):
            hist = tr[tr.series == s].sort_values("d_num").sales.values
            for m in ["lgbm", "autoets", "direct_ets"]:
                rows.append({"fold": F, "level": level, "series": s, "method": m,
                             "RMSSE": rmsse(g.sales.values, g[m].values, hist)})

        # coherence check: do the direct department forecasts add up to the direct store forecast?
        if level == "store":
            direct_store = bu.set_index("d_num").direct_ets
        if level == "department":
            dept_sum = bu.groupby("d_num").direct_ets.sum()
            gap = (dept_sum - direct_store).abs().sum() / direct_store.sum()
            coherence.append({"fold": F, "gap_%": 100 * gap})

res = pd.DataFrame(rows)
table = res.groupby(["level", "method"]).RMSSE.mean().unstack()
table = table.rename(columns={"lgbm": "bottom-up LightGBM", "autoets": "bottom-up AutoETS",
                              "direct_ets": "direct AutoETS"})
table = table.loc[["store", "category", "department"]]
table.round(3).to_csv(OUT / "hierarchy_rmsse.csv")
print(table.round(3))
print("\nsum of direct dept forecasts vs direct store forecast, avg abs gap (%):")
print(pd.DataFrame(coherence).round(2))
