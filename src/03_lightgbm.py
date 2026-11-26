"""
Step 3 - global LightGBM models (one model for all 3049 items).

"Global" = instead of one model per item (like ETS), one model learns from all
items at once. It can share patterns (weekends, SNAP, price drops...) between
items, which helps a lot for items with few sales.

The tricky part is forecasting 28 days ahead WITHOUT using data we wouldn't have.
If a feature uses "sales 7 days ago", it's fine for tomorrow, but for day 20 of the
window that value is in the future. Two ways I tried:

  v1 "lgbm_lag28"  : one single model, every lag >= 28 days.
                     simple, but for the first days of the window it ignores the last 4 weeks.
  v2 "lgbm"        : 4 models, one per week of the horizon ("direct" strategy).
                     model for week k only uses lags >= 7*k days.
                     -> week 1 can use last week's sales, week 4 is the same as v1.

v1 was my first attempt, it was barely better than AutoETS -> v2.
Loss = Tweedie: for count data with many zeros and a few big values.

Output: data/processed/fc_lgbm.parquet + feature importance figure
"""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from config import PROC, FIG, FOLDS, HORIZON, SEED
import plot_style
import matplotlib.pyplot as plt

base = pd.read_parquet(PROC / "ca1_long.parquet").sort_values(["item_id", "d_num"]).reset_index(drop=True)

# features that don't depend on the lag
base["dayofmonth"] = base.date.dt.day
base["weekofyear"] = base.date.dt.isocalendar().week.astype(int)
p = base.groupby("item_id", observed=True)["sell_price"]
base["price_rel"] = base.sell_price / p.transform("mean")      # <1 = cheaper than usual
base["price_change_w"] = base.sell_price / p.shift(7) - 1       # vs last week
# note: prices are known in advance (the store decides them), so using the price of
# the forecast day is OK. Same for calendar / SNAP / events.


def add_lag_features(df, L):
    """all sales-based features use data at least L days old (L = multiple of 7)"""
    df = df.copy()
    g = df.groupby("item_id", observed=True)["sales"]
    lags = [L, L + 7, L + 14, L + 21, L + 28]
    for i, lag in enumerate(lags):
        df[f"lag_{i}"] = g.shift(lag)            # named by position, not by days, so v1/v2 share names
    # L is a multiple of 7 -> these lags are all the SAME weekday as the target day
    df["same_wday_mean4"] = df[["lag_0", "lag_1", "lag_2", "lag_3"]].mean(axis=1)

    shifted = g.shift(L)
    sg = shifted.groupby(df["item_id"], observed=True)
    for w in [7, 28, 56]:
        df[f"rmean_{w}"] = sg.transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["rstd_28"] = sg.transform(lambda s: s.rolling(28, min_periods=7).std())
    # share of zero days -> tells the model how intermittent the item is
    df["zero_share_56"] = (shifted == 0).astype(float).groupby(df["item_id"], observed=True) \
        .transform(lambda s: s.rolling(56, min_periods=7).mean())
    return df[df.d_num >= df.d_num.min() + L + 56]


FEATURES = ["item_id", "dept_id", "cat_id",
            "lag_0", "lag_1", "lag_2", "lag_3", "lag_4", "same_wday_mean4",
            "rmean_7", "rmean_28", "rmean_56", "rstd_28", "zero_share_56",
            "wday", "month", "dayofmonth", "weekofyear", "snap_CA",
            "event_name_1", "event_type_1",
            "sell_price", "price_rel", "price_change_w"]
CATS = ["item_id", "dept_id", "cat_id", "event_name_1", "event_type_1"]

PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.03,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": SEED,
    "num_threads": 2,
}


def n_rounds_early_stopping(df):
    """pick the number of trees on the 28 days just before fold 1 (never on the test folds)"""
    F0 = FOLDS[0] - HORIZON
    tr, va = df[df.d_num < F0], df[(df.d_num >= F0) & (df.d_num < FOLDS[0])]
    dtr = lgb.Dataset(tr[FEATURES], tr.sales, categorical_feature=CATS)
    dva = lgb.Dataset(va[FEATURES], va.sales, categorical_feature=CATS, reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=1500, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.best_iteration


def run(L, horizon_days, name):
    """train one model with min lag L and forecast only the days F+h for h in horizon_days"""
    t0 = time.time()
    df = add_lag_features(base, L)
    n = n_rounds_early_stopping(df)
    out, imp = [], []
    for F in FOLDS:
        tr = df[df.d_num < F]
        te = df[df.d_num.isin([F + h for h in horizon_days])]
        model = lgb.train(PARAMS, lgb.Dataset(tr[FEATURES], tr.sales, categorical_feature=CATS),
                          num_boost_round=n)
        fc = te[["item_id", "d_num"]].copy()
        fc[name] = model.predict(te[FEATURES])
        fc["fold"] = F
        out.append(fc)
        imp.append(pd.Series(model.feature_importance("gain"), index=FEATURES))
        if F == FOLDS[-1]:
            model.save_model(str(PROC / f"{name}_L{L}_last_fold.txt"))
    print(f"{name} L={L}: {n} trees, {time.time() - t0:.0f}s")
    return pd.concat(out), pd.concat(imp, axis=1).mean(axis=1)


# v1: single model, lag >= 28, all 28 days
v1, _ = run(28, range(28), "lgbm_lag28")

# v2: one model per week
parts, imps = [], []
for k in range(1, 5):
    fc_k, imp_k = run(7 * k, range(7 * (k - 1), 7 * k), "lgbm")
    parts.append(fc_k)
    imps.append(imp_k)
v2 = pd.concat(parts)

out = v1.merge(v2, on=["item_id", "d_num", "fold"])
out["item_id"] = out["item_id"].astype(str)
out.to_parquet(PROC / "fc_lgbm.parquet", index=False)
print(out.shape)

# importance of the week-1 model (the one that changed the most vs v1)
imp = imps[0] / imps[0].sum()
imp = imp.sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(imp.index, imp.values, color=plot_style.COLORS[0])
ax.set_title("LightGBM feature importance - week 1 model (gain, avg of 3 folds)")
ax.set_xlabel("share of total gain")
plt.tight_layout()
plt.savefig(FIG / "lgbm_feature_importance.png")
print(imp.sort_values(ascending=False).round(3).head(10))
