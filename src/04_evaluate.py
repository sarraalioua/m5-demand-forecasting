"""
Step 4 - compare all models on the 3 backtest folds.
Output: reports/metrics_by_fold.csv, reports/metrics_summary.csv + figures
"""
import numpy as np
import pandas as pd
from config import PROC, FIG, OUT, FOLDS
from metrics import rmsse_scale, revenue_weights, evaluate
import plot_style
from plot_style import COLORS, GREY
import matplotlib.pyplot as plt

MODELS = ["naive", "snaive", "ma28", "autoets", "crostonsba", "lgbm_lag28", "lgbm", "ensemble"]

df = pd.read_parquet(PROC / "ca1_long.parquet")
df["item_id"] = df["item_id"].astype(str)
fc = pd.read_parquet(PROC / "fc_baselines.parquet").merge(
    pd.read_parquet(PROC / "fc_lgbm.parquet"),
    on=["item_id", "d_num", "fold"], how="left")
# simple ensemble: average of the two best models (they make different kinds of errors)
fc["ensemble"] = (fc["lgbm"] + fc["autoets"]) / 2
fc[MODELS] = fc[MODELS].fillna(0)
fc.to_parquet(PROC / "forecasts_all.parquet", index=False)

rows = []
for F in FOLDS:
    train = df[df.d_num < F]
    scale = rmsse_scale(train)
    w = revenue_weights(train, F)
    f = fc[fc.fold == F]
    for m in MODELS:
        r = evaluate(f.rename(columns={m: "forecast"}), scale, w)
        r["model"], r["fold"] = m, F
        rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(OUT / "metrics_by_fold.csv", index=False)
summary = res.groupby("model")[["WRMSSE", "RMSSE (mean)", "WAPE", "MAE", "RMSE", "Bias"]].mean()
summary = summary.loc[MODELS].sort_values("WRMSSE")
summary.round(4).to_csv(OUT / "metrics_summary.csv")
print(summary.round(3))

# ---- figure 1: WRMSSE per fold
piv = res.pivot(index="model", columns="fold", values="WRMSSE").loc[summary.index[::-1]]
fig, ax = plt.subplots(figsize=(8, 4.6))
y = np.arange(len(piv))
for i, F in enumerate(FOLDS):
    ax.barh(y + (i - 1) * 0.27, piv[F], height=0.25, color=COLORS[i], label=f"fold starting d_{F}")
ax.set_yticks(y, piv.index)
ax.set_xlabel("WRMSSE (lower is better)")
ax.set_title("Model comparison on 3 backtest windows of 28 days")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
plt.tight_layout()
plt.savefig(FIG / "wrmsse_by_model.png")

# ---- figure 2: does the ranking change with intermittency?
last_year = df[df.d_num > FOLDS[-1] - 365]
zero_share = (last_year.sales == 0).groupby(last_year.item_id).mean()
fc["zero_bucket"] = pd.cut(fc.item_id.map(zero_share), [0, .25, .5, .75, 1.0001],
                           labels=["<25%", "25-50%", "50-75%", ">75%"], include_lowest=True)
seg = []
for b, g in fc.groupby("zero_bucket", observed=True):
    for m in ["snaive", "autoets", "crostonsba", "lgbm"]:
        seg.append({"bucket": b, "model": m,
                    "WAPE": (g[m] - g.sales).abs().sum() / g.sales.sum()})
seg = pd.DataFrame(seg).pivot(index="bucket", columns="model", values="WAPE")
seg = seg.reindex(["<25%", "25-50%", "50-75%", ">75%"])
seg.round(3).to_csv(OUT / "wape_by_zero_share.csv")
print("\nWAPE by share of zero days:\n", seg.round(3))
fig, ax = plt.subplots(figsize=(8, 4))
for i, m in enumerate(["snaive", "autoets", "crostonsba", "lgbm"]):
    ax.plot(seg.index.astype(str), seg[m], marker="o", color=COLORS[i], label=m)
ax.set_xlabel("share of days with zero sales (item, last year)")
ax.set_ylabel("WAPE")
ax.set_title("Error grows with intermittency, for every model")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "wape_by_intermittency.png")

# ---- figure 3: a few example items on the last fold
F = FOLDS[-1]
examples = ["FOODS_3_090", "HOUSEHOLD_1_118", "HOBBIES_1_008"]
fig, axes = plt.subplots(len(examples), 1, figsize=(10, 8), sharex=True)
for ax, it in zip(axes, examples):
    hist = df[(df.item_id == it) & (df.d_num >= F - 56) & (df.d_num < F + 28)]
    f = fc[(fc.item_id == it) & (fc.fold == F)]
    ax.plot(hist.d_num, hist.sales, color=GREY, label="actual")
    ax.plot(f.d_num, f.lgbm, color=COLORS[0], label="lgbm")
    ax.plot(f.d_num, f.autoets, color=COLORS[1], label="autoets")
    ax.axvline(F, color="black", linestyle="--", linewidth=0.8)
    ax.set_title(it, loc="left", fontsize=9)
axes[0].legend(ncol=3, loc="upper left")
axes[-1].set_xlabel("day number (dashed line = start of forecast)")
plt.tight_layout()
plt.savefig(FIG / "example_items.png")
