"""
Step 6 - so what? Turning forecasts into stock decisions.

A better WRMSSE is nice, but a store manager cares about: how much stock do I
hold, and how often is the shelf empty? So I simulate a simple replenishment
policy on the last test window (d_1914 -> d_1941, 4 weeks) for every item.

Policy (periodic review, "order-up-to"):
  - every week, before the store opens, order enough to reach the level
        S = forecast of the week's demand + z * sigma
    sigma = typical size of this model's weekly error for this item,
            measured on the 2 earlier folds (so the test fold is not used)
  - delivery is overnight (lead time 0)  -> simplification
  - demand that can't be served is lost (customer leaves)

A better model has smaller errors -> smaller sigma -> needs less safety stock
for the same service level. That's the whole point.

Costs (assumptions, they are in the README):
  - holding cost: 25% of the item price per year (capital, space, losses)
  - lost sale  : 30% of the item price (the margin we don't make)

Output: reports/inventory_results.csv, reports/inventory_summary.csv + figure
"""
import numpy as np
import pandas as pd
from config import PROC, OUT, FIG, FOLDS
import plot_style
from plot_style import COLORS
import matplotlib.pyplot as plt

HOLDING_RATE_YEAR = 0.25
MARGIN = 0.30
Z_GRID = np.round(np.arange(0, 5.01, 0.25), 2)
MODELS = ["snaive", "ma28", "autoets", "lgbm", "ensemble"]
TEST = FOLDS[-1]
TARGET_FILL = 0.95

df = pd.read_parquet(PROC / "ca1_long.parquet")
df["item_id"] = df["item_id"].astype(str)
fc = pd.read_parquet(PROC / "forecasts_all.parquet")
fc["week"] = (fc.d_num - fc.fold) // 7

# ---- sigma per item and model, from the weekly errors of the 2 earlier folds
past = fc[fc.fold < TEST]
wk = past.groupby(["item_id", "fold", "week"])[["sales"] + MODELS].sum()
sigma = {}
for m in MODELS:
    err = wk[m] - wk["sales"]
    s = np.sqrt((err ** 2).groupby("item_id").mean())   # RMSE of the weekly forecast
    sigma[m] = s.clip(lower=0.5)                         # only 8 weeks of errors -> avoid sigma = 0

# ---- matrices items x days for the test window
test = fc[fc.fold == TEST].merge(df[["item_id", "d_num", "sell_price"]], on=["item_id", "d_num"])
items = sorted(test.item_id.unique())
demand = test.pivot(index="item_id", columns="d_num", values="sales").loc[items].values
price = test.pivot(index="item_id", columns="d_num", values="sell_price").loc[items].values
h_daily = HOLDING_RATE_YEAR / 365


def simulate(fcast, sig, z):
    n_items, n_days = demand.shape
    inv = np.zeros(n_items)
    sold = lost = hold = inv_value = 0.0
    for t in range(n_days):
        if t % 7 == 0:                                    # weekly order
            week_fc = fcast[:, t:t + 7].sum(axis=1)
            S = np.ceil(week_fc + z * sig)
            inv = np.maximum(inv, S)                      # order S - inv if positive
        d = demand[:, t]
        s = np.minimum(inv, d)
        inv = inv - s
        sold += (s).sum()
        lost += ((d - s) * price[:, t] * MARGIN).sum()
        hold += (inv * price[:, t] * h_daily).sum()
        inv_value += (inv * price[:, t]).sum()
    return {"fill_rate": sold / demand.sum(), "lost_margin": lost, "holding_cost": hold,
            "total_cost": lost + hold, "avg_inventory_value": inv_value / n_days}


rows = []
for m in MODELS:
    fcast = test.pivot(index="item_id", columns="d_num", values=m).loc[items].values
    sig = sigma[m].reindex(items).fillna(sigma[m].median()).values
    for z in Z_GRID:
        r = simulate(fcast, sig, z)
        r.update(model=m, z=z)
        rows.append(r)
res = pd.DataFrame(rows)
res.round(4).to_csv(OUT / "inventory_results.csv", index=False)

# ---- summary: (a) stock needed for 95% fill rate, (b) best z by total cost
summary = []
for m, g in res.groupby("model"):
    g = g.sort_values("fill_rate")
    inv95 = np.interp(TARGET_FILL, g.fill_rate, g.avg_inventory_value) \
        if g.fill_rate.max() >= TARGET_FILL else np.nan
    best = g.loc[g.total_cost.idxmin()]
    summary.append({"model": m, "avg_inventory_value_at_95pct_fill": inv95,
                    "best_z": best.z, "fill_rate_at_best_z": best.fill_rate,
                    "total_cost_at_best_z": best.total_cost})
summary = pd.DataFrame(summary).set_index("model").loc[MODELS]
ref = summary.loc["snaive"]
summary["inventory_vs_snaive_%"] = 100 * (summary.avg_inventory_value_at_95pct_fill
                                          / ref.avg_inventory_value_at_95pct_fill - 1)
summary["cost_vs_snaive_%"] = 100 * (summary.total_cost_at_best_z / ref.total_cost_at_best_z - 1)
summary.round(3).to_csv(OUT / "inventory_summary.csv")
pd.set_option("display.width", 200)
print(summary.round(3))

# ---- figure: trade-off curve
fig, ax = plt.subplots(figsize=(8, 5))
for i, m in enumerate(MODELS):
    g = res[res.model == m].sort_values("z")
    ax.plot(g.avg_inventory_value, 100 * g.fill_rate, marker="o", markersize=4,
            color=COLORS[i], label=m)
ax.axhline(100 * TARGET_FILL, color="black", linestyle="--", linewidth=0.8)
ax.text(ax.get_xlim()[0], 100 * TARGET_FILL + 0.3, " 95% target", fontsize=8)
ax.set_xlabel("average stock on hand ($, store CA_1)")
ax.set_ylabel("fill rate (% of demand served)")
ax.set_title("Stock vs service, test window (each dot = one safety factor z)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "inventory_tradeoff.png")

# ---- sensitivity: do the conclusions depend on my cost assumptions?
# lost margin is proportional to MARGIN and holding cost to HOLDING_RATE_YEAR,
# so I can rescale the simulated costs without re-running the simulation
sens = []
for margin in [0.15, 0.30, 0.50]:
    for hr in [0.10, 0.25, 0.40]:
        cost = res.lost_margin * margin / MARGIN + res.holding_cost * hr / HOLDING_RATE_YEAR
        best = res.assign(cost=cost).groupby("model").cost.min()
        sens.append({"margin": margin, "holding_rate": hr,
                     "ranking": " < ".join(best.sort_values().index)})
sens = pd.DataFrame(sens)
sens.to_csv(OUT / "inventory_cost_sensitivity.csv", index=False)
print("\ncost ranking under other assumptions (cheapest first):")
print(sens.to_string(index=False))

# ---- why does the ensemble (best WRMSSE) need more stock than lgbm?
# check: is the sigma measured on folds 1-2 a good guide to the error on the test window?
test_week = test.assign(week=(test.d_num - TEST) // 7).groupby(["item_id", "week"])[["sales"] + MODELS].sum()
print("\ncorrelation between an item's sigma (folds 1-2) and its weekly RMSE on the test window:")
for m in MODELS:
    test_rmse = np.sqrt(((test_week[m] - test_week.sales) ** 2).groupby("item_id").mean())
    print(f"  {m:9s} {np.corrcoef(sigma[m].reindex(test_rmse.index), test_rmse)[0, 1]:.3f}")
