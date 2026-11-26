"""
Step 1 - build one long table (one row = one item on one day) for store CA_1.

M5 comes in "wide" format: one row per item and one column per day (d_1 ... d_1941).
Models need "long" format so I melt it, then join the calendar and the prices.
"""
import pandas as pd
import numpy as np
from config import RAW, PROC, STORE, START_DAY

PROC.mkdir(parents=True, exist_ok=True)

print("reading sales...")
sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
sales = sales[sales.store_id == STORE].copy()
print("items in store:", len(sales))

id_cols = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
day_cols = [c for c in sales.columns if c.startswith("d_") and int(c[2:]) >= START_DAY]
sales = sales[id_cols + day_cols]

df = sales.melt(id_vars=id_cols, var_name="d", value_name="sales")
df["d_num"] = df["d"].str[2:].astype(int)

print("joining calendar...")
cal = pd.read_csv(RAW / "calendar.csv", parse_dates=["date"])
# the version of calendar.csv I downloaded has no "d" column -> row 1 is d_1
if "d" not in cal.columns:
    cal["d"] = "d_" + (cal.index + 1).astype(str)
cal = cal[["d", "date", "wm_yr_wk", "wday", "month", "year",
           "event_name_1", "event_type_1", "snap_CA"]]
df = df.merge(cal, on="d", how="left")

print("joining prices...")
prices = pd.read_csv(RAW / "sell_prices.csv")
prices = prices[prices.store_id == STORE]
df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

# no price = the item was not on the shelf yet (not launched).
# those rows are not real zeros so I drop them, otherwise the model learns
# "lots of zeros" for new items
before = len(df)
df = df[df.sell_price.notna()].copy()
print(f"dropped {before - len(df)} rows with no price (item not sold yet)")

# smaller dtypes, the table is a few million rows
for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id",
          "event_name_1", "event_type_1"]:
    df[c] = df[c].astype("category")
df["sales"] = df["sales"].astype(np.float32)
df["sell_price"] = df["sell_price"].astype(np.float32)
df = df.drop(columns=["d"]).sort_values(["item_id", "d_num"]).reset_index(drop=True)

df.to_parquet(PROC / "ca1_long.parquet", index=False)
print(df.shape)
print(df.head())
