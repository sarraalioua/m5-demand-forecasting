"""
Error metrics.

MAPE does not work here (lots of days with 0 sales -> division by zero),
so I use:
- MAE / RMSE  : in units, easy to read but not comparable between items
- WAPE        : sum|error| / sum(actual), a "percentage" that survives zeros
- Bias        : sum(forecast - actual) / sum(actual), >0 = over-forecasting
- RMSSE       : RMSE divided by the RMSE of a naive "yesterday" forecast on the
                training data -> scale free, 1.0 = as good as the naive in-sample.
                This is the metric of the M5 competition.
- WRMSSE      : RMSSE averaged over items, weighted by each item's revenue in the
                last 28 days before the forecast. Expensive/fast movers count more.
                (the official M5 one also averages over 12 aggregation levels,
                here it's only the item level)
"""
import numpy as np
import pandas as pd


def rmsse_scale(train):
    """train = long df with item_id, d_num, sales (only days BEFORE the forecast window).
    returns the denominator of RMSSE for every item"""
    def _scale(s):
        s = s.values
        # M5 rule: start counting from the first non-zero sale
        nz = np.flatnonzero(s)
        if len(nz) == 0:
            return np.nan
        s = s[nz[0]:]
        if len(s) < 2:
            return np.nan
        return np.sqrt(np.mean(np.diff(s) ** 2))
    return train.sort_values("d_num").groupby("item_id", observed=True).sales.apply(_scale)


def revenue_weights(train, fold_start):
    last = train[train.d_num >= fold_start - 28]
    rev = (last.sales * last.sell_price).groupby(last.item_id, observed=True).sum()
    return rev / rev.sum()


def evaluate(fc, scale, weights):
    """fc = df with item_id, sales (actual), forecast"""
    e = fc.forecast - fc.sales
    out = {
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "WAPE": e.abs().sum() / fc.sales.sum(),
        "Bias": e.sum() / fc.sales.sum(),
    }
    per_item = np.sqrt((e ** 2).groupby(fc.item_id, observed=True).mean())
    rmsse = (per_item / scale).replace([np.inf, -np.inf], np.nan).dropna()
    w = weights.reindex(rmsse.index).fillna(0)
    out["RMSSE (mean)"] = rmsse.mean()
    out["WRMSSE"] = (rmsse * w).sum() / w.sum()
    return pd.Series(out)
