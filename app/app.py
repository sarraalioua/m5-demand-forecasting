# small app to look at the results
# run from the repo root:  streamlit run app/app.py
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from plot_style import COLORS, GREY  # noqa: E402

st.set_page_config(page_title="M5 demand forecasting - CA_1", layout="wide")


@st.cache_data
def load():
    hist = pd.read_parquet(ROOT / "data/processed/ca1_long.parquet",
                           columns=["item_id", "dept_id", "d_num", "date", "sales", "sell_price"])
    hist["item_id"] = hist["item_id"].astype(str)
    fc = pd.read_parquet(ROOT / "data/processed/forecasts_all.parquet")
    summary = pd.read_csv(ROOT / "reports/metrics_summary.csv", index_col=0)
    inv = pd.read_csv(ROOT / "reports/inventory_results.csv")
    return hist, fc, summary, inv


hist, fc, summary, inv = load()
MODELS = ["snaive", "ma28", "autoets", "crostonsba", "lgbm", "ensemble"]

st.title("Demand forecasting for a Walmart store (M5, store CA_1)")
st.caption("3,049 products, forecast horizon 28 days. Data: M5 competition (Kaggle).")

tab1, tab2, tab3 = st.tabs(["Item explorer", "Model comparison", "Stock simulation"])

with tab1:
    c1, c2, c3 = st.columns([2, 1, 2])
    dept = c1.selectbox("Department", sorted(hist.dept_id.astype(str).unique()), index=2)
    items = sorted(hist[hist.dept_id == dept].item_id.unique())
    item = c1.selectbox("Item", items, index=min(89, len(items) - 1))
    fold = c2.selectbox("Forecast window starts at day", sorted(fc.fold.unique()), index=2)
    models = c3.multiselect("Models", MODELS, default=["lgbm", "autoets", "snaive"])

    h = hist[(hist.item_id == item) & (hist.d_num >= fold - 84) & (hist.d_num < fold + 28)]
    f = fc[(fc.item_id == item) & (fc.fold == fold)]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(h.d_num, h.sales, color=GREY, label="actual sales")
    for i, m in enumerate(models):
        ax.plot(f.d_num, f[m], color=COLORS[MODELS.index(m)], linewidth=2, label=m)
    ax.axvline(fold, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("day number")
    ax.set_ylabel("units")
    ax.legend(ncol=4, fontsize=8)
    st.pyplot(fig)

    rows = []
    for m in models:
        e = f[m] - f.sales
        rows.append({"model": m, "MAE": e.abs().mean(), "forecast total": f[m].sum(),
                     "actual total": f.sales.sum()})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
    st.caption(f"zero-sales days in the last 84 days: {(h[h.d_num < fold].sales == 0).mean():.0%}")

with tab2:
    st.subheader("Average over 3 backtest windows (all items)")
    st.dataframe(summary.round(3))
    st.markdown("""
- **WRMSSE**: error scaled by each item's own volatility, weighted by revenue (M5 metric). Lower = better.
- **WAPE**: total absolute error / total sales.
- **Bias**: > 0 means the model forecasts too much on average.
""")
    st.image(str(ROOT / "reports/figures/wrmsse_by_model.png"))

with tab3:
    st.subheader("What does a better forecast mean for stock?")
    st.write("Weekly order-up-to policy on the last window (d_1914-1941). "
             "Safety stock = z x (typical weekly error of the model).")
    z = st.slider("safety factor z", 0.0, 5.0, 1.5, 0.25)
    sel = inv[inv.z == z].set_index("model")[["fill_rate", "avg_inventory_value",
                                              "holding_cost", "lost_margin", "total_cost"]]
    st.dataframe(sel.style.format({"fill_rate": "{:.1%}", "avg_inventory_value": "${:,.0f}",
                                   "holding_cost": "${:,.0f}", "lost_margin": "${:,.0f}",
                                   "total_cost": "${:,.0f}"}))
    st.image(str(ROOT / "reports/figures/inventory_tradeoff.png"))
