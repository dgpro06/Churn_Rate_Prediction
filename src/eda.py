"""Exploratory data analysis helpers (Step 2). Used by notebooks/01_eda.ipynb.

Dataset-level charts (overview, balance, missing values) use the full raw file.
Pattern charts (churn rate by feature, correlations) use the TRAINING split only,
so nothing we decide from EDA has peeked at the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src import config
from src.plot_style import CHURN, DIVERGING, NEUTRAL, STAY, TEXT, TEXT_2, apply_style, save

apply_style()

# How continuous features are bucketed for churn-rate charts (edges chosen to keep every bucket readable).
BINS: dict[str, tuple[list[float], list[str]]] = {
    "Tenure": ([-0.1, 1, 6, 12, 24, np.inf], ["0–1", "2–6", "7–12", "13–24", "25+"]),
    "DaySinceLastOrder": ([-0.1, 0, 1, 3, 6, 10, np.inf], ["0", "1", "2–3", "4–6", "7–10", "11+"]),
    "OrderCount": ([0, 1, 2, 3, 5, np.inf], ["1", "2", "3", "4–5", "6+"]),
    "HourSpendOnApp": ([-0.1, 1, 2, 3, 4, np.inf], ["0–1", "2", "3", "4", "5"]),
    "CouponUsed": ([-0.1, 0, 1, 2, 4, np.inf], ["0", "1", "2", "3–4", "5+"]),
    "OrderAmountHikeFromlastYear": ([10, 12, 14, 16, 19, np.inf], ["11–12", "13–14", "15–16", "17–19", "20+"]),
    "WarehouseToHome": ([0, 9, 14, 20, 30, np.inf], ["≤9", "10–14", "15–20", "21–30", "31+"]),
    "NumberOfAddress": ([0, 1, 2, 3, 5, np.inf], ["1", "2", "3", "4–5", "6+"]),
}
CASHBACK_QUARTILES = 4  # CashbackAmount is binned by quartile (continuous, many unique values)

GROUP_FEATURES: dict[str, list[str]] = {
    **config.FEATURE_GROUPS,
    "Other": [
        "MaritalStatus",
        "PreferedOrderCat",
        "NumberOfDeviceRegistered",
        "Gender",
        "NumberOfAddress",
        "WarehouseToHome",
    ],
}


# ---------------------------------------------------------------- tables
def overview_table(df: pd.DataFrame) -> pd.DataFrame:
    """Dtype, missing count/%, unique values and an example value for every column."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
            "example": df.iloc[0],
        }
    )


def bucket(df: pd.DataFrame, col: str) -> pd.Series:
    """Return the column as display buckets (missing values kept as 'Missing')."""
    s = df[col]
    if col in BINS:
        edges, labels = BINS[col]
        out = pd.cut(s, edges, labels=labels).astype(object)
    elif col == "CashbackAmount":
        q = pd.qcut(s, CASHBACK_QUARTILES)
        names = [f"Q{i + 1}\n{iv.left:.0f}–{iv.right:.0f}" for i, iv in enumerate(q.cat.categories)]
        out = q.cat.rename_categories(names).astype(object)
    else:
        out = s.astype(object)
    return out.where(s.notna(), "Missing")


def churn_rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Churn rate (%) and customer count per category/bucket of one feature."""
    b = bucket(df, col)
    t = df.groupby(b, sort=False)[config.TARGET].agg(churn_rate="mean", customers="size")
    t["churn_rate"] = (t["churn_rate"] * 100).round(1)
    order = _bucket_order(df, col, t.index)
    return t.loc[order]


def _bucket_order(df: pd.DataFrame, col: str, present) -> list:
    if col in BINS:
        order = BINS[col][1]
    elif col == "CashbackAmount":
        order = sorted(i for i in present if i != "Missing")
    elif pd.api.types.is_numeric_dtype(df[col]):
        order = sorted(i for i in present if i != "Missing")
    else:  # categories: highest churn first
        rates = df.groupby(col)[config.TARGET].mean().sort_values(ascending=False)
        order = list(rates.index)
    order = [o for o in order if o in present]
    return order + (["Missing"] if "Missing" in present else [])


def missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Churn rate when a value is missing vs present, for columns with missing values."""
    rows = []
    for col in df.columns[df.isna().any()]:
        miss = df[col].isna()
        rows.append(
            {
                "feature": col,
                "missing_rows": int(miss.sum()),
                "churn_rate_missing_%": round(df.loc[miss, config.TARGET].mean() * 100, 1),
                "churn_rate_present_%": round(df.loc[~miss, config.TARGET].mean() * 100, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("churn_rate_missing_%", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- charts
def plot_churn_balance(df: pd.DataFrame) -> plt.Figure:
    counts = df[config.TARGET].value_counts().reindex([0, 1])
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bars = ax.bar(["Not churn (0)", "Churn (1)"], counts.values, color=[STAY, CHURN], width=0.55)
    for bar, n, p in zip(bars, counts.values, pct.values):
        ax.annotate(f"{n:,}  ({p:.1f}%)", (bar.get_x() + bar.get_width() / 2, n),
                    xytext=(0, 4), textcoords="offset points", ha="center", color=TEXT, fontsize=10)
    ax.set_title("Churn balance — churners are a minority")
    ax.set_ylabel("Customers")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, "eda_churn_balance")
    return fig


def plot_missing(df: pd.DataFrame) -> plt.Figure:
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(miss.index, miss.values, color=NEUTRAL, height=0.6)
    for i, v in enumerate(miss.values):
        ax.annotate(f"{v}  ({v / len(df) * 100:.1f}%)", (v, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Missing values per column")
    ax.set_xlabel("Missing rows")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, miss.max() * 1.3)
    save(fig, "eda_missing_values")
    return fig


def plot_missingness_vs_churn(df: pd.DataFrame) -> plt.Figure:
    t = missingness_table(df).iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(y + 0.2, t["churn_rate_missing_%"], height=0.38, color=CHURN, label="value missing")
    ax.barh(y - 0.2, t["churn_rate_present_%"], height=0.38, color=NEUTRAL, label="value present")
    ax.set_yticks(y, t["feature"])
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("Is missingness itself a churn signal?")
    ax.set_xlabel("Churn rate")
    ax.legend(loc="lower right")
    save(fig, "eda_missingness_vs_churn")
    return fig


def plot_numeric_distributions(df: pd.DataFrame, cols: list[str] | None = None) -> plt.Figure:
    """Histograms (as % of each class) of numeric features, stay vs churn overlaid."""
    cols = cols or [c for c in config.NUMERIC_COLS if df[c].nunique() > 3]
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.7 * nrows))
    for ax, col in zip(axes.flat, cols):
        data = df[[col, config.TARGET]].dropna()
        bins = np.histogram_bin_edges(data[col], bins=min(25, data[col].nunique()))
        for label, color, name in [(0, STAY, "Not churn"), (1, CHURN, "Churn")]:
            vals = data.loc[data[config.TARGET] == label, col]
            ax.hist(vals, bins=bins, weights=np.full(len(vals), 100 / len(vals)), color=color,
                    alpha=0.55, label=name, edgecolor="white", linewidth=0.5)
        ax.set_title(col, fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper right")
    fig.suptitle("Numeric features — distribution for churners vs non-churners (% of each group)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    save(fig, "eda_numeric_distributions")
    return fig


def plot_boxplots(df: pd.DataFrame, cols: list[str] | None = None) -> plt.Figure:
    """Box plots of numeric features by churn — shows medians, spread and outliers."""
    cols = cols or [c for c in config.NUMERIC_COLS if df[c].nunique() > 3]
    ncols = 5
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.9 * nrows))
    for ax, col in zip(axes.flat, cols):
        groups = [df.loc[df[config.TARGET] == k, col].dropna() for k in (0, 1)]
        bp = ax.boxplot(groups, tick_labels=["Stay", "Churn"], patch_artist=True, widths=0.55,
                        medianprops={"color": TEXT, "linewidth": 1.5},
                        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": NEUTRAL,
                                    "markeredgecolor": "none", "alpha": 0.5})
        for patch, color in zip(bp["boxes"], (STAY, CHURN)):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
            patch.set_edgecolor(color)
        ax.set_title(col, fontsize=9.5)
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Box plots by churn — medians, spread and outliers",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    save(fig, "eda_boxplots_by_churn")
    return fig


def _fits(index) -> bool:
    """True when tick labels are short enough to stay horizontal."""
    return len(index) <= 6 and max(len(str(i)) for i in index) < 10


def _rate_bars(ax: plt.Axes, df: pd.DataFrame, col: str, base_rate: float) -> None:
    t = churn_rate_table(df, col)
    labels = [f"{i}\nn={n:,}" for i, n in zip(t.index, t["customers"])]  # n shows how big each group is
    colors = [NEUTRAL if i == "Missing" else CHURN for i in t.index]
    bars = ax.bar(range(len(t)), t["churn_rate"], color=colors, width=0.62)
    ax.axhline(base_rate, color=TEXT_2, linestyle="--", linewidth=1)
    for bar, r, n in zip(bars, t["churn_rate"], t["customers"]):
        ax.annotate(f"{r:.0f}%", (bar.get_x() + bar.get_width() / 2, r), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(t)), labels, fontsize=8, rotation=0 if _fits(t.index) else 30,
                  ha="center" if _fits(t.index) else "right")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylim(0, max(t["churn_rate"].max() * 1.2, base_rate * 1.5))
    ax.set_title(col, fontsize=10)


def plot_group_churn_rates(df: pd.DataFrame, group: str) -> plt.Figure:
    """Churn rate per category/bucket for every feature in one proposal group (Activity, Satisfaction, ...)."""
    cols = GROUP_FEATURES[group]
    ncols = min(3, len(cols))
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.2 * nrows), squeeze=False)
    base = df[config.TARGET].mean() * 100
    for ax, col in zip(axes.flat, cols):
        _rate_bars(ax, df, col, base)
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(f"{group} features — churn rate per group (dashed line = overall {base:.1f}%)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    save(fig, f"eda_churn_rate_{group.lower()}")
    return fig


def plot_tenure_buckets(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    _rate_bars(ax, df, "Tenure", df[config.TARGET].mean() * 100)
    ax.set_title("Churn rate by tenure (months with the company)")
    ax.set_xlabel("Tenure bucket (months)")
    ax.set_ylabel("Churn rate")
    save(fig, "eda_tenure_buckets")
    return fig


def plot_correlation(df: pd.DataFrame) -> plt.Figure:
    """Correlation heatmap of numeric features (+ Churn), and each feature's correlation with Churn."""
    corr = df[config.NUMERIC_COLS + [config.TARGET]].corr()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
    im = ax1.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax1.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax1.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax1.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if abs(v) > 0.55 else TEXT)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    ax1.set_title("Correlation between numeric features")

    with_churn = corr[config.TARGET].drop(config.TARGET).sort_values()
    ax2.barh(with_churn.index, with_churn.values,
             color=[STAY if v < 0 else CHURN for v in with_churn.values], height=0.6)
    ax2.axvline(0, color=TEXT_2, linewidth=0.8)
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", visible=True)
    for i, v in enumerate(with_churn.values):
        ax2.annotate(f"{v:+.2f}", (v, i), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                     ha="left" if v >= 0 else "right", va="center", fontsize=8, color=TEXT_2)
    ax2.set_xlim(with_churn.min() - 0.12, with_churn.max() + 0.12)
    ax2.set_title("Correlation with Churn (blue = less churn, orange = more)")
    fig.tight_layout()
    save(fig, "eda_correlation")
    return fig
