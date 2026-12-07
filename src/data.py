"""Data loading and the dataset sanity check (Step 1 — Collect).

Run the sanity check with:
    python -m src.data
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config


def _find_raw_file(raw_dir: Path = config.RAW_DIR) -> Path:
    """Return the raw dataset path: the Kaggle .xlsx if present, else the first CSV."""
    if config.RAW_XLSX.exists():
        return config.RAW_XLSX
    xlsx_files = sorted(raw_dir.glob("*.xlsx"))
    if xlsx_files:
        return xlsx_files[0]
    csv_files = sorted(raw_dir.glob("*.csv"))
    if csv_files:
        return csv_files[0]
    raise FileNotFoundError(
        f"No dataset found in {raw_dir}.\n"
        "Download 'E Commerce Dataset.xlsx' from Kaggle "
        "(ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) "
        f"and place it at: {config.RAW_XLSX}"
    )


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the raw e-commerce churn data (xlsx sheet 'E Comm' or a CSV export).

    Checks that every expected column is present and that the target is 0/1.
    No cleaning happens here, so EDA sees the data exactly as published.
    """
    path = Path(path) if path is not None else _find_raw_file()
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=config.RAW_SHEET, engine="openpyxl")

    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    bad_target = set(df[config.TARGET].dropna().unique()) - {0, 1}
    if bad_target or df[config.TARGET].isna().any():
        raise ValueError(f"Target '{config.TARGET}' must be 0/1 with no gaps; found {bad_target}")
    df[config.TARGET] = df[config.TARGET].astype(int)
    return df


def sanity_report(df: pd.DataFrame) -> None:
    """Print the facts we need to confirm CLAUDE.md §2 against the real data."""
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 30)

    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    print("Head:")
    print(df.head(), "\n")

    overview = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
        }
    )
    print("Column overview:")
    print(overview, "\n")

    print("Categorical value counts (raw labels, before normalisation):")
    for col in config.CATEGORICAL_COLS:
        print(f"  {col}: {df[col].value_counts(dropna=False).to_dict()}")
    print()

    counts = df[config.TARGET].value_counts().sort_index()
    rate = df[config.TARGET].mean() * 100
    print(f"Churn balance: not churn={counts.get(0, 0):,}  churn={counts.get(1, 0):,}  "
          f"churn rate={rate:.2f}%")

    dupes = df.drop(columns=[config.ID_COL]).duplicated().sum()
    print(f"Duplicate rows (ignoring {config.ID_COL}): {dupes:,}")
    print(f"Duplicate {config.ID_COL}s: {df[config.ID_COL].duplicated().sum():,}")

    unexpected = [c for c in df.columns if c not in config.EXPECTED_COLUMNS]
    if unexpected:
        print(f"Columns not in CLAUDE.md §2: {unexpected}")


if __name__ == "__main__":
    sanity_report(load_raw())
