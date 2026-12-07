"""Data loading, cleaning and the train/test split (Steps 1 and 3).

Run the sanity check and (re)create data/processed/split.json with:
    python -m src.data
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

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


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Merge category labels that mean the same thing (e.g. 'COD' -> 'Cash on Delivery').

    Used by both training and the API (through the pipeline's LabelNormalizer step),
    so a user typing 'COD' in the demo gets the same treatment as the training data.
    """
    df = df.copy()
    for col in config.CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        # Plain object dtype: sklearn imputers/encoders handle it reliably across pandas versions.
        values = df[col].astype(object)
        values = values.where(values.isna(), values.astype(str).str.strip())
        df[col] = values.replace(config.LABEL_MAPS.get(col, {}))
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows identical in every column except CustomerID (keep the first copy).

    Reason: an exact copy could land in both train and test and inflate test scores.
    On the Kaggle file this removes 557 rows (5,630 -> 5,073): 556 raw copies plus
    1 pair that only matches once labels are normalised (e.g. 'Phone' vs 'Mobile Phone').
    """
    feature_cols = [c for c in df.columns if c != config.ID_COL]
    return df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """Raw data -> normalised labels -> duplicates removed. The starting point for modelling."""
    return drop_duplicates(clean_labels(load_raw()))


def make_split(df: pd.DataFrame, path: Path = config.SPLIT_FILE) -> dict[str, list[int]]:
    """Create the 80/20 stratified split (seed 42) and save the CustomerIDs of each side.

    IDs (not row positions) are stored so the split stays valid however the file is re-read.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    split = {
        "train_ids": sorted(int(i) for i in train_df[config.ID_COL]),
        "test_ids": sorted(int(i) for i in test_df[config.ID_COL]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split))
    return split


def load_split(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) using the saved split.json, creating it if it doesn't exist.

    Every model, notebook and test uses this, so they all see the identical test set.
    """
    df = load_clean() if df is None else df
    if config.SPLIT_FILE.exists():
        split = json.loads(config.SPLIT_FILE.read_text())
    else:
        split = make_split(df)
    ids = df[config.ID_COL]
    train_df = df[ids.isin(split["train_ids"])].reset_index(drop=True)
    test_df = df[ids.isin(split["test_ids"])].reset_index(drop=True)
    if len(train_df) != len(split["train_ids"]) or len(test_df) != len(split["test_ids"]):
        raise ValueError("split.json does not match the current data — delete it and re-run `python -m src.data`.")
    return train_df, test_df


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a frame into features X (no ID, no target) and target y."""
    return df[config.FEATURE_COLS].copy(), df[config.TARGET].copy()


if __name__ == "__main__":
    raw = load_raw()
    sanity_report(raw)

    clean = drop_duplicates(clean_labels(raw))
    split = make_split(clean)
    train_df, test_df = load_split(clean)
    print("\nAfter cleaning:")
    for col in config.LABEL_MAPS:
        print(f"  {col}: {clean[col].value_counts().to_dict()}")
    print(f"  Rows: {len(raw):,} -> {len(clean):,} after dropping duplicates")
    print(f"\nSplit saved to {config.SPLIT_FILE.relative_to(config.ROOT_DIR)}")
    for name, part in [("train", train_df), ("test", test_df)]:
        print(f"  {name}: {len(part):,} rows, churn rate {part[config.TARGET].mean() * 100:.2f}%")
