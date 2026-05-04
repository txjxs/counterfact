"""
data_loader.py — LendingClub Data Engineering
==============================================
Downloads (or loads local) LendingClub data, cleans it, removes
look-ahead bias columns, and prepares train/test splits.

Usage:
    from src.data_loader import load_and_clean_data
    X_train, X_test, y_train, y_test, feature_names = load_and_clean_data()
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path

# ---- LOOK-AHEAD BIAS COLUMNS ----
# These columns contain information the bank would NOT have at application time.
# Including them would make the model unrealistically accurate and the recourse meaningless.
LOOK_AHEAD_COLUMNS = [
    'total_pymnt',          # Total payments received — only known after the loan ends
    'total_pymnt_inv',      # Payments received by investors
    'total_rec_prncp',      # Principal received
    'total_rec_int',        # Interest received
    'total_rec_late_fee',   # Late fees received
    'recoveries',           # Post-charge-off recovery
    'collection_recovery_fee',
    'last_pymnt_d',         # Date of last payment
    'last_pymnt_amnt',      # Amount of last payment
    'last_credit_pull_d',   # Last credit pull date
    'last_fico_range_high', # FICO at time of last pull
    'last_fico_range_low',
    'out_prncp',            # Remaining outstanding principal
    'out_prncp_inv',
    'funded_amnt',          # How much was actually funded (post-application)
    'funded_amnt_inv',
    'issue_d',              # When the loan was issued
]

# ---- FEATURES WE KEEP ----
# These are features available at APPLICATION TIME that the model uses.
SELECTED_FEATURES = [
    'loan_amnt',        # Requested loan amount
    'term',             # 36 or 60 months
    'int_rate',         # Interest rate assigned
    'installment',      # Monthly payment amount
    'grade',            # LC assigned loan grade
    'sub_grade',        # LC assigned loan subgrade
    'emp_length',       # Employment length in years
    'home_ownership',   # RENT, OWN, MORTGAGE, OTHER
    'annual_inc',       # Self-reported annual income
    'verification_status',  # Income verification status
    'purpose',          # Purpose of the loan
    'dti',              # Debt-to-income ratio
    'delinq_2yrs',      # Delinquencies in past 2 years
    'fico_range_low',   # FICO score (lower bound) — EDA: strongest predictor
    'fico_range_high',  # FICO score (upper bound)
    'inq_last_6mths',   # Credit inquiries in last 6 months
    'open_acc',         # Number of open credit lines
    'pub_rec',          # Number of derogatory public records
    'revol_bal',        # Total revolving balance
    'revol_util',       # Revolving utilization rate
    'total_acc',        # Total number of credit lines
    # DROPPED after EDA: mths_since_last_delinq (48% missing), mths_since_last_record (82% missing)
]

TARGET_COLUMN = 'loan_status'

# Only keep loans with clear outcomes (Fully Paid or Charged Off)
VALID_LOAN_STATUSES = ['Fully Paid', 'Charged Off']


PARQUET_CACHE = Path('data/lending_club_clean.parquet')

# Columns we need from the raw CSV (only ~23 out of 151 → ~85% memory savings)
_COLUMNS_TO_LOAD = SELECTED_FEATURES + [TARGET_COLUMN, 'issue_d']


def _build_clean_parquet(csv_path: str) -> pd.DataFrame:
    """
    Read the raw CSV with only needed columns, clean, and cache as Parquet.
    This runs ONCE — afterwards loads are instant (~1-2 seconds).
    """
    print(f"  First-time CSV processing → Parquet cache (this takes a few minutes)...")
    print(f"  Reading only {len(_COLUMNS_TO_LOAD)} of ~151 columns...")

    # Read only the columns we actually need
    df = pd.read_csv(csv_path, usecols=_COLUMNS_TO_LOAD, low_memory=False)
    print(f"  Raw shape: {df.shape}, Memory: {df.memory_usage(deep=True).sum()/1e6:.0f} MB")

    # Filter to clear outcomes
    df = df[df[TARGET_COLUMN].isin(VALID_LOAN_STATUSES)].copy()
    print(f"  After status filter: {df.shape}")

    # Right-censoring filter
    if 'issue_d' in df.columns:
        df['issue_d'] = pd.to_datetime(df['issue_d'], format='mixed')
        before = len(df)
        df = df[df['issue_d'] < '2016-01-01'].copy()
        df = df.drop(columns=['issue_d'])
        print(f"  After right-censoring (< 2016): {df.shape} (removed {before - len(df):,})")

    # Encode target
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] == 'Charged Off').astype(int)

    # Clean string features → numeric
    if 'term' in df.columns:
        df['term'] = df['term'].astype(str).str.extract(r'(\d+)').astype(float)
    if 'emp_length' in df.columns:
        emp_map = {
            '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3,
            '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
            '8 years': 8, '9 years': 9, '10+ years': 10
        }
        df['emp_length'] = df['emp_length'].map(emp_map)
    if 'int_rate' in df.columns and df['int_rate'].dtype == object:
        df['int_rate'] = df['int_rate'].str.rstrip('%').astype(float)
    if 'revol_util' in df.columns and df['revol_util'].dtype == object:
        df['revol_util'] = df['revol_util'].str.rstrip('%').astype(float)

    # Save Parquet cache
    PARQUET_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET_CACHE, index=False)
    parquet_size = PARQUET_CACHE.stat().st_size / 1e6
    print(f"  ✅ Cached to {PARQUET_CACHE} ({parquet_size:.0f} MB — loads in <2 sec next time)")

    return df


def _find_csv_path(filepath: str = None) -> str:
    """Locate the CSV file."""
    if filepath:
        return filepath
    candidates = [
        Path('data/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv'),
        Path('data/lending_club.csv'),
        Path('data/loan.csv'),
        Path('data/accepted_2007_to_2018Q4.csv'),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        "No LendingClub CSV found. Please download from Kaggle and place in data/ directory.\n"
        "Recommended: https://www.kaggle.com/datasets/wordsforthewise/lending-club"
    )


def load_and_clean_data(
    filepath: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
    sample_size: int = None,
    force_rebuild: bool = False,
):
    """
    Load and clean LendingClub dataset.

    First call processes the CSV and caches as Parquet (~2 min).
    Subsequent calls load from Parquet cache (~1-2 sec).

    Parameters
    ----------
    filepath : str
        Path to the CSV file. If None, auto-detects.
    test_size : float
        Fraction of data for test split.
    random_state : int
        Random seed for reproducibility.
    sample_size : int or None
        If set, subsample to this many rows after loading.
    force_rebuild : bool
        If True, re-process CSV even if Parquet cache exists.

    Returns
    -------
    X_train, X_test, y_train, y_test : DataFrames/Series
        Train/test splits.
    feature_meta : dict
        Metadata about feature types (continuous vs categorical).
    """
    # ---- 1. Load (from Parquet cache or CSV) ----
    if PARQUET_CACHE.exists() and not force_rebuild:
        print(f"Loading from Parquet cache: {PARQUET_CACHE}")
        df = pd.read_parquet(PARQUET_CACHE)
        print(f"  Shape: {df.shape} (loaded in ~1 sec)")
    else:
        csv_path = _find_csv_path(filepath)
        print(f"Loading data from: {csv_path}")
        df = _build_clean_parquet(csv_path)

    print(f"  Target distribution:\n{df[TARGET_COLUMN].value_counts()}")
    print(f"  Default rate: {df[TARGET_COLUMN].mean()*100:.1f}%")

    # ---- 2. Select Features ----
    available_features = [f for f in SELECTED_FEATURES if f in df.columns]
    missing_features = [f for f in SELECTED_FEATURES if f not in df.columns]
    if missing_features:
        print(f"  WARNING: Missing features: {missing_features}")

    df = df[available_features + [TARGET_COLUMN]].copy()

    # ---- 3. Handle Missing Values ----
    continuous_features = df.select_dtypes(include=[np.number]).columns.tolist()
    continuous_features = [f for f in continuous_features if f != TARGET_COLUMN]
    for col in continuous_features:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled {col} NaN with median: {median_val}")

    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    for col in categorical_features:
        if df[col].isna().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Filled {col} NaN with mode: {mode_val}")

    # ---- 4. Subsample if requested ----
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state)
        print(f"  Subsampled to: {df.shape}")

    # ---- 5. Train/Test Split ----
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"\n  Final splits:")
    print(f"    Train: {X_train.shape}, Default rate: {y_train.mean():.3f}")
    print(f"    Test:  {X_test.shape}, Default rate: {y_test.mean():.3f}")

    # ---- 6. Build Feature Metadata ----
    feature_meta = {
        'continuous': [f for f in available_features if f not in categorical_features],
        'categorical': [f for f in available_features if f in categorical_features],
        'all': available_features,
    }

    return X_train, X_test, y_train, y_test, feature_meta


def get_rejected_users(X_test, y_test, y_pred, n=1000, random_state=42):
    """
    Get a stratified sample of users predicted to default (rejected).

    Parameters
    ----------
    X_test : DataFrame
    y_test : Series
    y_pred : array
        Model predictions (1 = predicted default/rejected).
    n : int
        Number of rejected users to return.
    random_state : int

    Returns
    -------
    rejected_X : DataFrame
        Features of rejected users.
    rejected_y : Series
        True labels (for analysis, not used in recourse generation).
    """
    rejected_mask = y_pred == 1
    rejected_X = X_test[rejected_mask].copy()
    rejected_y = y_test[rejected_mask].copy()

    if len(rejected_X) > n:
        rejected_X = rejected_X.sample(n=n, random_state=random_state)
        rejected_y = rejected_y.loc[rejected_X.index]

    print(f"Selected {len(rejected_X)} rejected users for recourse generation.")
    return rejected_X, rejected_y


if __name__ == "__main__":
    # Quick test
    X_train, X_test, y_train, y_test, meta = load_and_clean_data(sample_size=50000)
    print(f"\nContinuous features: {meta['continuous']}")
    print(f"Categorical features: {meta['categorical']}")
    print(f"\nSample row:\n{X_train.iloc[0]}")
