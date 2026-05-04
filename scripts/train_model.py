"""
Train the credit risk model and save to models/credit_model.joblib.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --sample 50000   # Quick test with subset
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_and_clean_data
from src.target_model import train_model, evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Train credit risk model")
    parser.add_argument("--sample", type=int, default=None,
                        help="Sample size for quick testing (default: full dataset)")
    args = parser.parse_args()

    print("=" * 60)
    print("TRAINING CREDIT RISK MODEL")
    print("=" * 60)

    X_train, X_test, y_train, y_test, meta = load_and_clean_data(sample_size=args.sample)

    print(f"\nTrain: {X_train.shape[0]:,} samples")
    print(f"Test:  {X_test.shape[0]:,} samples")
    print(f"Default rate: {y_train.mean()*100:.1f}%")

    model, pipeline = train_model(X_train, y_train, meta)
    results = evaluate_model(model, X_test, y_test)

    print(f"\nROC-AUC: {results['roc_auc']:.4f}")
    print("Model saved to: models/credit_model.joblib")


if __name__ == "__main__":
    main()
