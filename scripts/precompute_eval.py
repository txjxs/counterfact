"""
Pre-compute batch evaluation results for the Streamlit dashboard.

Runs both constrained and naive DiCE on N rejected users and saves
results to results/batch_eval.json.

Memory-optimized for 8GB machines: passes a stratified 10K subsample
of X_train to DiCE workers (with boundary rows to preserve exact
min/max). The trained model is unchanged.

Usage:
    python scripts/precompute_eval.py --n-users 50    # Quick test
    python scripts/precompute_eval.py --n-users 200   # Thesis eval
    python scripts/precompute_eval.py --n-users 200 --workers 4
    python scripts/precompute_eval.py --n-users 200 --skip-naive  # Reuse cached naive
"""

import sys
import json
import argparse
import time
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


# ── Sampling helper ──────────────────────────────────────────────────────

def create_dice_sample(X_train, y_train, meta, sample_size=10000):
    """
    Create a memory-efficient stratified subsample for DiCE workers.

    DiCE's genetic algorithm only uses the training data for:
    1. normalize_data() — reads min()/max() per feature
    2. build_KD_tree() — nearest-neighbor search (Level 3 only)
    3. Feature range / categorical level computation

    We create a stratified sample preserving the class distribution,
    then inject 2 boundary rows with the exact min/max of the full
    dataset so DiCE's normalization is identical to using all 661K rows.

    Returns (X_sample, sample_path) where sample_path is a temp parquet.
    """
    from sklearn.model_selection import train_test_split

    actual_size = min(sample_size, len(X_train))
    X_sample, _, y_sample, _ = train_test_split(
        X_train, y_train, train_size=actual_size,
        stratify=y_train, random_state=42
    )

    # Inject boundary rows: one with all mins, one with all maxes
    min_row = {}
    max_row = {}
    for col in X_sample.columns:
        if col in meta['continuous']:
            min_row[col] = float(X_train[col].min())
            max_row[col] = float(X_train[col].max())
        else:
            # Categorical: use most common value
            min_row[col] = X_train[col].mode().iloc[0]
            max_row[col] = X_train[col].mode().iloc[0]

    boundary_df = pd.DataFrame([min_row, max_row])
    X_sample = pd.concat([X_sample, boundary_df], ignore_index=True)

    # Verify min/max match
    for col in meta['continuous']:
        assert X_sample[col].min() == X_train[col].min(), f"min mismatch on {col}"
        assert X_sample[col].max() == X_train[col].max(), f"max mismatch on {col}"

    # Save to temp parquet
    sample_path = str(Path("data/_worker_dice_sample.parquet").resolve())
    X_sample.to_parquet(sample_path)

    full_mb = X_train.memory_usage(deep=True).sum() / 1024**2
    samp_mb = X_sample.memory_usage(deep=True).sum() / 1024**2
    print(f"  DiCE sample: {len(X_sample):,} rows ({samp_mb:.1f} MB) "
          f"vs full: {len(X_train):,} rows ({full_mb:.1f} MB)")
    print(f"  Memory per worker: ~{samp_mb + 50:.0f} MB (model + DiCE + sample)")
    print(f"  Min/max boundary rows injected — normalization identical to full data")

    return X_sample, sample_path


# ── Worker functions ─────────────────────────────────────────────────────

def _worker_init_constrained(model_path, sample_path, meta_json, config_path, total_cfs):
    """Initialize per-worker state for constrained evaluation."""
    global _worker_gen, _worker_engine, _worker_total_cfs
    import joblib
    from src.recourse_generator import RecourseGenerator
    from src.constraint_engine import ConstraintEngine

    model = joblib.load(model_path)
    X_sample = pd.read_parquet(sample_path)
    meta = json.loads(meta_json)
    _worker_gen = RecourseGenerator(model, X_sample, meta, config_path=config_path)
    _worker_engine = ConstraintEngine(config_path)
    _worker_total_cfs = total_cfs


def _worker_constrained(user_row_json):
    """Process one user through the constrained system."""
    global _worker_gen, _worker_engine, _worker_total_cfs
    from io import StringIO
    user_row = pd.read_json(StringIO(user_row_json), typ='series')
    query = pd.DataFrame([user_row])

    try:
        result = _worker_gen.generate(query, total_cfs=_worker_total_cfs, verbose=False)
        user_dict = result.to_dict()

        violation_types = {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}
        for v in result.violations:
            if "IMMUTABLE" in v:
                violation_types["immutable"] += 1
            elif "MONOTONICITY" in v:
                violation_types["monotonicity"] += 1
            elif "INTEGER" in v:
                violation_types["integer"] += 1
            elif "VALUE" in v:
                violation_types["value"] += 1

        user_dict["violation_types"] = violation_types
        return user_dict

    except Exception as e:
        return {
            "has_recourse": False, "is_valid": False, "num_violations": 0,
            "total_cost": None, "num_features_changed": 0,
            "confidence": 0.0, "level": 4, "method": "error",
            "violation_types": {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0},
        }


def _worker_init_naive(model_path, sample_path, meta_json, config_path, total_cfs):
    """Initialize per-worker state for naive evaluation."""
    global _naive_model, _naive_dice_data, _naive_dice_model, _naive_engine, _naive_total_cfs
    import joblib
    import dice_ml
    from src.constraint_engine import ConstraintEngine

    model = joblib.load(model_path)
    X_sample = pd.read_parquet(sample_path)
    meta = json.loads(meta_json)

    train_with_target = X_sample.copy()
    train_with_target["loan_status"] = 0
    _naive_dice_data = dice_ml.Data(
        dataframe=train_with_target,
        continuous_features=meta["continuous"],
        outcome_name="loan_status",
    )
    _naive_dice_model = dice_ml.Model(model=model, backend="sklearn")
    _naive_model = model
    _naive_engine = ConstraintEngine(config_path)
    _naive_total_cfs = total_cfs


def _worker_naive(user_row_json):
    """Process one user through naive DiCE (no constraints)."""
    global _naive_model, _naive_dice_data, _naive_dice_model, _naive_engine, _naive_total_cfs
    import dice_ml
    from io import StringIO

    user_row = pd.read_json(StringIO(user_row_json), typ='series')
    query = pd.DataFrame([user_row])

    try:
        exp = dice_ml.Dice(_naive_dice_data, _naive_dice_model, method="genetic")
        dice_result = exp.generate_counterfactuals(
            query_instances=query, total_CFs=_naive_total_cfs, desired_class=0
        )
        cf_list = dice_result.cf_examples_list[0]

        if cf_list.final_cfs_df is not None and len(cf_list.final_cfs_df) > 0:
            cf = cf_list.final_cfs_df.iloc[0].drop("loan_status", errors="ignore")
            is_valid, violations = _naive_engine.validate_counterfactual(user_row, cf)
            cost = _naive_engine.compute_actionability_cost(user_row, cf)

            violation_types = {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}
            for v in violations:
                if "IMMUTABLE" in v:
                    violation_types["immutable"] += 1
                elif "MONOTONICITY" in v:
                    violation_types["monotonicity"] += 1
                elif "INTEGER" in v:
                    violation_types["integer"] += 1
                elif "VALUE" in v:
                    violation_types["value"] += 1

            try:
                cf_df = pd.DataFrame([cf])
                pred = _naive_model.predict(cf_df)[0]
                flips = pred == 0
            except Exception:
                flips = False

            return {
                "has_recourse": True,
                "is_valid": is_valid and flips,
                "num_violations": len(violations),
                "total_cost": cost.get("total_cost"),
                "num_features_changed": cost.get("num_features_changed", 0),
                "confidence": 0.5 if flips else 0.0,
                "level": 0,
                "violation_types": violation_types,
            }
        else:
            return _empty_naive_result()
    except Exception:
        return _empty_naive_result()


def _empty_naive_result():
    return {
        "has_recourse": False, "is_valid": False, "num_violations": 0,
        "total_cost": None, "num_features_changed": 0,
        "confidence": 0.0, "level": 0,
        "violation_types": {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0},
    }


# ── Aggregation ──────────────────────────────────────────────────────────

def aggregate_results(per_user):
    """Compute summary metrics from per-user results."""
    found = [r for r in per_user if r["has_recourse"]]
    valid = [r for r in found if r["is_valid"]]
    violated = [r for r in found if r["num_violations"] > 0]
    costs = [r["total_cost"] for r in found
             if r["total_cost"] is not None and r["total_cost"] < float("inf")]
    sparsities = [r["num_features_changed"] for r in found]
    confidences = [r["confidence"] for r in found]

    violation_counts = {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}
    for r in per_user:
        for vtype, count in r.get("violation_types", {}).items():
            violation_counts[vtype] += count

    clean_per_user = [{k: v for k, v in r.items() if k != "violation_types"}
                      for r in per_user]

    return {
        "coverage": len(found) / len(per_user) * 100 if per_user else 0,
        "validity": len(valid) / len(found) * 100 if found else 0,
        "violation_rate": len(violated) / len(found) * 100 if found else 0,
        "avg_sparsity": float(np.mean(sparsities)) if sparsities else 0,
        "avg_cost": float(np.mean(costs)) if costs else 0,
        "avg_confidence": float(np.mean(confidences)) if confidences else 0,
        "violation_breakdown": violation_counts,
        "per_user": clean_per_user,
    }


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pre-compute batch evaluation")
    parser.add_argument("--n-users", type=int, default=200)
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel workers (default: CPU cores - 2, max 4 on 8GB)")
    parser.add_argument("--total-cfs", type=int, default=1,
                        help="Counterfactuals per DiCE call (default: 1 for speed)")
    parser.add_argument("--sample-size", type=int, default=10000,
                        help="Stratified subsample size for DiCE (default: 10000)")
    parser.add_argument("--skip-naive", action="store_true",
                        help="Reuse cached naive results from previous run")
    args = parser.parse_args()

    n_workers = args.workers or min(4, max(1, mp.cpu_count() - 2))
    print(f"Config: {args.n_users} users, {n_workers} workers, "
          f"{args.total_cfs} CFs/call, {args.sample_size} sample rows")

    start = time.time()

    # Load data in main process
    from src.data_loader import load_and_clean_data, get_rejected_users
    from src.target_model import load_model

    model = load_model()
    X_train, X_test, y_train, y_test, meta = load_and_clean_data()
    y_pred = model.predict(X_test)

    rejected_X, rejected_y = get_rejected_users(X_test, y_test, y_pred, n=args.n_users)
    print(f"Evaluating {len(rejected_X)} rejected users\n")

    # Create memory-efficient DiCE sample
    print("Creating DiCE training sample...")
    _, sample_path = create_dice_sample(X_train, y_train, meta, args.sample_size)

    model_path = str(Path("models/credit_model.joblib").resolve())
    config_path = str(Path("configs/feature_config.yaml").resolve())
    meta_json = json.dumps(meta)

    user_jsons = [rejected_X.iloc[i].to_json() for i in range(len(rejected_X))]

    # ── Constrained evaluation ───────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("CONSTRAINED SYSTEM EVALUATION")
    print(f"{'=' * 60}")

    t0 = time.time()
    with mp.Pool(
        n_workers,
        initializer=_worker_init_constrained,
        initargs=(model_path, sample_path, meta_json, config_path, args.total_cfs),
    ) as pool:
        constrained_per_user = []
        for i, result in enumerate(pool.imap(_worker_constrained, user_jsons, chunksize=2)):
            constrained_per_user.append(result)
            if (i + 1) % 25 == 0 or i + 1 == len(user_jsons):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed * 60
                eta = (len(user_jsons) - i - 1) / rate if rate > 0 else 0
                print(f"  [{i+1}/{len(user_jsons)}] "
                      f"{rate:.0f} users/min, ETA: {eta:.1f} min")

    print(f"  Constrained done in {(time.time() - t0)/60:.1f} min")

    # ── Naive evaluation ─────────────────────────────────────────────
    out_path = Path("results/batch_eval.json")
    naive = None

    if args.skip_naive and out_path.exists():
        print(f"\n{'=' * 60}")
        print("NAIVE: Reusing cached results from previous run")
        print(f"{'=' * 60}")
        with open(out_path) as f:
            old_data = json.load(f)
        if "naive" in old_data and len(old_data["naive"].get("per_user", [])) >= len(user_jsons):
            naive = old_data["naive"]
            # Trim to current n_users
            naive["per_user"] = naive["per_user"][:len(user_jsons)]
            naive = aggregate_results([
                {**u, "violation_types": {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}}
                for u in naive["per_user"]
            ])
            print(f"  Loaded {len(naive['per_user'])} cached naive results")
        else:
            print("  Cache insufficient, running fresh naive evaluation...")

    if naive is None:
        print(f"\n{'=' * 60}")
        print("NAIVE DiCE EVALUATION (no constraints)")
        print(f"{'=' * 60}")

        t0 = time.time()
        with mp.Pool(
            n_workers,
            initializer=_worker_init_naive,
            initargs=(model_path, sample_path, meta_json, config_path, args.total_cfs),
        ) as pool:
            naive_per_user = []
            for i, result in enumerate(pool.imap(_worker_naive, user_jsons, chunksize=2)):
                naive_per_user.append(result)
                if (i + 1) % 25 == 0 or i + 1 == len(user_jsons):
                    elapsed = time.time() - t0
                    rate = (i + 1) / elapsed * 60
                    eta = (len(user_jsons) - i - 1) / rate if rate > 0 else 0
                    print(f"  [{i+1}/{len(user_jsons)}] "
                          f"{rate:.0f} users/min, ETA: {eta:.1f} min")

        print(f"  Naive done in {(time.time() - t0)/60:.1f} min")
        naive = aggregate_results(naive_per_user)

    # ── Aggregate and save ───────────────────────────────────────────
    constrained = aggregate_results(constrained_per_user)

    output = {
        "n_users": len(rejected_X),
        "constrained": constrained,
        "naive": naive,
        "elapsed_seconds": time.time() - start,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Cleanup temp sample
    Path(sample_path).unlink(missing_ok=True)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"DONE! Results saved to {out_path}")
    print(f"Elapsed: {elapsed/60:.1f} minutes ({n_workers} workers)")
    print(f"{'=' * 60}")

    print(f"\n{'Metric':<25} {'Naive':>10} {'Constrained':>12}")
    print("-" * 50)
    for key in ["coverage", "validity", "violation_rate", "avg_sparsity", "avg_cost"]:
        print(f"{key:<25} {naive[key]:>10.1f} {constrained[key]:>12.1f}")


if __name__ == "__main__":
    main()
