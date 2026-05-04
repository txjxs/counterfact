"""
Pre-compute batch evaluation results for the Streamlit dashboard.

Runs both constrained and naive DiCE on N rejected users and saves
results to results/batch_eval.json.

Parallelized for Apple Silicon — uses multiprocessing to leverage all CPU cores.

Usage:
    python scripts/precompute_eval.py --n-users 50    # Quick test
    python scripts/precompute_eval.py --n-users 1000  # Full eval
    python scripts/precompute_eval.py --n-users 1000 --workers 6  # Custom core count
"""

import sys
import json
import argparse
import time
import multiprocessing as mp
from pathlib import Path
from functools import partial

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


# ── Worker functions (each process builds its own DiCE instance) ─────────

def _worker_init_constrained(model_path, X_train_path, meta_json, config_path):
    """Initialize per-worker state for constrained evaluation."""
    global _worker_gen, _worker_engine
    import joblib
    from src.recourse_generator import RecourseGenerator
    from src.constraint_engine import ConstraintEngine

    model = joblib.load(model_path)
    X_train = pd.read_parquet(X_train_path)
    meta = json.loads(meta_json)
    _worker_gen = RecourseGenerator(model, X_train, meta, config_path=config_path)
    _worker_engine = ConstraintEngine(config_path)


def _worker_constrained(user_row_json):
    """Process one user through the constrained system."""
    global _worker_gen, _worker_engine
    from io import StringIO
    user_row = pd.read_json(StringIO(user_row_json), typ='series')
    query = pd.DataFrame([user_row])

    try:
        result = _worker_gen.generate(query, verbose=False)
        user_dict = result.to_dict()

        # Count violation types
        violations_by_type = {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}
        for v in result.violations:
            if "IMMUTABLE" in v:
                violations_by_type["immutable"] += 1
            elif "MONOTONICITY" in v:
                violations_by_type["monotonicity"] += 1
            elif "INTEGER" in v:
                violations_by_type["integer"] += 1
            elif "VALUE" in v:
                violations_by_type["value"] += 1

        user_dict["violation_types"] = violations_by_type
        return user_dict

    except Exception as e:
        return {
            "has_recourse": False, "is_valid": False, "num_violations": 0,
            "total_cost": None, "num_features_changed": 0,
            "confidence": 0.0, "level": 4, "method": "error",
            "violation_types": {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0},
        }


def _worker_init_naive(model_path, X_train_path, meta_json, config_path):
    """Initialize per-worker state for naive evaluation."""
    global _naive_model, _naive_dice_data, _naive_dice_model, _naive_engine
    import joblib
    import dice_ml
    from src.constraint_engine import ConstraintEngine

    model = joblib.load(model_path)
    X_train = pd.read_parquet(X_train_path)
    meta = json.loads(meta_json)

    train_with_target = X_train.copy()
    train_with_target["loan_status"] = 0
    _naive_dice_data = dice_ml.Data(
        dataframe=train_with_target,
        continuous_features=meta["continuous"],
        outcome_name="loan_status",
    )
    _naive_dice_model = dice_ml.Model(model=model, backend="sklearn")
    _naive_model = model
    _naive_engine = ConstraintEngine(config_path)


def _worker_naive(user_row_json):
    """Process one user through naive DiCE (no constraints)."""
    global _naive_model, _naive_dice_data, _naive_dice_model, _naive_engine
    import dice_ml

    from io import StringIO
    user_row = pd.read_json(StringIO(user_row_json), typ='series')
    query = pd.DataFrame([user_row])

    try:
        exp = dice_ml.Dice(_naive_dice_data, _naive_dice_model, method="genetic")
        dice_result = exp.generate_counterfactuals(
            query_instances=query, total_CFs=3, desired_class=0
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
    costs = [r["total_cost"] for r in found if r["total_cost"] is not None and r["total_cost"] < float("inf")]
    sparsities = [r["num_features_changed"] for r in found]
    confidences = [r["confidence"] for r in found]

    # Sum violation types
    violation_counts = {"immutable": 0, "monotonicity": 0, "integer": 0, "value": 0}
    for r in per_user:
        for vtype, count in r.get("violation_types", {}).items():
            violation_counts[vtype] += count

    # Strip violation_types from per_user before saving (redundant)
    clean_per_user = [{k: v for k, v in r.items() if k != "violation_types"} for r in per_user]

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
    parser.add_argument("--n-users", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel workers (default: CPU cores - 2)")
    args = parser.parse_args()

    n_workers = args.workers or max(1, mp.cpu_count() - 2)
    print(f"Using {n_workers} parallel workers (detected {mp.cpu_count()} CPU cores)")

    start = time.time()

    # Load everything in the main process
    from src.data_loader import load_and_clean_data, get_rejected_users
    from src.target_model import load_model

    model = load_model()
    X_train, X_test, y_train, y_test, meta = load_and_clean_data()
    y_pred = model.predict(X_test)

    rejected_X, rejected_y = get_rejected_users(X_test, y_test, y_pred, n=args.n_users)
    print(f"Evaluating {len(rejected_X)} rejected users")

    # Serialize data for workers (avoid pickling sklearn models)
    model_path = str(Path("models/credit_model.joblib").resolve())
    config_path = str(Path("configs/feature_config.yaml").resolve())

    # Save X_train as parquet for workers to load
    worker_train_path = str(Path("data/_worker_X_train.parquet").resolve())
    X_train.to_parquet(worker_train_path)
    meta_json = json.dumps(meta)

    # Serialize each user row as JSON
    user_jsons = [rejected_X.iloc[i].to_json() for i in range(len(rejected_X))]

    # ── Constrained evaluation ───────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("CONSTRAINED SYSTEM EVALUATION")
    print(f"{'=' * 60}")

    t0 = time.time()
    with mp.Pool(
        n_workers,
        initializer=_worker_init_constrained,
        initargs=(model_path, worker_train_path, meta_json, config_path),
    ) as pool:
        constrained_per_user = list(pool.imap(
            _worker_constrained, user_jsons, chunksize=4
        ))

    constrained_elapsed = time.time() - t0
    print(f"  Constrained done in {constrained_elapsed/60:.1f} min")

    # ── Naive evaluation ─────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("NAIVE DiCE EVALUATION (no constraints)")
    print(f"{'=' * 60}")

    t0 = time.time()
    with mp.Pool(
        n_workers,
        initializer=_worker_init_naive,
        initargs=(model_path, worker_train_path, meta_json, config_path),
    ) as pool:
        naive_per_user = list(pool.imap(
            _worker_naive, user_jsons, chunksize=4
        ))

    naive_elapsed = time.time() - t0
    print(f"  Naive done in {naive_elapsed/60:.1f} min")

    # ── Aggregate and save ───────────────────────────────────────────
    constrained = aggregate_results(constrained_per_user)
    naive = aggregate_results(naive_per_user)

    output = {
        "n_users": len(rejected_X),
        "constrained": constrained,
        "naive": naive,
        "elapsed_seconds": time.time() - start,
    }

    out_path = Path("results/batch_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Cleanup worker data
    Path(worker_train_path).unlink(missing_ok=True)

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
