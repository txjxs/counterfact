"""
recourse_generator.py — The Orchestrator (Edge-Case Router)
============================================================
Ties together DiCE optimization + ConstraintEngine to generate
actionable recourse with progressive fallback:

    Level 1: Strict constraints (genetic method)
    Level 2: Relaxed constraints (allow more features to vary)
    Level 3: KD-Tree fallback (find closest real approved person)

Usage:
    from src.recourse_generator import RecourseGenerator
    gen = RecourseGenerator(model, X_train, feature_meta)
    result = gen.generate(rejected_user)
"""

import dice_ml
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from .constraint_engine import ConstraintEngine


class RecourseResult:
    """Container for a single recourse result."""

    def __init__(
        self,
        original: pd.Series,
        counterfactual: Optional[pd.Series],
        method_used: str,
        level: int,
        is_valid: bool,
        violations: List[str],
        cost: Dict,
        advice: str,
        confidence: float,
    ):
        self.original = original
        self.counterfactual = counterfactual
        self.method_used = method_used
        self.level = level
        self.is_valid = is_valid
        self.violations = violations
        self.cost = cost
        self.advice = advice
        self.confidence = confidence

    def __repr__(self):
        status = "✅ FOUND" if self.counterfactual is not None else "❌ NO RECOURSE"
        return (
            f"RecourseResult({status}, method={self.method_used}, "
            f"level={self.level}, cost={self.cost.get('total_cost', 'N/A'):.1f})"
        )

    def to_dict(self):
        return {
            'method': self.method_used,
            'level': self.level,
            'is_valid': self.is_valid,
            'num_violations': len(self.violations),
            'total_cost': self.cost.get('total_cost', None),
            'num_features_changed': self.cost.get('num_features_changed', None),
            'confidence': self.confidence,
            'has_recourse': self.counterfactual is not None,
        }


class RecourseGenerator:
    """
    Orchestrator that generates actionable counterfactual recourse
    with progressive fallback levels.
    """

    def __init__(
        self,
        model,
        X_train: pd.DataFrame,
        feature_meta: dict,
        config_path: str = "configs/feature_config.yaml",
        target_name: str = "loan_status",
    ):
        """
        Parameters
        ----------
        model : trained sklearn model
        X_train : DataFrame
            Training data for DiCE data interface.
        feature_meta : dict
            From data_loader containing 'continuous' and 'categorical'.
        config_path : str
            Path to feature_config.yaml.
        target_name : str
            Name of the target column.
        """
        self.model = model
        self.X_train = X_train
        self.feature_meta = feature_meta
        self.target_name = target_name
        self.engine = ConstraintEngine(config_path)

        # Build DiCE interfaces
        self._setup_dice()

    def _setup_dice(self):
        """Initialize DiCE Data and Model objects."""
        # DiCE Data needs a DataFrame with the outcome column
        train_with_target = self.X_train.copy()
        train_with_target[self.target_name] = 0  # placeholder

        self.dice_data = dice_ml.Data(
            dataframe=train_with_target,
            continuous_features=self.feature_meta['continuous'],
            outcome_name=self.target_name,
        )

        self.dice_model = dice_ml.Model(
            model=self.model,
            backend='sklearn',
        )

    def generate(
        self,
        query_instance: pd.DataFrame,
        desired_class: int = 0,
        total_cfs: int = 3,
        verbose: bool = True,
    ) -> RecourseResult:
        """
        Generate actionable recourse with progressive fallback.

        Parameters
        ----------
        query_instance : DataFrame (1 row)
            The rejected user's features.
        desired_class : int
            The class we want to flip to (0 = Fully Paid).
        total_cfs : int
            Number of counterfactuals to generate per attempt.
        verbose : bool

        Returns
        -------
        RecourseResult
        """
        original = query_instance.iloc[0]

        # ============================================
        # LEVEL 1: Strict Constraints (Genetic Method)
        # ============================================
        if verbose:
            print("\n🔒 Level 1: Trying STRICT constraints (genetic)...")

        result = self._try_dice(
            query_instance, original,
            method="genetic",
            features_to_vary=self.engine.get_features_to_vary(),
            permitted_range=self.engine.get_permitted_ranges(original),
            total_cfs=total_cfs,
            desired_class=desired_class,
            level=1,
        )
        if result is not None and result.is_valid:
            if verbose:
                print("  ✅ Found recourse at Level 1!")
            return result

        # Store best invalid result as fallback
        best_invalid = result

        # ============================================
        # LEVEL 2: Relaxed Constraints (More features)
        # ============================================
        if verbose:
            print("\n🔓 Level 2: Trying RELAXED constraints (genetic)...")

        # Allow ALL non-immutable features (remove cost-based restrictions)
        relaxed_features = [
            name for name, meta in self.engine.features.items()
            if meta.get('actionability') != 'immutable'
        ]

        # Widen permitted ranges by 50%
        relaxed_ranges = self.engine.get_permitted_ranges(original)
        for feat, rng in relaxed_ranges.items():
            if isinstance(rng, list) and len(rng) == 2:
                span = rng[1] - rng[0]
                relaxed_ranges[feat] = [
                    rng[0] - span * 0.25,
                    rng[1] + span * 0.25,
                ]

        result = self._try_dice(
            query_instance, original,
            method="genetic",
            features_to_vary=relaxed_features,
            permitted_range=relaxed_ranges,
            total_cfs=total_cfs,
            desired_class=desired_class,
            level=2,
        )
        if result is not None and result.is_valid:
            if verbose:
                print("  ✅ Found recourse at Level 2 (relaxed)!")
            return result
        if result is not None and (best_invalid is None or result.cost.get('total_cost', float('inf')) < best_invalid.cost.get('total_cost', float('inf'))):
            best_invalid = result

        # ============================================
        # LEVEL 3: KD-Tree Fallback (Long-Term Plan)
        # ============================================
        if verbose:
            print("\n🌳 Level 3: KD-Tree fallback (finding nearest approved person)...")

        result = self._try_dice(
            query_instance, original,
            method="kdtree",
            features_to_vary="all",  # KD-Tree searches full space
            permitted_range=None,
            total_cfs=total_cfs,
            desired_class=desired_class,
            level=3,
        )
        if result is not None and result.is_valid:
            if verbose:
                print("  ✅ Found long-term goal profile at Level 3!")
            return result
        if result is not None and (best_invalid is None or result.cost.get('total_cost', float('inf')) < best_invalid.cost.get('total_cost', float('inf'))):
            best_invalid = result

        # ============================================
        # LEVEL 4: Return best invalid result or no recourse
        # ============================================
        if best_invalid is not None:
            if verbose:
                print(f"\n⚠️ Returning best result from Level {best_invalid.level} (has violations)")
            return best_invalid

        if verbose:
            print("\n❌ No recourse found at any level.")

        return RecourseResult(
            original=original,
            counterfactual=None,
            method_used="none",
            level=4,
            is_valid=False,
            violations=["No counterfactual found at any constraint level"],
            cost={'total_cost': float('inf'), 'num_features_changed': 0},
            advice="⚠️ Unable to generate a recourse plan for this profile.",
            confidence=0.0,
        )

    def _try_dice(
        self,
        query_instance: pd.DataFrame,
        original: pd.Series,
        method: str,
        features_to_vary,
        permitted_range: Optional[Dict],
        total_cfs: int,
        desired_class: int,
        level: int,
    ) -> Optional[RecourseResult]:
        """
        Attempt to generate counterfactuals using DiCE with given constraints.

        Returns None if DiCE finds no counterfactuals.
        Returns the BEST RecourseResult (lowest cost) if successful.
        """
        try:
            exp = dice_ml.Dice(
                self.dice_data,
                self.dice_model,
                method=method,
            )

            kwargs = {
                'query_instances': query_instance,
                'total_CFs': total_cfs,
                'desired_class': desired_class,
            }

            if features_to_vary != "all":
                # Only pass features that actually exist in the data
                valid_features = [
                    f for f in features_to_vary
                    if f in query_instance.columns
                ]
                kwargs['features_to_vary'] = valid_features

            if permitted_range is not None:
                # Only pass ranges for features that exist
                valid_ranges = {
                    k: v for k, v in permitted_range.items()
                    if k in query_instance.columns
                }
                kwargs['permitted_range'] = valid_ranges

            dice_result = exp.generate_counterfactuals(**kwargs)

            # Extract the counterfactual DataFrames
            cf_list = dice_result.cf_examples_list[0]
            if cf_list.final_cfs_df is None or len(cf_list.final_cfs_df) == 0:
                return None

            cfs_df = cf_list.final_cfs_df.drop(
                columns=[self.target_name], errors='ignore'
            )

            # Post-process each counterfactual and pick the best one
            best_result = None
            best_cost = float('inf')

            for idx in range(len(cfs_df)):
                cf = cfs_df.iloc[idx]

                # 1. Fix constraint violations
                cf_fixed = self.engine.fix_counterfactual(original, cf)

                # 2. Apply causal links
                cf_fixed = self.engine.apply_causal_links(original, cf_fixed)

                # 3. Validate
                is_valid, violations = self.engine.validate_counterfactual(
                    original, cf_fixed
                )

                # 4. Re-verify with model (does it still flip?)
                cf_df = pd.DataFrame([cf_fixed])
                try:
                    pred = self.model.predict(cf_df)[0]
                    still_flips = (pred == desired_class)
                except Exception:
                    still_flips = False

                if not still_flips:
                    violations.append("CF no longer flips prediction after post-processing")
                    is_valid = False

                # 5. Compute cost
                cost = self.engine.compute_actionability_cost(original, cf_fixed)

                # 6. Compute confidence (0-1 scale)
                confidence = self._compute_confidence(level, is_valid, cost)

                if cost['total_cost'] < best_cost and is_valid:
                    best_cost = cost['total_cost']
                    advice = self.engine.generate_advice(original, cf_fixed)
                    best_result = RecourseResult(
                        original=original,
                        counterfactual=cf_fixed,
                        method_used=method,
                        level=level,
                        is_valid=is_valid,
                        violations=violations,
                        cost=cost,
                        advice=advice,
                        confidence=confidence,
                    )

            # If no valid CF found, return the last one anyway (with violations noted)
            if best_result is None and len(cfs_df) > 0:
                cf = cfs_df.iloc[0]
                cf_fixed = self.engine.fix_counterfactual(original, cf)
                is_valid, violations = self.engine.validate_counterfactual(
                    original, cf_fixed
                )
                cost = self.engine.compute_actionability_cost(original, cf_fixed)
                confidence = self._compute_confidence(level, False, cost)
                advice = self.engine.generate_advice(original, cf_fixed)
                best_result = RecourseResult(
                    original=original,
                    counterfactual=cf_fixed,
                    method_used=method,
                    level=level,
                    is_valid=is_valid,
                    violations=violations,
                    cost=cost,
                    advice=advice,
                    confidence=confidence,
                )

            return best_result

        except Exception as e:
            # DiCE throws UserConfigValidationException when no CFs found
            if "No counterfactuals found" in str(e):
                return None
            # Re-raise unexpected errors
            raise

    def _compute_confidence(
        self, level: int, is_valid: bool, cost: Dict
    ) -> float:
        """
        Compute a confidence score (0-1) for a recourse result.

        - Level 1 strict = high confidence
        - Level 3 KD-Tree = lower confidence (long-term plan)
        - Invalid CFs = reduced confidence
        """
        base_confidence = {1: 0.9, 2: 0.7, 3: 0.4, 4: 0.0}
        conf = base_confidence.get(level, 0.0)

        if not is_valid:
            conf *= 0.3

        # Penalize high-cost plans
        total_cost = cost.get('total_cost', 0)
        if total_cost > 100:
            conf *= 0.5
        elif total_cost > 50:
            conf *= 0.7

        return round(conf, 2)

    def generate_batch(
        self,
        rejected_users: pd.DataFrame,
        desired_class: int = 0,
        total_cfs: int = 3,
        verbose: bool = False,
    ) -> List[RecourseResult]:
        """
        Generate recourse for a batch of rejected users.
        Used by the evaluator for the 1,000-user evaluation.
        """
        results = []
        n = len(rejected_users)

        for i in range(n):
            if verbose and i % 50 == 0:
                print(f"  Processing user {i+1}/{n}...")

            query = rejected_users.iloc[i:i+1]
            result = self.generate(
                query,
                desired_class=desired_class,
                total_cfs=total_cfs,
                verbose=False,
            )
            results.append(result)

        return results
