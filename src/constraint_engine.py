"""
constraint_engine.py — The Feasibility Engine (Thesis Contribution)
====================================================================
This is the core innovation: a constraint architecture that wraps DiCE's
optimizer to filter out impossible advice, enforce causal dependencies,
and score counterfactuals by real-world actionability cost.

Architecture Overview:
    1. PRE-GENERATION:  Build permitted_range and features_to_vary for DiCE
    2. POST-GENERATION: Validate CFs, apply causal links, compute costs
    3. RANKING:         Score and rank CFs by actionability

How Causal Links Work (answering your question):
    DiCE generates a counterfactual → we POST-PROCESS it:
    1. Check if any "trigger" feature was changed
    2. If yes, recalculate the "affected" feature using the formula
    3. Re-run the model prediction on the FIXED counterfactual
    4. If the CF still flips the prediction → keep it
    5. If the fix broke the prediction → discard it
    This is much simpler than modifying DiCE's internal optimizer.
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ConstraintEngine:
    """
    The Feasibility Engine that makes counterfactual explanations actionable.

    Responsibilities:
    - Define which features can/cannot change (immutability)
    - Set permitted ranges for continuous features (monotonicity)
    - Apply causal dependencies after CF generation (causal links)
    - Validate integer and categorical constraints
    - Score CFs by actionability cost
    """

    def __init__(self, config_path: str = "configs/feature_config.yaml"):
        """Load feature configuration from YAML."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.features = self.config.get('features', {})
        self.causal_links = self.config.get('causal_links', [])
        self.integer_features = self.config.get('integer_features', [])
        self.categorical_ordering = self.config.get('categorical_ordering', {})

        # Features that are the "affected" side of a causal link are derived
        # values (e.g., installment = f(loan_amnt, int_rate, term)).
        # They may be marked immutable (user can't control them directly)
        # but SHOULD change when their trigger changes. Exempt from
        # immutability enforcement in validate/fix.
        self.causal_derived_features = {
            link['affected'] for link in self.causal_links
        }

    # ================================================================
    # PRE-GENERATION: Build constraints for DiCE
    # ================================================================

    def get_features_to_vary(self) -> List[str]:
        """
        Return list of features DiCE is ALLOWED to change.
        Excludes all immutable features.
        """
        return [
            name for name, meta in self.features.items()
            if meta.get('actionability') != 'immutable'
        ]

    def get_immutable_features(self) -> List[str]:
        """Return list of features that CANNOT change.

        Excludes causal-derived features (e.g., installment) which are
        marked immutable (user can't control directly) but legitimately
        change as a consequence of their trigger feature changing.
        """
        return [
            name for name, meta in self.features.items()
            if meta.get('actionability') == 'immutable'
            and name not in self.causal_derived_features
        ]

    def get_permitted_ranges(self, original_instance: pd.Series) -> Dict:
        """
        Build DiCE-compatible permitted_range dict based on the original
        user's values.

        For 'increasing' features: [current_value, current + max_increase]
        For 'actionable' features: [min, max] from config
        For features with 'permitted_values': use those exact values

        Parameters
        ----------
        original_instance : pd.Series
            The rejected user's current feature values.

        Returns
        -------
        Dict mapping feature_name → [min, max] or list of allowed values.
        """
        permitted = {}

        for name, meta in self.features.items():
            actionability = meta.get('actionability')
            if actionability == 'immutable':
                continue

            if 'permitted_values' in meta:
                # Discrete set of allowed values (e.g., term: [36, 60])
                permitted[name] = meta['permitted_values']

            elif 'permitted_range' in meta:
                range_mode = meta.get('permitted_range_mode', 'absolute')
                prange = meta['permitted_range']

                if range_mode == 'relative' and name in original_instance.index:
                    current_val = original_instance[name]
                    if actionability == 'increasing':
                        # Can only go UP from current value
                        permitted[name] = [
                            float(current_val),
                            float(current_val + prange[1])
                        ]
                    else:
                        permitted[name] = [
                            float(current_val + prange[0]),
                            float(current_val + prange[1])
                        ]
                else:
                    # Absolute range
                    if actionability == 'increasing' and name in original_instance.index:
                        # Floor at current value (can't decrease)
                        current_val = original_instance[name]
                        permitted[name] = [
                            float(max(prange[0], current_val)),
                            float(prange[1])
                        ]
                    else:
                        permitted[name] = [float(prange[0]), float(prange[1])]

        return permitted

    def get_feature_weights(self) -> Dict[str, float]:
        """
        Return cost weights for DiCE's feature_weights parameter.
        Higher weight = DiCE will try harder to NOT change that feature.

        We invert the cost: expensive features get higher weight (harder to change).
        """
        weights = {}
        for name, meta in self.features.items():
            if meta.get('actionability') == 'immutable':
                continue
            cost = meta.get('cost_weight', 1)
            # DiCE interprets higher weight as "more important to stay close"
            # So expensive-to-change features get high weights
            weights[name] = float(cost)
        return weights

    # ================================================================
    # POST-GENERATION: Validate and fix counterfactuals
    # ================================================================

    def apply_causal_links(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
    ) -> pd.Series:
        """
        Apply causal dependency rules to a counterfactual.

        If a trigger feature was changed, recalculate affected features.

        Parameters
        ----------
        original : pd.Series
            The original rejected user's features.
        counterfactual : pd.Series
            The generated counterfactual (may have inconsistencies).

        Returns
        -------
        pd.Series
            The fixed counterfactual with causal consistency.
        """
        cf = counterfactual.copy()

        for link in self.causal_links:
            trigger = link['trigger']
            affected = link['affected']
            formula = link['formula']

            # Only apply if the trigger feature actually changed
            if trigger in original.index and trigger in cf.index:
                if original[trigger] != cf[trigger]:
                    try:
                        # Build evaluation context with all current values
                        context = cf.to_dict()

                        # Special handling: compute credit_limit from original data
                        if 'credit_limit' in formula:
                            orig_bal = original.get('revol_bal', 0)
                            orig_util = original.get('revol_util', 1)
                            if orig_util > 0:
                                context['credit_limit'] = orig_bal / (orig_util / 100)
                            else:
                                context['credit_limit'] = orig_bal

                        # Evaluate the formula
                        result = eval(formula, {"__builtins__": {}}, context)
                        cf[affected] = result

                    except Exception as e:
                        print(f"  WARNING: Causal link {trigger}→{affected} "
                              f"failed: {e}")

        return cf

    def validate_counterfactual(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
    ) -> Tuple[bool, List[str]]:
        """
        Check a counterfactual for constraint violations.

        Returns
        -------
        is_valid : bool
            True if no violations found.
        violations : list of str
            Human-readable descriptions of each violation.
        """
        violations = []
        cf = counterfactual

        # 1. Check immutable features weren't changed
        for feat in self.get_immutable_features():
            if feat in original.index and feat in cf.index:
                if original[feat] != cf[feat]:
                    violations.append(
                        f"IMMUTABLE VIOLATION: {feat} changed from "
                        f"{original[feat]} to {cf[feat]}"
                    )

        # 2. Check increasing-only features didn't decrease
        for name, meta in self.features.items():
            if meta.get('actionability') == 'increasing':
                if name in original.index and name in cf.index:
                    if cf[name] < original[name]:
                        violations.append(
                            f"MONOTONICITY VIOLATION: {name} decreased from "
                            f"{original[name]} to {cf[name]}"
                        )

        # 3. Check integer constraints
        for feat in self.integer_features:
            if feat in cf.index:
                val = cf[feat]
                if isinstance(val, float) and val != int(val):
                    violations.append(
                        f"INTEGER VIOLATION: {feat} = {val} (not a whole number)"
                    )

        # 4. Check permitted ranges
        for name, meta in self.features.items():
            if 'permitted_values' in meta and name in cf.index:
                if cf[name] not in meta['permitted_values']:
                    violations.append(
                        f"VALUE VIOLATION: {name} = {cf[name]}, "
                        f"allowed: {meta['permitted_values']}"
                    )

        return len(violations) == 0, violations

    def fix_counterfactual(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
    ) -> pd.Series:
        """
        Attempt to fix constraint violations in a counterfactual.

        - Round integer features
        - Clip to permitted ranges
        - Apply causal links
        """
        cf = counterfactual.copy()

        # 1. Restore immutable features to original values
        for feat in self.get_immutable_features():
            if feat in original.index and feat in cf.index:
                cf[feat] = original[feat]

        # 2. Round integer features
        for feat in self.integer_features:
            if feat in cf.index and isinstance(cf[feat], float):
                cf[feat] = round(cf[feat])

        # 3. Enforce monotonicity for increasing-only features
        for name, meta in self.features.items():
            if meta.get('actionability') == 'increasing':
                if name in original.index and name in cf.index:
                    cf[name] = max(cf[name], original[name])

        # 4. Clip to permitted ranges (respecting relative mode)
        for name, meta in self.features.items():
            if 'permitted_range' in meta and name in cf.index:
                prange = meta['permitted_range']
                range_mode = meta.get('permitted_range_mode', 'absolute')

                if range_mode == 'relative' and name in original.index:
                    current_val = float(original[name])
                    abs_min = current_val + prange[0]
                    abs_max = current_val + prange[1]
                    cf[name] = np.clip(cf[name], abs_min, abs_max)
                else:
                    cf[name] = np.clip(cf[name], prange[0], prange[1])

        # 5. Apply causal links
        cf = self.apply_causal_links(original, cf)

        return cf

    # ================================================================
    # SCORING: Compute actionability cost
    # ================================================================

    def compute_actionability_cost(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
    ) -> Dict:
        """
        Compute the weighted actionability cost of a counterfactual.

        Returns both the total cost and per-feature breakdown.
        """
        total_cost = 0.0
        feature_costs = {}
        features_changed = []

        for name, meta in self.features.items():
            if name not in original.index or name not in counterfactual.index:
                continue

            orig_val = original[name]
            cf_val = counterfactual[name]

            if orig_val == cf_val:
                continue

            features_changed.append(name)
            weight = meta.get('cost_weight', 1)

            if meta['type'] == 'continuous':
                # Normalized absolute difference × weight
                diff = abs(float(cf_val) - float(orig_val))
                # Normalize by the feature's permitted range
                if 'permitted_range' in meta:
                    prange = meta['permitted_range']
                    range_size = prange[1] - prange[0]
                    if range_size > 0:
                        diff = diff / range_size
                feature_costs[name] = diff * weight
            else:
                # Categorical: binary cost (changed or not) × weight
                feature_costs[name] = weight

            total_cost += feature_costs[name]

        return {
            'total_cost': total_cost,
            'feature_costs': feature_costs,
            'features_changed': features_changed,
            'num_features_changed': len(features_changed),
        }

    # ================================================================
    # SUMMARY: Human-readable recourse advice
    # ================================================================

    # Human-readable names for features
    FEATURE_LABELS = {
        'loan_amnt': 'Loan Amount',
        'term': 'Loan Term (months)',
        'int_rate': 'Interest Rate',
        'installment': 'Monthly Installment',
        'grade': 'Credit Grade',
        'sub_grade': 'Credit Sub-Grade',
        'emp_length': 'Employment Length (years)',
        'home_ownership': 'Home Ownership',
        'annual_inc': 'Annual Income',
        'verification_status': 'Verification Status',
        'purpose': 'Loan Purpose',
        'dti': 'Debt-to-Income Ratio',
        'delinq_2yrs': 'Delinquencies (2yr)',
        'inq_last_6mths': 'Inquiries (6mo)',
        'open_acc': 'Open Accounts',
        'pub_rec': 'Public Records',
        'revol_bal': 'Revolving Balance',
        'revol_util': 'Revolving Utilization (%)',
        'total_acc': 'Total Accounts',
        'fico_range_low': 'FICO (low)',
        'fico_range_high': 'FICO (high)',
    }

    @staticmethod
    def _fmt_val(name: str, val) -> str:
        """Format a feature value for display."""
        if isinstance(val, str):
            return val
        if name in ('annual_inc', 'loan_amnt', 'revol_bal', 'installment'):
            return f"${val:,.0f}"
        if name in ('int_rate', 'revol_util', 'dti'):
            return f"{val:.1f}%"
        if isinstance(val, float) and val == int(val):
            return str(int(val))
        if isinstance(val, float):
            return f"{val:.1f}"
        return str(val)

    def generate_advice(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
    ) -> str:
        """
        Generate human-readable advice from a counterfactual.

        Skips causal-derived features (installment, revol_util) since
        those change automatically as a consequence of other actions.
        """
        action_lines = []
        consequence_lines = []

        step = 1
        for name, meta in self.features.items():
            if name not in original.index or name not in counterfactual.index:
                continue

            orig_val = original[name]
            cf_val = counterfactual[name]

            if orig_val == cf_val:
                continue

            label = self.FEATURE_LABELS.get(name, name)
            orig_fmt = self._fmt_val(name, orig_val)
            cf_fmt = self._fmt_val(name, cf_val)

            # Causal-derived features are consequences, not user actions
            if name in self.causal_derived_features:
                consequence_lines.append(
                    f"  → {label} will automatically adjust: "
                    f"{orig_fmt} → {cf_fmt}"
                )
                continue

            if meta['type'] == 'continuous':
                direction = "Increase" if cf_val > orig_val else "Reduce"
                action_lines.append(
                    f"  Step {step}: {direction} {label} "
                    f"from {orig_fmt} to {cf_fmt}"
                )
            else:
                action_lines.append(
                    f"  Step {step}: Change {label} "
                    f"from '{orig_val}' to '{cf_val}'"
                )

            step += 1

        lines = ["YOUR ROADMAP TO APPROVAL"]
        lines.append("─" * 36)

        if action_lines:
            lines.extend(action_lines)
        else:
            lines.append("  No changes needed — you should already qualify!")

        if consequence_lines:
            lines.append("")
            lines.append("  Automatic consequences:")
            lines.extend(consequence_lines)

        cost = self.compute_actionability_cost(original, counterfactual)
        num_actions = step - 1
        lines.append("")
        lines.append(f"  Difficulty Score: {cost['total_cost']:.1f}")
        lines.append(f"  Actions required: {num_actions}")

        return "\n".join(lines)


if __name__ == "__main__":
    # Quick test
    engine = ConstraintEngine()
    print("Features to vary:", engine.get_features_to_vary())
    print("\nImmutable features:", engine.get_immutable_features())
    print("\nFeature weights:", engine.get_feature_weights())
