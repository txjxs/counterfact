"""
Individual Recourse Page — Live single-user demo.
Select a rejected applicant, generate constrained recourse, see the roadmap.
"""

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Individual Recourse", page_icon="🔍", layout="wide")
st.title("Individual Recourse")
st.markdown("Select a rejected applicant and generate an actionable roadmap to approval.")

# Load shared resources from app.py
from app import load_resources
from src.constraint_engine import ConstraintEngine

resources = load_resources()
if resources is None:
    st.error("Resources not loaded. Go to the home page first.")
    st.stop()

model = resources["model"]
X_test = resources["X_test"]
y_test = resources["y_test"]
y_pred = resources["y_pred"]
meta = resources["meta"]
gen = resources["generator"]
engine = resources["engine"]

# Get rejected users
rejected_mask = y_pred == 1
rejected_X = X_test[rejected_mask]
rejected_y = y_test[rejected_mask]
rejected_indices = rejected_X.index.tolist()

# --- Formatting helpers ---
LABELS = ConstraintEngine.FEATURE_LABELS
fmt = ConstraintEngine._fmt_val


def fmt_value(feat, val):
    """Format a feature value for display, rounding appropriately."""
    return fmt(feat, val)


# --- SIDEBAR: User Selection ---
st.sidebar.header("Select Applicant")
user_idx = st.sidebar.slider(
    "Rejected user index",
    min_value=0,
    max_value=len(rejected_indices) - 1,
    value=0,
    help=f"Choose from {len(rejected_indices):,} rejected applicants",
)

selected_index = rejected_indices[user_idx]
user_row = rejected_X.loc[selected_index]
true_label = rejected_y.loc[selected_index]

# Show user info
st.sidebar.divider()
if true_label == 1:
    st.sidebar.markdown("**True outcome:** Default")
else:
    st.sidebar.markdown("**True outcome:** Fully Paid *(false rejection)*")
st.sidebar.markdown("**Model prediction:** Rejected")

# --- MAIN: User Profile ---
col_profile, col_action = st.columns([1, 1])

with col_profile:
    st.subheader("Applicant Profile")

    profile_data = []
    for feat in user_row.index:
        action = engine.features.get(feat, {}).get('actionability', 'unknown')
        profile_data.append({
            "Feature": LABELS.get(feat, feat),
            "Value": fmt_value(feat, user_row[feat]),
            "Status": {
                'immutable': '🔒 Fixed',
                'increasing': '📈 Can increase',
                'actionable': '✏️ Changeable',
            }.get(action, action),
        })

    profile_df = pd.DataFrame(profile_data)
    st.dataframe(profile_df, use_container_width=True, hide_index=True, height=500)
    st.caption("🔒 Fixed = cannot change | 📈 Can increase = only goes up | ✏️ Changeable = free to adjust")

# --- GENERATE RECOURSE ---
with col_action:
    st.subheader("Recourse Generation")

    if st.button("Generate Recourse", type="primary", use_container_width=True):
        with st.spinner("Running ConstraintEngine + DiCE (3-level fallback)..."):
            query = pd.DataFrame([user_row])
            result = gen.generate(query, verbose=False)

        if result.counterfactual is None:
            st.error("No recourse found at any level.")
            st.stop()

        # --- Metrics Row ---
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Confidence", f"{result.confidence:.0%}")
        with m2:
            st.metric("Difficulty", f"{result.cost.get('total_cost', 0):.1f}")
        with m3:
            st.metric("Changes", result.cost.get("num_features_changed", 0))
        with m4:
            level_labels = {1: "Strict", 2: "Relaxed", 3: "KD-Tree", 4: "None"}
            st.metric("Level", f"L{result.level} ({level_labels.get(result.level, '?')})")

        # --- Validity ---
        if result.is_valid:
            st.success("**Valid** — this plan flips the prediction to Approved with zero violations")
        else:
            st.warning(f"**Partial** — {len(result.violations)} violation(s) remain")
            for v in result.violations:
                st.caption(f"  - {v}")

        # --- Changes Required Table ---
        st.markdown("#### What to Change")

        actions = []     # things the user does
        consequences = []  # things that change automatically

        for feat in user_row.index:
            orig = user_row[feat]
            cf_val = result.counterfactual[feat]
            if orig == cf_val:
                continue

            label = LABELS.get(feat, feat)
            orig_fmt = fmt_value(feat, orig)
            cf_fmt = fmt_value(feat, cf_val)
            cost_w = engine.features.get(feat, {}).get('cost_weight', '-')

            if isinstance(orig, (int, float, np.integer, np.floating)):
                direction = "↑" if float(cf_val) > float(orig) else "↓"
                pct = (float(cf_val) - float(orig)) / float(orig) * 100 if float(orig) != 0 else 0
                pct_str = f"{pct:+.1f}%"
            else:
                direction = "→"
                pct_str = "—"

            row_data = {
                "Feature": label,
                "Current": orig_fmt,
                "Target": cf_fmt,
                "Direction": direction,
                "Change": pct_str,
                "Difficulty": cost_w,
            }

            if feat in engine.causal_derived_features:
                row_data["Feature"] = f"{label} *(auto)*"
                row_data["Difficulty"] = "—"
                consequences.append(row_data)
            else:
                actions.append(row_data)

        all_changes = actions + consequences
        if all_changes:
            st.dataframe(
                pd.DataFrame(all_changes),
                use_container_width=True, hide_index=True,
            )
            if consequences:
                st.caption("*(auto)* = changes automatically as a consequence of other changes")
        else:
            st.info("No feature changes required.")

        # --- Roadmap ---
        st.markdown("#### Roadmap to Approval")
        st.code(result.advice, language=None)

        # --- Side-by-side profile comparison ---
        with st.expander("Full Profile Comparison (Original vs Counterfactual)"):
            comparison = []
            for feat in user_row.index:
                orig = user_row[feat]
                cf_val = result.counterfactual[feat]
                changed = orig != cf_val
                action = engine.features.get(feat, {}).get('actionability', '?')
                comparison.append({
                    "Feature": LABELS.get(feat, feat),
                    "Original": fmt_value(feat, orig),
                    "Counterfactual": fmt_value(feat, cf_val),
                    "Changed?": "Yes" if changed else "",
                    "Type": action,
                })

            st.dataframe(
                pd.DataFrame(comparison),
                use_container_width=True, hide_index=True,
            )

        # --- Naive DiCE comparison ---
        with st.expander("Compare: What would NAIVE DiCE suggest? (no constraints)"):
            st.markdown(
                "Running DiCE **without** the ConstraintEngine — no immutability, "
                "no monotonicity, no causal links. This shows what a naive system "
                "would recommend."
            )

            with st.spinner("Running naive DiCE..."):
                import dice_ml

                try:
                    naive_exp = dice_ml.Dice(
                        gen.dice_data, gen.dice_model, method="genetic"
                    )
                    naive_result = naive_exp.generate_counterfactuals(
                        query_instances=query,
                        total_CFs=3,
                        desired_class=0,
                    )

                    cf_list = naive_result.cf_examples_list[0]
                    if cf_list.final_cfs_df is not None and len(cf_list.final_cfs_df) > 0:
                        naive_cf = cf_list.final_cfs_df.iloc[0].drop("loan_status", errors="ignore")

                        # Validate through ConstraintEngine
                        is_valid_naive, violations_naive = engine.validate_counterfactual(
                            user_row, naive_cf
                        )

                        st.error(f"Naive DiCE: **{len(violations_naive)} violations** found")
                        for v in violations_naive:
                            st.caption(f"  - {v}")

                        # Show what naive DiCE changed
                        naive_changes = []
                        for feat in user_row.index:
                            if feat in naive_cf.index and user_row[feat] != naive_cf[feat]:
                                action = engine.features.get(feat, {}).get('actionability', '?')
                                naive_changes.append({
                                    "Feature": LABELS.get(feat, feat),
                                    "Current": fmt_value(feat, user_row[feat]),
                                    "Naive Suggestion": fmt_value(feat, naive_cf[feat]),
                                    "Type": action,
                                    "Feasible?": "No" if action == "immutable" else "Yes",
                                })

                        if naive_changes:
                            st.dataframe(
                                pd.DataFrame(naive_changes),
                                use_container_width=True, hide_index=True,
                            )

                        st.markdown(
                            f"**Summary:** Naive DiCE suggests {len(naive_changes)} changes "
                            f"with **{len(violations_naive)} violations**. "
                            f"Our constrained system suggests {len(actions)} actions "
                            f"with **{len(result.violations)} violations**."
                        )
                    else:
                        st.info("Naive DiCE also found no counterfactuals for this user.")
                except Exception as e:
                    st.warning(f"Naive DiCE failed: {e}")
