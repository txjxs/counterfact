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

# Show user profile
st.sidebar.divider()
st.sidebar.markdown(f"**True outcome:** {'Default' if true_label == 1 else 'Fully Paid (false rejection!)'}")
st.sidebar.markdown(f"**Model prediction:** Rejected")

# --- MAIN: User Profile ---
col_profile, col_action = st.columns([1, 1])

with col_profile:
    st.subheader("Applicant Profile")

    immutable_feats = set(engine.get_immutable_features())

    profile_data = []
    for feat in user_row.index:
        action = engine.features.get(feat, {}).get('actionability', 'unknown')
        profile_data.append({
            "Feature": feat,
            "Value": user_row[feat],
            "Actionability": action,
        })

    profile_df = pd.DataFrame(profile_data)

    # Style: gray out immutable, green for actionable
    def color_actionability(row):
        if row["Actionability"] == "immutable":
            return ["color: #999; background-color: #f5f5f5"] * len(row)
        elif row["Actionability"] == "increasing":
            return ["color: #1976D2; background-color: #E3F2FD"] * len(row)
        else:
            return ["color: #2E7D32; background-color: #E8F5E9"] * len(row)

    st.dataframe(
        profile_df.style.apply(color_actionability, axis=1),
        use_container_width=True,
        hide_index=True,
        height=500,
    )

    st.caption("🔒 Gray = immutable | 🔵 Blue = increasing only | 🟢 Green = actionable")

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
            st.metric("Total Cost", f"{result.cost.get('total_cost', 0):.1f}")
        with m3:
            st.metric("Features Changed", result.cost.get("num_features_changed", 0))
        with m4:
            level_labels = {1: "Strict", 2: "Relaxed", 3: "KD-Tree", 4: "None"}
            st.metric("Fallback Level", f"L{result.level} ({level_labels.get(result.level, '?')})")

        # --- Validity ---
        if result.is_valid:
            st.success("Counterfactual is VALID — flips prediction to Approved")
        else:
            st.warning(f"Counterfactual has {len(result.violations)} violation(s)")
            for v in result.violations:
                st.caption(f"  - {v}")

        # --- Change Summary Table ---
        st.markdown("#### Changes Required")
        changes = []
        for feat in user_row.index:
            orig = user_row[feat]
            cf_val = result.counterfactual[feat]
            if orig != cf_val:
                action = engine.features.get(feat, {}).get('actionability', '?')
                cost_w = engine.features.get(feat, {}).get('cost_weight', '?')
                feat_cost = result.cost.get('feature_costs', {}).get(feat, 0)

                if isinstance(orig, (int, float, np.integer, np.floating)):
                    direction = "↑" if float(cf_val) > float(orig) else "↓"
                    pct = (float(cf_val) - float(orig)) / float(orig) * 100 if float(orig) != 0 else 0
                    pct_str = f"{pct:+.1f}%"
                else:
                    direction = "→"
                    pct_str = "—"

                changes.append({
                    "Feature": feat,
                    "Original": orig,
                    "New": cf_val,
                    "Direction": direction,
                    "% Change": pct_str,
                    "Cost Weight": cost_w,
                    "Feature Cost": f"{feat_cost:.2f}",
                })

        if changes:
            st.dataframe(pd.DataFrame(changes), use_container_width=True, hide_index=True)
        else:
            st.info("No feature changes required.")

        # --- Roadmap ---
        st.markdown("#### Roadmap to Approval")
        st.info(result.advice)

        # --- Side-by-side profile comparison ---
        with st.expander("Full Profile Comparison (Original vs Counterfactual)"):
            comparison = pd.DataFrame({
                "Feature": user_row.index,
                "Original": user_row.values,
                "Counterfactual": [result.counterfactual[f] for f in user_row.index],
                "Changed": [user_row[f] != result.counterfactual[f] for f in user_row.index],
                "Actionability": [engine.features.get(f, {}).get('actionability', '?') for f in user_row.index],
            })

            def highlight_changed(row):
                if row["Changed"]:
                    return ["background-color: #C8E6C9"] * len(row)
                elif row["Actionability"] == "immutable":
                    return ["background-color: #F5F5F5"] * len(row)
                return [""] * len(row)

            st.dataframe(
                comparison.style.apply(highlight_changed, axis=1),
                use_container_width=True,
                hide_index=True,
            )

        # --- Naive DiCE comparison ---
        with st.expander("Compare: What would NAIVE DiCE suggest? (no constraints)"):
            st.markdown("""
            Running DiCE **without** the ConstraintEngine — no immutability, no monotonicity,
            no causal links. This shows what a naive system would recommend.
            """)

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
                                    "Feature": feat,
                                    "Original": user_row[feat],
                                    "Naive Suggestion": naive_cf[feat],
                                    "Actionability": action,
                                    "Feasible?": "No" if action == "immutable" else "Yes",
                                })

                        if naive_changes:
                            st.dataframe(pd.DataFrame(naive_changes), use_container_width=True, hide_index=True)

                        st.markdown(f"""
                        **Summary:** Naive DiCE suggests {len(naive_changes)} changes with
                        {len(violations_naive)} constraint violations.
                        Our constrained system suggests {len(changes)} changes with
                        {len(result.violations)} violations.
                        """)
                    else:
                        st.info("Naive DiCE also found no counterfactuals for this user.")
                except Exception as e:
                    st.warning(f"Naive DiCE failed: {e}")
