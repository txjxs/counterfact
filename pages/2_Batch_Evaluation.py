"""
Batch Evaluation Page — Pre-computed results dashboard.
Shows comparison between naive DiCE and constrained system across many users.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Batch Evaluation", page_icon="📊", layout="wide")
st.title("📊 Batch Evaluation")
st.markdown(
    "Quantitative comparison of **Naive DiCE** (unconstrained counterfactuals) "
    "vs our **Constrained Feasibility Engine** across a sample of rejected loan applicants."
)

RESULTS_PATH = Path("results/batch_eval.json")

if not RESULTS_PATH.exists():
    st.error(
        "**Batch evaluation results not found.**\n\n"
        "Run: `python scripts/precompute_eval.py --n-users 50` (quick test) or\n"
        "`python scripts/precompute_eval.py --n-users 200` (thesis evaluation)"
    )
    st.stop()


@st.cache_data
def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


data = load_results()
constrained = data["constrained"]
naive = data["naive"]
n_users = data["n_users"]

st.info(f"Evaluated on **{n_users} rejected applicants** (predicted to default, need recourse)")

# ── KEY TAKEAWAY BOX ────────────────────────────────────────────────────
st.subheader("Key Takeaway")

# Compute dynamic takeaway text
validity_gain = constrained["validity"] - naive["validity"]
violation_drop = naive["violation_rate"] - constrained["violation_rate"]

st.success(
    f"**The Constrained Feasibility Engine eliminates {violation_drop:.0f}% of constraint violations** "
    f"while raising validity from {naive['validity']:.0f}% to {constrained['validity']:.0f}%. "
    f"Naive DiCE generates advice that is mathematically optimal but practically impossible "
    f"(e.g., 'lower your FICO score' or 'reduce your employment length'). "
    f"Our system enforces immutability, monotonicity, and causal consistency to produce "
    f"actionable roadmaps."
)

st.divider()

# ── METRIC DEFINITIONS ──────────────────────────────────────────────────
with st.expander("What do these metrics mean?", expanded=False):
    st.markdown("""
| Metric | Definition | Good Direction |
|--------|-----------|---------------|
| **Coverage** | % of users for whom *any* counterfactual was found | Higher is better |
| **Validity** | % of found CFs that actually flip the model prediction AND have zero constraint violations | Higher is better |
| **Violation Rate** | % of found CFs that violate at least one constraint (immutability, monotonicity, integer, range) | Lower is better |
| **Avg Sparsity** | Average number of features changed per CF (fewer changes = simpler advice) | Lower is better |
| **Avg Cost** | Weighted actionability cost — accounts for how expensive/difficult each change is | Lower is better |
| **Avg Confidence** | System's confidence in the recourse plan (0-1), based on constraint level and validity | Higher is better |
    """)

# ── HEADLINE METRICS ────────────────────────────────────────────────────
st.subheader("Headline Metrics")

metrics = [
    ("Coverage", constrained["coverage"], naive["coverage"], "%", True),
    ("Validity", constrained["validity"], naive["validity"], "%", True),
    ("Violation Rate", constrained["violation_rate"], naive["violation_rate"], "%", False),
    ("Avg Sparsity", constrained["avg_sparsity"], naive["avg_sparsity"], "", False),
    ("Avg Cost", constrained["avg_cost"], naive["avg_cost"], "", False),
    ("Avg Confidence", constrained["avg_confidence"], naive.get("avg_confidence", 0), "", True),
]

cols = st.columns(len(metrics))
for col, (name, const_val, naive_val, suffix, higher_better) in zip(cols, metrics):
    with col:
        delta = const_val - naive_val
        delta_color = "normal" if (delta > 0) == higher_better else "inverse"
        fmt_val = f"{const_val:.1f}{suffix}" if suffix == "%" else f"{const_val:.2f}"
        fmt_delta = f"{delta:+.1f}{suffix}" if suffix == "%" else f"{delta:+.2f}"
        st.metric(name, fmt_val, delta=f"{fmt_delta} vs naive", delta_color=delta_color)

st.caption(
    "Green deltas = constrained system is better. "
    "Each metric shows the constrained value with the delta compared to naive DiCE."
)

st.divider()

# ── SIDE-BY-SIDE COMPARISON TABLE ───────────────────────────────────────
st.subheader("Side-by-Side Comparison")

def winner_emoji(const_wins):
    return "✅ Constrained" if const_wins else "⚠️ Naive"

comparison_df = pd.DataFrame({
    "Metric": [
        "Coverage (%)", "Validity (%)", "Violation Rate (%)",
        "Avg Features Changed", "Avg Cost", "Avg Confidence",
    ],
    "What It Measures": [
        "Can the system find any recourse?",
        "Does the CF flip the prediction with zero violations?",
        "How often does the CF break real-world constraints?",
        "How many things must the user change? (simpler = better)",
        "How hard/expensive are the changes? (weighted sum)",
        "How confident is the system in the plan?",
    ],
    "Naive DiCE": [
        f"{naive['coverage']:.1f}", f"{naive['validity']:.1f}",
        f"{naive['violation_rate']:.1f}", f"{naive['avg_sparsity']:.2f}",
        f"{naive['avg_cost']:.2f}", f"{naive.get('avg_confidence', 0):.2f}",
    ],
    "Constrained": [
        f"{constrained['coverage']:.1f}", f"{constrained['validity']:.1f}",
        f"{constrained['violation_rate']:.1f}", f"{constrained['avg_sparsity']:.2f}",
        f"{constrained['avg_cost']:.2f}", f"{constrained['avg_confidence']:.2f}",
    ],
    "Winner": [
        winner_emoji(constrained['coverage'] >= naive['coverage']),
        winner_emoji(constrained['validity'] >= naive['validity']),
        winner_emoji(constrained['violation_rate'] <= naive['violation_rate']),
        winner_emoji(constrained['avg_sparsity'] <= naive['avg_sparsity']),
        winner_emoji(constrained['avg_cost'] <= naive['avg_cost']),
        winner_emoji(constrained['avg_confidence'] >= naive.get('avg_confidence', 0)),
    ],
})

st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.divider()

# ── DETAILED CHARTS ─────────────────────────────────────────────────────
st.subheader("Detailed Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "🚫 Violations", "📐 Sparsity", "💰 Cost", "🔄 Fallback Levels"
])

with tab1:
    st.markdown(
        "**What this shows:** The number of constraint violations by type. "
        "Naive DiCE freely changes protected features (FICO, delinquencies) "
        "and violates monotonicity (reducing income). Our engine eliminates these."
    )

    if "violation_breakdown" in naive:
        vb = naive["violation_breakdown"]
        fig = go.Figure(data=[
            go.Bar(
                name="Naive DiCE", x=list(vb.keys()), y=list(vb.values()),
                marker_color="#E53935",
                text=list(vb.values()), textposition="auto",
            ),
        ])
        if "violation_breakdown" in constrained:
            vb_c = constrained["violation_breakdown"]
            fig.add_trace(go.Bar(
                name="Constrained", x=list(vb_c.keys()), y=list(vb_c.values()),
                marker_color="#43A047",
                text=list(vb_c.values()), textposition="auto",
            ))
        fig.update_layout(
            title="Constraint Violations by Type",
            xaxis_title="Violation Type",
            yaxis_title="Count (total across all users)",
            barmode="group",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Interpretation
        immut_naive = vb.get("immutable", 0)
        immut_const = constrained.get("violation_breakdown", {}).get("immutable", 0)
        st.markdown(
            f"**Immutable violations** are the most critical: naive DiCE produced "
            f"**{immut_naive}** (suggesting changes to FICO, delinquencies, etc.) "
            f"vs **{immut_const}** for the constrained system."
        )
    else:
        st.info("Violation breakdown not available in results.")

with tab2:
    st.markdown(
        "**What this shows:** How many features each system changes per user. "
        "Lower sparsity = simpler, more actionable advice. "
        "A plan that changes 3 features is easier to follow than one that changes 15."
    )

    if "per_user" in constrained and "per_user" in naive:
        c_sparsity = [u["num_features_changed"] for u in constrained["per_user"] if u["has_recourse"]]
        n_sparsity = [u["num_features_changed"] for u in naive["per_user"] if u["has_recourse"]]

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=n_sparsity, name="Naive DiCE",
            marker_color="#E53935", opacity=0.7,
        ))
        fig.add_trace(go.Histogram(
            x=c_sparsity, name="Constrained",
            marker_color="#43A047", opacity=0.7,
        ))
        fig.update_layout(
            title="Features Changed per User (Sparsity)",
            xaxis_title="Number of Features Changed",
            yaxis_title="Number of Users",
            barmode="overlay",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        avg_c = np.mean(c_sparsity) if c_sparsity else 0
        avg_n = np.mean(n_sparsity) if n_sparsity else 0
        st.markdown(
            f"The constrained system changes **{avg_c:.1f} features** on average "
            f"vs **{avg_n:.1f}** for naive DiCE — "
            f"a **{((avg_n - avg_c) / avg_n * 100) if avg_n > 0 else 0:.0f}% reduction** "
            f"in plan complexity."
        )

with tab3:
    st.markdown(
        "**What this shows:** The weighted actionability cost of each plan. "
        "Cost accounts for *how hard* each change is (income changes are weighted "
        "50x vs purpose changes at 2x). Lower cost = more achievable plan."
    )

    if "per_user" in constrained and "per_user" in naive:
        c_costs = [u["total_cost"] for u in constrained["per_user"]
                    if u["has_recourse"] and u["total_cost"] is not None and u["total_cost"] < 500]
        n_costs = [u["total_cost"] for u in naive["per_user"]
                    if u["has_recourse"] and u["total_cost"] is not None and u["total_cost"] < 500]

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=n_costs, name="Naive DiCE",
            marker_color="#E53935", opacity=0.7, nbinsx=30,
        ))
        fig.add_trace(go.Histogram(
            x=c_costs, name="Constrained",
            marker_color="#43A047", opacity=0.7, nbinsx=30,
        ))
        fig.update_layout(
            title="Actionability Cost Distribution",
            xaxis_title="Total Weighted Cost",
            yaxis_title="Number of Users",
            barmode="overlay",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Note about cost tradeoff
        st.markdown(
            "**Note on cost:** The constrained system may show *higher* average cost "
            "because it only allows realistic changes (which tend to be expensive, "
            "like increasing income) while naive DiCE 'cheats' by changing immutable "
            "features that cost nothing to change in theory but are impossible in practice."
        )

with tab4:
    st.markdown(
        "**What this shows:** Our system uses a 3-level progressive fallback. "
        "Level 1 (strict) is the most trustworthy; Level 3 (KD-Tree) provides "
        "a long-term goal profile. This chart shows how many users were served at each level."
    )

    if "per_user" in constrained:
        levels = [u.get("level", 4) for u in constrained["per_user"]]
        level_counts = pd.Series(levels).value_counts().sort_index()

        level_labels = {
            1: "L1: Strict", 2: "L2: Relaxed",
            3: "L3: KD-Tree", 4: "L4: No Recourse",
        }
        level_colors = {
            1: "#43A047", 2: "#FF9800", 3: "#1976D2", 4: "#E53935",
        }

        fig = go.Figure(data=[
            go.Bar(
                x=[level_labels.get(l, f"L{l}") for l in level_counts.index],
                y=level_counts.values,
                marker_color=[level_colors.get(l, "#666") for l in level_counts.index],
                text=level_counts.values,
                textposition="auto",
            )
        ])
        fig.update_layout(
            title="Constrained System: Fallback Level Distribution",
            xaxis_title="Fallback Level",
            yaxis_title="Number of Users",
        )
        st.plotly_chart(fig, use_container_width=True)

        total = sum(level_counts.values)
        st.markdown(f"""
| Level | Users | % | Description |
|-------|-------|---|-------------|
| **L1 (Strict)** | {level_counts.get(1, 0)} | {level_counts.get(1, 0)/total*100:.0f}% | Tight constraints, genetic optimizer — highest confidence |
| **L2 (Relaxed)** | {level_counts.get(2, 0)} | {level_counts.get(2, 0)/total*100:.0f}% | Wider ranges (+50%), genetic optimizer — moderate confidence |
| **L3 (KD-Tree)** | {level_counts.get(3, 0)} | {level_counts.get(3, 0)/total*100:.0f}% | Nearest approved neighbor — long-term aspirational plan |
| **L4 (No Recourse)** | {level_counts.get(4, 0)} | {level_counts.get(4, 0)/total*100:.0f}% | No viable path found — system honestly reports impossibility |
        """)

        l1_pct = level_counts.get(1, 0) / total * 100
        l12_pct = (level_counts.get(1, 0) + level_counts.get(2, 0)) / total * 100
        st.markdown(
            f"**{l12_pct:.0f}%** of users receive recourse at Level 1 or 2 "
            f"(high-confidence, actionable plans). The remaining users get "
            f"aspirational goals or honest 'no viable path' assessments."
        )

# ── PER-USER TABLE ──────────────────────────────────────────────────────
st.divider()
st.subheader("Per-User Results")

with st.expander("Expand to see individual user results"):
    if "per_user" in constrained:
        user_df = pd.DataFrame(constrained["per_user"])

        # Rename columns for clarity
        col_rename = {
            "method": "Method",
            "level": "Level",
            "is_valid": "Valid?",
            "num_violations": "Violations",
            "total_cost": "Cost",
            "num_features_changed": "Features Changed",
            "confidence": "Confidence",
            "has_recourse": "Recourse Found?",
        }
        display_df = user_df.rename(columns=col_rename)
        st.dataframe(display_df, use_container_width=True, height=400)

# ── METHODOLOGY NOTE ────────────────────────────────────────────────────
st.divider()
with st.expander("Methodology"):
    st.markdown(f"""
**Evaluation Setup:**
- **{n_users} rejected applicants** randomly sampled from the test set
  (users predicted to default by the XGBoost model)
- Each user evaluated by both systems under identical conditions
- **Constrained system:** 3-level fallback (strict genetic -> relaxed genetic -> KD-tree)
  with immutability, monotonicity, causal links, and range enforcement
- **Naive DiCE:** Unconstrained genetic optimizer with no feasibility checks
- Both systems use the same trained XGBoost + CalibratedClassifierCV model
- Constraint violations assessed by the same ConstraintEngine for fair comparison

**What counts as a violation:**
1. **Immutable:** Changing a feature the user cannot control (FICO, delinquencies, grade)
2. **Monotonicity:** Decreasing a feature that can only increase (income, employment length)
3. **Integer:** Non-whole-number values for count features (open accounts, inquiries)
4. **Range:** Values outside permitted bounds
    """)
