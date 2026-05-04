"""
Batch Evaluation Page — Pre-computed results dashboard.
Shows comparison between naive DiCE and constrained system across many users.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Batch Evaluation", page_icon="📊", layout="wide")
st.title("Batch Evaluation")
st.markdown("Performance comparison: **Naive DiCE** vs **Constrained System** across rejected applicants.")

RESULTS_PATH = Path("results/batch_eval.json")

if not RESULTS_PATH.exists():
    st.error(
        "**Batch evaluation results not found.**\n\n"
        "Run: `python scripts/precompute_eval.py --n-users 50` (quick test) or\n"
        "`python scripts/precompute_eval.py --n-users 1000` (full evaluation)"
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

st.markdown(f"**Evaluated on {n_users} rejected applicants**")

# --- HEADLINE METRICS ---
st.subheader("Key Metrics Comparison")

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

st.divider()

# --- COMPARISON TABLE ---
st.subheader("Side-by-Side Comparison")

comparison_df = pd.DataFrame({
    "Metric": ["Coverage (%)", "Validity (%)", "Violation Rate (%)",
               "Avg Features Changed", "Avg Cost", "Avg Confidence"],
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
        "Constrained" if constrained['coverage'] >= naive['coverage'] else "Naive",
        "Constrained" if constrained['validity'] >= naive['validity'] else "Naive",
        "Constrained" if constrained['violation_rate'] <= naive['violation_rate'] else "Naive",
        "Constrained" if constrained['avg_sparsity'] <= naive['avg_sparsity'] else "Naive",
        "Constrained" if constrained['avg_cost'] <= naive['avg_cost'] else "Naive",
        "Constrained" if constrained['avg_confidence'] >= naive.get('avg_confidence', 0) else "Naive",
    ],
})

st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.divider()

# --- CHARTS ---
st.subheader("Detailed Analysis")

tab1, tab2, tab3, tab4 = st.tabs(["Violations", "Sparsity", "Cost", "Fallback Levels"])

with tab1:
    # Violation breakdown
    if "violation_breakdown" in naive:
        vb = naive["violation_breakdown"]
        fig = go.Figure(data=[
            go.Bar(name="Naive DiCE", x=list(vb.keys()), y=list(vb.values()),
                   marker_color="#E53935"),
        ])
        if "violation_breakdown" in constrained:
            vb_c = constrained["violation_breakdown"]
            fig.add_trace(go.Bar(
                name="Constrained", x=list(vb_c.keys()), y=list(vb_c.values()),
                marker_color="#43A047",
            ))
        fig.update_layout(
            title="Constraint Violations by Type",
            xaxis_title="Violation Type",
            yaxis_title="Count",
            barmode="group",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Violation breakdown not available in results.")

with tab2:
    # Sparsity histograms
    if "per_user" in constrained and "per_user" in naive:
        c_sparsity = [u["num_features_changed"] for u in constrained["per_user"] if u["has_recourse"]]
        n_sparsity = [u["num_features_changed"] for u in naive["per_user"] if u["has_recourse"]]

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=n_sparsity, name="Naive DiCE",
                                    marker_color="#E53935", opacity=0.7))
        fig.add_trace(go.Histogram(x=c_sparsity, name="Constrained",
                                    marker_color="#43A047", opacity=0.7))
        fig.update_layout(
            title="Features Changed per User (Sparsity)",
            xaxis_title="Number of Features Changed",
            yaxis_title="Count",
            barmode="overlay",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    # Cost histograms
    if "per_user" in constrained and "per_user" in naive:
        c_costs = [u["total_cost"] for u in constrained["per_user"]
                    if u["has_recourse"] and u["total_cost"] is not None and u["total_cost"] < 500]
        n_costs = [u["total_cost"] for u in naive["per_user"]
                    if u["has_recourse"] and u["total_cost"] is not None and u["total_cost"] < 500]

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=n_costs, name="Naive DiCE",
                                    marker_color="#E53935", opacity=0.7, nbinsx=30))
        fig.add_trace(go.Histogram(x=c_costs, name="Constrained",
                                    marker_color="#43A047", opacity=0.7, nbinsx=30))
        fig.update_layout(
            title="Actionability Cost Distribution",
            xaxis_title="Total Cost",
            yaxis_title="Count",
            barmode="overlay",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    # Fallback level distribution (constrained only)
    if "per_user" in constrained:
        levels = [u.get("level", 4) for u in constrained["per_user"]]
        level_counts = pd.Series(levels).value_counts().sort_index()

        level_labels = {1: "L1: Strict", 2: "L2: Relaxed", 3: "L3: KD-Tree", 4: "L4: No Recourse"}
        fig = go.Figure(data=[
            go.Bar(
                x=[level_labels.get(l, f"L{l}") for l in level_counts.index],
                y=level_counts.values,
                marker_color=["#43A047", "#FF9800", "#1976D2", "#E53935"][:len(level_counts)],
            )
        ])
        fig.update_layout(
            title="Constrained System: Fallback Level Distribution",
            xaxis_title="Fallback Level",
            yaxis_title="Number of Users",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        - **L1 (Strict):** {level_counts.get(1, 0)} users — tight constraints, genetic method
        - **L2 (Relaxed):** {level_counts.get(2, 0)} users — wider ranges, genetic method
        - **L3 (KD-Tree):** {level_counts.get(3, 0)} users — nearest approved neighbor
        - **L4 (No Recourse):** {level_counts.get(4, 0)} users — no viable path found
        """)

# --- PER-USER TABLE ---
st.divider()
with st.expander("Per-User Results (expandable)"):
    if "per_user" in constrained:
        user_df = pd.DataFrame(constrained["per_user"])
        st.dataframe(user_df, use_container_width=True, height=400)
