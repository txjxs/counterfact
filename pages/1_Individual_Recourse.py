"""
Individual Recourse Page — Live single-user demo.
Select a rejected applicant, generate constrained recourse, see the roadmap.
"""

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Individual Recourse", page_icon="🔍", layout="wide")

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
    return fmt(feat, val)


# --- Custom CSS ---
st.markdown("""
<style>
    /* Hero card */
    .hero-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-card h1 {
        color: #e2e8f0;
        font-size: 1.8rem;
        margin-bottom: 0.3rem;
    }
    .hero-card .subtitle {
        color: #94a3b8;
        font-size: 1rem;
    }

    /* Stat pills */
    .stat-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin: 1rem 0;
    }
    .stat-pill {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 0.6rem 1.2rem;
        text-align: center;
        flex: 1;
        min-width: 120px;
    }
    .stat-pill .label {
        color: #94a3b8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stat-pill .value {
        color: #e2e8f0;
        font-size: 1.4rem;
        font-weight: 600;
    }

    /* Action cards */
    .action-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.8rem;
    }
    .action-card .step-num {
        color: #60a5fa;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }
    .action-card .action-text {
        color: #e2e8f0;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    .action-card .action-detail {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }

    /* Consequence card */
    .consequence-card {
        background: rgba(255,255,255,0.02);
        border: 1px dashed rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 0.8rem;
    }
    .consequence-card .label {
        color: #64748b;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .consequence-card .text {
        color: #94a3b8;
        font-size: 0.95rem;
    }

    /* Validity badge */
    .badge-valid {
        background: rgba(34,197,94,0.15);
        border: 1px solid rgba(34,197,94,0.3);
        color: #4ade80;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        text-align: center;
        margin: 0.8rem 0;
    }
    .badge-warning {
        background: rgba(234,179,8,0.15);
        border: 1px solid rgba(234,179,8,0.3);
        color: #facc15;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        text-align: center;
        margin: 0.8rem 0;
    }

    /* Profile mini-table */
    .profile-section {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .profile-section .section-title {
        color: #94a3b8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.6rem;
        font-weight: 600;
    }
    .profile-row {
        display: flex;
        justify-content: space-between;
        padding: 0.3rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .profile-row:last-child { border-bottom: none; }
    .profile-row .feat-name {
        color: #94a3b8;
        font-size: 0.9rem;
    }
    .profile-row .feat-val {
        color: #e2e8f0;
        font-size: 0.9rem;
        font-weight: 500;
    }

    /* Difficulty meter */
    .diff-meter {
        margin: 1rem 0;
    }
    .diff-meter .meter-bar {
        height: 8px;
        border-radius: 4px;
        background: rgba(255,255,255,0.1);
        overflow: hidden;
    }
    .diff-meter .meter-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s ease;
    }
</style>
""", unsafe_allow_html=True)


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

# Sidebar info
st.sidebar.divider()
if true_label == 1:
    st.sidebar.markdown("**True outcome:** Default")
else:
    st.sidebar.markdown("**True outcome:** Fully Paid *(false rejection)*")
st.sidebar.markdown("**Model prediction:** Rejected")


# ── HERO CARD ────────────────────────────────────────────────────────────

# Key stats for the hero
income = fmt_value('annual_inc', user_row.get('annual_inc', 0))
loan = fmt_value('loan_amnt', user_row.get('loan_amnt', 0))
fico = fmt_value('fico_range_low', user_row.get('fico_range_low', 0))
dti_val = fmt_value('dti', user_row.get('dti', 0))
grade_val = user_row.get('grade', '?')

st.markdown(f"""
<div class="hero-card">
    <h1>Applicant #{user_idx}</h1>
    <div class="subtitle">Rejected by model — exploring recourse options</div>
    <div class="stat-row">
        <div class="stat-pill">
            <div class="label">Income</div>
            <div class="value">{income}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Loan</div>
            <div class="value">{loan}</div>
        </div>
        <div class="stat-pill">
            <div class="label">FICO</div>
            <div class="value">{fico}</div>
        </div>
        <div class="stat-pill">
            <div class="label">DTI</div>
            <div class="value">{dti_val}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Grade</div>
            <div class="value">{grade_val}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── GENERATE BUTTON ─────────────────────────────────────────────────────

if st.button("Generate Roadmap to Approval", type="primary", use_container_width=True):
    with st.spinner("Running ConstraintEngine + DiCE optimizer..."):
        query = pd.DataFrame([user_row])
        result = gen.generate(query, verbose=False)

    if result.counterfactual is None:
        st.error("No recourse found at any constraint level. This applicant may not have a viable path to approval with the current model.")
        st.stop()

    # ── RESULT: Validity + Metrics ───────────────────────────────────

    # Validity badge
    if result.is_valid:
        st.markdown('<div class="badge-valid">VALID PLAN — flips prediction to Approved with zero constraint violations</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="badge-warning">PARTIAL PLAN — {len(result.violations)} violation(s) remain</div>', unsafe_allow_html=True)

    # Metrics row
    level_labels = {1: "Strict", 2: "Relaxed", 3: "KD-Tree", 4: "None"}
    level_name = level_labels.get(result.level, '?')
    conf_pct = f"{result.confidence:.0%}"
    cost_val = f"{result.cost.get('total_cost', 0):.1f}"
    n_changes = result.cost.get("num_features_changed", 0)

    # Difficulty color
    total_cost = result.cost.get('total_cost', 0)
    if total_cost < 30:
        diff_color = "#4ade80"  # green
        diff_label = "Easy"
    elif total_cost < 100:
        diff_color = "#facc15"  # yellow
        diff_label = "Moderate"
    else:
        diff_color = "#f87171"  # red
        diff_label = "Hard"
    diff_pct = min(total_cost / 200 * 100, 100)

    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-pill">
            <div class="label">Confidence</div>
            <div class="value">{conf_pct}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Difficulty</div>
            <div class="value" style="color: {diff_color}">{cost_val}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Changes</div>
            <div class="value">{n_changes}</div>
        </div>
        <div class="stat-pill">
            <div class="label">Method</div>
            <div class="value">L{result.level}</div>
        </div>
    </div>
    <div class="diff-meter">
        <div class="meter-bar">
            <div class="meter-fill" style="width: {diff_pct}%; background: {diff_color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── ROADMAP: Action Cards ────────────────────────────────────────

    st.markdown("### Your Roadmap to Approval")

    # Separate actions from consequences
    action_items = []
    consequence_items = []

    for feat in user_row.index:
        orig = user_row[feat]
        cf_val = result.counterfactual[feat]
        if orig == cf_val:
            continue

        label = LABELS.get(feat, feat)
        orig_fmt = fmt_value(feat, orig)
        cf_fmt = fmt_value(feat, cf_val)

        if isinstance(orig, (int, float, np.integer, np.floating)):
            direction = "Increase" if float(cf_val) > float(orig) else "Reduce"
            pct = (float(cf_val) - float(orig)) / float(orig) * 100 if float(orig) != 0 else 0
        else:
            direction = "Change"
            pct = None

        item = {
            'feat': feat, 'label': label, 'direction': direction,
            'orig_fmt': orig_fmt, 'cf_fmt': cf_fmt, 'pct': pct,
            'cost_weight': engine.features.get(feat, {}).get('cost_weight', None),
        }

        if feat in engine.causal_derived_features:
            consequence_items.append(item)
        else:
            action_items.append(item)

    # Render action cards
    for i, item in enumerate(action_items):
        pct_text = f" ({item['pct']:+.0f}%)" if item['pct'] is not None else ""
        cost_text = f"Difficulty weight: {item['cost_weight']}" if item['cost_weight'] else ""

        st.markdown(f"""
        <div class="action-card">
            <div class="step-num">Step {i + 1}</div>
            <div class="action-text">{item['direction']} your <strong>{item['label']}</strong> from {item['orig_fmt']} to {item['cf_fmt']}{pct_text}</div>
            <div class="action-detail">{cost_text}</div>
        </div>
        """, unsafe_allow_html=True)

    # Render consequences
    if consequence_items:
        for item in consequence_items:
            st.markdown(f"""
            <div class="consequence-card">
                <div class="label">Automatic consequence</div>
                <div class="text">{item['label']} adjusts from {item['orig_fmt']} to {item['cf_fmt']}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── LLM ROADMAP NARRATIVE ────────────────────────────────────────

    st.markdown("### AI-Powered Advice")
    with st.spinner("Generating personalized roadmap..."):
        try:
            from src.llm_roadmap import generate_llm_roadmap
            llm_narrative = generate_llm_roadmap(
                actions=action_items,
                consequences=consequence_items,
                confidence=result.confidence,
                difficulty=result.cost.get('total_cost', 0),
                level=result.level,
                is_valid=result.is_valid,
            )
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, rgba(99,102,241,0.1) 0%, rgba(139,92,246,0.08) 100%);
                border: 1px solid rgba(139,92,246,0.2);
                border-radius: 12px;
                padding: 1.5rem 2rem;
                line-height: 1.7;
                color: #e2e8f0;
                font-size: 1rem;
            ">
                {llm_narrative}
            </div>
            <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.5rem; text-align: right;">
                Generated by Llama 3.1 70B via NVIDIA NIM
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.caption(f"AI roadmap unavailable: {e}")

    st.markdown("---")

    # ── COLLAPSIBLE: Applicant Profile ───────────────────────────────

    with st.expander("Applicant Profile (all features)"):
        # Group features by actionability
        immutable = []
        changeable = []
        for feat in user_row.index:
            action = engine.features.get(feat, {}).get('actionability', 'unknown')
            row_html = f"""<div class="profile-row">
                <span class="feat-name">{LABELS.get(feat, feat)}</span>
                <span class="feat-val">{fmt_value(feat, user_row[feat])}</span>
            </div>"""
            if action == 'immutable':
                immutable.append(row_html)
            else:
                changeable.append(row_html)

        col1, col2 = st.columns(2)
        with col1:
            rows_html = "\n".join(changeable)
            st.markdown(f"""
            <div class="profile-section">
                <div class="section-title">Changeable Features</div>
                {rows_html}
            </div>
            """, unsafe_allow_html=True)

        with col2:
            rows_html = "\n".join(immutable)
            st.markdown(f"""
            <div class="profile-section">
                <div class="section-title">Fixed Features (cannot change)</div>
                {rows_html}
            </div>
            """, unsafe_allow_html=True)

    # ── COLLAPSIBLE: Full Comparison Table ───────────────────────────

    with st.expander("Full Before/After Comparison"):
        comparison = []
        for feat in user_row.index:
            orig = user_row[feat]
            cf_val = result.counterfactual[feat]
            changed = orig != cf_val
            comparison.append({
                "Feature": LABELS.get(feat, feat),
                "Before": fmt_value(feat, orig),
                "After": fmt_value(feat, cf_val),
                "Changed": "Yes" if changed else "",
            })

        st.dataframe(
            pd.DataFrame(comparison),
            use_container_width=True, hide_index=True,
        )

    # ── COLLAPSIBLE: Naive DiCE Comparison ───────────────────────────

    with st.expander("What would naive DiCE suggest? (no constraints)"):
        st.markdown(
            "Running DiCE **without** the ConstraintEngine — no immutability, "
            "no monotonicity, no causal links."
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

                    is_valid_naive, violations_naive = engine.validate_counterfactual(
                        user_row, naive_cf
                    )

                    st.error(f"Naive DiCE: **{len(violations_naive)} violations**")
                    for v in violations_naive:
                        st.caption(f"  - {v}")

                    naive_changes = []
                    for feat in user_row.index:
                        if feat in naive_cf.index and user_row[feat] != naive_cf[feat]:
                            action = engine.features.get(feat, {}).get('actionability', '?')
                            naive_changes.append({
                                "Feature": LABELS.get(feat, feat),
                                "Current": fmt_value(feat, user_row[feat]),
                                "Naive Suggestion": fmt_value(feat, naive_cf[feat]),
                                "Feasible?": "No" if action == "immutable" else "Yes",
                            })

                    if naive_changes:
                        st.dataframe(
                            pd.DataFrame(naive_changes),
                            use_container_width=True, hide_index=True,
                        )

                    st.markdown(
                        f"**Naive** suggests {len(naive_changes)} changes "
                        f"with **{len(violations_naive)} violations**. "
                        f"**Ours** suggests {len(action_items)} actions "
                        f"with **{len(result.violations)} violations**."
                    )
                else:
                    st.info("Naive DiCE found no counterfactuals for this user.")
            except Exception as e:
                st.warning(f"Naive DiCE failed: {e}")
