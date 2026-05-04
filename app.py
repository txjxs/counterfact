"""
Counterfact — Actionable Algorithmic Recourse Dashboard
Streamlit entry point and home page.
"""

import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Counterfact",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_resources():
    """Load model, data, and RecourseGenerator once (shared across pages)."""
    from src.data_loader import load_and_clean_data
    from src.target_model import load_model
    from src.recourse_generator import RecourseGenerator
    from src.constraint_engine import ConstraintEngine

    model_path = "models/credit_model.joblib"
    if not Path(model_path).exists():
        return None

    model = load_model(model_path)
    X_train, X_test, y_train, y_test, meta = load_and_clean_data()

    # Get rejected users for demo
    y_pred = model.predict(X_test)

    gen = RecourseGenerator(model, X_train, meta)
    engine = ConstraintEngine()

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "meta": meta,
        "generator": gen,
        "engine": engine,
    }


# --- HOME PAGE ---
st.title("Counterfact")
st.markdown("### Actionable Algorithmic Recourse for Loan Applicants")

st.markdown("""
When a machine learning model rejects a loan application, applicants deserve more than just
"denied." They need a **concrete, actionable roadmap** showing what they can change to get approved.

**The problem:** Existing counterfactual explanation tools (like DiCE) generate advice that is
mathematically valid but practically impossible — "decrease your FICO score," "change your
interest rate," or modifications that violate causal dependencies.

**Our solution:** A **ConstraintEngine** that wraps DiCE to ensure every suggestion is:
""")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("#### Immutable-Safe")
    st.markdown("Blocks changes to features the applicant cannot control (FICO, grade, interest rate)")
with col2:
    st.markdown("#### Monotonically Consistent")
    st.markdown("Income and employment can only go up — no advice to 'reduce your salary'")
with col3:
    st.markdown("#### Causally Coherent")
    st.markdown("If loan amount changes, installment is automatically recalculated via the amortization formula")

st.divider()

# Check model
if not Path("models/credit_model.joblib").exists():
    st.error("**Model not found.** Run `python scripts/train_model.py` first.")
    st.stop()

resources = load_resources()
if resources is None:
    st.error("**Failed to load resources.** Check that the model and data files exist.")
    st.stop()

# Quick stats
st.markdown("### System Status")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Training Samples", f"{len(resources['X_train']):,}")
with col2:
    st.metric("Test Samples", f"{len(resources['X_test']):,}")
with col3:
    n_rejected = (resources['y_pred'] == 1).sum()
    st.metric("Rejected (Test)", f"{n_rejected:,}")
with col4:
    st.metric("Features", f"{len(resources['meta']['all'])}")

st.markdown("### Navigate")
st.page_link("pages/1_Individual_Recourse.py", label="Individual Recourse — Live single-user demo", icon="🔍")
st.page_link("pages/2_Batch_Evaluation.py", label="Batch Evaluation — Results dashboard (naive vs constrained)", icon="📊")
