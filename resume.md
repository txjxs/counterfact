# Resume Bullet Points — Counterfact

Use these quantified achievements for your resume, LinkedIn, and thesis defense.
Numbers will be updated as the full 1,000-user evaluation completes.

---

## Project Title

**Counterfact: Actionable Algorithmic Recourse for Loan Applicants**

## One-Liner

Built a feasibility-constrained counterfactual explanation system that generates realistic "roadmaps to approval" for rejected loan applicants, reducing infeasible AI suggestions by enforcing immutability, monotonicity, and causal consistency constraints.

---

## Key Bullet Points

### System Design & Architecture
- Designed and implemented a **ConstraintEngine** wrapping DiCE-ML's counterfactual optimizer with 3-phase feasibility enforcement (pre-generation, post-generation, ranking)
- Built a **3-level fallback architecture** (strict → relaxed → KD-tree) ensuring recourse coverage even for edge-case applicants
- Engineered **causal post-processing** for financial feature dependencies (amortization formula: R²=0.999 against 826K real loans)

### Data & Model
- Processed **826,604 LendingClub loans** (1.2M raw → cleaned, right-censored, feature-engineered) with Parquet caching (2 min → 1 sec load)
- Trained a **calibrated XGBoost pipeline** (ROC-AUC: 0.72) with class-weight adjustment for 4.4:1 imbalance
- Identified the **"Actionability Paradox"**: 66.1% of model predictive power comes from immutable features, making naive recourse infeasible

### Evaluation Results (update after full run)
<!-- UPDATE THESE after running: python scripts/precompute_eval.py --n-users 1000 -->
- Reduced feasibility violation rate from **X%** (naive DiCE) to **Y%** across 1,000 rejected applicants
- Achieved **X% coverage** (users receiving an actionable plan) with 3-level fallback
- Maintained **X% validity** (plans that flip the model prediction) after constraint enforcement
- Reduced average features changed from **X** to **Y** (sparser, more actionable plans)

### Interactive Dashboard
- Built a **Streamlit dashboard** with live single-user recourse demo and batch evaluation visualization
- Implemented side-by-side **naive vs constrained** comparison showing constraint violation reduction
- Interactive **Plotly charts**: sparsity distributions, cost histograms, fallback level breakdowns

### Statistical Foundation (from hypothesis testing)
- **H1**: Lender-assigned features (grade, int_rate) dominate predictions (Cramér's V=0.26, Cohen's d=0.66)
- **H2**: Causal links validated mathematically (amortization R²=0.999, 99.7% within $1)
- **H3**: Class imbalance creates a recourse pool where 68.2% of rejections are false positives
- **H4**: The Actionability Paradox — applicants can influence only 33.9% of the model's decision

---

## Tech Stack

Python, XGBoost, scikit-learn, DiCE-ML, Streamlit, Plotly, Pandas, NumPy, SciPy

---

## Tags / Keywords

Explainable AI (XAI), Algorithmic Recourse, Counterfactual Explanations, ML Fairness, Responsible AI, Causal Constraints, LendingClub, Credit Risk
