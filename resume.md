# Resume Bullet Points — Counterfact

Use these quantified achievements for your resume, LinkedIn, and thesis defense.

---

## Project Title

**Counterfact: Actionable Algorithmic Recourse for Loan Applicants**

## One-Liner

Built a feasibility-constrained counterfactual explanation system that generates realistic "roadmaps to approval" for rejected loan applicants, eliminating all 1,409 constraint violations (100% -> 0%) while achieving 100% validity and coverage across 200 evaluated users.

---

## Key Bullet Points

### System Design & Architecture
- Designed and implemented a **ConstraintEngine** wrapping DiCE-ML's counterfactual optimizer with 3-phase feasibility enforcement (pre-generation, post-generation, ranking), eliminating **100% of constraint violations** vs unconstrained baselines
- Built a **3-level progressive fallback architecture** (strict genetic -> relaxed genetic -> KD-tree nearest neighbor) achieving **100% recourse coverage** even for edge-case applicants
- Engineered **causal post-processing** for financial feature dependencies (amortization formula: R^2=0.999 against 826K real loans; revolving utilization recalculation)

### Data & Model
- Processed **826,604 LendingClub loans** (1.2M raw -> cleaned, right-censored, feature-engineered) with Parquet caching (2 min -> 1 sec load)
- Trained a **calibrated XGBoost pipeline** (ROC-AUC: 0.72) with class-weight adjustment for 4.4:1 imbalance
- Identified the **"Actionability Paradox"**: 66.1% of model predictive power comes from immutable features, making naive recourse infeasible

### Evaluation Results (n=200 rejected applicants)
- Reduced feasibility violation rate from **100%** (naive DiCE) to **0%** across 200 rejected applicants — eliminating all 1,175 immutable and 234 monotonicity violations
- Achieved **100% coverage** and **100% validity** (every plan flips the model prediction with zero constraint violations)
- Reduced average features changed from **14.4 to 6.1** (57% reduction in plan complexity)
- Reduced weighted actionability cost from **212.3 to 154.4** (27% reduction)
- **95.5%** of users served at Level 1 (strict constraints, highest confidence)
- Naive DiCE validity: **0%** — every single suggestion violates at least one real-world constraint

### Performance Engineering
- Optimized batch evaluation for **8GB M2 MacBook Air** using stratified subsampling with boundary-row injection, reducing per-worker memory from **262 MB to 4 MB** while preserving identical DiCE normalization
- Parallelized evaluation with 4 multiprocessing pool workers, achieving **238 users/min** throughput (full 200-user eval in 4.1 minutes)

### Interactive Dashboard
- Built a **Streamlit dashboard** with live single-user recourse demo and batch evaluation visualization
- Implemented side-by-side **naive vs constrained** comparison across 6 metrics (coverage, validity, violation rate, sparsity, cost, confidence)
- Interactive **Plotly charts**: violation breakdowns, sparsity distributions, cost histograms, fallback level analysis

### Statistical Foundation (from hypothesis testing)
- **H1**: Lender-assigned features (grade, int_rate) dominate predictions (Cramer's V=0.26, Cohen's d=0.66)
- **H2**: Causal links validated mathematically (amortization R^2=0.999, 99.7% within $1)
- **H3**: Class imbalance creates a recourse pool where 68.2% of rejections are false positives
- **H4**: The Actionability Paradox — applicants can influence only 33.9% of the model's decision

---

## Tech Stack

Python, XGBoost, scikit-learn, DiCE-ML, Streamlit, Plotly, Pandas, NumPy, SciPy, multiprocessing

---

## Tags / Keywords

Explainable AI (XAI), Algorithmic Recourse, Counterfactual Explanations, ML Fairness, Responsible AI, Causal Constraints, LendingClub, Credit Risk
