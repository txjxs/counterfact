# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Counterfact** is a Python research project implementing an Actionable Algorithmic Recourse System for loan applicants. It wraps DiCE-ML's counterfactual engine with a custom **ConstraintEngine** that enforces immutability, monotonicity, and causal constraints to generate realistic "Roadmaps to Approval" for rejected loan applicants.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train model (required before running dashboard)
python scripts/train_model.py                    # Full dataset (~2 min)
python scripts/train_model.py --sample 50000     # Quick test

# Run Streamlit dashboard
streamlit run app.py

# Pre-compute batch evaluation results (for dashboard Page 2)
python scripts/precompute_eval.py --n-users 50   # Quick test (~10 min)
python scripts/precompute_eval.py --n-users 1000  # Full eval (hours)

# Quick-test individual modules (each has __main__ block)
python src/constraint_engine.py
python src/data_loader.py
python src/target_model.py

# Run notebooks
jupyter notebook notebooks/
```

There is no pytest test suite — validation is done via notebook runs, module `__main__` blocks, and the batch evaluation script.

## Architecture

The system has five core modules, one config file, and a Streamlit dashboard:

```
configs/feature_config.yaml   ← Domain knowledge (immutable, costs, causal links)
         ↓
src/data_loader.py             ← LendingClub CSV → cleaned DataFrame + feature metadata
         ↓
src/target_model.py            ← XGBoost + CalibratedClassifierCV pipeline
         ↓
src/recourse_generator.py      ← Orchestrator: 3-level DiCE fallback
         ↓
src/constraint_engine.py       ← ★ Core thesis: pre/post-processing for feasibility
         ↓
src/evaluator.py               ← Metrics (coverage, validity, sparsity, cost) + plots
         ↓
app.py + pages/                ← Streamlit dashboard (home, individual recourse, batch eval)
```

### Streamlit Dashboard (`app.py` + `pages/`)

- **Home Page** (`app.py`): `@st.cache_resource` loads model + data + RecourseGenerator once, shared across pages
- **Individual Recourse** (`pages/1_Individual_Recourse.py`): Live demo — pick a rejected user, generate constrained recourse, side-by-side naive comparison
- **Batch Evaluation** (`pages/2_Batch_Evaluation.py`): Loads pre-computed `results/batch_eval.json`, shows comparison table + Plotly charts

### ConstraintEngine (`src/constraint_engine.py`)

The core thesis contribution. Operates in two phases:

**Pre-generation** (inputs to DiCE):
- `get_features_to_vary()` / `get_immutable_features()` — block immutable features (FICO, delinquencies, etc.)
- `get_permitted_ranges()` — enforces monotonicity: increasing-only features (annual_inc, emp_length, total_acc) can only go up
- `get_feature_weights()` — cost weights encode how hard each change is

**Post-generation** (validation/fixing counterfactuals):
- `apply_causal_links()` — propagates changes through causal dependencies (e.g., loan_amnt → installment via amortization formula; revol_bal → revol_util)
- `validate_counterfactual()` — checks 4 violation types: immutability, monotonicity, integer constraints, range violations
- `fix_counterfactual()` — repairs violations via rounding, clipping (respects `permitted_range_mode: relative`), causal recalculation
- `compute_actionability_cost()` — weighted cost across all feature changes
- `generate_advice()` — human-readable steps ("Increase annual income from $X to $Y")

### RecourseGenerator (`src/recourse_generator.py`)

Three-level fallback strategy with **validity-gated progression** — only advances to the next level if the current level fails to produce a valid (prediction-flipping) counterfactual:
1. **Level 1 (Strict)**: Non-immutable features only, tight permitted ranges → DiCE genetic
2. **Level 2 (Relaxed)**: All non-immutable features, 50% wider ranges → DiCE genetic
3. **Level 3 (KD-Tree)**: Nearest approved neighbor as target → DiCE kdtree
4. **Level 4**: Returns best invalid result if any, otherwise no recourse

All DiCE outputs are post-processed by ConstraintEngine before being returned. The best counterfactual (lowest actionability cost) is selected when multiple are generated.

### Data Pipeline (`src/data_loader.py`)

- Input: LendingClub CSV (1.2M loans, 151 columns) from `data/`
- Removes 18 look-ahead bias columns (e.g., total_pymnt, last_pymnt_d)
- Selects 21 application-time features (16 continuous, 5 categorical)
- Encodes term ("36 months" → 36), emp_length ("1 year" → 1)
- Right-censoring filter: only loans issued before 2016 (826,604 loans)
- **Caches** to Parquet on first load (~2 min); subsequent loads ~1-2 sec

### Target Model (`src/target_model.py`)

- ColumnTransformer → StandardScaler (continuous) + OneHotEncoder (categorical) → XGBoost
- `scale_pos_weight=4` to handle 4.4:1 class imbalance (81.6% Paid vs 18.4% Default)
- Wrapped in `CalibratedClassifierCV` (isotonic) for well-calibrated probability outputs
- ROC-AUC: 0.72 on 165K test samples
- Saved to `models/credit_model.joblib`

### Feature Config (`configs/feature_config.yaml`)

Central source of truth for all domain constraints. Defines per-feature:
- `actionability`: immutable | increasing | actionable
- `cost_weight`: weight for actionability cost scoring
- `permitted_range` / `permitted_values` with `permitted_range_mode` (absolute or relative)
- Causal links with trigger features, affected features, and Python-evaluable formulas
- `integer_features` list

### Scripts (`scripts/`)

- `train_model.py` — Train and save the XGBoost model
- `precompute_eval.py` — Batch evaluation of constrained vs naive DiCE, saves to `results/batch_eval.json`

### Key Files

- `resume.md` — Quantified achievements for resume/LinkedIn (update after full eval run)
- `notebooks/00_eda.ipynb` — Descriptive EDA
- `notebooks/00b_hypothesis_testing.ipynb` — Statistical hypothesis testing (H1-H4)
