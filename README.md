# Actionable Algorithmic Recourse
### Integrating Causal and Feasibility Constraints into Counterfactual Explanations

A Master's capstone project that wraps DiCE's counterfactual optimization engine 
in a custom **Feasibility and Causal Constraint Architecture** to generate 
actionable, legal, and realistic "Roadmaps to Approval" for rejected loan applicants.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download LendingClub data
# Place CSV in data/loan.csv
# Source: https://www.kaggle.com/datasets/wordsforthewise/lending-club

# 3. Run notebooks in order:
#    notebooks/01_baseline_failures.ipynb
#    notebooks/02_constrained_recourse.ipynb
#    notebooks/03_evaluation.ipynb
```

## Project Structure

```
counterfact/
├── src/
│   ├── data_loader.py          # LendingClub data cleaning + look-ahead bias removal
│   ├── target_model.py         # XGBoost + CalibratedClassifierCV
│   ├── constraint_engine.py    # ★ THESIS CONTRIBUTION: Feasibility Engine
│   ├── recourse_generator.py   # Orchestrator with 3-level fallback
│   └── evaluator.py            # Scientific evaluation framework
├── configs/
│   └── feature_config.yaml     # Feature metadata, costs, causal links
├── notebooks/
│   ├── 01_baseline_failures.ipynb
│   ├── 02_constrained_recourse.ipynb
│   └── 03_evaluation.ipynb
├── data/                       # LendingClub CSV (not tracked in git)
├── models/                     # Saved model artifacts
└── results/                    # Evaluation outputs and plots
```

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                 RecourseGenerator                    │
│                                                     │
│  Level 1: Strict Constraints ──► DiCE (genetic)     │
│       │ (fail)                                      │
│  Level 2: Relaxed Constraints ──► DiCE (genetic)    │
│       │ (fail)                                      │
│  Level 3: Long-Term Plan ──► DiCE (kdtree)          │
│                                                     │
│  All results pass through:                          │
│  ┌───────────────────────────────────────┐          │
│  │         ConstraintEngine              │          │
│  │  • Immutable checks                   │          │
│  │  • Monotonicity enforcement           │          │
│  │  • Causal link post-processing        │          │
│  │  • Integer/logic validation           │          │
│  │  • Actionability cost scoring         │          │
│  └───────────────────────────────────────┘          │
└─────────────────────────────────────────────────────┘
```
