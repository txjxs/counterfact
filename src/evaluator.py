"""
evaluator.py — Scientific Evaluation Framework
================================================
Evaluates the recourse system on a sample of rejected users
and computes the metrics needed for your defense:

    1. Validity:               % of CFs that flip the model prediction
    2. Sparsity:               Avg # of features changed
    3. Feasibility Violation Rate: % with impossible suggestions
    4. Proximity (Cost):       Avg weighted actionability cost
    5. Coverage:               % of rejected users who got ANY plan

Usage:
    from src.evaluator import Evaluator
    evaluator = Evaluator(recourse_generator)
    report = evaluator.evaluate(rejected_users)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
from pathlib import Path


class Evaluator:
    """
    Evaluate recourse quality across a population of rejected users.
    """

    def __init__(self, recourse_generator):
        """
        Parameters
        ----------
        recourse_generator : RecourseGenerator
            Configured generator instance.
        """
        self.generator = recourse_generator

    def evaluate(
        self,
        rejected_users: pd.DataFrame,
        desired_class: int = 0,
        total_cfs: int = 3,
        verbose: bool = True,
    ) -> Dict:
        """
        Run full evaluation pipeline.

        Parameters
        ----------
        rejected_users : DataFrame
            Rejected user profiles (already filtered by model prediction).
        desired_class : int
        total_cfs : int
        verbose : bool

        Returns
        -------
        report : dict
            Full evaluation report with metrics and per-user results.
        """
        n = len(rejected_users)
        if verbose:
            print(f"\n{'='*60}")
            print(f"EVALUATION: Running recourse on {n} rejected users")
            print(f"{'='*60}\n")

        # Generate recourse for all users
        results = self.generator.generate_batch(
            rejected_users,
            desired_class=desired_class,
            total_cfs=total_cfs,
            verbose=verbose,
        )

        # Compute metrics
        metrics = self._compute_metrics(results)

        if verbose:
            self._print_report(metrics, n)

        return {
            'metrics': metrics,
            'results': results,
            'n_users': n,
        }

    def _compute_metrics(self, results: List) -> Dict:
        """Compute all evaluation metrics."""
        n = len(results)
        if n == 0:
            return {}

        # Filter to results that found any counterfactual
        found = [r for r in results if r.counterfactual is not None]

        # 1. Coverage — % of users who got ANY plan
        coverage = len(found) / n

        # 2. Validity — % of found CFs that actually flip the prediction
        valid = [r for r in found if r.is_valid]
        validity = len(valid) / len(found) if found else 0

        # 3. Sparsity — avg features changed (lower is better)
        sparsities = [
            r.cost['num_features_changed']
            for r in found
            if r.cost.get('num_features_changed') is not None
        ]
        avg_sparsity = np.mean(sparsities) if sparsities else 0

        # 4. Feasibility Violation Rate — % with ANY violation
        violated = [r for r in found if len(r.violations) > 0]
        violation_rate = len(violated) / len(found) if found else 0

        # 5. Proximity (Cost) — avg actionability cost
        costs = [
            r.cost['total_cost']
            for r in found
            if r.cost.get('total_cost') is not None
            and r.cost['total_cost'] < float('inf')
        ]
        avg_cost = np.mean(costs) if costs else 0

        # 6. Level distribution — what % needed each fallback level
        level_counts = {}
        for r in results:
            level = r.level
            level_counts[level] = level_counts.get(level, 0) + 1

        # 7. Confidence distribution
        confidences = [r.confidence for r in found]
        avg_confidence = np.mean(confidences) if confidences else 0

        return {
            'coverage': coverage,
            'validity': validity,
            'avg_sparsity': avg_sparsity,
            'feasibility_violation_rate': violation_rate,
            'avg_cost': avg_cost,
            'avg_confidence': avg_confidence,
            'level_distribution': level_counts,
            'n_found': len(found),
            'n_valid': len(valid),
            'n_violated': len(violated),
            'sparsity_distribution': sparsities,
            'cost_distribution': costs,
        }

    def _print_report(self, metrics: Dict, n: int):
        """Print formatted evaluation report."""
        print(f"\n{'='*60}")
        print(f"EVALUATION RESULTS ({n} rejected users)")
        print(f"{'='*60}")

        print(f"\n📊 CORE METRICS:")
        print(f"  Coverage:                 {metrics['coverage']*100:.1f}% "
              f"({metrics['n_found']}/{n} users got a plan)")
        print(f"  Validity:                 {metrics['validity']*100:.1f}% "
              f"({metrics['n_valid']}/{metrics['n_found']} plans flip the model)")
        print(f"  Avg Sparsity:             {metrics['avg_sparsity']:.1f} "
              f"features changed")
        print(f"  Feasibility Violation Rate: {metrics['feasibility_violation_rate']*100:.1f}% "
              f"({metrics['n_violated']}/{metrics['n_found']} plans have violations)")
        print(f"  Avg Proximity (Cost):     {metrics['avg_cost']:.1f}")
        print(f"  Avg Confidence:           {metrics['avg_confidence']:.2f}")

        print(f"\n🔒 FALLBACK LEVEL DISTRIBUTION:")
        level_names = {
            1: "Level 1 (Strict)",
            2: "Level 2 (Relaxed)",
            3: "Level 3 (KD-Tree)",
            4: "Level 4 (No Recourse)",
        }
        for level, count in sorted(metrics['level_distribution'].items()):
            pct = count / n * 100
            name = level_names.get(level, f"Level {level}")
            print(f"  {name}: {count} ({pct:.1f}%)")

    def compare_systems(
        self,
        naive_results: List,
        constrained_results: List,
        save_path: str = "results/comparison.png",
    ) -> pd.DataFrame:
        """
        Generate a comparison table: Naive DiCE vs. Your System.

        Parameters
        ----------
        naive_results : list of RecourseResult
            From unconstrained DiCE.
        constrained_results : list of RecourseResult
            From your feasibility-constrained system.

        Returns
        -------
        comparison : DataFrame
        """
        naive_metrics = self._compute_metrics(naive_results)
        constrained_metrics = self._compute_metrics(constrained_results)

        comparison = pd.DataFrame({
            'Metric': [
                'Coverage (%)',
                'Validity (%)',
                'Avg Sparsity (features)',
                'Feasibility Violation Rate (%)',
                'Avg Cost (actionability)',
                'Avg Confidence',
            ],
            'Naive DiCE': [
                f"{naive_metrics['coverage']*100:.1f}",
                f"{naive_metrics['validity']*100:.1f}",
                f"{naive_metrics['avg_sparsity']:.1f}",
                f"{naive_metrics['feasibility_violation_rate']*100:.1f}",
                f"{naive_metrics['avg_cost']:.1f}",
                f"{naive_metrics['avg_confidence']:.2f}",
            ],
            'Your System': [
                f"{constrained_metrics['coverage']*100:.1f}",
                f"{constrained_metrics['validity']*100:.1f}",
                f"{constrained_metrics['avg_sparsity']:.1f}",
                f"{constrained_metrics['feasibility_violation_rate']*100:.1f}",
                f"{constrained_metrics['avg_cost']:.1f}",
                f"{constrained_metrics['avg_confidence']:.2f}",
            ],
        })

        print("\n" + "=" * 60)
        print("COMPARISON: Naive DiCE vs. Your Feasibility System")
        print("=" * 60)
        print(comparison.to_string(index=False))

        return comparison

    def plot_results(
        self,
        metrics: Dict,
        save_dir: str = "results/",
    ):
        """Generate evaluation plots for the thesis."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Recourse System Evaluation', fontsize=16, fontweight='bold')

        # 1. Sparsity Distribution
        ax = axes[0, 0]
        if metrics['sparsity_distribution']:
            ax.hist(metrics['sparsity_distribution'], bins=range(0, 15),
                    color='#2196F3', edgecolor='white', alpha=0.8)
        ax.set_xlabel('Number of Features Changed')
        ax.set_ylabel('Count')
        ax.set_title('Sparsity Distribution')
        ax.axvline(x=3, color='red', linestyle='--', label='Goal: < 3')
        ax.legend()

        # 2. Cost Distribution
        ax = axes[0, 1]
        if metrics['cost_distribution']:
            ax.hist(metrics['cost_distribution'], bins=30,
                    color='#FF9800', edgecolor='white', alpha=0.8)
        ax.set_xlabel('Actionability Cost')
        ax.set_ylabel('Count')
        ax.set_title('Cost Distribution')

        # 3. Fallback Level Distribution
        ax = axes[1, 0]
        levels = metrics['level_distribution']
        level_names = {1: 'Strict', 2: 'Relaxed', 3: 'KD-Tree', 4: 'No Recourse'}
        colors = ['#4CAF50', '#FFC107', '#FF5722', '#9E9E9E']
        names = [level_names.get(k, f'L{k}') for k in sorted(levels.keys())]
        values = [levels[k] for k in sorted(levels.keys())]
        ax.bar(names, values, color=colors[:len(names)], edgecolor='white')
        ax.set_ylabel('Count')
        ax.set_title('Fallback Level Distribution')

        # 4. Summary Metrics
        ax = axes[1, 1]
        ax.axis('off')
        summary_text = (
            f"Coverage: {metrics['coverage']*100:.1f}%\n"
            f"Validity: {metrics['validity']*100:.1f}%\n"
            f"Avg Sparsity: {metrics['avg_sparsity']:.1f}\n"
            f"Violation Rate: {metrics['feasibility_violation_rate']*100:.1f}%\n"
            f"Avg Cost: {metrics['avg_cost']:.1f}\n"
            f"Avg Confidence: {metrics['avg_confidence']:.2f}"
        )
        ax.text(0.2, 0.5, summary_text, fontsize=14, verticalalignment='center',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        ax.set_title('Summary Metrics')

        plt.tight_layout()
        save_path = str(Path(save_dir) / "evaluation_results.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Plots saved to: {save_path}")
