"""
Result Analyzer for BenchmarkCAT

Analyzes and visualizes CAT test results.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class CATResult:
    """Results from a CAT test session."""
    
    final_theta: float
    final_sem: float
    ci_lower: float
    ci_upper: float
    num_items: int
    accuracy: float
    test_duration: float
    
    theta_estimates: List[float]
    sem_history: List[float]
    administered_items: List[int]
    responses: List[int]
    
    detailed_log: List[Dict[str, Any]] = field(default_factory=list)
    
    token_usage: Optional[Dict[str, int]] = None
    stop_reason: str = ""
    
    # Test configuration metadata
    test_config: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "final_theta": self.final_theta,
            "final_sem": self.final_sem,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "num_items": self.num_items,
            "accuracy": self.accuracy,
            "test_duration": self.test_duration,
            "theta_estimates": self.theta_estimates,
            "sem_history": self.sem_history,
            "administered_items": self.administered_items,
            "responses": self.responses,
            "detailed_log": self.detailed_log,
            "token_usage": self.token_usage,
            "stop_reason": self.stop_reason
        }
    
    def save_json(self, file_path: str):
        """Save results to JSON file."""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def summary(self) -> str:
        """Get summary string."""
        return (
            f"CAT Test Results:\n"
            f"  Final θ: {self.final_theta:.3f}\n"
            f"  95% CI: [{self.ci_lower:.3f}, {self.ci_upper:.3f}]\n"
            f"  SEM: {self.final_sem:.3f}\n"
            f"  Items: {self.num_items}\n"
            f"  Accuracy: {self.accuracy:.1%}\n"
            f"  Duration: {self.test_duration:.1f}s\n"
            f"  Stop Reason: {self.stop_reason}"
        )


class ResultAnalyzer:
    """Analyzes CAT test results."""
    
    @staticmethod
    def compute_bias(
        estimated_thetas: List[float],
        true_thetas: List[float]
    ) -> float:
        """Compute bias between estimated and true thetas."""
        estimated = np.array(estimated_thetas)
        true = np.array(true_thetas)
        return float(np.mean(estimated - true))
    
    @staticmethod
    def compute_mse(
        estimated_thetas: List[float],
        true_thetas: List[float]
    ) -> float:
        """Compute mean squared error."""
        estimated = np.array(estimated_thetas)
        true = np.array(true_thetas)
        return float(np.mean((estimated - true) ** 2))
    
    @staticmethod
    def compute_rmse(
        estimated_thetas: List[float],
        true_thetas: List[float]
    ) -> float:
        """Compute root mean squared error."""
        return float(np.sqrt(ResultAnalyzer.compute_mse(estimated_thetas, true_thetas)))
    
    @staticmethod
    def aggregate_results(results: List[CATResult]) -> Dict[str, Any]:
        """Aggregate multiple test results."""
        if not results:
            return {}
        
        final_thetas = [r.final_theta for r in results]
        sems = [r.final_sem for r in results]
        accuracies = [r.accuracy for r in results]
        n_items = [r.num_items for r in results]
        durations = [r.test_duration for r in results]
        
        return {
            "n_tests": len(results),
            "theta": {
                "mean": float(np.mean(final_thetas)),
                "std": float(np.std(final_thetas)),
                "min": float(np.min(final_thetas)),
                "max": float(np.max(final_thetas))
            },
            "sem": {
                "mean": float(np.mean(sems)),
                "std": float(np.std(sems))
            },
            "accuracy": {
                "mean": float(np.mean(accuracies)),
                "std": float(np.std(accuracies))
            },
            "items_per_test": {
                "mean": float(np.mean(n_items)),
                "std": float(np.std(n_items)),
                "min": int(np.min(n_items)),
                "max": int(np.max(n_items))
            },
            "duration": {
                "mean": float(np.mean(durations)),
                "std": float(np.std(durations))
            }
        }
    
    @staticmethod
    def convergence_analysis(result: CATResult) -> Dict[str, Any]:
        """Analyze convergence of theta estimates."""
        theta_changes = np.diff(result.theta_estimates)
        
        return {
            "initial_theta": result.theta_estimates[0],
            "final_theta": result.theta_estimates[-1],
            "total_change": result.theta_estimates[-1] - result.theta_estimates[0],
            "max_change": float(np.max(np.abs(theta_changes))),
            "mean_abs_change": float(np.mean(np.abs(theta_changes))),
            "converged": np.abs(theta_changes[-1]) < 0.1 if len(theta_changes) > 0 else True
        }
    
    @staticmethod
    def item_usage_analysis(
        results: List[CATResult],
        n_items_total: int
    ) -> Dict[str, Any]:
        """Analyze item usage across tests."""
        usage_counts = np.zeros(n_items_total)
        
        for result in results:
            for idx in result.administered_items:
                if 0 <= idx < n_items_total:
                    usage_counts[idx] += 1
        
        return {
            "usage_counts": usage_counts.tolist(),
            "mean_usage": float(np.mean(usage_counts)),
            "std_usage": float(np.std(usage_counts)),
            "max_usage": int(np.max(usage_counts)),
            "min_usage": int(np.min(usage_counts)),
            "unused_items": int(np.sum(usage_counts == 0)),
            "overused_items": int(np.sum(usage_counts > len(results) * 0.5))
        }
