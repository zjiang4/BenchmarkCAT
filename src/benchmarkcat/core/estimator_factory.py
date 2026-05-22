"""
Estimator Factory for BenchmarkCAT

Creates and manages all 7 catsim ability estimation methods.
"""

import logging
from typing import Dict, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)

try:
    from catsim.estimation import NumericalSearchEstimator
    from catsim.estimation.base import BaseEstimator
    CATSIM_AVAILABLE = True
except ImportError:
    CATSIM_AVAILABLE = False
    BaseEstimator = object
    logger.warning("catsim not available. Install with: pip install catsim")

from ..config.cat_config import EstimatorConfig, EstimatorMethod


class EstimatorFactory:
    """Factory for creating catsim ability estimators."""
    
    AVAILABLE_METHODS = {
        EstimatorMethod.BOUNDED: "Bounded optimization using scipy.minimize_scalar",
        EstimatorMethod.TERNARY: "Ternary search algorithm",
        EstimatorMethod.DICHOTOMOUS: "Dichotomous (binary) search",
        EstimatorMethod.FIBONACCI: "Fibonacci search algorithm",
        EstimatorMethod.GOLDEN: "Golden-section search",
        EstimatorMethod.BRENT: "Brent's method",
        EstimatorMethod.GOLDEN2: "Improved golden-section search",
    }
    
    @staticmethod
    def create(config: EstimatorConfig) -> "BaseEstimator":
        """
        Create an estimator based on configuration.
        
        Args:
            config: Estimator configuration
            
        Returns:
            Configured estimator instance
        """
        if not CATSIM_AVAILABLE:
            raise ImportError("catsim is required for estimator functionality")
        
        return NumericalSearchEstimator(
            method=config.method,
            tol=config.tol,
            dodd=config.use_dodd,
            verbose=False
        )
    
    @staticmethod
    def get_method_performance() -> Dict[str, Dict[str, float]]:
        """
        Get typical performance characteristics of each method.
        
        Returns:
            Dictionary with speed and accuracy ratings (0-1)
        """
        return {
            EstimatorMethod.BOUNDED: {"speed": 0.9, "accuracy": 0.95},
            EstimatorMethod.BRENT: {"speed": 0.95, "accuracy": 0.95},
            EstimatorMethod.GOLDEN: {"speed": 0.85, "accuracy": 0.90},
            EstimatorMethod.GOLDEN2: {"speed": 0.85, "accuracy": 0.92},
            EstimatorMethod.TERNARY: {"speed": 0.70, "accuracy": 0.85},
            EstimatorMethod.DICHOTOMOUS: {"speed": 0.75, "accuracy": 0.88},
            EstimatorMethod.FIBONACCI: {"speed": 0.80, "accuracy": 0.88},
        }
    
    @staticmethod
    def recommend_method(
        prioritize_speed: bool = False,
        prioritize_accuracy: bool = False
    ) -> EstimatorMethod:
        """
        Recommend an estimation method based on priorities.
        
        Args:
            prioritize_speed: Whether to prioritize speed
            prioritize_accuracy: Whether to prioritize accuracy
            
        Returns:
            Recommended EstimatorMethod
        """
        if prioritize_speed and prioritize_accuracy:
            return EstimatorMethod.BRENT
        elif prioritize_speed:
            return EstimatorMethod.BOUNDED
        elif prioritize_accuracy:
            return EstimatorMethod.BRENT
        else:
            return EstimatorMethod.BOUNDED


def estimate_ability(
    responses: list,
    item_params: np.ndarray,
    method: EstimatorMethod = EstimatorMethod.BOUNDED,
    initial_theta: float = 0.0,
    use_dodd: bool = True
) -> Tuple[float, int]:
    """
    Convenience function for ability estimation.
    
    Args:
        responses: List of binary responses (0/1)
        item_params: Item parameters array [n_items, 4]
        method: Estimation method
        initial_theta: Initial theta estimate
        use_dodd: Whether to use Dodd's heuristic
        
    Returns:
        Tuple of (estimated_theta, number_of_iterations)
    """
    if not CATSIM_AVAILABLE:
        raise ImportError("catsim is required")
    
    estimator = NumericalSearchEstimator(
        method=method,
        dodd=use_dodd
    )
    
    theta = estimator.estimate(
        item_bank=item_params,
        administered_items=list(range(len(responses))),
        response_vector=responses,
        est_theta=initial_theta
    )
    
    return theta, estimator.evaluations
