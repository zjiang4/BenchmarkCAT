"""
IRT utility functions for BenchmarkCAT

Wrapper around catsim.irt functions with additional utilities.
"""

import numpy as np
from typing import Union
import logging

logger = logging.getLogger(__name__)

try:
    from catsim.irt import icc, inf, log_likelihood
    CATSIM_AVAILABLE = True
except ImportError:
    CATSIM_AVAILABLE = False
    logger.warning("catsim not available. Install with: pip install catsim")


def calculate_item_information(
    theta: float,
    a: float,
    b: float,
    c: float = 0.0,
    d: float = 1.0
) -> float:
    """
    Calculate item information at a given ability level.
    
    Args:
        theta: Ability level
        a: Discrimination parameter
        b: Difficulty parameter
        c: Guessing parameter (default 0.0)
        d: Upper asymptote parameter (default 1.0)
    
    Returns:
        Item information value
    """
    if not CATSIM_AVAILABLE:
        p = probability_correct(theta, a, b, c, d)
        q = 1 - p
        if c == 0 and d == 1:  # 2PL
            return (a ** 2) * p * q
        elif d == 1:  # 3PL
            return (a ** 2) * (p - c) ** 2 * q / (p * (1 - c) ** 2)
        else:  # 4PL
            return (a ** 2) * (p - c) ** 2 * (d - p) ** 2 / (p * (1 - p) * (d - c) ** 2)
    
    return inf(theta, a, b, c, d)


def probability_correct(
    theta: float,
    a: float,
    b: float,
    c: float = 0.0,
    d: float = 1.0
) -> float:
    """
    Calculate probability of correct response using 4PL IRT model.
    
    Args:
        theta: Ability level
        a: Discrimination parameter
        b: Difficulty parameter
        c: Guessing parameter (default 0.0)
        d: Upper asymptote parameter (default 1.0)
    
    Returns:
        Probability of correct response
    """
    if not CATSIM_AVAILABLE:
        if c == 0 and d == 1:  # 2PL
            return 1 / (1 + np.exp(-a * (theta - b)))
        elif d == 1:  # 3PL
            return c + (1 - c) / (1 + np.exp(-a * (theta - b)))
        else:  # 4PL
            return c + (d - c) / (1 + np.exp(-a * (theta - b)))
    
    return icc(theta, a, b, c, d)


def calculate_test_information(
    theta: float,
    items: np.ndarray,
    administered_indices: list
) -> float:
    """
    Calculate total test information.
    
    Args:
        theta: Ability level
        items: Item parameters array [n_items, 4]
        administered_indices: List of administered item indices
    
    Returns:
        Total test information
    """
    total_info = 0.0
    for idx in administered_indices:
        a, b, c, d = items[idx, :4]
        total_info += calculate_item_information(theta, a, b, c, d)
    
    return total_info


def calculate_sem(theta: float, items: np.ndarray, administered_indices: list) -> float:
    """
    Calculate standard error of measurement.
    
    Args:
        theta: Ability level
        items: Item parameters array
        administered_indices: List of administered item indices
    
    Returns:
        Standard error of measurement
    """
    info = calculate_test_information(theta, items, administered_indices)
    return 1.0 / np.sqrt(info) if info > 0 else float('inf')
