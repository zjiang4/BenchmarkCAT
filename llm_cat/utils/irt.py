import numpy as np
from typing import Dict

def calculate_item_information(theta: float, item_params: np.ndarray) -> float:
    """
    Calculate item information at a given ability level.
    
    Args:
        theta (float): Ability level
        item_params (np.ndarray): Item parameters [a, b, c, d]
    
    Returns:
        float: Item information
    """
    a, b, c, d = item_params
    
    p = probability_correct(theta, item_params)
    q = 1 - p
    
    # Calculate information based on IRT model
    if c == 0 and d == 1:  # 2PL
        info = (a**2) * p * q
    elif d == 1:  # 3PL
        info = (a**2) * (p - c)**2 * q / (p * (1 - c)**2)
    else:  # 4PL
        info = (a**2) * (p - c)**2 * (d - p)**2 / (p * (1 - p) * (d - c)**2)
    
    return info

def probability_correct(theta: float, item_params: np.ndarray) -> float:
    """
    Calculate probability of correct response at a given ability level.
    
    Args:
        theta (float): Ability level
        item_params (np.ndarray): Item parameters [a, b, c, d]
    
    Returns:
        float: Probability of correct response
    """
    a, b, c, d = item_params
    
    # Calculate probability based on IRT model
    if c == 0 and d == 1:  # 2PL
        p = 1 / (1 + np.exp(-a * (theta - b)))
    elif d == 1:  # 3PL
        p = c + (1 - c) / (1 + np.exp(-a * (theta - b)))
    else:  # 4PL
        p = c + (d - c) / (1 + np.exp(-a * (theta - b)))
    
    return p 