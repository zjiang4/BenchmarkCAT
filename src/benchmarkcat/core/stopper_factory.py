"""
Stopper Factory for BenchmarkCAT

Creates and manages all 4 catsim stopping criteria.
"""

import logging
from typing import List, Optional, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

try:
    from catsim.stopping import (
        MaxItemStopper,
        MinErrorStopper,
        TestLengthStopper,
        ConfidenceIntervalStopper,
    )
    from catsim.stopping.base import BaseStopper
    CATSIM_AVAILABLE = True
except ImportError:
    CATSIM_AVAILABLE = False
    BaseStopper = object
    logger.warning("catsim not available. Install with: pip install catsim")

from ..config.cat_config import StopperConfig, StopperType


class StopperFactory:
    """Factory for creating catsim stopping criteria."""
    
    @staticmethod
    def create(config: StopperConfig) -> List["BaseStopper"]:
        """
        Create stopper(s) based on configuration.
        
        Args:
            config: Stopper configuration
            
        Returns:
            List of configured stopper instances
        """
        if not CATSIM_AVAILABLE:
            raise ImportError("catsim is required for stopper functionality")
        
        stoppers = []
        
        if config.type == StopperType.MAX_ITEMS:
            stoppers.append(MaxItemStopper(max_itens=config.max_items))
        
        elif config.type == StopperType.MIN_ERROR:
            stoppers.append(MinErrorStopper(min_error=config.min_error or 0.3))
            if config.max_items:
                stoppers.append(MaxItemStopper(max_itens=config.max_items))
        
        elif config.type == StopperType.TEST_LENGTH:
            stoppers.append(TestLengthStopper(
                min_items=config.min_items or 1,
                max_items=config.max_items or 20
            ))
        
        elif config.type == StopperType.CONFIDENCE_INTERVAL:
            if not config.interval_bounds:
                config.interval_bounds = [-2.0, -0.5, 0.5, 2.0]
            stoppers.append(ConfidenceIntervalStopper(
                interval_bounds=config.interval_bounds,
                confidence=config.confidence or 0.95,
                min_items=config.min_items,
                max_items=config.max_items
            ))
        
        if not stoppers:
            stoppers.append(MaxItemStopper(max_itens=config.max_items or 20))
        
        return stoppers
    
    @staticmethod
    def create_combined(configs: List[StopperConfig]) -> List["BaseStopper"]:
        """
        Create multiple stoppers from a list of configurations.
        
        Args:
            configs: List of stopper configurations
            
        Returns:
            Combined list of stoppers
        """
        all_stoppers = []
        for config in configs:
            all_stoppers.extend(StopperFactory.create(config))
        return all_stoppers


class CompositeStopper:
    """
    Combines multiple stopping criteria with AND/OR logic.
    """
    
    def __init__(
        self,
        stoppers: List["BaseStopper"],
        mode: str = "or",
        verbose: bool = False
    ):
        """
        Initialize composite stopper.
        
        Args:
            stoppers: List of stopper instances
            mode: "and" (all must agree) or "or" (any can trigger)
            verbose: Print stopping reasons
        """
        self.stoppers = stoppers
        self.mode = mode
        self.verbose = verbose
        self._stop_reasons = []
    
    def should_stop(
        self,
        index: int = None,
        administered_items: list = None,
        theta: float = None,
        item_bank: np.ndarray = None,
        **kwargs
    ) -> tuple:
        """
        Check if stopping criteria are met.
        
        Returns:
            Tuple of (should_stop: bool, reason: str)
        """
        self._stop_reasons = []
        
        for stopper in self.stoppers:
            try:
                if isinstance(stopper, MaxItemStopper):
                    if len(administered_items) >= stopper.max_itens:
                        self._stop_reasons.append("Maximum items reached")
                elif isinstance(stopper, MinErrorStopper):
                    # Calculate SEM
                    from ..utils.irt import calculate_sem
                    sem = calculate_sem(theta, item_bank, list(range(len(administered_items))))
                    if sem <= stopper._min_error:
                        self._stop_reasons.append("Target precision reached")
                elif isinstance(stopper, TestLengthStopper):
                    result = stopper.stop(
                        index=index,
                        administered_items=administered_items,
                        theta=theta
                    )
                    if result:
                        self._stop_reasons.append("Test length criteria met")
                elif isinstance(stopper, ConfidenceIntervalStopper):
                    result = stopper.stop(
                        index=index,
                        administered_items=administered_items,
                        theta=theta
                    )
                    if result:
                        self._stop_reasons.append("Confidence interval criteria met")
            except Exception as e:
                logger.warning(f"Stopper check failed: {e}")
        
        if self.mode == "or":
            should_stop = len(self._stop_reasons) > 0
        else:  # and
            should_stop = len(self._stop_reasons) == len(self.stoppers)
        
        reason = "; ".join(self._stop_reasons) if self._stop_reasons else ""
        
        if self.verbose and should_stop:
            logger.info(f"Stopping: {reason}")
        
        return should_stop, reason


def get_stopper_recommendations(
    test_purpose: str = "ability",
    item_bank_size: int = 100,
    target_precision: Optional[float] = None
) -> StopperType:
    """
    Get recommended stopper based on test purpose.
    
    Args:
        test_purpose: "ability", "classification", or "mastery"
        item_bank_size: Size of item bank
        target_precision: Optional target SEM
        
    Returns:
        Recommended StopperType
    """
    if test_purpose == "classification":
        return StopperType.CONFIDENCE_INTERVAL
    elif test_purpose == "mastery" and target_precision:
        return StopperType.MIN_ERROR
    else:
        return StopperType.TEST_LENGTH
