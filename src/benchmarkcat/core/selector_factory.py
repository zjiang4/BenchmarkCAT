"""
Selector Factory for BenchmarkCAT

Creates and manages all 14 catsim item selectors with unified configuration.
"""

import logging
from typing import Any, List, Optional, Dict
import numpy as np

logger = logging.getLogger(__name__)

try:
    from catsim.selection import (
        MaxInfoSelector,
        RandomSelector,
        LinearSelector,
        RandomesqueSelector,
        IntervalInfoSelector,
        UrrySelector,
        The54321Selector,
        ClusterSelector,
        AStratSelector,
        AStratBBlockSelector,
        MaxInfoStratSelector,
        MaxInfoBBlockSelector,
    )
    from catsim.selection.base import BaseSelector
    CATSIM_AVAILABLE = True
except ImportError:
    CATSIM_AVAILABLE = False
    BaseSelector = object
    logger.warning("catsim not available. Install with: pip install catsim")

from ..config.cat_config import SelectorConfig, SelectorType


class SelectorFactory:
    """Factory for creating catsim item selectors."""
    
    @staticmethod
    def create(config: SelectorConfig, item_bank_size: int = 0) -> "BaseSelector":
        """
        Create a selector based on configuration.
        
        Args:
            config: Selector configuration
            item_bank_size: Size of item bank (needed for some selectors)
            
        Returns:
            Configured selector instance
        """
        if not CATSIM_AVAILABLE:
            raise ImportError("catsim is required for selector functionality")
        
        selector_map = {
            SelectorType.MAX_INFO: SelectorFactory._create_max_info,
            SelectorType.RANDOM: SelectorFactory._create_random,
            SelectorType.LINEAR: SelectorFactory._create_linear,
            SelectorType.RANDOMESQUE: SelectorFactory._create_randomesque,
            SelectorType.INTERVAL_INFO: SelectorFactory._create_interval_info,
            SelectorType.URRY: SelectorFactory._create_urry,
            SelectorType.THE_54321: SelectorFactory._create_54321,
            SelectorType.CLUSTER: SelectorFactory._create_cluster,
            SelectorType.A_STRAT: SelectorFactory._create_a_strat,
            SelectorType.A_STRAT_B_BLOCK: SelectorFactory._create_a_strat_b_block,
            SelectorType.MAX_INFO_STRAT: SelectorFactory._create_max_info_strat,
            SelectorType.MAX_INFO_B_BLOCK: SelectorFactory._create_max_info_b_block,
        }
        
        factory_func = selector_map.get(config.type)
        if factory_func is None:
            logger.warning(f"Unknown selector type {config.type}, using MaxInfoSelector")
            return MaxInfoSelector(r_max=config.r_max)
        
        return factory_func(config, item_bank_size)
    
    @staticmethod
    def _create_max_info(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create MaxInfoSelector."""
        return MaxInfoSelector(r_max=config.r_max)
    
    @staticmethod
    def _create_random(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create RandomSelector."""
        return RandomSelector()
    
    @staticmethod
    def _create_linear(config: SelectorConfig, item_bank_size: int) -> "BaseSelector":
        """Create LinearSelector."""
        indexes = config.indexes or list(range(item_bank_size))
        return LinearSelector(indexes=indexes)
    
    @staticmethod
    def _create_randomesque(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create RandomesqueSelector."""
        return RandomesqueSelector(bin_size=config.bin_size or 5)
    
    @staticmethod
    def _create_interval_info(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create IntervalInfoSelector."""
        interval = config.interval or 0.5
        return IntervalInfoSelector(interval=interval)
    
    @staticmethod
    def _create_urry(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create UrrySelector."""
        return UrrySelector()
    
    @staticmethod
    def _create_54321(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create The54321Selector."""
        return The54321Selector()
    
    @staticmethod
    def _create_cluster(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create ClusterSelector."""
        if not config.clusters:
            raise ValueError("ClusterSelector requires 'clusters' parameter")
        return ClusterSelector(
            clusters=config.clusters,
            method=config.cluster_method or "item_info",
            r_max=config.r_max,
            r_control="passive"
        )
    
    @staticmethod
    def _create_a_strat(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create AStratSelector."""
        test_size = config.test_size or 20
        return AStratSelector(test_size=test_size)
    
    @staticmethod
    def _create_a_strat_b_block(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create AStratBBlockSelector."""
        test_size = config.test_size or 20
        return AStratBBlockSelector(test_size=test_size)
    
    @staticmethod
    def _create_max_info_strat(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create MaxInfoStratSelector."""
        test_size = config.test_size or 20
        return MaxInfoStratSelector(test_size=test_size)
    
    @staticmethod
    def _create_max_info_b_block(config: SelectorConfig, _: int) -> "BaseSelector":
        """Create MaxInfoBBlockSelector."""
        test_size = config.test_size or 20
        return MaxInfoBBlockSelector(test_size=test_size)


def get_available_selectors() -> Dict[str, str]:
    """Get dictionary of available selector types and their descriptions."""
    return {
        SelectorType.MAX_INFO: "Selects item with maximum information at current theta",
        SelectorType.RANDOM: "Randomly selects items",
        SelectorType.LINEAR: "Selects items in predefined order",
        SelectorType.RANDOMESQUE: "Randomly selects from n most informative items",
        SelectorType.INTERVAL_INFO: "Maximizes integral of information in interval",
        SelectorType.URRY: "Urry's selection method",
        SelectorType.THE_54321: "5-4-3-2-1 selection method",
        SelectorType.CLUSTER: "Cluster-based item selection",
        SelectorType.A_STRAT: "Alpha-stratified selection",
        SelectorType.A_STRAT_B_BLOCK: "Alpha-stratified with b-blocking",
        SelectorType.MAX_INFO_STRAT: "Maximum information stratification",
        SelectorType.MAX_INFO_B_BLOCK: "MIS with b-blocking",
    }


def recommend_selector(
    item_bank_size: int,
    test_length: int,
    exposure_control: bool = False,
    content_balancing: bool = False
) -> SelectorType:
    """
    Recommend a selector based on test requirements.
    
    Args:
        item_bank_size: Number of items in bank
        test_length: Expected test length
        exposure_control: Whether exposure control is needed
        content_balancing: Whether content balancing is needed
        
    Returns:
        Recommended SelectorType
    """
    if content_balancing and exposure_control:
        return SelectorType.A_STRAT_B_BLOCK
    elif content_balancing:
        return SelectorType.A_STRAT
    elif exposure_control:
        return SelectorType.RANDOMESQUE
    elif test_length <= 10:
        return SelectorType.MAX_INFO
    else:
        return SelectorType.MAX_INFO
