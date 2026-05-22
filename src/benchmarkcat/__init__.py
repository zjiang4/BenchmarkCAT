"""
BenchmarkCAT - Computerized Adaptive Testing for LLM Benchmarks

A comprehensive framework for evaluating Large Language Models using 
Item Response Theory (IRT) and Computerized Adaptive Testing (CAT).
"""

__version__ = "0.1.0"
__author__ = "BenchmarkCAT Team"

# Core components
from .core import (
    CATEngine,
    CATSession,
    ItemBank,
    CATResult,
    ResultAnalyzer,
    SelectorFactory,
    EstimatorFactory,
    StopperFactory,
    CompositeStopper,
    get_available_selectors,
    recommend_selector,
    estimate_ability,
    get_stopper_recommendations,
)

# Configuration
from .config.cat_config import (
    CATConfig,
    InitializationConfig,
    SelectorConfig,
    EstimatorConfig,
    StopperConfig,
    ItemBankConfig,
    SelectorType,
    EstimatorMethod,
    StopperType,
    InitializationMethod,
)

from .config.llm_config import (
    LLMConfig,
    LLMProvider,
)

# LLM Providers
from .llm import (
    BaseLLMProvider,
    create_provider,
)

# Utils
from .utils.irt import (
    calculate_item_information,
    probability_correct,
    calculate_test_information,
    calculate_sem,
)

# Visualization
try:
    from .visualization import CATVisualizer, visualize_result
except ImportError:
    CATVisualizer = None
    visualize_result = None

# Convenience imports
try:
    from .core.cat_engine import CATEngine as create_engine
except ImportError:
    pass

__all__ = [
    # Core
    "CATEngine",
    "CATSession",
    "ItemBank",
    "CATResult",
    "ResultAnalyzer",
    "create_engine",
    
    # Factories
    "SelectorFactory",
    "EstimatorFactory",
    "StopperFactory",
    "CompositeStopper",
    
    # Helpers
    "get_available_selectors",
    "recommend_selector",
    "estimate_ability",
    "get_stopper_recommendations",
    
    # Config
    "CATConfig",
    "InitializationConfig",
    "SelectorConfig",
    "EstimatorConfig",
    "StopperConfig",
    "ItemBankConfig",
    "LLMConfig",
    
    # Enums
    "SelectorType",
    "EstimatorMethod",
    "StopperType",
    "InitializationMethod",
    "LLMProvider",
    
    # LLM
    "BaseLLMProvider",
    "create_provider",
    
    # Utils
    "calculate_item_information",
    "probability_correct",
    "calculate_test_information",
    "calculate_sem",
    
    # Visualization
    "CATVisualizer",
    "visualize_result",
]
