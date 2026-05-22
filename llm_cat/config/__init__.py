"""Configuration classes for LLM-CAT."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any, Union

@dataclass
class LLMConfig:
    """Configuration for the LLM API settings."""
    api_key: str
    base_url: str
    model: str
    system_prompt: str = "Please answer the following question. Only provide the option you select without any other words into a json format, for example, {\"Answer\": \"D\"}"
    temperature: float = 0.0
    max_tokens: int = 50

@dataclass
class CATConfig:
    """Configuration for Computerized Adaptive Testing."""
    
    # Initialization method
    initialization_method: str = "random"  # "random" or "fixed"
    initial_theta: float = 0.0  # Used when initialization_method is "fixed"
    
    # Item selection method
    item_selector: str = "MaxInfoSelector"  # "MaxInfoSelector", "RandomSelector", or "LinearSelector"
    item_selector_params: Dict[str, Any] = field(default_factory=dict)
    
    # Ability estimation method
    estimator_params: Dict[str, Any] = field(default_factory=dict)
    
    # Stopping criterion
    stopping_criterion: Dict[str, Union[int, float]] = field(
        default_factory=lambda: {"max_items": 20}
    )
    
    # LLM configuration
    llm_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "base_url": "",
            "api_key": "",
            "model": "",
            "temperature": 0.0,
            "max_tokens": 50
        }
    )
    
    # Theta bounds
    theta_bounds: tuple = (-4.0, 4.0)  # Min and max values for theta
    
    # Target standard error for stopping
    target_sem: float = 0.3  # Target standard error for stopping
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        # Validate initialization method
        valid_init_methods = ["random", "fixed"]
        if self.initialization_method not in valid_init_methods:
            raise ValueError(f"Invalid initialization method. Must be one of: {valid_init_methods}")
            
        # Validate item selector
        valid_selectors = ["MaxInfoSelector", "RandomSelector", "LinearSelector"]
        if self.item_selector not in valid_selectors:
            raise ValueError(f"Invalid item selector. Must be one of: {valid_selectors}")
            
        # Validate stopping criterion
        if not any(key in self.stopping_criterion for key in ["max_items", "min_error"]):
            # Default to max_items = 20 if no valid stopping criterion is specified
            self.stopping_criterion = {"max_items": 20}
            
        # Validate max_items
        if "max_items" in self.stopping_criterion:
            max_items = self.stopping_criterion["max_items"]
            if not isinstance(max_items, int) or max_items <= 0:
                raise ValueError("max_items must be a positive integer")
                
        # Validate min_error
        if "min_error" in self.stopping_criterion:
            min_error = self.stopping_criterion["min_error"]
            if not isinstance(min_error, (int, float)) or min_error <= 0:
                raise ValueError("min_error must be a positive number")

# Export classes
__all__ = ["LLMConfig", "CATConfig"]

from .cat_config import (
    ItemBankConfig,
    LLMConfig,
    DEFAULT_ITEM_BANK_CONFIG,
    DEFAULT_LLM_CONFIG
)

__all__ = [
    'ItemBankConfig',
    'LLMConfig',
    'DEFAULT_ITEM_BANK_CONFIG',
    'DEFAULT_LLM_CONFIG'
] 