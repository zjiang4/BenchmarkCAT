from dataclasses import dataclass, field
from typing import Dict, Any
import os

@dataclass
class ItemBankConfig:
    file_path: str
    encoding: str
    column_map: Dict[str, str]
    default_params: Dict[str, float]

@dataclass
class LLMConfig:
    base_url: str = ""
    model: str = ""
    api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    system_prompt: str = "Please answer the following question. Only provide the option you select without any other words into a json format, for example, {\"Answer\": \"D\"}"
    temperature: float = 0.1
    max_tokens: int = 1000

@dataclass
class CATConfig:
    initialization_method: str = "fixed"
    initial_theta: float = 0.0
    item_selector: str = "MaxInfoSelector"
    estimator_params: Dict[str, Any] = field(default_factory=lambda: {"precision": 4})
    stopping_criterion: Dict[str, Any] = field(default_factory=lambda: {"max_items": 20})
    
    def get(self, key: str, default=None):
        """Get a configuration value with a default."""
        return getattr(self, key, default)

# Default item bank configuration
DEFAULT_ITEM_BANK_CONFIG = ItemBankConfig(
    file_path="abParm.csv",
    encoding="latin1",
    column_map={
        "question": "Question",
        "answer": "Key",
        "a_param": "a",
        "b_param": "b",
        "c_param": "c",
        "d_param": "d"
    },
    default_params={
        "a_param": 1.0,
        "b_param": 0.0,
        "c_param": 0.0,
        "d_param": 1.0,
        "exposure": 0.0
    }
)

# Default LLM configuration (use environment variables for sensitive data)
DEFAULT_LLM_CONFIG = LLMConfig(
    base_url=os.environ.get("LLM_BASE_URL", ""),
    model=os.environ.get("LLM_MODEL", ""),
    api_key=os.environ.get("LLM_API_KEY", ""),
    temperature=0.1,
    max_tokens=1000
)