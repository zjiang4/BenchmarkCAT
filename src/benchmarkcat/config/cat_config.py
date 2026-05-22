"""
CAT Configuration using Pydantic for validation

This module provides comprehensive configuration for all CAT components:
- Initialization methods
- Item selectors (14 types from catsim)
- Ability estimators (7 methods)
- Stopping criteria (4 types)
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator
import yaml
import json


class InitializationMethod(str, Enum):
    """Initialization methods for ability estimation"""
    FIXED = "fixed"
    RANDOM_UNIFORM = "random_uniform"
    RANDOM_NORMAL = "random_normal"


class SelectorType(str, Enum):
    """Item selection methods from catsim"""
    MAX_INFO = "MaxInfoSelector"
    RANDOM = "RandomSelector"
    LINEAR = "LinearSelector"
    RANDOMESQUE = "RandomesqueSelector"
    INTERVAL_INFO = "IntervalInfoSelector"
    URRY = "UrrySelector"
    THE_54321 = "The54321Selector"
    CLUSTER = "ClusterSelector"
    A_STRAT = "AStratSelector"
    A_STRAT_B_BLOCK = "AStratBBlockSelector"
    MAX_INFO_STRAT = "MaxInfoStratSelector"
    MAX_INFO_B_BLOCK = "MaxInfoBBlockSelector"


class EstimatorMethod(str, Enum):
    """Ability estimation methods from catsim"""
    BOUNDED = "bounded"
    TERNARY = "ternary"
    DICHOTOMOUS = "dichotomous"
    FIBONACCI = "fibonacci"
    GOLDEN = "golden"
    BRENT = "brent"
    GOLDEN2 = "golden2"


class StopperType(str, Enum):
    """Stopping criteria types"""
    MAX_ITEMS = "MaxItemStopper"
    MIN_ERROR = "MinErrorStopper"
    TEST_LENGTH = "TestLengthStopper"
    CONFIDENCE_INTERVAL = "ConfidenceIntervalStopper"


class InitializationConfig(BaseModel):
    """Configuration for ability initialization"""
    method: InitializationMethod = InitializationMethod.FIXED
    initial_theta: float = Field(default=0.0, ge=-5.0, le=5.0)
    dist_params: Optional[tuple] = None
    
    @field_validator('dist_params')
    @classmethod
    def validate_dist_params(cls, v, info):
        method = info.data.get('method')
        if method in [InitializationMethod.RANDOM_UNIFORM, InitializationMethod.RANDOM_NORMAL]:
            if v is None:
                return (-5, 5) if method == InitializationMethod.RANDOM_UNIFORM else (0, 1)
        return v


class SelectorConfig(BaseModel):
    """Configuration for item selector"""
    type: SelectorType = SelectorType.MAX_INFO
    r_max: float = Field(default=1.0, ge=0.0, le=1.0, description="Maximum exposure rate")
    bin_size: int = Field(default=5, ge=1, description="For RandomesqueSelector")
    interval: Optional[float] = Field(default=None, description="For IntervalInfoSelector")
    test_size: Optional[int] = Field(default=None, description="For StratifiedSelectors")
    clusters: Optional[List[int]] = Field(default=None, description="For ClusterSelector")
    cluster_method: str = Field(default="item_info", description="Cluster selection method")
    indexes: Optional[List[int]] = Field(default=None, description="For LinearSelector")


class EstimatorConfig(BaseModel):
    """Configuration for ability estimator"""
    method: EstimatorMethod = EstimatorMethod.BOUNDED
    precision: int = Field(default=4, ge=1, le=10)
    tol: float = Field(default=1e-6, description="Tolerance for convergence")
    use_dodd: bool = Field(default=True, description="Use Dodd's heuristic for edge cases")
    bounds: tuple = Field(default=(-5.0, 5.0), description="Search bounds for theta")


class StopperConfig(BaseModel):
    """Configuration for stopping criterion"""
    type: StopperType = StopperType.MAX_ITEMS
    max_items: int = Field(default=20, ge=1, description="Maximum items to administer")
    min_items: int = Field(default=1, ge=0, description="Minimum items before stopping")
    min_error: Optional[float] = Field(default=None, ge=0.0, description="Minimum standard error")
    confidence: float = Field(default=0.95, ge=0.0, le=1.0, description="Confidence level")
    interval_bounds: Optional[List[float]] = Field(default=None, description="For ConfidenceIntervalStopper")


class ItemBankConfig(BaseModel):
    """Configuration for item bank"""
    file_path: str
    encoding: str = "utf-8"
    format: str = Field(default="csv", description="File format: csv or json")
    
    column_map: Dict[str, str] = Field(
        default_factory=lambda: {
            "question": "Question",
            "answer": "Key",
            "a_param": "a",
            "b_param": "b",
            "c_param": "c",
            "d_param": "d"
        }
    )
    
    default_params: Dict[str, float] = Field(
        default_factory=lambda: {
            "a_param": 1.0,
            "b_param": 0.0,
            "c_param": 0.0,
            "d_param": 1.0,
            "exposure": 0.0
        }
    )


class CATConfig(BaseModel):
    """Main CAT configuration"""
    initialization: InitializationConfig = Field(default_factory=InitializationConfig)
    selector: SelectorConfig = Field(default_factory=SelectorConfig)
    estimator: EstimatorConfig = Field(default_factory=EstimatorConfig)
    stopper: StopperConfig = Field(default_factory=StopperConfig)
    item_bank: Optional[ItemBankConfig] = None
    
    verbose: bool = Field(default=False, description="Print detailed logs")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    
    @classmethod
    def from_yaml(cls, path: str) -> "CATConfig":
        """Load configuration from YAML file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    @classmethod
    def from_json(cls, path: str) -> "CATConfig":
        """Load configuration from JSON file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file"""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)
    
    def to_json(self, path: str) -> None:
        """Save configuration to JSON file"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.model_dump(), f, indent=2)
    
    model_config = {
        "use_enum_values": True,
        "extra": "forbid"
    }
