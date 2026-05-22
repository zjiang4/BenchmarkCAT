"""
Tests for BenchmarkCAT
"""

import pytest
import asyncio
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmarkcat import CATEngine, ItemBank, CATConfig
 LLMConfig
from benchmarkcat.config.cat_config import (
    InitializationConfig,
    SelectorConfig
    EstimatorConfig
    StopperConfig
)
 from benchmarkcat.config.llm_config import LLMProvider
from benchmarkcat.core.item_bank import ItemBank


from benchmarkcat.core.result_analyzer import CATResult


class TestItemBank:
    def test_load_item_bank(self):
        """Test loading item bank from CSV."""
        item_bank = ItemBank.from_csv(
            file_path="abParm.csv",
            encoding="latin1"
        )
        
        assert len(item_bank) > 0
        assert item_bank.items.shape == (len(item_bank), 5)
        assert len(item_bank.questions) == len(item_bank)
        assert len(item_bank.answers) == len(item_bank)
    
    def test_item_bank_params(self):
        """Test item parameter extraction."""
        item_bank = ItemBank.from_csv(
            file_path="abParm.csv",
            encoding="latin1"
        )
        
        # Check first item
        params, question, answer = item_bank[0]
        
        assert len(params) == 5
        assert isinstance(question, str)
        assert isinstance(answer, str)
    
    def test_irt_model_detection(self):
        """Test IRT model detection."""
        # Create 2PL item bank
        items_2pl = np.array([[1.0, 0.0, 0.0, 1.0, 0.0]])
        questions_2pl = ["Q1?"]
        answers_2pl = ["A"]
        bank_2pl = ItemBank(items_2pl, questions_2pl, answers_2pl)
        assert bank_2pl.get_irt_model() == "2PL"
        
        # Create 3PL item bank
        items_3pl = np.array([[1.0, 0.0, 0.25, 1.0, 0.0]])
        questions_3pl = ["Q1?"] * 3
        answers_3pl = ["A"]
        bank_3pl = ItemBank(items_3pl, questions_3pl, answers_3pl)
        assert bank_3pl.get_irt_model() == "3PL"
        
        # Create 4PL item bank
        items_4pl = np.array([[1.0, 0.0, 0.25, 0.9, 0.0]])
        questions_4pl = ["Q1?"] * 4
        answers_4pl = ["A"]
        bank_4pl = ItemBank(items_4pl, questions_4pl, answers_4pl)
        assert bank_4pl.get_irt_model() == "4PL"


class TestCATConfig:
    def test_default_config(self):
        """Test default CAT configuration."""
        config = CATConfig()
        
        assert config.initialization.method == "fixed"
        assert config.initialization.initial_theta == 0.0
        assert config.selector.type == "MaxInfoSelector"
        assert config.estimator.method == "bounded"
        assert config.stopper.type == "MaxItemStopper"
    
    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        config = CATConfig(
            initialization={"method": "random_uniform", "initial_theta": 0.5},
            selector={"type": "RandomSelector"},
            estimator={"method": "golden", "precision": 5},
            stopper={"type": "MinErrorStopper", "min_error": 0.3}
        )
        
        assert config.initialization.method == "random_uniform"
        assert config.selector.type == "RandomSelector"


class TestLLMConfig:
    def test_default_config(self):
        """Test default LLM configuration."""
        config = LLMConfig()
        
        assert config.provider == "openai"
        assert config.model == "gpt-4o-mini"
        assert config.temperature == 0.1
        assert config.max_tokens == 1000
    
    def test_config_validation(self):
        """Test LLM configuration validation."""
        # Valid temperature
        config = LLMConfig(temperature=0.5)
        assert config.temperature == 0.5
        
        # Invalid temperature should raise error
        with pytest.raises(Exception):
            LLMConfig(temperature=3.0)


if __name__ == "__main__":
    pytest.main()
