"""
Comprehensive tests for BenchmarkCAT
"""

import pytest
import asyncio
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmarkcat import (
    CATEngine,
    ItemBank,
    CATConfig,
    LLMConfig,
    SelectorFactory,
    EstimatorFactory,
    StopperFactory,
    CATResult,
)
from benchmarkcat.config.cat_config import (
    InitializationConfig,
    SelectorConfig,
    EstimatorConfig,
    StopperConfig,
    SelectorType,
    EstimatorMethod,
    StopperType,
)
from benchmarkcat.config.llm_config import LLMProvider
from benchmarkcat.llm import MockProvider, create_mock_provider


class TestItemBank:
    """Tests for ItemBank class."""
    
    def test_from_csv(self):
        """Test loading item bank from CSV."""
        item_bank = ItemBank.from_csv(
            file_path="abParm.csv",
            encoding="latin1"
        )
        
        assert len(item_bank) > 0
        assert item_bank.items.shape[1] == 5
        assert len(item_bank.questions) == len(item_bank)
        assert len(item_bank.answers) == len(item_bank)
    
    def test_irt_model_detection(self):
        """Test IRT model type detection."""
        # 2PL
        items = np.array([[1.0, 0.0, 0.0, 1.0, 0.0], [1.5, 0.5, 0.0, 1.0, 0.0]])
        bank = ItemBank(items, ["Q1", "Q2"], ["A", "B"])
        assert bank.get_irt_model() == "2PL"
        
        # 3PL
        items = np.array([[1.0, 0.0, 0.25, 1.0, 0.0]])
        bank = ItemBank(items, ["Q1"], ["A"])
        assert bank.get_irt_model() == "3PL"
        
        # 4PL
        items = np.array([[1.0, 0.0, 0.25, 0.9, 0.0]])
        bank = ItemBank(items, ["Q1"], ["A"])
        assert bank.get_irt_model() == "4PL"
    
    def test_getitem(self):
        """Test item retrieval by index."""
        items = np.array([[1.0, 0.5, 0.0, 1.0, 0.0]])
        bank = ItemBank(items, ["Test question?"], ["A"])
        
        params, question, answer = bank[0]
        
        assert np.array_equal(params, items[0])
        assert question == "Test question?"
        assert answer == "A"
    
    def test_available_mask(self):
        """Test available item mask generation."""
        items = np.array([[1.0, 0.0, 0.0, 1.0, 0.0]] * 5)
        bank = ItemBank(items, ["Q"] * 5, ["A"] * 5)
        
        mask = bank.get_available_mask([0, 2])
        
        assert mask[0] == False
        assert mask[1] == True
        assert mask[2] == False
        assert mask[3] == True


class TestCATConfig:
    """Tests for CAT configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = CATConfig()
        
        assert config.initialization.method == "fixed"
        assert config.initialization.initial_theta == 0.0
        assert config.selector.type == SelectorType.MAX_INFO
        assert config.estimator.method == EstimatorMethod.BOUNDED
        assert config.stopper.type == StopperType.MAX_ITEMS
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = CATConfig(
            initialization=InitializationConfig(
                method="random_uniform",
                initial_theta=0.5
            ),
            selector=SelectorConfig(type=SelectorType.RANDOMESQUE, bin_size=10),
            estimator=EstimatorConfig(method=EstimatorMethod.GOLDEN),
            stopper=StopperConfig(type=StopperType.MIN_ERROR, min_error=0.3)
        )
        
        assert config.initialization.method == "random_uniform"
        assert config.selector.bin_size == 10
        assert config.estimator.method == EstimatorMethod.GOLDEN
        assert config.stopper.min_error == 0.3
    
    def test_config_validation(self):
        """Test configuration validation with pydantic."""
        # Invalid temperature should raise error
        with pytest.raises(Exception):
            LLMConfig(temperature=3.0)
        
        # Valid temperature
        config = LLMConfig(temperature=0.5)
        assert config.temperature == 0.5


class TestLLMConfig:
    """Tests for LLM configuration."""
    
    def test_default_config(self):
        """Test default LLM configuration."""
        config = LLMConfig()
        
        assert config.provider == "openai"
        assert config.model == "gpt-4o-mini"
        assert config.temperature == 0.1
        assert config.max_tokens == 1000
    
    def test_provider_configs(self):
        """Test different provider configurations."""
        # OpenAI
        openai_config = LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4")
        assert openai_config.base_url == "https://api.openai.com/v1"
        
        # LMStudio
        lmstudio_config = LLMConfig(provider=LLMProvider.LMSTUDIO)
        assert lmstudio_config.base_url == "http://localhost:1234/v1"
        
        # Ollama
        ollama_config = LLMConfig(provider=LLMProvider.OLLAMA)
        assert ollama_config.base_url == "http://localhost:11434"


class TestSelectorFactory:
    """Tests for selector factory."""
    
    def test_create_max_info_selector(self):
        """Test MaxInfoSelector creation."""
        config = SelectorConfig(type=SelectorType.MAX_INFO, r_max=0.8)
        selector = SelectorFactory.create(config, 100)
        
        assert selector is not None
    
    def test_create_random_selector(self):
        """Test RandomSelector creation."""
        config = SelectorConfig(type=SelectorType.RANDOM)
        selector = SelectorFactory.create(config, 100)
        
        assert selector is not None
    
    def test_create_randomesque_selector(self):
        """Test RandomesqueSelector creation."""
        config = SelectorConfig(type=SelectorType.RANDOMESQUE, bin_size=7)
        selector = SelectorFactory.create(config, 100)
        
        assert selector is not None
    
    def test_get_available_selectors(self):
        """Test getting available selectors."""
        selectors = SelectorFactory.get_available_selectors()
        
        assert len(selectors) > 0
        assert SelectorType.MAX_INFO in selectors


class TestEstimatorFactory:
    """Tests for estimator factory."""
    
    def test_create_bounded_estimator(self):
        """Test bounded estimator creation."""
        config = EstimatorConfig(method=EstimatorMethod.BOUNDED)
        estimator = EstimatorFactory.create(config)
        
        assert estimator is not None
    
    def test_create_golden_estimator(self):
        """Test golden-section estimator creation."""
        config = EstimatorConfig(method=EstimatorMethod.GOLDEN)
        estimator = EstimatorFactory.create(config)
        
        assert estimator is not None
    
    def test_available_methods(self):
        """Test available estimation methods."""
        methods = EstimatorFactory.AVAILABLE_METHODS
        
        assert EstimatorMethod.BOUNDED in methods
        assert EstimatorMethod.GOLDEN in methods
        assert len(methods) == 7


class TestStopperFactory:
    """Tests for stopper factory."""
    
    def test_create_max_items_stopper(self):
        """Test MaxItemStopper creation."""
        config = StopperConfig(type=StopperType.MAX_ITEMS, max_items=15)
        stoppers = StopperFactory.create(config)
        
        assert len(stoppers) == 1
    
    def test_create_min_error_stopper(self):
        """Test MinErrorStopper creation."""
        config = StopperConfig(type=StopperType.MIN_ERROR, min_error=0.3, max_items=30)
        stoppers = StopperFactory.create(config)
        
        assert len(stoppers) == 2  # MinError + MaxItems safety


class TestMockProvider:
    """Tests for mock LLM provider."""
    
    @pytest.mark.asyncio
    async def test_mock_provider_basic(self):
        """Test basic mock provider functionality."""
        config = LLMConfig()
        provider = MockProvider(config, mock_answers=["A", "B", "C"])
        
        response = await provider.generate("Test question")
        
        assert response.answer == "A"
        assert response.error is None
    
    @pytest.mark.asyncio
    async def test_mock_provider_cycle(self):
        """Test mock provider cycles through answers."""
        config = LLMConfig()
        provider = MockProvider(config, mock_answers=["A", "B"])
        
        r1 = await provider.generate("Q1")
        r2 = await provider.generate("Q2")
        r3 = await provider.generate("Q3")
        
        assert r1.answer == "A"
        assert r2.answer == "B"
        assert r3.answer == "A"  # Cycles back


class TestCATEngine:
    """Tests for CAT engine."""
    
    @pytest.fixture
    def mock_setup(self):
        """Setup mock engine components."""
        # Create small item bank
        items = np.array([
            [1.0, -1.0, 0.0, 1.0, 0.0],
            [1.2, -0.5, 0.0, 1.0, 0.0],
            [1.1, 0.0, 0.0, 1.0, 0.0],
            [0.9, 0.5, 0.0, 1.0, 0.0],
            [1.3, 1.0, 0.0, 1.0, 0.0],
        ])
        questions = [f"Question {i}?" for i in range(5)]
        answers = ["A", "B", "C", "D", "A"]
        item_bank = ItemBank(items, questions, answers)
        
        # Config
        cat_config = CATConfig(
            stopper=StopperConfig(type=StopperType.MAX_ITEMS, max_items=3),
            verbose=False
        )
        
        llm_config = LLMConfig()
        
        return item_bank, cat_config, llm_config
    
    @pytest.mark.asyncio
    async def test_engine_creation(self, mock_setup):
        """Test engine creation."""
        item_bank, cat_config, llm_config = mock_setup
        
        engine = CATEngine(cat_config, llm_config, item_bank)
        
        assert engine is not None
        assert engine.item_bank is not None
    
    @pytest.mark.asyncio
    async def test_mock_test_run(self, mock_setup):
        """Test running CAT with mock provider."""
        item_bank, cat_config, llm_config = mock_setup
        
        # Use mock provider
        from benchmarkcat.llm.base import MockProvider
        mock_provider = MockProvider(llm_config, mock_answers=["A", "B", "C"])
        
        engine = CATEngine(cat_config, llm_config, item_bank)
        engine._llm_provider = mock_provider
        
        result = await engine.run_test()
        
        assert result is not None
        assert result.num_items == 3
        assert result.final_theta is not None
        assert len(result.theta_estimates) > 0


class TestIRTUtils:
    """Tests for IRT utility functions."""
    
    def test_probability_correct(self):
        """Test probability of correct response calculation."""
        from benchmarkcat.utils.irt import probability_correct
        
        # At theta = b, probability should be 0.5 for 2PL
        p = probability_correct(theta=0.0, a=1.0, b=0.0, c=0.0, d=1.0)
        assert abs(p - 0.5) < 0.01
        
        # Higher theta should give higher probability
        p_high = probability_correct(theta=1.0, a=1.0, b=0.0, c=0.0, d=1.0)
        p_low = probability_correct(theta=-1.0, a=1.0, b=0.0, c=0.0, d=1.0)
        assert p_high > p_low
    
    def test_item_information(self):
        """Test item information calculation."""
        from benchmarkcat.utils.irt import calculate_item_information
        
        # Information should be maximum near b
        info_at_b = calculate_item_information(theta=0.0, a=1.0, b=0.0)
        info_away = calculate_item_information(theta=2.0, a=1.0, b=0.0)
        
        assert info_at_b > info_away
    
    def test_sem_calculation(self):
        """Test SEM calculation."""
        from benchmarkcat.utils.irt import calculate_sem
        import numpy as np
        
        items = np.array([[1.0, 0.0, 0.0, 1.0, 0.0]])
        
        sem = calculate_sem(theta=0.0, items=items, administered_indices=[0])
        
        assert sem > 0
        assert sem < 10  # Reasonable range


class TestResultAnalyzer:
    """Tests for result analysis."""
    
    def test_result_summary(self):
        """Test result summary generation."""
        result = CATResult(
            final_theta=0.5,
            final_sem=0.3,
            ci_lower=-0.1,
            ci_upper=1.1,
            num_items=10,
            accuracy=0.7,
            test_duration=5.0,
            theta_estimates=[0.0, 0.2, 0.5],
            sem_history=[0.5, 0.4, 0.3],
            administered_items=[0, 1, 2],
            responses=[1, 0, 1],
            detailed_log=[],
            stop_reason="Max items"
        )
        
        summary = result.summary()
        
        assert "0.5" in summary
        assert "70%" in summary or "0.7" in summary
    
    def test_aggregate_results(self):
        """Test result aggregation."""
        from benchmarkcat.core.result_analyzer import ResultAnalyzer
        
        results = [
            CATResult(
                final_theta=0.5, final_sem=0.3, ci_lower=-0.1, ci_upper=1.1,
                num_items=10, accuracy=0.7, test_duration=5.0,
                theta_estimates=[0.5], sem_history=[0.3],
                administered_items=[0], responses=[1],
                detailed_log=[], stop_reason=""
            ),
            CATResult(
                final_theta=0.3, final_sem=0.4, ci_lower=-0.5, ci_upper=1.0,
                num_items=12, accuracy=0.6, test_duration=6.0,
                theta_estimates=[0.3], sem_history=[0.4],
                administered_items=[0], responses=[0],
                detailed_log=[], stop_reason=""
            ),
        ]
        
        agg = ResultAnalyzer.aggregate_results(results)
        
        assert agg["n_tests"] == 2
        assert agg["theta"]["mean"] == pytest.approx(0.4, rel=0.01)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
