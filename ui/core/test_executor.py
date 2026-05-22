"""
Test Executor for BenchmarkCAT UI

Handles test execution with progress tracking and real-time updates.
"""

import asyncio
import time
from typing import Optional, Callable, Dict, Any, List
import numpy as np

from benchmarkcat.config.cat_config import CATConfig
from benchmarkcat.config.llm_config import LLMConfig
from benchmarkcat.core.item_bank import ItemBank
from benchmarkcat.core.result_analyzer import CATResult
from benchmarkcat.core.answer_extraction import AnswerExtractor, AnswerMatcher
from benchmarkcat.llm import create_provider, BaseLLMProvider


class TestProgress:
    """Tracks test progress for UI updates."""
    
    def __init__(self):
        self.current_item: int = 0
        self.total_items: int = 0
        self.current_theta: float = 0.0
        self.current_sem: float = float('inf')
        self.responses: List[Dict[str, Any]] = []
        self.theta_history: List[float] = []
        self.sem_history: List[float] = []
        self.accuracy: float = 0.0
        self.is_running: bool = False
        self.is_paused: bool = False
        self.stop_requested: bool = False
        self.current_question: str = ""
        self.waiting_for_response: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "current_item": self.current_item,
            "total_items": self.total_items,
            "current_theta": self.current_theta,
            "current_sem": self.current_sem,
            "accuracy": self.accuracy,
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "responses_count": len(self.responses),
            "theta_history": self.theta_history,
            "sem_history": self.sem_history,
        }


class TestExecutor:
    """
    Executes CAT tests with real-time progress tracking.
    
    Features:
    - Async execution for non-blocking UI
    - Progress callbacks for real-time updates
    - Pause/Resume/Stop controls
    - Answer extraction with confidence scoring
    """
    
    def __init__(
        self,
        cat_config: CATConfig,
        llm_config: LLMConfig,
        item_bank: ItemBank,
        extraction_strategy: str = "multi_stage",
        confidence_threshold: float = 0.7
    ):
        """
        Initialize test executor.
        
        Args:
            cat_config: CAT configuration
            llm_config: LLM configuration
            item_bank: Item bank for testing
            extraction_strategy: Answer extraction strategy
            confidence_threshold: Minimum confidence for extraction
        """
        self.cat_config = cat_config
        self.llm_config = llm_config
        self.item_bank = item_bank
        
        self.extractor = AnswerExtractor(
            strategies=[extraction_strategy] if extraction_strategy != "multi_stage" else None,
            confidence_threshold=confidence_threshold
        )
        
        self.progress = TestProgress()
        self._llm_provider: Optional[BaseLLMProvider] = None
        self._cat_engine = None
        
    def _initialize(self):
        """Initialize LLM provider and CAT engine."""
        from benchmarkcat.core.cat_engine import CATEngine
        
        self._llm_provider = create_provider(self.llm_config)
        self._cat_engine = CATEngine(
            self.cat_config,
            self.llm_config,
            self.item_bank
        )
        self._cat_engine._llm_provider = self._llm_provider
    
    async def run_test(
        self,
        progress_callback: Optional[Callable[[TestProgress], None]] = None,
        response_callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> CATResult:
        """
        Run a complete CAT test.
        
        Args:
            progress_callback: Called after each item with progress update
            response_callback: Called after each response with details
            
        Returns:
            CATResult with test results
        """
        self._initialize()
        
        self.progress = TestProgress()
        self.progress.is_running = True
        self.progress.total_items = self.cat_config.stopper.max_items or 20
        
        start_time = time.time()
        
        try:
            from catsim.initialization import FixedPointInitializer, RandomInitializer
            from catsim.selection import MaxInfoSelector
            from catsim.estimation import NumericalSearchEstimator
            from catsim.stopping import TestLengthStopper, MinErrorStopper
            from catsim.irt import inf
            
            init_config = self.cat_config.initialization
            if init_config.method == "fixed":
                initializer = FixedPointInitializer(init_config.initial_theta)
            else:
                initializer = RandomInitializer()
            
            current_theta = initializer.initialize()
            self.progress.current_theta = current_theta
            self.progress.theta_history.append(current_theta)
            
            estimator = NumericalSearchEstimator(
                method=self.cat_config.estimator.method,
                dodd=self.cat_config.estimator.use_dodd
            )
            
            administered_items = []
            responses = []
            theta_estimates = [current_theta]
            sem_history = []
            detailed_log = []
            
            selector = MaxInfoSelector()
            max_items = self.cat_config.stopper.max_items or 20
            min_error = self.cat_config.stopper.min_error
            
            while len(administered_items) < max_items:
                if self.progress.stop_requested:
                    break
                
                while self.progress.is_paused:
                    await asyncio.sleep(0.1)
                    if self.progress.stop_requested:
                        break
                
                available_mask = self.item_bank.get_available_mask(administered_items)
                available_indices = np.where(available_mask)[0]
                
                if len(available_indices) == 0:
                    break
                
                if len(administered_items) == 0:
                    item_idx = int(np.random.choice(available_indices))
                else:
                    try:
                        item_idx = selector.select(
                            item_bank=self.item_bank.items,
                            administered_items=administered_items,
                            est_theta=current_theta
                        )
                        if item_idx in administered_items:
                            item_idx = int(np.random.choice(available_indices))
                    except Exception:
                        item_idx = int(np.random.choice(available_indices))
                
                params, question, correct_answer = self.item_bank[item_idx]
                
                self.progress.current_item = len(administered_items) + 1
                self.progress.current_question = question[:100] + "..." if len(question) > 100 else question
                self.progress.waiting_for_response = True
                
                if progress_callback:
                    progress_callback(self.progress)
                
                llm_response = await self._llm_provider.generate(question)
                
                self.progress.waiting_for_response = False
                
                extracted = self.extractor.extract(llm_response.content)
                extracted_answer = extracted.answer or "ERROR"
                
                match_result = AnswerMatcher.match(
                    extracted_answer,
                    correct_answer,
                    extracted.confidence
                )
                
                is_correct = match_result.is_correct
                response_value = 1 if is_correct else 0
                
                administered_items.append(item_idx)
                responses.append(response_value)
                
                if len(responses) > 0:
                    administered_params = self.item_bank.items[administered_items]
                    try:
                        current_theta = estimator.estimate(
                            item_bank=administered_params,
                            administered_items=list(range(len(administered_items))),
                            response_vector=responses,
                            est_theta=current_theta
                        )
                        current_theta = float(np.clip(current_theta, -5, 5))
                    except Exception:
                        if response_value == 1:
                            current_theta = min(current_theta + 0.3, 5.0)
                        else:
                            current_theta = max(current_theta - 0.3, -5.0)
                
                theta_estimates.append(current_theta)
                
                total_info = 0.0
                for idx in administered_items:
                    item_params = self.item_bank.items[idx]
                    item_info = inf(current_theta, item_params[0], item_params[1], item_params[2], item_params[3])
                    total_info += item_info
                
                current_sem = 1.0 / np.sqrt(total_info) if total_info > 0 else float('inf')
                sem_history.append(current_sem)
                
                self.progress.current_theta = current_theta
                self.progress.current_sem = current_sem
                self.progress.theta_history = theta_estimates
                self.progress.sem_history = sem_history
                self.progress.accuracy = np.mean(responses) if responses else 0.0
                
                response_entry = {
                    "item_number": len(administered_items),
                    "item_idx": item_idx,
                    "question": question[:200],
                    "llm_response": llm_response.content[:500],
                    "extracted_answer": extracted_answer,
                    "extraction_confidence": extracted.confidence,
                    "extraction_strategy": extracted.strategy,
                    "correct_answer": correct_answer,
                    "is_correct": is_correct,
                    "match_type": match_result.match_type,
                    "theta": current_theta,
                    "sem": current_sem
                }
                
                self.progress.responses.append(response_entry)
                detailed_log.append(response_entry)
                
                if response_callback:
                    response_callback(response_entry)
                
                if progress_callback:
                    progress_callback(self.progress)
                
                if min_error and current_sem <= min_error:
                    break
                
                await asyncio.sleep(0.01)
            
            duration = time.time() - start_time
            accuracy = np.mean(responses) if responses else 0.0
            
            ci_lower = current_theta - 1.96 * current_sem if current_sem != float('inf') else current_theta
            ci_upper = current_theta + 1.96 * current_sem if current_sem != float('inf') else current_theta
            
            # Build config metadata
            test_config = {
                "llm_provider": self.llm_config.provider,
                "llm_model": self.llm_config.model,
                "selector": str(self.cat_config.selector.type),
                "estimator": self.cat_config.estimator.method,
                "stopper": str(self.cat_config.stopper.type),
                "max_items": self.cat_config.stopper.max_items,
                "min_error": self.cat_config.stopper.min_error,
                "initial_theta": self.cat_config.initialization.initial_theta,
                "extraction_strategy": self.extractor._strategies[0].__class__.__name__ if hasattr(self.extractor, '_strategies') and self.extractor._strategies else "multi_stage",
                "item_pool_size": len(self.item_bank),
            }
            
            result = CATResult(
                final_theta=current_theta,
                final_sem=current_sem if current_sem != float('inf') else 0.0,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                num_items=len(administered_items),
                accuracy=float(accuracy),
                test_duration=duration,
                theta_estimates=theta_estimates,
                sem_history=sem_history,
                administered_items=administered_items,
                responses=responses,
                detailed_log=detailed_log,
                token_usage=None,
                stop_reason="Completed" if not self.progress.stop_requested else "Stopped by user",
                test_config=test_config
            )
            
            self.progress.is_running = False
            if progress_callback:
                progress_callback(self.progress)
            
            return result
            
        except Exception as e:
            self.progress.is_running = False
            raise e
    
    def pause(self):
        """Pause the test."""
        self.progress.is_paused = True
    
    def resume(self):
        """Resume the test."""
        self.progress.is_paused = False
    
    def stop(self):
        """Stop the test."""
        self.progress.stop_requested = True
        self.progress.is_running = False
