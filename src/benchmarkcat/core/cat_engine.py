"""
CAT Engine - Core Adaptive Testing Engine for BenchmarkCAT

This module integrates catsim's CAT components with LLM providers
to create a complete adaptive testing system for LLM benchmarks.
"""

import time
import json
import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import numpy as np

from ..config.cat_config import (
    CATConfig,
    InitializationMethod,
    SelectorType,
    EstimatorMethod,
    StopperType,
)
from ..config.llm_config import LLMConfig, LLMProvider
from .item_bank import ItemBank
from .result_analyzer import CATResult

logger = logging.getLogger(__name__)

try:
    from catsim.initialization import RandomInitializer, FixedPointInitializer
    from catsim.selection import (
        MaxInfoSelector, RandomSelector, LinearSelector,
        RandomesqueSelector, IntervalInfoSelector, UrrySelector,
        The54321Selector, ClusterSelector, AStratSelector,
        AStratBBlockSelector, MaxInfoStratSelector, MaxInfoBBlockSelector,
    )
    from catsim.estimation import NumericalSearchEstimator
    from catsim.stopping import MaxItemStopper, MinErrorStopper
    from catsim.irt import icc, inf
    CATSIM_AVAILABLE = True
except ImportError:
    CATSIM_AVAILABLE = False
    logger.warning("catsim not available. Install with: pip install catsim")


@dataclass
class CATSession:
    """Represents a single CAT testing session."""
    
    session_id: str
    cat_config: CATConfig
    llm_config: LLMConfig
    item_bank: ItemBank
    
    current_theta: float = 0.0
    current_sem: Optional[float] = None
    administered_items: List[int] = field(default_factory=list)
    responses: List[int] = field(default_factory=list)
    theta_estimates: List[float] = field(default_factory=list)
    sem_history: List[float] = field(default_factory=list)
    detailed_log: List[Dict[str, Any]] = field(default_factory=list)
    
    start_time: Optional[float] = None
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})
    
    def __post_init__(self):
        self._initialize_cat_components()
    
    def _initialize_cat_components(self):
        """Initialize catsim components based on configuration."""
        if not CATSIM_AVAILABLE:
            raise ImportError("catsim is required for CAT functionality")
        
        init_config = self.cat_config.initialization
        if init_config.method == InitializationMethod.FIXED:
            self.initializer = FixedPointInitializer(init_config.initial_theta)
        else:
            self.initializer = RandomInitializer(dist_params=init_config.dist_params)
        
        sel_config = self.cat_config.selector
        self.selector = self._create_selector(sel_config.type, sel_config)
        
        est_config = self.cat_config.estimator
        self.estimator = NumericalSearchEstimator(
            method=est_config.method,
            tol=est_config.tol,
            dodd=est_config.use_dodd
        )
        
        stop_config = self.cat_config.stopper
        self.stoppers = self._create_stoppers(stop_config)
    
    def _create_selector(self, selector_type: SelectorType, config) -> Any:
        """Create item selector based on type."""
        selectors = {
            SelectorType.MAX_INFO: lambda: MaxInfoSelector(r_max=config.r_max),
            SelectorType.RANDOM: lambda: RandomSelector(),
            SelectorType.LINEAR: lambda: LinearSelector(indexes=config.indexes or list(range(len(self.item_bank)))),
            SelectorType.RANDOMESQUE: lambda: RandomesqueSelector(bin_size=config.bin_size),
            SelectorType.INTERVAL_INFO: lambda: IntervalInfoSelector(interval=config.interval),
            SelectorType.URRY: lambda: UrrySelector(),
            SelectorType.THE_54321: lambda: The54321Selector(),
            SelectorType.CLUSTER: lambda: ClusterSelector(
                clusters=config.clusters or [],
                method=config.cluster_method,
                r_max=config.r_max
            ),
            SelectorType.A_STRAT: lambda: AStratSelector(test_size=config.test_size or 20),
            SelectorType.A_STRAT_B_BLOCK: lambda: AStratBBlockSelector(test_size=config.test_size or 20),
            SelectorType.MAX_INFO_STRAT: lambda: MaxInfoStratSelector(test_size=config.test_size or 20),
            SelectorType.MAX_INFO_B_BLOCK: lambda: MaxInfoBBlockSelector(test_size=config.test_size or 20),
        }
        
        if selector_type not in selectors:
            logger.warning(f"Unknown selector type {selector_type}, using MaxInfoSelector")
            return MaxInfoSelector(r_max=config.r_max)
        
        return selectors[selector_type]()
    
    def _create_stoppers(self, config) -> List[Any]:
        """Create stopping criteria."""
        stoppers = []
        
        if config.type in [StopperType.MAX_ITEMS, StopperType.TEST_LENGTH]:
            stoppers.append(MaxItemStopper(max_itens=config.max_items))
        
        if config.type == StopperType.MIN_ERROR and config.min_error:
            stoppers.append(MinErrorStopper(min_error=config.min_error))
        
        if not stoppers:
            stoppers.append(MaxItemStopper(max_itens=config.max_items))
        
        return stoppers
    
    def check_stopping(self) -> Tuple[bool, str]:
        """Check if stopping criteria are met."""
        for stopper in self.stoppers:
            if isinstance(stopper, MaxItemStopper):
                if len(self.administered_items) >= stopper.max_itens:
                    return True, "Maximum items reached"
            elif isinstance(stopper, MinErrorStopper):
                if self.current_sem is not None and self.current_sem <= stopper._min_error:
                    return True, "Target precision reached"
        return False, ""
    
    def select_next_item(self) -> int:
        """Select the next item to administer."""
        available_mask = self.item_bank.get_available_mask(self.administered_items)
        available_indices = np.where(available_mask)[0]
        
        if len(available_indices) == 0:
            raise ValueError("No more items available")
        
        if len(self.administered_items) == 0:
            return int(np.random.choice(available_indices))
        
        local_idx = self.selector.select(
            item_bank=self.item_bank.items,
            administered_items=self.administered_items,
            est_theta=self.current_theta
        )
        
        if local_idx not in self.administered_items:
            return local_idx
        
        return int(np.random.choice(available_indices))
    
    def update_ability(self):
        """Update ability estimate based on responses."""
        if len(self.responses) < 1:
            return
        
        administered_params = self.item_bank.items[self.administered_items]
        response_vector = np.array(self.responses, dtype=int)
        
        try:
            self.current_theta = self.estimator.estimate(
                item_bank=administered_params,
                administered_items=list(range(len(self.administered_items))),
                response_vector=response_vector.tolist(),
                est_theta=self.current_theta
            )
        except Exception as e:
            logger.error(f"Error in ability estimation: {e}")
            if self.responses[-1] == 1:
                self.current_theta = min(self.current_theta + 0.5, 5.0)
            else:
                self.current_theta = max(self.current_theta - 0.5, -5.0)
    
    def calculate_sem(self) -> float:
        """Calculate standard error of measurement."""
        if len(self.administered_items) == 0:
            return float('inf')
        
        info = 0.0
        for idx in self.administered_items:
            item = self.item_bank.items[idx]
            item_info = inf(self.current_theta, item[0], item[1], item[2], item[3])
            info += item_info
        
        return 1.0 / np.sqrt(info) if info > 0 else float('inf')


class CATEngine:
    """
    Main CAT Engine that coordinates testing sessions.
    
    This is the primary interface for running CAT tests on LLMs.
    """
    
    def __init__(
        self,
        cat_config: CATConfig,
        llm_config: LLMConfig,
        item_bank: ItemBank
    ):
        """
        Initialize the CAT Engine.
        
        Args:
            cat_config: CAT configuration
            llm_config: LLM configuration
            item_bank: Item bank to use for testing
        """
        self.cat_config = cat_config
        self.llm_config = llm_config
        self.item_bank = item_bank
        
        self._llm_provider = None
        self._initialize_llm_provider()
    
    def _initialize_llm_provider(self):
        """Initialize the LLM provider based on configuration."""
        from ..llm.factory import create_provider
        self._llm_provider = create_provider(self.llm_config)
    
    def create_session(self, session_id: Optional[str] = None) -> CATSession:
        """Create a new CAT session."""
        import uuid
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        
        return CATSession(
            session_id=session_id,
            cat_config=self.cat_config,
            llm_config=self.llm_config,
            item_bank=self.item_bank
        )
    
    async def query_llm(self, session: CATSession, question: str) -> str:
        """Query the LLM with a question."""
        from ..llm.base import LLMResponse
        
        response = await self._llm_provider.generate(question)
        
        if response.token_usage:
            session.token_usage["prompt"] += response.token_usage.get("prompt", 0)
            session.token_usage["completion"] += response.token_usage.get("completion", 0)
            session.token_usage["total"] += response.token_usage.get("total", 0)
        
        return response.answer or ""
    
    def _extract_answer(self, response: str) -> Optional[str]:
        """Extract answer from LLM response."""
        if not response:
            return None
        
        patterns = [
            r'[\{\s]*"Answer"[\s]*:[\s]*"([A-E])"',
            r'[\{\s]*"answer"[\s]*:[\s]*"([A-E])"',
            r'Answer:[\s]*([A-E])',
            r'answer:[\s]*([A-E])',
            r'\b([A-E])\b',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        
        return None
    
    async def run_test(
        self,
        session: Optional[CATSession] = None,
        progress_callback: Optional[callable] = None
    ) -> CATResult:
        """
        Run a complete CAT test.
        
        Args:
            session: Optional pre-existing session
            progress_callback: Optional callback for progress updates
            
        Returns:
            CATResult object with test results
        """
        if session is None:
            session = self.create_session()
        
        session.start_time = time.time()
        
        if self.cat_config.verbose:
            print(f"\nStarting CAT test (session: {session.session_id})")
            print(f"Item bank: {len(self.item_bank)} items")
            print(f"LLM: {self.llm_config.provider} / {self.llm_config.model}\n")
        
        session.current_theta = session.initializer.initialize()
        session.theta_estimates.append(session.current_theta)
        
        try:
            while True:
                should_stop, stop_reason = session.check_stopping()
                if should_stop:
                    if self.cat_config.verbose:
                        print(f"\nTest stopped: {stop_reason}")
                    break
                
                next_item_idx = session.select_next_item()
                question = self.item_bank.questions[next_item_idx]
                correct_answer = self.item_bank.answers[next_item_idx]
                
                if self.cat_config.verbose:
                    print(f"\nItem {len(session.administered_items) + 1}: {question[:80]}...")
                
                llm_response = await self.query_llm(session, question)
                llm_answer = self._extract_answer(llm_response)
                
                if llm_answer is None:
                    llm_answer = "ERROR"
                
                is_correct = (llm_answer == correct_answer.strip().upper())
                
                if self.cat_config.verbose:
                    print(f"  LLM: {llm_answer} | Correct: {correct_answer} | {'✓' if is_correct else '❌'}")
                
                session.administered_items.append(next_item_idx)
                session.responses.append(1 if is_correct else 0)
                
                session.update_ability()
                session.theta_estimates.append(session.current_theta)
                
                session.current_sem = session.calculate_sem()
                session.sem_history.append(session.current_sem)
                
                step_log = {
                    "item_idx": next_item_idx,
                    "question": question[:100],
                    "llm_answer": llm_answer,
                    "correct_answer": correct_answer,
                    "is_correct": is_correct,
                    "theta": session.current_theta,
                    "sem": session.current_sem
                }
                session.detailed_log.append(step_log)
                
                if progress_callback:
                    progress_callback(
                        len(session.administered_items),
                        session.current_theta,
                        session.current_sem
                    )
        
        except Exception as e:
            logger.error(f"Error during CAT test: {e}")
            stop_reason = f"Error: {str(e)}"
        
        test_duration = time.time() - session.start_time
        accuracy = np.mean(session.responses) if session.responses else 0.0
        
        ci_lower = session.current_theta - 1.96 * session.current_sem if session.current_sem else session.current_theta
        ci_upper = session.current_theta + 1.96 * session.current_sem if session.current_sem else session.current_theta
        
        return CATResult(
            final_theta=session.current_theta,
            final_sem=session.current_sem if session.current_sem else 0.0,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            num_items=len(session.administered_items),
            accuracy=float(accuracy),
            test_duration=test_duration,
            theta_estimates=session.theta_estimates,
            sem_history=session.sem_history,
            administered_items=session.administered_items,
            responses=session.responses,
            detailed_log=session.detailed_log,
            token_usage=session.token_usage if session.token_usage["total"] > 0 else None,
            stop_reason=stop_reason
        )
    
    async def run_tests_batch(
        self,
        n_tests: int,
        progress_callback: Optional[callable] = None
    ) -> List[CATResult]:
        """
        Run multiple CAT tests.
        
        Args:
            n_tests: Number of tests to run
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of CATResult objects
        """
        results = []
        
        for i in range(n_tests):
            if progress_callback:
                progress_callback(i, n_tests, None, None)
            
            result = await self.run_test()
            results.append(result)
        
        return results
