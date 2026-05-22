"""
Batch Runner for BenchmarkCAT UI

Handles parallel execution of multiple CAT tests.
"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

from benchmarkcat.config.cat_config import CATConfig
from benchmarkcat.config.llm_config import LLMConfig
from benchmarkcat.core.item_bank import ItemBank
from benchmarkcat.core.result_analyzer import CATResult
from .test_executor import TestExecutor


@dataclass
class BatchConfig:
    """Configuration for batch testing."""
    num_tests: int = 5
    max_concurrent: int = 3
    save_individual_results: bool = True
    stop_on_error: bool = False


@dataclass
class BatchProgress:
    """Progress tracking for batch tests."""
    total_tests: int = 0
    completed_tests: int = 0
    failed_tests: int = 0
    current_running: int = 0
    results: List[CATResult] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    start_time: Optional[float] = None
    is_running: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        return {
            "total_tests": self.total_tests,
            "completed_tests": self.completed_tests,
            "failed_tests": self.failed_tests,
            "current_running": self.current_running,
            "elapsed_time": elapsed,
            "is_running": self.is_running,
            "progress_percent": (self.completed_tests / self.total_tests * 100) if self.total_tests > 0 else 0,
        }


class BatchRunner:
    """
    Runs multiple CAT tests in parallel.
    
    Features:
    - Configurable concurrency limit
    - Progress tracking
    - Error handling
    - Aggregate results analysis
    """
    
    def __init__(
        self,
        cat_config: CATConfig,
        llm_config: LLMConfig,
        item_bank: ItemBank,
        batch_config: Optional[BatchConfig] = None
    ):
        """
        Initialize batch runner.
        
        Args:
            cat_config: CAT configuration
            llm_config: LLM configuration
            item_bank: Item bank for testing
            batch_config: Batch testing configuration
        """
        self.cat_config = cat_config
        self.llm_config = llm_config
        self.item_bank = item_bank
        self.batch_config = batch_config or BatchConfig()
        
        self.progress = BatchProgress()
    
    async def run_batch(
        self,
        progress_callback: Optional[Callable[[BatchProgress], None]] = None
    ) -> List[CATResult]:
        """
        Run batch tests with parallel execution.
        
        Args:
            progress_callback: Called after each test completion
            
        Returns:
            List of CATResult objects
        """
        self.progress = BatchProgress()
        self.progress.total_tests = self.batch_config.num_tests
        self.progress.is_running = True
        self.progress.start_time = time.time()
        
        semaphore = asyncio.Semaphore(self.batch_config.max_concurrent)
        
        async def run_single_test(test_id: int) -> Optional[CATResult]:
            """Run a single test with semaphore control."""
            async with semaphore:
                self.progress.current_running += 1
                if progress_callback:
                    progress_callback(self.progress)
                
                try:
                    executor = TestExecutor(
                        self.cat_config,
                        self.llm_config,
                        self.item_bank
                    )
                    
                    result = await executor.run_test()
                    
                    self.progress.completed_tests += 1
                    self.progress.results.append(result)
                    
                    if progress_callback:
                        progress_callback(self.progress)
                    
                    return result
                    
                except Exception as e:
                    self.progress.failed_tests += 1
                    self.progress.errors.append({
                        "test_id": test_id,
                        "error": str(e),
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    if progress_callback:
                        progress_callback(self.progress)
                    
                    if self.batch_config.stop_on_error:
                        raise
                    
                    return None
                
                finally:
                    self.progress.current_running -= 1
        
        try:
            tasks = [
                run_single_test(i) 
                for i in range(self.batch_config.num_tests)
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            self.progress.is_running = False
            if progress_callback:
                progress_callback(self.progress)
            
            return [r for r in results if isinstance(r, CATResult)]
            
        except Exception as e:
            self.progress.is_running = False
            raise e
    
    def get_aggregate_results(self) -> Dict[str, Any]:
        """
        Calculate aggregate statistics from batch results.
        
        Returns:
            Dictionary with aggregate statistics
        """
        if not self.progress.results:
            return {}
        
        thetas = [r.final_theta for r in self.progress.results]
        sems = [r.final_sem for r in self.progress.results]
        accuracies = [r.accuracy for r in self.progress.results]
        num_items = [r.num_items for r in self.progress.results]
        durations = [r.test_duration for r in self.progress.results]
        
        return {
            "total_tests": self.progress.total_tests,
            "completed_tests": self.progress.completed_tests,
            "failed_tests": self.progress.failed_tests,
            "theta": {
                "mean": float(np.mean(thetas)),
                "std": float(np.std(thetas)),
                "min": float(np.min(thetas)),
                "max": float(np.max(thetas)),
                "median": float(np.median(thetas)),
            },
            "sem": {
                "mean": float(np.mean(sems)),
                "std": float(np.std(sems)),
            },
            "accuracy": {
                "mean": float(np.mean(accuracies)),
                "std": float(np.std(accuracies)),
                "min": float(np.min(accuracies)),
                "max": float(np.max(accuracies)),
            },
            "items_per_test": {
                "mean": float(np.mean(num_items)),
                "std": float(np.std(num_items)),
                "min": int(np.min(num_items)),
                "max": int(np.max(num_items)),
            },
            "duration": {
                "total": float(sum(durations)),
                "mean": float(np.mean(durations)),
                "std": float(np.std(durations)),
            }
        }
