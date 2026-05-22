"""
Session State Manager for BenchmarkCAT UI

Centralized management of Streamlit session state for all UI components.
"""

import streamlit as st
from typing import Optional, Any, Dict
from dataclasses import dataclass, asdict
import json

from benchmarkcat.config.cat_config import CATConfig
from benchmarkcat.config.llm_config import LLMConfig, LLMProvider
from benchmarkcat.core.item_bank import ItemBank


@dataclass
class ExtractionConfig:
    """Configuration for answer extraction."""
    strategy: str = "multi_stage"
    confidence_threshold: float = 0.7
    show_correct_immediately: bool = True
    custom_patterns: list = None
    
    def __post_init__(self):
        if self.custom_patterns is None:
            self.custom_patterns = []


@dataclass
class UISettings:
    """UI display settings."""
    theme: str = "light"
    progress_detail_level: str = "full"
    auto_scroll_log: bool = True
    chart_height: int = 400


class SessionManager:
    """
    Centralized session state manager for Streamlit.
    
    Manages all application state including:
    - LLM configuration
    - Item pool
    - CAT configuration
    - Test results
    - Extraction settings
    - UI preferences
    """
    
    # Session state keys
    KEYS = {
        'llm_config': 'llm_config',
        'llm_connected': 'llm_connected',
        'item_pool': 'item_pool',
        'item_pool_name': 'item_pool_name',
        'cat_config': 'cat_config',
        'extraction_config': 'extraction_config',
        'ui_settings': 'ui_settings',
        'test_running': 'test_running',
        'current_result': 'current_result',
        'all_results': 'all_results',
        'batch_results': 'batch_results',
        'page': 'page',
    }
    
    @staticmethod
    def init():
        """Initialize all session state variables."""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = True
            st.session_state.llm_config = None
            st.session_state.llm_connected = False
            st.session_state.item_pool = None
            st.session_state.item_pool_name = None
            st.session_state.cat_config = CATConfig()
            st.session_state.extraction_config = ExtractionConfig()
            st.session_state.ui_settings = UISettings()
            st.session_state.test_running = False
            st.session_state.current_result = None
            st.session_state.all_results = []
            st.session_state.batch_results = []
            st.session_state.test_progress = None
            st.session_state.response_log = []
    
    @staticmethod
    def get(key: str, default: Any = None) -> Any:
        """Get a value from session state."""
        SessionManager.init()
        return st.session_state.get(key, default)
    
    @staticmethod
    def set(key: str, value: Any):
        """Set a value in session state."""
        SessionManager.init()
        st.session_state[key] = value
    
    # LLM Configuration
    @staticmethod
    def get_llm_config() -> Optional[LLMConfig]:
        """Get current LLM configuration."""
        return SessionManager.get('llm_config')
    
    @staticmethod
    def set_llm_config(config: LLMConfig):
        """Set LLM configuration."""
        SessionManager.set('llm_config', config)
        SessionManager.set('llm_connected', False)
    
    @staticmethod
    def is_llm_connected() -> bool:
        """Check if LLM is connected."""
        return SessionManager.get('llm_connected', False)
    
    @staticmethod
    def set_llm_connected(connected: bool):
        """Set LLM connection status."""
        SessionManager.set('llm_connected', connected)
    
    # Item Pool
    @staticmethod
    def get_item_pool() -> Optional[ItemBank]:
        """Get current item pool."""
        return SessionManager.get('item_pool')
    
    @staticmethod
    def set_item_pool(item_pool: ItemBank, name: str = None):
        """Set item pool."""
        SessionManager.set('item_pool', item_pool)
        SessionManager.set('item_pool_name', name or "Custom Item Pool")
    
    @staticmethod
    def get_item_pool_name() -> str:
        """Get item pool name."""
        return SessionManager.get('item_pool_name', 'No item pool loaded')
    
    @staticmethod
    def has_item_pool() -> bool:
        """Check if item pool is loaded."""
        return SessionManager.get('item_pool') is not None
    
    # CAT Configuration
    @staticmethod
    def get_cat_config() -> CATConfig:
        """Get CAT configuration."""
        config = SessionManager.get('cat_config')
        if config is None:
            config = CATConfig()
            SessionManager.set('cat_config', config)
        return config
    
    @staticmethod
    def set_cat_config(config: CATConfig):
        """Set CAT configuration."""
        SessionManager.set('cat_config', config)
    
    # Extraction Configuration
    @staticmethod
    def get_extraction_config() -> ExtractionConfig:
        """Get extraction configuration."""
        config = SessionManager.get('extraction_config')
        if config is None:
            config = ExtractionConfig()
            SessionManager.set('extraction_config', config)
        return config
    
    @staticmethod
    def set_extraction_config(config: ExtractionConfig):
        """Set extraction configuration."""
        SessionManager.set('extraction_config', config)
    
    # UI Settings
    @staticmethod
    def get_ui_settings() -> UISettings:
        """Get UI settings."""
        settings = SessionManager.get('ui_settings')
        if settings is None:
            settings = UISettings()
            SessionManager.set('ui_settings', settings)
        return settings
    
    @staticmethod
    def set_ui_settings(settings: UISettings):
        """Set UI settings."""
        SessionManager.set('ui_settings', settings)
    
    # Test State
    @staticmethod
    def is_test_running() -> bool:
        """Check if test is running."""
        return SessionManager.get('test_running', False)
    
    @staticmethod
    def set_test_running(running: bool):
        """Set test running state."""
        SessionManager.set('test_running', running)
    
    @staticmethod
    def get_current_result():
        """Get current test result."""
        return SessionManager.get('current_result')
    
    @staticmethod
    def set_current_result(result):
        """Set current test result."""
        SessionManager.set('current_result', result)
        if result is not None:
            results = SessionManager.get('all_results', [])
            results.append(result)
            SessionManager.set('all_results', results)
    
    @staticmethod
    def get_all_results() -> list:
        """Get all test results."""
        return SessionManager.get('all_results', [])
    
    @staticmethod
    def clear_results():
        """Clear all results."""
        SessionManager.set('all_results', [])
        SessionManager.set('current_result', None)
        SessionManager.set('batch_results', [])
    
    # Progress Tracking
    @staticmethod
    def get_test_progress() -> dict:
        """Get current test progress."""
        return SessionManager.get('test_progress', {})
    
    @staticmethod
    def set_test_progress(progress: dict):
        """Set test progress."""
        SessionManager.set('test_progress', progress)
    
    @staticmethod
    def get_response_log() -> list:
        """Get response log."""
        return SessionManager.get('response_log', [])
    
    @staticmethod
    def add_response_log(entry: dict):
        """Add entry to response log."""
        log = SessionManager.get('response_log', [])
        log.append(entry)
        SessionManager.set('response_log', log)
    
    @staticmethod
    def clear_response_log():
        """Clear response log."""
        SessionManager.set('response_log', [])
    
    # Batch Results
    @staticmethod
    def get_batch_results() -> list:
        """Get batch test results."""
        return SessionManager.get('batch_results', [])
    
    @staticmethod
    def set_batch_results(results: list):
        """Set batch test results."""
        SessionManager.set('batch_results', results)
    
    # Validation
    @staticmethod
    def is_ready_for_test() -> tuple:
        """
        Check if all prerequisites are met for running a test.
        
        Returns:
            Tuple of (is_ready: bool, message: str)
        """
        if not SessionManager.is_llm_connected():
            return False, "LLM not connected. Please configure and test connection."
        
        if not SessionManager.has_item_pool():
            return False, "No item pool loaded. Please upload or select an item pool."
        
        return True, "Ready to run test."
    
    # Summary
    @staticmethod
    def get_status_summary() -> Dict[str, Any]:
        """Get summary of current session status."""
        ready, message = SessionManager.is_ready_for_test()
        
        return {
            "llm_connected": SessionManager.is_llm_connected(),
            "llm_provider": SessionManager.get_llm_config().provider if SessionManager.get_llm_config() else None,
            "llm_model": SessionManager.get_llm_config().model if SessionManager.get_llm_config() else None,
            "item_pool_loaded": SessionManager.has_item_pool(),
            "item_pool_name": SessionManager.get_item_pool_name(),
            "item_pool_size": len(SessionManager.get_item_pool()) if SessionManager.has_item_pool() else 0,
            "ready_for_test": ready,
            "status_message": message,
            "results_count": len(SessionManager.get_all_results()),
        }
