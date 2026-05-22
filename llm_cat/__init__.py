"""LLM-CAT: Computerized Adaptive Testing for Large Language Models."""

from .config import CATConfig, LLMConfig, ItemBankConfig, DEFAULT_ITEM_BANK_CONFIG, DEFAULT_LLM_CONFIG
from .tester import LLMAdaptiveTester

class LLMCATSession:
    """High-level interface for running LLM-based CAT sessions."""
    
    def __init__(self, item_bank_config, cat_config, llm_config=None):
        """Initialize a CAT session with the given configuration."""
        self.item_bank_config = item_bank_config
        
        # Convert cat_config to CATConfig object if it's a dict
        if isinstance(cat_config, dict):
            self.cat_config = CATConfig(
                initialization_method=cat_config.get("initialization_method", "fixed"),
                initial_theta=cat_config.get("initial_theta", 0.0),
                item_selector=cat_config.get("item_selector", "MaxInfoSelector"),
                estimator_params=cat_config.get("estimator_params", {"precision": 4}),
                stopping_criterion=cat_config.get("stopping_criterion", {"max_items": 20})
            )
        else:
            self.cat_config = cat_config
        
        # Use provided llm_config or create from cat_config
        if llm_config:
            if isinstance(llm_config, dict):
                self.llm_config = LLMConfig(
                    base_url=llm_config.get("base_url", ""),
                    api_key=llm_config.get("api_key", ""),
                    model=llm_config.get("model", ""),
                    temperature=llm_config.get("temperature", 0.7),
                    max_tokens=llm_config.get("max_tokens", 2048)
                )
            else:
                self.llm_config = llm_config
        else:
            # For mock testing, no LLM config is needed
            self.llm_config = None
        
        # Initialize tester
        self._initialize_tester()
        
    def _initialize_tester(self):
        """Initialize the LLMAdaptiveTester with the current configuration."""
        self.tester = LLMAdaptiveTester(
            item_bank_path=self.item_bank_config["file_path"],
            llm_config=self.llm_config,
            cat_config=self.cat_config,
            encoding=self.item_bank_config.get("encoding"),
            column_map=self.item_bank_config.get("column_map"),
            default_params=self.item_bank_config.get("default_params")
        )
        
    def run(self):
        """Run the CAT session and return results."""
        return self.tester.run_test()

# Export classes
__all__ = [
    "LLMAdaptiveTester", 
    "LLMCATSession", 
    "CATConfig", 
    "LLMConfig",
    "ItemBankConfig",
    "DEFAULT_ITEM_BANK_CONFIG",
    "DEFAULT_LLM_CONFIG"
] 