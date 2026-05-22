"""
LLM Provider Factory for BenchmarkCAT
"""

import logging
from typing import Type

from .base import BaseLLMProvider, MockProvider
from .providers.openai_provider import (
    OpenAIProvider,
    ClaudeProvider,
    GeminiProvider,
    LMStudioProvider,
    OllamaProvider,
)

logger = logging.getLogger(__name__)

from ..config.llm_config import LLMConfig, LLMProvider


_PROVIDER_CLASSES = {
    LLMProvider.OPENAI: OpenAIProvider,
    LLMProvider.CLAUDE: ClaudeProvider,
    LLMProvider.GEMINI: GeminiProvider,
    LLMProvider.LMSTUDIO: LMStudioProvider,
    LLMProvider.OLLAMA: OllamaProvider,
}


def create_provider(config: LLMConfig) -> BaseLLMProvider:
    """
    Create an LLM provider based on configuration.
    
    Args:
        config: LLM configuration
        
    Returns:
        Configured provider instance
    """
    provider_class = _PROVIDER_CLASSES.get(config.provider)
    
    if provider_class is None:
        logger.warning(f"Unknown provider: {config.provider}, using OpenAI")
        return OpenAIProvider(config)
    
    return provider_class(config)


def create_mock_provider(mock_answers: list = None) -> MockProvider:
    """
    Create a mock provider for testing.
    
    Args:
        mock_answers: List of predefined answers
        
    Returns:
        Mock provider instance
    """
    from ..config.llm_config import LLMConfig
    return MockProvider(LLMConfig(), mock_answers=mock_answers)


def get_available_providers() -> dict:
    """Get dictionary of available provider types."""
    return {
        LLMProvider.OPENAI: "OpenAI GPT models (GPT-4, GPT-3.5, GPT-4o)",
        LLMProvider.CLAUDE: "Anthropic Claude models (Claude 3 series)",
        LLMProvider.GEMINI: "Google Gemini models (Gemini Pro, Gemini 1.5)",
        LLMProvider.LMSTUDIO: "LMStudio local models (OpenAI-compatible)",
        LLMProvider.OLLAMA: "Ollama local models (Llama, Mistral, etc.)",
    }
