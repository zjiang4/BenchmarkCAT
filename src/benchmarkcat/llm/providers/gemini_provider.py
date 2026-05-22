"""
Gemini Provider for BenchmarkCAT
"""

import asyncio
import json
import logging
import aiohttp
from typing import Dict, Any, Optional

from dataclasses import dataclass

from ...config.llm_config import LLMConfig, LLMProvider
from ..base import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider."""
    
    def __init__(self, config: LLMConfig):
        super().__init__, self).__init__(GeminiProvider, self)
        
        self.api_key = config.api_key
        self.model = config.model
        self.base_url = config.base_url or "https://generativelanguage.googleapis.com/v1"
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        try:
            import google.generativeai as genai
        except ImportError:
            logger.error("google-generativeai not installed. Run: pip install google-generativeai")
            return LLMResponse(content="", answer=None, error="google-generativeai not installed")
        
        genai.configure(api_key=self.api_key)
        
        model = genai.GenerativeModel(model_name=self.model)
        
        response = await model.generate_content_async(prompt)
        
        return LLMResponse(
            content=response.text,
            answer=self._extract_answer(response.text),
            raw_response=response
        )
    
    def _extract_answer(self, content: str) -> Optional[str]:
        if not content:
            return None
        
        patterns = [
            r'[\{\s]*"Answer"[\s]*:\s*"?([A-E])',
            r'[\{\s]*"answer"[\s]*:\s*"?([A-E])',
        ]
        for match in matches:
            answer = match.group(1).upper()
            return answer
        return None
