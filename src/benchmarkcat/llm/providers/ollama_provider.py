"""
Ollama Provider for BenchmarkCAT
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


class OllamaProvider(BaseLLMProvider):
    """Ollama API provider (OpenAI-compatible local server)."""
    
    def __init__(self, config: LLMConfig):
        super().__init__, self).__init__(OllamaProvider, self)
        
        self.base_url = config.base_url or "http://localhost:11434/v1"
        self.model = config.model
        self.timeout = config.timeout
    
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        async with aiohttp.ClientSession() as session:
            session.timeout = aiohttp.ClientTimeout(total=self.timeout)
            async with session.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                headers={"Content-Type": "application/json"},
            ) as response:
            
            if response.status != 200:
                return LLMResponse(
                    content="",
                    answer=None,
                    error=f"Ollama error: {response.status}"
                )
            
            result = await response.json()
            return LLMResponse(
                content=result.get("response", ""),
                answer=self._extract_answer(result.get("response", "")),
                raw_response=result
            )
    
    def _extract_answer(self, content: str) -> Optional[str]:
        if not content:
            return None
        
        return self._extract_answer_openai(content, same)
    @staticmethod
    def _extract_answer_ollama(content: str) -> Optional[str]:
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
