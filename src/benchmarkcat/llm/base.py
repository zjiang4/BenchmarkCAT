"""
Base LLM Provider for BenchmarkCAT

Abstract base class and response data structure.
"""

import asyncio
import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    content: str
    answer: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})
    error: Optional[str] = None
    latency: float = 0.0


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config):
        """Initialize provider with configuration."""
        self.config = config
        self._extract_answer_patterns = [
            r'[\{\s]*"Answer"[\s]*:\s*"?([A-E])"?',
            r'[\{\s]*"answer"[\s]*:\s*"?([A-E])"?',
            r'"Answer":\s*"?([A-E])"?',
            r'"answer":\s*"?([A-E])"?',
            r'Answer:\s*([A-E])',
            r'answer:\s*([A-E])',
            r'答案[是为：:\s]*([A-E])',
            r'\b([A-E])\b',
        ]
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate a response from the LLM."""
        pass
    
    def extract_answer(self, content: str) -> Optional[str]:
        """
        Extract answer from LLM response.
        
        Args:
            content: Raw response content
            
        Returns:
            Extracted answer (A, B, C, D, E) or None
        """
        if not content:
            return None
        
        content = content.strip()
        
        # Remove code blocks
        if content.startswith("```"):
            lines = content.split("\n")
            if len(lines) > 1:
                content = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        
        # Try JSON parsing first
        try:
            data = json.loads(content)
            for key in ['Answer', 'answer', 'Key', 'key', '答案']:
                if key in data:
                    return str(data[key]).strip().upper()
        except json.JSONDecodeError:
            pass
        
        # Try regex patterns
        for pattern in self._extract_answer_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()
                if answer in ['A', 'B', 'C', 'D', 'E']:
                    return answer
        
        return None
    
    def get_provider_name(self) -> str:
        """Get provider name."""
        return self.__class__.__name__.replace("Provider", "")
    
    def _create_error_response(self, error: str) -> LLMResponse:
        """Create an error response."""
        return LLMResponse(
            content="",
            answer=None,
            error=error,
            latency=0.0
        )


class MockProvider(BaseLLMProvider):
    """Mock provider for testing without API calls."""
    
    def __init__(self, config, mock_answers: Optional[list] = None):
        super().__init__(config)
        self.mock_answers = mock_answers or []
        self._call_count = 0
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate a mock response."""
        self._call_count += 1
        
        if self.mock_answers:
            idx = (self._call_count - 1) % len(self.mock_answers)
            answer = self.mock_answers[idx]
        else:
            import random
            answer = random.choice(['A', 'B', 'C', 'D'])
        
        return LLMResponse(
            content=json.dumps({"Answer": answer}),
            answer=answer,
            latency=0.001
        )
