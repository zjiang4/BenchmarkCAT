"""
OpenAI Provider for BenchmarkCAT
"""

import logging
from typing import Optional, Dict, Any
import asyncio

from ..base import BaseLLMProvider, LLMResponse
from ...config.llm_config import LLMConfig

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API provider."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        self.client = None
        self.model = config.model or "gpt-4o-mini"
        self.base_url = config.base_url or "https://api.openai.com/v1"
        self.api_key = config.api_key
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        self.system_prompt = config.system_prompt
        
        if self.api_key:
            self._init_client()
    
    def _init_client(self):
        """Initialize OpenAI client."""
        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            logger.warning("openai package not installed. Run: pip install openai")
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from OpenAI."""
        if not self.client:
            return self._create_error_response("OpenAI client not initialized (missing API key)")
        
        try:
            import time
            start = time.time()
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            latency = time.time() - start
            content = response.choices[0].message.content
            
            usage = response.usage
            token_usage = {
                "prompt": usage.prompt_tokens,
                "completion": usage.completion_tokens,
                "total": usage.total_tokens
            }
            
            return LLMResponse(
                content=content,
                answer=self.extract_answer(content),
                raw_response=response.model_dump() if hasattr(response, 'model_dump') else None,
                token_usage=token_usage,
                latency=latency
            )
        
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return self._create_error_response(str(e))


class ClaudeProvider(BaseLLMProvider):
    """Anthropic Claude API provider."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        self.client = None
        self.model = config.model or "claude-3-5-sonnet-20241022"
        self.api_key = config.api_key
        self.max_tokens = config.max_tokens
        self.system_prompt = config.system_prompt
        
        if self.api_key:
            self._init_client()
    
    def _init_client(self):
        """Initialize Claude client."""
        try:
            from anthropic import AsyncAnthropic
            self.client = AsyncAnthropic(api_key=self.api_key)
        except ImportError:
            logger.warning("anthropic package not installed. Run: pip install anthropic")
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from Claude."""
        if not self.client:
            return self._create_error_response("Claude client not initialized (missing API key)")
        
        try:
            import time
            start = time.time()
            
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            latency = time.time() - start
            content = response.content[0].text
            
            usage = response.usage
            token_usage = {
                "prompt": usage.input_tokens,
                "completion": usage.output_tokens,
                "total": usage.input_tokens + usage.output_tokens
            }
            
            return LLMResponse(
                content=content,
                answer=self.extract_answer(content),
                raw_response=response.model_dump() if hasattr(response, 'model_dump') else None,
                token_usage=token_usage,
                latency=latency
            )
        
        except Exception as e:
            logger.error(f"Claude API error: {e}")
            return self._create_error_response(str(e))


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        self.client = None
        self.model = config.model or "gemini-pro"
        self.api_key = config.api_key
        self.system_prompt = config.system_prompt
        
        if self.api_key:
            self._init_client()
    
    def _init_client(self):
        """Initialize Gemini client."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(
                model_name=self.model,
                system_instruction=self.system_prompt
            )
        except ImportError:
            logger.warning("google-generativeai not installed. Run: pip install google-generativeai")
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from Gemini."""
        if not self.client:
            return self._create_error_response("Gemini client not initialized (missing API key)")
        
        try:
            import time
            start = time.time()
            
            response = await self.client.generate_content_async(prompt)
            
            latency = time.time() - start
            content = response.text
            
            return LLMResponse(
                content=content,
                answer=self.extract_answer(content),
                latency=latency
            )
        
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return self._create_error_response(str(e))


class LMStudioProvider(BaseLLMProvider):
    """LMStudio local server provider (OpenAI-compatible)."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        self.model = config.model or "local-model"
        self.base_url = config.base_url or "http://localhost:1234/v1"
        self.timeout = config.timeout or 120
        self.system_prompt = config.system_prompt
        self.max_tokens = config.max_tokens
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from LMStudio."""
        try:
            import aiohttp
            import time
            
            start = time.time()
            
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.1,
                        "max_tokens": self.max_tokens
                    },
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status != 200:
                        return self._create_error_response(f"LMStudio error: {response.status}")
                    
                    result = await response.json()
                    content = result["choices"][0]["message"]["content"]
                    latency = time.time() - start
                    
                    usage = result.get("usage", {})
                    
                    return LLMResponse(
                        content=content,
                        answer=self.extract_answer(content),
                        raw_response=result,
                        token_usage={
                            "prompt": usage.get("prompt_tokens", 0),
                            "completion": usage.get("completion_tokens", 0),
                            "total": usage.get("total_tokens", 0)
                        },
                        latency=latency
                    )
        
        except Exception as e:
            logger.error(f"LMStudio error: {e}")
            return self._create_error_response(str(e))


class OllamaProvider(BaseLLMProvider):
    """Ollama local server provider."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        self.model = config.model or "llama2"
        self.base_url = config.base_url or "http://localhost:11434"
        self.timeout = config.timeout or 120
        self.system_prompt = config.system_prompt
    
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from Ollama."""
        try:
            import aiohttp
            import time
            
            start = time.time()
            
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": f"{self.system_prompt}\n\n{prompt}",
                        "stream": False
                    },
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status != 200:
                        return self._create_error_response(f"Ollama error: {response.status}")
                    
                    result = await response.json()
                    content = result.get("response", "")
                    latency = time.time() - start
                    
                    return LLMResponse(
                        content=content,
                        answer=self.extract_answer(content),
                        raw_response=result,
                        latency=latency
                    )
        
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return self._create_error_response(str(e))
