"""
LLM Configuration using Pydantic

Supports multiple LLM providers:
- OpenAI (GPT-4, GPT-3.5, GPT-4o)
- Anthropic Claude
- Google Gemini
- LMStudio (local)
- Ollama (local)
- Azure OpenAI
- Custom OpenAI-compatible endpoints
"""

from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator
import os


class LLMProvider(str, Enum):
    """Supported LLM providers"""
    OPENAI = "openai"
    CLAUDE = "claude"
    GEMINI = "gemini"
    LMSTUDIO = "lmstudio"
    OLLAMA = "ollama"
    AZURE = "azure"
    CUSTOM = "custom"


class OpenAIConfig(BaseModel):
    """OpenAI-specific configuration"""
    model: str = Field(default="gpt-4o-mini", description="Model name")
    base_url: str = Field(default="https://api.openai.com/v1")
    api_key: Optional[str] = Field(default=None, description="API key (or use env var)")
    organization: Optional[str] = None


class ClaudeConfig(BaseModel):
    """Anthropic Claude-specific configuration"""
    model: str = Field(default="claude-3-5-sonnet-20241022", description="Model name")
    base_url: str = Field(default="https://api.anthropic.com")
    api_key: Optional[str] = Field(default=None)
    max_tokens: int = Field(default=4096)


class GeminiConfig(BaseModel):
    """Google Gemini-specific configuration"""
    model: str = Field(default="gemini-pro", description="Model name")
    api_key: Optional[str] = Field(default=None)
    project_id: Optional[str] = None
    location: str = Field(default="us-central1")


class LMStudioConfig(BaseModel):
    """LMStudio-specific configuration"""
    model: str = Field(default="local-model", description="Model identifier")
    base_url: str = Field(default="http://localhost:1234/v1")
    timeout: int = Field(default=120, description="Request timeout in seconds")


class OllamaConfig(BaseModel):
    """Ollama-specific configuration"""
    model: str = Field(default="llama2", description="Model name")
    base_url: str = Field(default="http://localhost:11434")
    timeout: int = Field(default=120)


class AzureOpenAIConfig(BaseModel):
    """Azure OpenAI-specific configuration"""
    model: str = Field(default="gpt-4", description="Deployment name")
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    api_version: str = Field(default="2024-02-15-preview")
    deployment_name: Optional[str] = None


class LLMConfig(BaseModel):
    """Main LLM configuration"""
    provider: LLMProvider = LLMProvider.OPENAI
    model: str = Field(default="gpt-4o-mini", description="Model name")
    
    api_key: Optional[str] = Field(
        default=None, 
        description="API key (falls back to env var)"
    )
    base_url: Optional[str] = Field(
        default=None, 
        description="API base URL (auto-set based on provider)"
    )
    
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    
    system_prompt: str = Field(
        default="Please answer the following question. Only provide the option you select without any other words into a json format, for example, {\"Answer\": \"D\"}"
    )
    
    timeout: int = Field(default=60, description="Request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retry attempts")
    retry_delay: float = Field(default=1.0, description="Delay between retries")
    
    provider_config: Optional[Dict[str, Any]] = Field(
        default=None, 
        description="Provider-specific configuration"
    )
    
    @field_validator('api_key')
    @classmethod
    def validate_api_key(cls, v, info):
        if v is None:
            provider = info.data.get('provider', LLMProvider.OPENAI)
            env_vars = {
                LLMProvider.OPENAI: "OPENAI_API_KEY",
                LLMProvider.CLAUDE: "ANTHROPIC_API_KEY",
                LLMProvider.GEMINI: "GOOGLE_API_KEY",
                LLMProvider.AZURE: "AZURE_OPENAI_API_KEY",
            }
            env_var = env_vars.get(provider, "LLM_API_KEY")
            return os.environ.get(env_var)
        return v
    
    @field_validator('base_url')
    @classmethod
    def validate_base_url(cls, v, info):
        if v is None:
            provider = info.data.get('provider', LLMProvider.OPENAI)
            default_urls = {
                LLMProvider.OPENAI: "https://api.openai.com/v1",
                LLMProvider.CLAUDE: "https://api.anthropic.com",
                LLMProvider.GEMINI: "https://generativelanguage.googleapis.com/v1",
                LLMProvider.LMSTUDIO: "http://localhost:1234/v1",
                LLMProvider.OLLAMA: "http://localhost:11434/v1",
            }
            return default_urls.get(provider)
        return v
    
    def get_openai_config(self) -> OpenAIConfig:
        """Get OpenAI-specific configuration"""
        return OpenAIConfig(
            model=self.model,
            base_url=self.base_url or "https://api.openai.com/v1",
            api_key=self.api_key,
            **(self.provider_config or {})
        )
    
    def get_claude_config(self) -> ClaudeConfig:
        """Get Claude-specific configuration"""
        return ClaudeConfig(
            model=self.model,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            **(self.provider_config or {})
        )
    
    def get_gemini_config(self) -> GeminiConfig:
        """Get Gemini-specific configuration"""
        return GeminiConfig(
            model=self.model,
            api_key=self.api_key,
            **(self.provider_config or {})
        )
    
    def get_ollama_config(self) -> OllamaConfig:
        """Get Ollama-specific configuration"""
        return OllamaConfig(
            model=self.model,
            base_url=self.base_url or "http://localhost:11434",
            timeout=self.timeout,
            **(self.provider_config or {})
        )
    
    def get_lmstudio_config(self) -> LMStudioConfig:
        """Get LMStudio-specific configuration"""
        return LMStudioConfig(
            model=self.model,
            base_url=self.base_url or "http://localhost:1234/v1",
            timeout=self.timeout,
            **(self.provider_config or {})
        )
    
    model_config = {
        "use_enum_values": True,
        "extra": "forbid"
    }
