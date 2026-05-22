"""
LLM Connection Page

Configure and test connections to LLM providers:
- OpenAI
- Claude (Anthropic)
- Gemini (Google)
- LMStudio (local)
- Ollama (local)
"""

import streamlit as st
import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from benchmarkcat.config.llm_config import LLMConfig, LLMProvider
from benchmarkcat.llm import create_provider, get_available_providers
from ui.core.session_manager import SessionManager

st.set_page_config(
    page_title="LLM Connection - BenchmarkCAT",
    page_icon="🔗",
    layout="wide"
)

st.title("🔗 LLM Connection")
st.markdown("Configure and test your LLM provider connection.")

# Provider information
PROVIDER_INFO = {
    LLMProvider.OPENAI: {
        "name": "OpenAI",
        "icon": "🟢",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo"],
        "requires_api_key": True,
        "requires_base_url": False,
        "description": "OpenAI GPT models including GPT-4 and GPT-3.5"
    },
    LLMProvider.CLAUDE: {
        "name": "Claude (Anthropic)",
        "icon": "🟣",
        "models": ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"],
        "requires_api_key": True,
        "requires_base_url": False,
        "description": "Anthropic Claude 3 series models"
    },
    LLMProvider.GEMINI: {
        "name": "Gemini (Google)",
        "icon": "🔵",
        "models": ["gemini-pro", "gemini-1.5-pro", "gemini-1.5-flash"],
        "requires_api_key": True,
        "requires_base_url": False,
        "description": "Google Gemini models"
    },
    LLMProvider.LMSTUDIO: {
        "name": "LMStudio (Local)",
        "icon": "🟠",
        "models": ["local-model"],
        "requires_api_key": False,
        "requires_base_url": True,
        "default_base_url": "http://localhost:1234/v1",
        "description": "Local models via LMStudio (OpenAI-compatible)"
    },
    LLMProvider.OLLAMA: {
        "name": "Ollama (Local)",
        "icon": "🦙",
        "models": ["llama2", "llama3", "mistral", "codellama", "phi3"],
        "requires_api_key": False,
        "requires_base_url": True,
        "default_base_url": "http://localhost:11434",
        "description": "Local models via Ollama"
    }
}


def render_provider_card(provider: LLMProvider, info: dict):
    """Render a provider configuration card."""
    icon = info["icon"]
    name = info["name"]
    
    with st.container():
        st.markdown(f"### {icon} {name}")
        st.markdown(f"*{info['description']}*")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Model selection
            if info["models"]:
                model_options = info["models"] + ["Custom..."]
                selected_model = st.selectbox(
                    "Model",
                    model_options,
                    key=f"model_{provider.value}"
                )
                
                if selected_model == "Custom...":
                    model = st.text_input(
                        "Custom Model Name",
                        key=f"custom_model_{provider.value}"
                    )
                else:
                    model = selected_model
            else:
                model = st.text_input(
                    "Model Name",
                    value="local-model",
                    key=f"model_input_{provider.value}"
                )
            
            # API Key (if required)
            api_key = None
            if info["requires_api_key"]:
                env_var = {
                    LLMProvider.OPENAI: "OPENAI_API_KEY",
                    LLMProvider.CLAUDE: "ANTHROPIC_API_KEY",
                    LLMProvider.GEMINI: "GOOGLE_API_KEY",
                }.get(provider, "LLM_API_KEY")
                
                api_key = st.text_input(
                    f"API Key (or set {env_var} env var)",
                    type="password",
                    key=f"api_key_{provider.value}"
                )
            
            # Base URL (if required or optional)
            base_url = None
            if info.get("requires_base_url") or provider == LLMProvider.OPENAI:
                default_url = info.get("default_base_url", "")
                base_url = st.text_input(
                    "Base URL (optional)",
                    value=default_url,
                    key=f"base_url_{provider.value}"
                )
        
        with col2:
            # Additional settings
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=0.1,
                step=0.1,
                key=f"temp_{provider.value}"
            )
            
            max_tokens = st.number_input(
                "Max Tokens",
                min_value=1,
                max_value=32000,
                value=1000,
                key=f"max_tokens_{provider.value}"
            )
        
        # Test connection button
        if st.button(f"Test Connection", key=f"test_{provider.value}", type="primary"):
            test_connection(provider, model, api_key, base_url, temperature, max_tokens)
        
        # Save configuration button
        if st.button(f"Save Configuration", key=f"save_{provider.value}"):
            save_configuration(provider, model, api_key, base_url, temperature, max_tokens)
        
        st.markdown("---")


def test_connection(provider: LLMProvider, model: str, api_key: str, base_url: str, temperature: float, max_tokens: int):
    """Test the LLM connection."""
    with st.spinner("Testing connection..."):
        try:
            config = LLMConfig(
                provider=provider,
                model=model,
                api_key=api_key or None,
                base_url=base_url or None,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            llm_provider = create_provider(config)
            
            # Run async test
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            test_prompt = "Please respond with the letter 'A' only."
            response = loop.run_until_complete(llm_provider.generate(test_prompt))
            
            if response.error:
                st.error(f"❌ Connection failed: {response.error}")
            else:
                st.success(f"✅ Connection successful!")
                st.info(f"Response: {response.content[:100]}...")
                
                # Save configuration
                SessionManager.set_llm_config(config)
                SessionManager.set_llm_connected(True)
                st.rerun()
            
            loop.close()
            
        except Exception as e:
            st.error(f"❌ Connection failed: {str(e)}")


def save_configuration(provider: LLMProvider, model: str, api_key: str, base_url: str, temperature: float, max_tokens: int):
    """Save the LLM configuration."""
    try:
        config = LLMConfig(
            provider=provider,
            model=model,
            api_key=api_key or None,
            base_url=base_url or None,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        SessionManager.set_llm_config(config)
        st.success("✅ Configuration saved!")
        
    except Exception as e:
        st.error(f"❌ Failed to save configuration: {str(e)}")


def main():
    # Current configuration status
    current_config = SessionManager.get_llm_config()
    is_connected = SessionManager.is_llm_connected()
    
    if is_connected and current_config:
        st.success(f"✅ Currently connected: {current_config.provider} / {current_config.model}")
        if st.button("Disconnect"):
            SessionManager.set_llm_connected(False)
            st.rerun()
    
    st.markdown("---")
    
    # Provider tabs
    tabs = st.tabs([f"{info['icon']} {info['name']}" for info in PROVIDER_INFO.values()])
    
    for tab, (provider, info) in zip(tabs, PROVIDER_INFO.items()):
        with tab:
            render_provider_card(provider, info)
    
    # Environment variables info
    st.markdown("---")
    st.markdown("### 📝 Environment Variables")
    st.markdown("""
    You can also configure API keys via environment variables:
    - `OPENAI_API_KEY` - OpenAI API key
    - `ANTHROPIC_API_KEY` - Claude API key
    - `GOOGLE_API_KEY` - Gemini API key
    """)


if __name__ == "__main__":
    main()
