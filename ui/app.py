"""
BenchmarkCAT UI - Main Application

A comprehensive web interface for Computerized Adaptive Testing of LLMs.

Features:
- Multiple LLM provider support (OpenAI, Claude, Gemini, LMStudio, Ollama)
- Item pool management with validation
- Full CAT configuration (12 selectors, 7 estimators, 4 stoppers)
- Real-time test execution with progress tracking
- Interactive result visualization
- Batch testing with parallel execution
"""

import streamlit as st
import sys
import os

# Add src and project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ui.core.session_manager import SessionManager

# Page configuration
st.set_page_config(
    page_title="BenchmarkCAT",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': """
        **BenchmarkCAT** - Computerized Adaptive Testing for LLM Benchmarks
        
        A comprehensive framework for evaluating Large Language Models 
        using Item Response Theory (IRT) and Computerized Adaptive Testing (CAT).
        """
    }
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .status-card {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .status-ready {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
    }
    .status-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
    }
    .status-error {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
SessionManager.init()


def render_sidebar():
    """Render the sidebar with status and navigation."""
    with st.sidebar:
        st.markdown("## 🎯 BenchmarkCAT")
        st.markdown("---")
        
        # Status summary
        status = SessionManager.get_status_summary()
        
        st.markdown("### Status")
        
        # LLM Status
        if status["llm_connected"]:
            st.success(f"🔗 LLM: {status['llm_model']}")
        else:
            st.warning("🔗 LLM: Not connected")
        
        # Item Pool Status
        if status["item_pool_loaded"]:
            st.success(f"📦 Items: {status['item_pool_size']}")
        else:
            st.warning("📦 Items: Not loaded")
        
        # Ready Status
        st.markdown("---")
        if status["ready_for_test"]:
            st.success("✅ Ready for testing")
        else:
            st.error(f"⚠️ {status['status_message']}")
        
        # Results count
        if status["results_count"] > 0:
            st.info(f"📊 Results: {status['results_count']} tests")
        
        st.markdown("---")
        
        # Quick actions
        st.markdown("### Quick Actions")
        if st.button("🔄 Reset Session", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        
        if st.button("🗑️ Clear Results", use_container_width=True):
            SessionManager.clear_results()
            st.success("Results cleared!")
            st.rerun()


def render_main_content():
    """Render the main page content."""
    # Header
    st.markdown('<p class="main-header">🎯 BenchmarkCAT</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Computerized Adaptive Testing for LLM Benchmarks</p>', unsafe_allow_html=True)
    
    # Quick start guide
    st.markdown("## 📋 Quick Start Guide")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        ### 1️⃣ Connect LLM
        Configure and test your LLM connection.
        
        **Supported:**
        - OpenAI (GPT-4, GPT-3.5)
        - Claude
        - Gemini
        - LMStudio
        - Ollama
        """)
        if st.button("🔗 Configure LLM", use_container_width=True):
            st.switch_page("pages/1_🔗_LLM_Connection.py")
    
    with col2:
        st.markdown("""
        ### 2️⃣ Load Items
        Upload or select an item pool.
        
        **Formats:**
        - CSV files
        - JSON files
        - Built-in sample
        """)
        if st.button("📦 Manage Items", use_container_width=True):
            st.switch_page("pages/2_📦_Item_Pool.py")
    
    with col3:
        st.markdown("""
        ### 3️⃣ Configure CAT
        Set up CAT parameters.
        
        **Options:**
        - 12 Selectors
        - 7 Estimators
        - 4 Stoppers
        """)
        if st.button("⚙️ Configure CAT", use_container_width=True):
            st.switch_page("pages/3_⚙️_CAT_Configuration.py")
    
    with col4:
        st.markdown("""
        ### 4️⃣ Run Test
        Execute and analyze tests.
        
        **Features:**
        - Real-time progress
        - Answer extraction
        - Visualization
        """)
        if st.button("🚀 Run Test", use_container_width=True):
            st.switch_page("pages/4_🚀_Run_Test.py")
    
    st.markdown("---")
    
    # Status dashboard
    st.markdown("## 📊 Dashboard")
    
    status = SessionManager.get_status_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="LLM Status",
            value="Connected" if status["llm_connected"] else "Disconnected",
            delta=status["llm_provider"] if status["llm_connected"] else None
        )
    
    with col2:
        st.metric(
            label="Item Pool",
            value=status["item_pool_size"] if status["item_pool_loaded"] else 0,
            delta="items loaded" if status["item_pool_loaded"] else "not loaded"
        )
    
    with col3:
        st.metric(
            label="Tests Run",
            value=status["results_count"]
        )
    
    with col4:
        st.metric(
            label="Ready Status",
            value="Ready" if status["ready_for_test"] else "Not Ready"
        )
    
    # Feature overview
    st.markdown("---")
    st.markdown("## ✨ Features")
    
    feature_col1, feature_col2, feature_col3 = st.columns(3)
    
    with feature_col1:
        st.markdown("""
        ### 🎯 CAT Components
        
        **Selectors (12 types)**
        - Max Information
        - Random
        - Randomesque
        - Stratified
        - And more...
        
        **Estimators (7 methods)**
        - Bounded optimization
        - Golden section
        - Brent's method
        - And more...
        """)
    
    with feature_col2:
        st.markdown("""
        ### 🤖 LLM Support
        
        **Cloud Providers**
        - OpenAI GPT models
        - Anthropic Claude
        - Google Gemini
        
        **Local Models**
        - LMStudio
        - Ollama
        """)
    
    with feature_col3:
        st.markdown("""
        ### 📈 Analysis
        
        **Real-time**
        - Live theta tracking
        - SEM progression
        - Response logging
        
        **Post-test**
        - Interactive charts
        - Export options
        - Batch analysis
        """)


def main():
    """Main application entry point."""
    render_sidebar()
    render_main_content()


if __name__ == "__main__":
    main()
