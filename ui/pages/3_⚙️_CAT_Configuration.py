"""
CAT Configuration Page

Configure all CAT parameters:
- Initialization
- Selector (12 types)
- Estimator (7 methods)
- Stopper (4 types)
- Answer extraction settings
"""

import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from benchmarkcat.config.cat_config import (
    CATConfig,
    InitializationConfig,
    SelectorConfig,
    EstimatorConfig,
    StopperConfig,
    SelectorType,
    EstimatorMethod,
    StopperType,
    InitializationMethod,
)
from ui.core.session_manager import SessionManager

st.set_page_config(
    page_title="CAT Configuration - BenchmarkCAT",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ CAT Configuration")
st.markdown("Configure all parameters for Computerized Adaptive Testing.")


# Selector information
SELECTOR_INFO = {
    SelectorType.MAX_INFO: {
        "name": "Maximum Information",
        "description": "Selects item with maximum information at current theta estimate",
        "params": ["r_max"]
    },
    SelectorType.RANDOM: {
        "name": "Random",
        "description": "Randomly selects items from the pool",
        "params": []
    },
    SelectorType.LINEAR: {
        "name": "Linear",
        "description": "Selects items in a predefined order",
        "params": ["indexes"]
    },
    SelectorType.RANDOMESQUE: {
        "name": "Randomesque",
        "description": "Randomly selects from n most informative items",
        "params": ["bin_size", "r_max"]
    },
    SelectorType.INTERVAL_INFO: {
        "name": "Interval Information",
        "description": "Maximizes information integral over an interval",
        "params": ["interval", "r_max"]
    },
    SelectorType.URRY: {
        "name": "Urry",
        "description": "Urry's selection method",
        "params": ["r_max"]
    },
    SelectorType.THE_54321: {
        "name": "5-4-3-2-1",
        "description": "5-4-3-2-1 progressive selection method",
        "params": ["r_max"]
    },
    SelectorType.CLUSTER: {
        "name": "Cluster",
        "description": "Cluster-based item selection",
        "params": ["clusters", "cluster_method", "r_max"]
    },
    SelectorType.A_STRAT: {
        "name": "α-Stratified",
        "description": "Stratified selection based on discrimination",
        "params": ["test_size"]
    },
    SelectorType.A_STRAT_B_BLOCK: {
        "name": "α-Stratified with b-Blocking",
        "description": "Stratified selection with difficulty blocking",
        "params": ["test_size"]
    },
    SelectorType.MAX_INFO_STRAT: {
        "name": "Max Info Stratified",
        "description": "Maximum information within strata",
        "params": ["test_size"]
    },
    SelectorType.MAX_INFO_B_BLOCK: {
        "name": "Max Info with b-Blocking",
        "description": "Maximum information with difficulty blocking",
        "params": ["test_size"]
    },
}

ESTIMATOR_INFO = {
    EstimatorMethod.BOUNDED: {"name": "Bounded Optimization", "speed": 5, "accuracy": 5},
    EstimatorMethod.BRENT: {"name": "Brent's Method", "speed": 5, "accuracy": 5},
    EstimatorMethod.GOLDEN: {"name": "Golden Section", "speed": 4, "accuracy": 4},
    EstimatorMethod.GOLDEN2: {"name": "Improved Golden Section", "speed": 4, "accuracy": 5},
    EstimatorMethod.TERNARY: {"name": "Ternary Search", "speed": 3, "accuracy": 4},
    EstimatorMethod.DICHOTOMOUS: {"name": "Dichotomous Search", "speed": 3, "accuracy": 4},
    EstimatorMethod.FIBONACCI: {"name": "Fibonacci Search", "speed": 4, "accuracy": 4},
}

STOPPER_INFO = {
    StopperType.MAX_ITEMS: {
        "name": "Maximum Items",
        "description": "Stop after a fixed number of items",
        "params": ["max_items"]
    },
    StopperType.MIN_ERROR: {
        "name": "Minimum Error",
        "description": "Stop when SEM falls below threshold",
        "params": ["min_error", "max_items"]
    },
    StopperType.TEST_LENGTH: {
        "name": "Test Length",
        "description": "Stop when min/max bounds are reached",
        "params": ["min_items", "max_items"]
    },
    StopperType.CONFIDENCE_INTERVAL: {
        "name": "Confidence Interval",
        "description": "Stop based on CI width",
        "params": ["confidence", "interval_bounds", "min_items", "max_items"]
    },
}


def render_initialization_section():
    """Render initialization configuration."""
    st.markdown("### 🚀 Initialization")
    st.markdown("Configure how the initial ability estimate is set.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        init_method = st.selectbox(
            "Initialization Method",
            options=[m.value for m in InitializationMethod],
            format_func=lambda x: {
                "fixed": "Fixed Point",
                "random_uniform": "Random (Uniform)",
                "random_normal": "Random (Normal)"
            }.get(x, x)
        )
    
    with col2:
        initial_theta = st.slider(
            "Initial Theta",
            min_value=-5.0,
            max_value=5.0,
            value=0.0,
            step=0.1,
            help="Starting ability estimate"
        )
    
    return InitializationConfig(
        method=init_method,
        initial_theta=initial_theta
    )


def render_selector_section():
    """Render selector configuration."""
    st.markdown("### 🎯 Item Selector")
    st.markdown("Choose how items are selected during the test.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selector_type = st.selectbox(
            "Selector Type",
            options=[s.value for s in SelectorType],
            format_func=lambda x: SELECTOR_INFO.get(SelectorType(x), {}).get("name", x)
        )
        
        info = SELECTOR_INFO.get(SelectorType(selector_type), {})
        st.info(f"**{info.get('name', '')}**: {info.get('description', '')}")
    
    with col2:
        st.markdown("**Parameters**")
        
        r_max = st.slider(
            "Max Exposure Rate (r_max)",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.1
        )
        
        bin_size = None
        interval = None
        test_size = None
        
        if selector_type == SelectorType.RANDOMESQUE.value:
            bin_size = st.number_input("Bin Size", min_value=1, max_value=20, value=5)
        elif selector_type == SelectorType.INTERVAL_INFO.value:
            interval = st.number_input("Interval Width", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
        elif selector_type in [SelectorType.A_STRAT.value, SelectorType.A_STRAT_B_BLOCK.value, 
                               SelectorType.MAX_INFO_STRAT.value, SelectorType.MAX_INFO_B_BLOCK.value]:
            test_size = st.number_input("Expected Test Size", min_value=5, max_value=100, value=20)
    
    kwargs = {"type": selector_type, "r_max": r_max}
    if bin_size is not None:
        kwargs["bin_size"] = bin_size
    if interval is not None:
        kwargs["interval"] = interval
    if test_size is not None:
        kwargs["test_size"] = test_size
    return SelectorConfig(**kwargs)


def render_estimator_section():
    """Render estimator configuration."""
    st.markdown("### 📊 Ability Estimator")
    st.markdown("Choose the method for estimating ability (theta).")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        estimator_method = st.selectbox(
            "Estimation Method",
            options=[e.value for e in EstimatorMethod],
            format_func=lambda x: ESTIMATOR_INFO.get(EstimatorMethod(x), {}).get("name", x)
        )
        
        info = ESTIMATOR_INFO.get(EstimatorMethod(estimator_method), {})
        
        # Performance indicators
        st.markdown("**Performance:**")
        speed = info.get("speed", 3)
        accuracy = info.get("accuracy", 3)
        
        perf_col1, perf_col2 = st.columns(2)
        with perf_col1:
            st.metric("Speed", "★" * speed + "☆" * (5 - speed))
        with perf_col2:
            st.metric("Accuracy", "★" * accuracy + "☆" * (5 - accuracy))
    
    with col2:
        st.markdown("**Parameters**")
        
        precision = st.number_input(
            "Precision (decimal places)",
            min_value=1,
            max_value=10,
            value=4
        )
        
        use_dodd = st.checkbox(
            "Use Dodd's Heuristic",
            value=True,
            help="Use Dodd's method for edge cases (all correct/incorrect)"
        )
        
        tol = st.select_slider(
            "Convergence Tolerance",
            options=[1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
            value=1e-6,
            format_func=lambda x: f"{x:.0e}"
        )
    
    return EstimatorConfig(
        method=estimator_method,
        precision=precision,
        tol=tol,
        use_dodd=use_dodd
    )


def render_stopper_section():
    """Render stopper configuration."""
    st.markdown("### 🛑 Stopping Criterion")
    st.markdown("Choose when to stop the test.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        stopper_type = st.selectbox(
            "Stopper Type",
            options=[s.value for s in StopperType],
            format_func=lambda x: STOPPER_INFO.get(StopperType(x), {}).get("name", x)
        )
        
        info = STOPPER_INFO.get(StopperType(stopper_type), {})
        st.info(f"**{info.get('name', '')}**: {info.get('description', '')}")
    
    with col2:
        st.markdown("**Parameters**")
        
        max_items = st.number_input("Max Items", min_value=1, max_value=100, value=20)
        min_items = None
        min_error = None
        confidence = None
        
        if stopper_type in [StopperType.MIN_ERROR.value, StopperType.TEST_LENGTH.value, 
                            StopperType.CONFIDENCE_INTERVAL.value]:
            min_items = st.number_input("Min Items", min_value=1, max_value=50, value=1)
        
        if stopper_type == StopperType.MIN_ERROR.value:
            min_error = st.number_input("Min Error (SEM)", min_value=0.1, max_value=2.0, value=0.3, step=0.05)
        
        if stopper_type == StopperType.CONFIDENCE_INTERVAL.value:
            confidence = st.select_slider(
                "Confidence Level",
                options=[0.90, 0.95, 0.99],
                value=0.95,
                format_func=lambda x: f"{int(x*100)}%"
            )
    
    kwargs = {"type": stopper_type, "max_items": max_items}
    if min_items is not None:
        kwargs["min_items"] = min_items
    if min_error is not None:
        kwargs["min_error"] = min_error
    if confidence is not None:
        kwargs["confidence"] = confidence
    return StopperConfig(**kwargs)


def render_extraction_section():
    """Render answer extraction configuration."""
    st.markdown("### 🔍 Answer Extraction")
    st.markdown("Configure how answers are extracted from LLM responses.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        strategy = st.selectbox(
            "Extraction Strategy",
            options=[
                "multi_stage",
                "json_exact",
                "json_fuzzy",
                "regex_patterns",
                "letter_extraction"
            ],
            format_func=lambda x: {
                "multi_stage": "Multi-Stage (Recommended)",
                "json_exact": "JSON Exact",
                "json_fuzzy": "JSON Fuzzy",
                "regex_patterns": "Regex Patterns",
                "letter_extraction": "Letter Extraction"
            }.get(x, x)
        )
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Minimum confidence to accept extracted answer"
        )
    
    with col2:
        show_correct = st.radio(
            "Show Correct Answer",
            options=["immediately", "end_of_test"],
            format_func=lambda x: {
                "immediately": "Immediately after each response",
                "end_of_test": "Only at end of test"
            }.get(x, x)
        )
    
    from ui.core.session_manager import ExtractionConfig
    return ExtractionConfig(
        strategy=strategy,
        confidence_threshold=confidence_threshold,
        show_correct_immediately=(show_correct == "immediately")
    )


def main():
    # Create tabs for each section
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚀 Initialization",
        "🎯 Selector",
        "📊 Estimator",
        "🛑 Stopper",
        "🔍 Extraction"
    ])
    
    with tab1:
        init_config = render_initialization_section()
    
    with tab2:
        selector_config = render_selector_section()
    
    with tab3:
        estimator_config = render_estimator_section()
    
    with tab4:
        stopper_config = render_stopper_section()
    
    with tab5:
        extraction_config = render_extraction_section()
    
    # Summary and save
    st.markdown("---")
    st.markdown("### 📋 Configuration Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Selector", SELECTOR_INFO.get(selector_config.type, {}).get("name", selector_config.type))
    
    with col2:
        st.metric("Estimator", ESTIMATOR_INFO.get(estimator_config.method, {}).get("name", estimator_config.method))
    
    with col3:
        st.metric("Stopper", STOPPER_INFO.get(stopper_config.type, {}).get("name", stopper_config.type))
    
    with col4:
        st.metric("Max Items", stopper_config.max_items)
    
    # Save configuration
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("💾 Save Configuration", type="primary", use_container_width=True):
            config = CATConfig(
                initialization=init_config,
                selector=selector_config,
                estimator=estimator_config,
                stopper=stopper_config
            )
            SessionManager.set_cat_config(config)
            SessionManager.set_extraction_config(extraction_config)
            st.success("✅ Configuration saved!")
    
    with col2:
        if st.button("🔄 Reset to Defaults", use_container_width=True):
            SessionManager.set_cat_config(CATConfig())
            st.success("✅ Reset to defaults!")
            st.rerun()


if __name__ == "__main__":
    main()
