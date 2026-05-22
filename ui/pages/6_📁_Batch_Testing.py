"""
Batch Testing Page

Run multiple CAT tests in parallel with aggregate analysis.
"""

import streamlit as st
import sys
import os
import asyncio
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from ui.core.session_manager import SessionManager
from ui.core.batch_runner import BatchRunner, BatchConfig, BatchProgress
from benchmarkcat.core.result_analyzer import ResultAnalyzer

st.set_page_config(
    page_title="Batch Testing - BenchmarkCAT",
    page_icon="📁",
    layout="wide"
)

st.title("📁 Batch Testing")
st.markdown("Run multiple CAT tests in parallel with aggregate analysis.")


def check_prerequisites():
    """Check if all prerequisites are met."""
    issues = []
    
    if not SessionManager.is_llm_connected():
        issues.append("❌ LLM not connected")
    
    if not SessionManager.has_item_pool():
        issues.append("❌ No item pool loaded")
    
    return issues


def render_batch_config():
    """Render batch configuration."""
    st.markdown("### ⚙️ Batch Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        num_tests = st.number_input(
            "Number of Tests",
            min_value=1,
            max_value=100,
            value=5,
            help="Total number of tests to run"
        )
        
        max_concurrent = st.slider(
            "Max Concurrent Tests",
            min_value=1,
            max_value=10,
            value=3,
            help="Maximum tests running simultaneously"
        )
    
    with col2:
        stop_on_error = st.checkbox(
            "Stop on Error",
            value=False,
            help="Stop all tests if one fails"
        )
        
        save_individual = st.checkbox(
            "Save Individual Results",
            value=True,
            help="Save each test result individually"
        )
    
    return BatchConfig(
        num_tests=num_tests,
        max_concurrent=max_concurrent,
        stop_on_error=stop_on_error,
        save_individual_results=save_individual
    )


def render_progress(progress: BatchProgress):
    """Render batch progress."""
    st.markdown("### 📊 Batch Progress")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Completed", f"{progress.completed_tests}/{progress.total_tests}")
    
    with col2:
        st.metric("Running", progress.current_running)
    
    with col3:
        st.metric("Failed", progress.failed_tests)
    
    with col4:
        elapsed = time.time() - progress.start_time if progress.start_time else 0
        st.metric("Elapsed", f"{elapsed:.1f}s")
    
    # Progress bar
    if progress.total_tests > 0:
        pct = progress.completed_tests / progress.total_tests
        st.progress(pct)
        st.caption(f"{pct*100:.1f}% Complete")


def render_aggregate_results(results):
    """Render aggregate results."""
    if not results:
        return
    
    st.markdown("### 📈 Aggregate Results")
    
    runner = BatchRunner(
        SessionManager.get_cat_config(),
        SessionManager.get_llm_config(),
        SessionManager.get_item_pool()
    )
    runner.progress.results = results
    
    agg = runner.get_aggregate_results()
    
    if not agg:
        return
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        theta_stats = agg.get("theta", {})
        st.metric(
            "Mean θ",
            f"{theta_stats.get('mean', 0):.3f}",
            f"±{theta_stats.get('std', 0):.3f}"
        )
    
    with col2:
        acc_stats = agg.get("accuracy", {})
        st.metric(
            "Mean Accuracy",
            f"{acc_stats.get('mean', 0):.1%}",
            f"±{acc_stats.get('std', 0):.1%}"
        )
    
    with col3:
        items_stats = agg.get("items_per_test", {})
        st.metric(
            "Avg Items",
            f"{items_stats.get('mean', 0):.1f}",
            f"Range: {items_stats.get('min', 0)}-{items_stats.get('max', 0)}"
        )
    
    with col4:
        dur_stats = agg.get("duration", {})
        st.metric(
            "Total Duration",
            f"{dur_stats.get('total', 0):.1f}s",
            f"Avg: {dur_stats.get('mean', 0):.1f}s"
        )
    
    # Detailed statistics
    with st.expander("📊 Detailed Statistics", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**θ Distribution**")
            st.json(theta_stats)
        
        with col2:
            st.markdown("**Accuracy Distribution**")
            st.json(acc_stats)
    
    # Visualizations
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Theta distribution
        thetas = [r.final_theta for r in results]
        accuracies = [r.accuracy for r in results]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('θ Distribution', 'Accuracy Distribution')
        )
        
        fig.add_trace(
            go.Histogram(x=thetas, nbinsx=20, name='θ'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Histogram(x=accuracies, nbinsx=20, name='Accuracy'),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
    except ImportError:
        st.warning("Install plotly for visualizations: pip install plotly")


def run_batch(batch_config):
    """Run the batch tests."""
    runner = BatchRunner(
        cat_config=SessionManager.get_cat_config(),
        llm_config=SessionManager.get_llm_config(),
        item_bank=SessionManager.get_item_pool(),
        batch_config=batch_config
    )
    
    progress_placeholder = st.empty()
    
    def progress_callback(progress):
        with progress_placeholder.container():
            render_progress(progress)
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        results = loop.run_until_complete(
            runner.run_batch(progress_callback=progress_callback)
        )
        
        SessionManager.set_batch_results(results)
        
        st.success(f"✅ Batch completed! {len(results)} tests finished.")
        st.balloons()
        
        return results
    
    except Exception as e:
        st.error(f"❌ Batch failed: {str(e)}")
        return []
    
    finally:
        loop.close()


def main():
    # Check prerequisites
    issues = check_prerequisites()
    
    if issues:
        for issue in issues:
            st.warning(issue)
        st.markdown("Please complete the prerequisites before running batch tests.")
        return
    
    # Status
    status = SessionManager.get_status_summary()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.success(f"🔗 {status['llm_provider']}: {status['llm_model']}")
    
    with col2:
        st.success(f"📦 {status['item_pool_size']} items")
    
    with col3:
        st.info(f"📊 {status['results_count']} previous tests")
    
    st.markdown("---")
    
    # Configuration
    batch_config = render_batch_config()
    
    st.markdown("---")
    
    # Run section
    st.markdown("### ▶️ Run Batch Tests")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"""
        **Configuration Summary:**
        - Tests to run: {batch_config.num_tests}
        - Max concurrent: {batch_config.max_concurrent}
        - Stop on error: {batch_config.stop_on_error}
        
        Estimated time: ~{batch_config.num_tests * 30 // batch_config.max_concurrent}s (at ~30s per test)
        """)
    
    with col2:
        if st.button("🚀 Start Batch", type="primary", use_container_width=True):
            st.session_state['batch_running'] = True
            st.rerun()
    
    # Run batch
    if st.session_state.get('batch_running', False):
        if st.button("⏹️ Stop Batch", type="secondary"):
            st.session_state['batch_running'] = False
            st.rerun()
        
        results = run_batch(batch_config)
        
        if results:
            st.markdown("---")
            render_aggregate_results(results)
        
        st.session_state['batch_running'] = False
    
    # Previous batch results
    prev_results = SessionManager.get_batch_results()
    if prev_results and not st.session_state.get('batch_running', False):
        st.markdown("---")
        st.markdown("### 📊 Previous Batch Results")
        render_aggregate_results(prev_results)
        
        if st.button("Clear Batch Results"):
            SessionManager.set_batch_results([])
            st.rerun()


if __name__ == "__main__":
    main()
