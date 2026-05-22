"""
Run Test Page

Execute CAT tests with real-time progress tracking and response logging.
"""

import streamlit as st
import sys
import os
import asyncio
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from ui.core.session_manager import SessionManager
from ui.core.test_executor import TestExecutor

st.set_page_config(
    page_title="Run Test - BenchmarkCAT",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Run CAT Test")
st.markdown("Execute a Computerized Adaptive Test with real-time progress tracking.")


def check_prerequisites():
    """Check if all prerequisites are met."""
    issues = []
    
    if not SessionManager.is_llm_connected():
        issues.append("❌ LLM not connected. Go to **LLM Connection** page first.")
    
    if not SessionManager.has_item_pool():
        issues.append("❌ No item pool loaded. Go to **Item Pool** page first.")
    
    return issues


def render_status_summary():
    """Render the current status summary."""
    status = SessionManager.get_status_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if status["llm_connected"]:
            st.success(f"🔗 {status['llm_provider']}\n{status['llm_model']}")
        else:
            st.error("🔗 Not Connected")
    
    with col2:
        if status["item_pool_loaded"]:
            st.success(f"📦 {status['item_pool_name']}\n{status['item_pool_size']} items")
        else:
            st.error("📦 No Item Pool")
    
    with col3:
        cat_config = SessionManager.get_cat_config()
        st.info(f"🎯 Selector\n{cat_config.selector.type}")
    
    with col4:
        st.info(f"🛑 Stopper\nMax {cat_config.stopper.max_items} items")


def render_progress_display(progress):
    """Render real-time progress display."""
    st.markdown("### 📊 Test Progress")
    
    # Progress metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Items",
            f"{progress.current_item}/{progress.total_items}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Current θ",
            f"{progress.current_theta:.3f}",
            delta=None
        )
    
    with col3:
        sem_str = f"{progress.current_sem:.3f}" if progress.current_sem != float('inf') else "∞"
        st.metric("SEM", sem_str)
    
    with col4:
        st.metric("Accuracy", f"{progress.accuracy:.1%}")
    
    # Progress bar
    progress_pct = progress.current_item / progress.total_items if progress.total_items > 0 else 0
    st.progress(progress_pct)
    
    # Current question
    if progress.current_question:
        with st.expander("Current Question", expanded=True):
            st.markdown(f"**{progress.current_question}**")
            if progress.waiting_for_response:
                st.info("⏳ Waiting for LLM response...")


def render_response_log(responses, show_correct_immediately=True):
    """Render the response log."""
    st.markdown("### 📝 Response Log")
    
    if not responses:
        st.info("No responses yet. Start a test to see the log.")
        return
    
    for resp in responses[-10:]:
        with st.container():
            col1, col2, col3 = st.columns([3, 2, 1])
            
            with col1:
                st.markdown(f"**Q{resp['item_number']}**: {resp['question'][:80]}...")
            
            with col2:
                st.markdown(f"**LLM**: {resp['extracted_answer']}")
                st.caption(f"Confidence: {resp['extraction_confidence']:.2f}")
            
            with col3:
                if resp['is_correct']:
                    st.success("✓ Correct")
                else:
                    st.error("✗ Incorrect")
                
                if show_correct_immediately:
                    st.caption(f"Answer: {resp['correct_answer']}")


def run_test_async():
    """Run the test asynchronously."""
    executor = TestExecutor(
        cat_config=SessionManager.get_cat_config(),
        llm_config=SessionManager.get_llm_config(),
        item_bank=SessionManager.get_item_pool(),
        extraction_strategy=SessionManager.get_extraction_config().strategy,
        confidence_threshold=SessionManager.get_extraction_config().confidence_threshold
    )
    
    progress_placeholder = st.empty()
    log_placeholder = st.empty()
    
    show_correct = SessionManager.get_extraction_config().show_correct_immediately
    
    def progress_callback(progress):
        with progress_placeholder.container():
            render_progress_display(progress)
    
    def response_callback(response):
        with log_placeholder.container():
            all_responses = SessionManager.get_response_log()
            render_response_log(all_responses, show_correct)
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        result = loop.run_until_complete(
            executor.run_test(
                progress_callback=progress_callback,
                response_callback=response_callback
            )
        )
        
        SessionManager.set_current_result(result)
        SessionManager.clear_response_log()
        
        st.success("✅ Test completed!")
        st.balloons()
        
        # Show summary
        st.markdown("### 🎯 Test Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Final θ", f"{result.final_theta:.3f}")
        
        with col2:
            st.metric("95% CI", f"[{result.ci_lower:.2f}, {result.ci_upper:.2f}]")
        
        with col3:
            st.metric("Accuracy", f"{result.accuracy:.1%}")
        
        with col4:
            st.metric("Duration", f"{result.test_duration:.1f}s")
        
        if st.button("View Full Results", type="primary"):
            st.switch_page("pages/5_📊_Results.py")
    
    except Exception as e:
        st.error(f"❌ Test failed: {str(e)}")
    
    finally:
        loop.close()


def main():
    # Check prerequisites
    issues = check_prerequisites()
    
    if issues:
        for issue in issues:
            st.warning(issue)
        
        st.markdown("---")
        st.markdown("### Please complete the prerequisites above before running a test.")
        return
    
    # Status summary
    render_status_summary()
    
    st.markdown("---")
    
    # Configuration summary
    with st.expander("📋 Configuration Summary", expanded=False):
        cat_config = SessionManager.get_cat_config()
        extraction_config = SessionManager.get_extraction_config()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**CAT Settings**")
            st.json({
                "Selector": cat_config.selector.type,
                "Estimator": cat_config.estimator.method,
                "Stopper": cat_config.stopper.type,
                "Max Items": cat_config.stopper.max_items,
                "Initial θ": cat_config.initialization.initial_theta
            })
        
        with col2:
            st.markdown("**Extraction Settings**")
            st.json({
                "Strategy": extraction_config.strategy,
                "Confidence Threshold": extraction_config.confidence_threshold,
                "Show Correct": "Immediately" if extraction_config.show_correct_immediately else "End of Test"
            })
    
    st.markdown("---")
    
    # Run test section
    st.markdown("### ▶️ Start Test")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("""
        Click the button below to start the CAT test. The test will:
        1. Initialize the ability estimate
        2. Select items adaptively based on current theta
        3. Query the LLM and extract answers
        4. Update the ability estimate
        5. Stop when the stopping criterion is met
        """)
    
    with col2:
        if st.button("🚀 Start Test", type="primary", use_container_width=True):
            st.session_state['test_running'] = True
            st.rerun()
    
    # If test is running
    if st.session_state.get('test_running', False):
        st.markdown("---")
        
        # Add stop button
        if st.button("⏹️ Stop Test", type="secondary"):
            st.session_state['test_running'] = False
            st.rerun()
        
        run_test_async()


if __name__ == "__main__":
    main()
