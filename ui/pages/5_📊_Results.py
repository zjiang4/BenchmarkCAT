"""
Results Page

View and analyze test results with interactive visualizations.
Shows: CAT configuration, correct/incorrect per item, theta progression, convergence.
"""

import streamlit as st
import sys
import os
import json
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from ui.core.session_manager import SessionManager
from benchmarkcat.core.result_analyzer import ResultAnalyzer

st.set_page_config(
    page_title="Results - BenchmarkCAT",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Test Results")
st.markdown("View and analyze your CAT test results.")


def render_no_results():
    """Render message when no results available."""
    st.info("No test results available yet. Run a test first!")
    
    if st.button("🚀 Go to Run Test"):
        st.switch_page("pages/4_🚀_Run_Test.py")


def render_test_config(result):
    """Render the CAT configuration used for this test."""
    st.markdown("### ⚙️ Test Configuration")
    
    config = getattr(result, 'test_config', None) or {}
    
    # Also try to get from session if not in result
    if not config:
        cat_config = SessionManager.get_cat_config()
        llm_config = SessionManager.get_llm_config()
        config = {
            "llm_provider": getattr(llm_config, 'provider', 'N/A') if llm_config else 'N/A',
            "llm_model": getattr(llm_config, 'model', 'N/A') if llm_config else 'N/A',
            "selector": str(getattr(cat_config.selector, 'type', 'N/A')),
            "estimator": getattr(cat_config.estimator, 'method', 'N/A'),
            "stopper": str(getattr(cat_config.stopper, 'type', 'N/A')),
            "max_items": getattr(cat_config.stopper, 'max_items', 20),
            "min_error": getattr(cat_config.stopper, 'min_error', None),
            "initial_theta": getattr(cat_config.initialization, 'initial_theta', 0.0),
            "item_pool_size": len(SessionManager.get_item_pool()) if SessionManager.has_item_pool() else 'N/A',
        }
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("**🤖 LLM**")
        provider = str(config.get('llm_provider', 'N/A'))
        model = str(config.get('llm_model', 'N/A'))
        st.code(f"{provider}\n{model}", language=None)
    
    with col2:
        st.markdown("**🎯 Item Selection**")
        selector = str(config.get('selector', 'N/A'))
        estimator = str(config.get('estimator', 'N/A'))
        st.code(f"Selector: {selector}\nEstimator: {estimator}", language=None)
    
    with col3:
        st.markdown("**🛑 Stopping Rule**")
        stopper = str(config.get('stopper', 'N/A'))
        max_items = config.get('max_items', 20)
        min_err = config.get('min_error', None)
        stop_text = f"Type: {stopper}\nMax Items: {max_items}"
        if min_err:
            stop_text += f"\nMin Error: {min_err}"
        st.code(stop_text, language=None)
    
    with col4:
        st.markdown("**📋 Test Parameters**")
        init_theta = config.get('initial_theta', 0.0)
        pool_size = config.get('item_pool_size', 'N/A')
        st.code(f"Initial θ: {init_theta}\nPool Size: {pool_size}", language=None)


def render_result_summary(result):
    """Render result summary metrics with prominent display."""
    st.markdown("### 🎯 Test Summary")
    
    # Row 1: Key results
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Final θ (Ability)",
            f"{result.final_theta:.3f}",
            delta=f"{result.final_theta - result.theta_estimates[0]:+.3f} from initial" if len(result.theta_estimates) > 1 else None,
            help="Final ability estimate on the IRT scale"
        )
    
    with col2:
        st.metric(
            "95% CI",
            f"[{result.ci_lower:.2f}, {result.ci_upper:.2f}]",
            help="95% confidence interval for the ability estimate"
        )
    
    with col3:
        st.metric(
            "SEM",
            f"{result.final_sem:.3f}",
            help="Standard error of measurement (lower = more precise)"
        )
    
    with col4:
        correct = sum(result.responses)
        total = len(result.responses)
        st.metric(
            "Accuracy",
            f"{correct}/{total} ({result.accuracy:.1%})",
            help=f"{correct} correct out of {total} items"
        )
    
    # Row 2: Additional info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Items Administered", result.num_items)
    
    with col2:
        st.metric("Duration", f"{result.test_duration:.1f}s")
    
    with col3:
        st.metric("Stop Reason", result.stop_reason)
    
    with col4:
        # Convergence status
        if len(result.theta_estimates) > 2:
            last_change = abs(result.theta_estimates[-1] - result.theta_estimates[-2])
            if last_change < 0.1:
                st.metric("Convergence", "✅ Converged", delta=f"Δθ = {last_change:.4f}")
            else:
                st.metric("Convergence", "⚠️ Not converged", delta=f"Δθ = {last_change:.4f}")
        else:
            st.metric("Convergence", "N/A")


def render_response_table(result):
    """Render a clear table of each item's correct/incorrect status."""
    st.markdown("### 📋 Item-by-Item Results")
    
    if not result.detailed_log:
        # Fallback to basic response display
        if result.responses:
            import pandas as pd
            data = []
            for i, resp in enumerate(result.responses):
                data.append({
                    "#": i + 1,
                    "Response": "✅ Correct" if resp == 1 else "❌ Incorrect",
                    "θ After": f"{result.theta_estimates[i+1]:.3f}" if i+1 < len(result.theta_estimates) else "N/A",
                    "SEM": f"{result.sem_history[i]:.3f}" if i < len(result.sem_history) else "N/A",
                })
            df = pd.DataFrame(data)
            st.dataframe(df, use_container_width=True, hide_index=True)
        return
    
    import pandas as pd
    
    log_data = []
    for entry in result.detailed_log:
        q = entry.get("question", "")
        if len(q) > 60:
            q = q[:60] + "..."
        
        log_data.append({
            "#": entry.get("item_number", 0),
            "Question": q,
            "LLM Answer": entry.get("extracted_answer", "N/A"),
            "Correct Answer": entry.get("correct_answer", "N/A"),
            "Result": "✅ Correct" if entry.get("is_correct", False) else "❌ Incorrect",
            "Confidence": f"{entry.get('extraction_confidence', 0):.2f}",
            "θ After": f"{entry.get('theta', 0):.3f}",
            "SEM": f"{entry.get('sem', 0):.3f}"
        })
    
    df = pd.DataFrame(log_data)
    
    # Color the Result column
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Question": st.column_config.TextColumn(width="large"),
            "Result": st.column_config.TextColumn(width="medium"),
        }
    )


def render_theta_chart(result):
    """Render theta progression chart using plotly."""
    try:
        import plotly.graph_objects as go
        
        fig = go.Figure()
        
        items = list(range(len(result.theta_estimates)))
        
        # Theta estimates
        fig.add_trace(go.Scatter(
            x=items,
            y=result.theta_estimates,
            mode='lines+markers',
            name='θ estimate',
            line=dict(color='#1f77b4', width=2),
            marker=dict(
                size=10,
                color=['green' if i > 0 and i-1 < len(result.responses) and result.responses[i-1] == 1 
                       else 'red' if i > 0 and i-1 < len(result.responses)
                       else '#1f77b4'
                       for i in range(len(result.theta_estimates))],
                symbol=['circle' if i == 0 else
                        'triangle-up' if i-1 < len(result.responses) and result.responses[i-1] == 1
                        else 'triangle-down'
                        for i in range(len(result.theta_estimates))]
            )
        ))
        
        # Confidence interval band
        if result.sem_history:
            sem_padded = [result.sem_history[0]] + list(result.sem_history)
            ci_lower = [t - 1.96 * s for t, s in zip(result.theta_estimates, sem_padded[:len(result.theta_estimates)])]
            ci_upper = [t + 1.96 * s for t, s in zip(result.theta_estimates, sem_padded[:len(result.theta_estimates)])]
            
            fig.add_trace(go.Scatter(
                x=items + items[::-1],
                y=ci_upper + ci_lower[::-1],
                fill='toself',
                fillcolor='rgba(31, 119, 180, 0.15)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=True,
                name='95% CI'
            ))
        
        # Final theta horizontal line
        fig.add_hline(y=result.final_theta, line_dash="dash", line_color="gray",
                      annotation_text=f"Final θ = {result.final_theta:.3f}")
        
        fig.update_layout(
            title='Ability (θ) Progression During Test',
            xaxis_title='Item Number',
            yaxis_title='θ (Ability Estimate)',
            hovermode='x unified',
            height=450,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    except ImportError:
        st.warning("Install plotly for interactive charts: pip install plotly")
        st.line_chart(result.theta_estimates)


def render_sem_chart(result):
    """Render SEM progression chart."""
    try:
        import plotly.graph_objects as go
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(1, len(result.sem_history) + 1)),
            y=result.sem_history,
            mode='lines+markers',
            name='SEM',
            line=dict(color='#ff7f0e', width=2),
            marker=dict(size=8),
            fill='tozeroy',
            fillcolor='rgba(255, 127, 14, 0.1)'
        ))
        
        fig.update_layout(
            title='Standard Error of Measurement (SEM) Progression',
            xaxis_title='Item Number',
            yaxis_title='SEM',
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    except ImportError:
        st.line_chart(result.sem_history)


def render_response_pattern(result):
    """Render visual response pattern (correct/incorrect bar chart)."""
    try:
        import plotly.graph_objects as go
        
        colors = ['#2ecc71' if r == 1 else '#e74c3c' for r in result.responses]
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(range(1, len(result.responses) + 1)),
                y=[1] * len(result.responses),
                marker_color=colors,
                text=['✓ Correct' if r == 1 else '✗ Incorrect' for r in result.responses],
                textposition='inside',
                hovertemplate='Item %{x}: %{text}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title=f'Response Pattern ({sum(result.responses)}/{len(result.responses)} correct)',
            xaxis_title='Item Number',
            yaxis=dict(visible=False),
            height=200,
            margin=dict(t=40, b=40)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    except ImportError:
        cols = st.columns(min(len(result.responses), 20))
        for i, (col, resp) in enumerate(zip(cols, result.responses[:20])):
            with col:
                if resp == 1:
                    st.success("✓")
                else:
                    st.error("✗")


def render_convergence_analysis(result):
    """Render convergence analysis of theta estimates."""
    st.markdown("### 📈 Convergence Analysis")
    
    conv = ResultAnalyzer.convergence_analysis(result)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Initial θ", f"{conv['initial_theta']:.3f}")
    
    with col2:
        st.metric("Final θ", f"{conv['final_theta']:.3f}")
    
    with col3:
        st.metric("Total Change", f"{conv['total_change']:+.3f}")
    
    with col4:
        st.metric("Max Step Change", f"{conv['max_change']:.3f}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Mean |Δθ|", f"{conv['mean_abs_change']:.3f}")
    
    with col2:
        if conv['converged']:
            st.success("✅ θ estimate converged (last step < 0.1)")
        else:
            st.warning("⚠️ θ estimate may not have fully converged")


def render_export_options(result):
    """Render export options."""
    st.markdown("### 💾 Export Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        result_dict = result.to_dict()
        if hasattr(result, 'test_config') and result.test_config:
            result_dict['test_config'] = result.test_config
        json_data = json.dumps(result_dict, indent=2, default=str)
        st.download_button(
            "📥 Export JSON",
            json_data,
            file_name=f"cat_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    with col2:
        import pandas as pd
        if result.detailed_log:
            csv_data = pd.DataFrame(result.detailed_log).to_csv(index=False)
        else:
            csv_data = pd.DataFrame({
                'item': range(1, len(result.responses) + 1),
                'response': result.responses,
                'theta': result.theta_estimates[1:],
                'sem': result.sem_history
            }).to_csv(index=False)
        st.download_button(
            "📥 Export CSV",
            csv_data,
            file_name=f"cat_responses_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col3:
        summary = result.summary()
        if hasattr(result, 'test_config') and result.test_config:
            summary += "\n\nTest Configuration:\n"
            for k, v in result.test_config.items():
                summary += f"  {k}: {v}\n"
        st.download_button(
            "📥 Export Summary",
            summary,
            file_name=f"cat_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )


def render_all_results_history():
    """Render history of all results."""
    all_results = SessionManager.get_all_results()
    
    if len(all_results) <= 1:
        return
    
    st.markdown("---")
    st.markdown("### 📈 Results History")
    
    agg = ResultAnalyzer.aggregate_results(all_results)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Tests", agg.get("n_tests", 0))
    
    with col2:
        theta_stats = agg.get("theta", {})
        st.metric("Avg θ", f"{theta_stats.get('mean', 0):.2f} ± {theta_stats.get('std', 0):.2f}")
    
    with col3:
        st.metric("Avg Accuracy", f"{agg.get('accuracy', {}).get('mean', 0):.1%}")
    
    with col4:
        st.metric("Avg Items", f"{agg.get('items_per_test', {}).get('mean', 0):.1f}")


def main():
    # Get current result
    result = SessionManager.get_current_result()
    
    if result is None:
        all_results = SessionManager.get_all_results()
        if all_results:
            result = all_results[-1]
    
    if result is None:
        render_no_results()
        return
    
    # 1. Test Configuration (what conditions were used)
    render_test_config(result)
    
    st.markdown("---")
    
    # 2. Summary metrics (theta, accuracy, items answered)
    render_result_summary(result)
    
    st.markdown("---")
    
    # 3. Response pattern (visual correct/incorrect)
    render_response_pattern(result)
    
    # 4. Item-by-item results table (always expanded)
    render_response_table(result)
    
    st.markdown("---")
    
    # 5. Theta & SEM progression charts
    tab1, tab2 = st.tabs(["📉 θ Progression", "📊 SEM Progression"])
    
    with tab1:
        render_theta_chart(result)
    
    with tab2:
        render_sem_chart(result)
    
    st.markdown("---")
    
    # 6. Convergence analysis
    if len(result.theta_estimates) > 2:
        render_convergence_analysis(result)
        st.markdown("---")
    
    # 7. Export options
    render_export_options(result)
    
    # 8. History
    render_all_results_history()


if __name__ == "__main__":
    main()
