"""
Item Pool Page

Upload, validate, and manage item pools for CAT testing.
"""

import streamlit as st
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from benchmarkcat.core.item_bank import ItemBank
from benchmarkcat.config.cat_config import ItemBankConfig
from ui.core.session_manager import SessionManager

st.set_page_config(
    page_title="Item Pool - BenchmarkCAT",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Item Pool Management")
st.markdown("Upload, validate, and manage your item pool for CAT testing.")


def validate_item_data(df: pd.DataFrame, column_map: dict) -> tuple:
    """Validate item data and return any errors."""
    errors = []
    warnings = []
    
    # Check required columns
    required = ["question", "answer", "a_param", "b_param"]
    for col in required:
        if col not in column_map or column_map[col] not in df.columns:
            errors.append(f"Missing required column: {col}")
    
    if errors:
        return errors, warnings
    
    # Validate IRT parameters
    a_col = column_map.get("a_param")
    b_col = column_map.get("b_param")
    c_col = column_map.get("c_param")
    d_col = column_map.get("d_param")
    
    if a_col and a_col in df.columns:
        a_values = df[a_col]
        if (a_values < 0).any():
            errors.append("Discrimination (a) values must be positive")
        if (a_values > 3).any():
            warnings.append("Some discrimination (a) values > 3 (unusual)")
        if (a_values < 0.5).any():
            warnings.append("Some discrimination (a) values < 0.5 (low)")
    
    if b_col and b_col in df.columns:
        b_values = df[b_col]
        if (b_values < -5).any() or (b_values > 5).any():
            warnings.append("Some difficulty (b) values outside [-5, 5] range")
    
    if c_col and c_col in df.columns:
        c_values = df[c_col]
        if (c_values < 0).any() or (c_values > 0.5).any():
            warnings.append("Some guessing (c) values outside [0, 0.5] range")
    
    if d_col and d_col in df.columns:
        d_values = df[d_col]
        if (d_values < 0.9).any() or (d_values > 1.0).any():
            warnings.append("Some upper asymptote (d) values outside [0.9, 1.0] range")
    
    # Validate answers
    answer_col = column_map.get("answer")
    if answer_col and answer_col in df.columns:
        valid_answers = set(['A', 'B', 'C', 'D', 'E', 'a', 'b', 'c', 'd', 'e'])
        invalid = set(df[answer_col].dropna().unique()) - valid_answers
        if invalid:
            warnings.append(f"Non-standard answer values found: {invalid}")
    
    return errors, warnings


def load_sample_item_pool():
    """Load the built-in sample item pool."""
    sample_data = {
        'Question': [
            "What is 2 + 2?",
            "What is the capital of France?",
            "Which planet is closest to the Sun?",
            "What is H2O commonly known as?",
            "Who wrote 'Romeo and Juliet'?",
            "What is the largest ocean?",
            "How many continents are there?",
            "What is the square root of 64?",
            "Which gas do plants absorb from the atmosphere?",
            "What is the chemical symbol for gold?",
        ],
        'Key': ['B', 'C', 'A', 'A', 'B', 'D', 'C', 'A', 'B', 'D'],
        'a': [1.2, 1.0, 0.9, 1.1, 1.3, 0.8, 1.0, 1.4, 0.9, 1.2],
        'b': [-1.5, -0.5, 0.0, -1.0, 0.5, 0.0, -0.8, 0.8, 0.3, 1.2],
        'c': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        'd': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    }
    
    df = pd.DataFrame(sample_data)
    return df


def display_item_pool_stats(item_bank: ItemBank):
    """Display item pool statistics."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Items", len(item_bank))
    
    with col2:
        st.metric("IRT Model", item_bank.get_irt_model())
    
    with col3:
        a_mean = float(np.mean(item_bank.items[:, 0]))
        st.metric("Avg Discrimination (a)", f"{a_mean:.2f}")
    
    with col4:
        b_mean = float(np.mean(item_bank.items[:, 1]))
        st.metric("Avg Difficulty (b)", f"{b_mean:.2f}")
    
    # Parameter distributions
    st.markdown("### Parameter Distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Discrimination (a)**")
        st.bar_chart(item_bank.items[:, 0])
    
    with col2:
        st.markdown("**Difficulty (b)**")
        st.bar_chart(item_bank.items[:, 1])


def main():
    # Current status
    if SessionManager.has_item_pool():
        st.success(f"✅ Item pool loaded: {SessionManager.get_item_pool_name()} ({len(SessionManager.get_item_pool())} items)")
    
    # Tabs for different upload methods
    tab1, tab2, tab3 = st.tabs(["📁 Upload File", "📋 Paste Data", "📝 Sample Data"])
    
    with tab1:
        st.markdown("### Upload Item Pool File")
        st.markdown("Upload a CSV or JSON file containing your item pool.")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'json'],
            help="Upload CSV or JSON file with columns: Question, Answer, a, b, c, d"
        )
        
        if uploaded_file:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    import json
                    data = json.load(uploaded_file)
                    if isinstance(data, dict) and 'items' in data:
                        df = pd.DataFrame(data['items'])
                    else:
                        df = pd.DataFrame(data)
                
                st.session_state['uploaded_df'] = df
                st.success(f"✅ File loaded: {len(df)} items")
                
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
    
    with tab2:
        st.markdown("### Paste Item Data")
        st.markdown("Paste your item data in CSV format.")
        
        pasted_data = st.text_area(
            "Paste CSV data here",
            height=200,
            help="First line should be column headers"
        )
        
        if pasted_data:
            try:
                import io
                df = pd.read_csv(io.StringIO(pasted_data))
                st.session_state['uploaded_df'] = df
                st.success(f"✅ Data parsed: {len(df)} items")
            except Exception as e:
                st.error(f"❌ Error parsing data: {str(e)}")
    
    with tab3:
        st.markdown("### Sample Item Pool")
        st.markdown("Load a built-in sample item pool for testing.")
        
        if st.button("Load Sample Item Pool", type="primary"):
            df = load_sample_item_pool()
            st.session_state['uploaded_df'] = df
            st.success(f"✅ Sample item pool loaded: {len(df)} items")
    
    # Column mapping and validation
    if 'uploaded_df' in st.session_state:
        df = st.session_state['uploaded_df']
        
        st.markdown("---")
        st.markdown("### Column Mapping")
        st.markdown("Map your columns to the required fields.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            question_col = st.selectbox("Question Column", df.columns.tolist(), index=0)
            answer_col = st.selectbox("Answer Column", df.columns.tolist(), index=1)
        
        with col2:
            a_col = st.selectbox("Discrimination (a)", df.columns.tolist(), index=min(2, len(df.columns)-1))
            b_col = st.selectbox("Difficulty (b)", df.columns.tolist(), index=min(3, len(df.columns)-1))
        
        with col3:
            c_col = st.selectbox("Guessing (c) - Optional", ['None'] + df.columns.tolist(), index=0)
            d_col = st.selectbox("Upper Asymptote (d) - Optional", ['None'] + df.columns.tolist(), index=0)
        
        column_map = {
            "question": question_col,
            "answer": answer_col,
            "a_param": a_col,
            "b_param": b_col,
        }
        
        if c_col != 'None':
            column_map["c_param"] = c_col
        if d_col != 'None':
            column_map["d_param"] = d_col
        
        # Validate
        errors, warnings = validate_item_data(df, column_map)
        
        if errors:
            st.markdown("---")
            st.markdown("### ❌ Validation Errors")
            for error in errors:
                st.error(error)
        
        if warnings:
            st.markdown("---")
            st.markdown("### ⚠️ Validation Warnings")
            for warning in warnings:
                st.warning(warning)
        
        # Preview
        st.markdown("---")
        st.markdown("### Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Load button
        if not errors:
            if st.button("Load Item Pool", type="primary"):
                try:
                    # Create ItemBank
                    items = np.zeros((len(df), 5))
                    questions = []
                    answers = []
                    
                    for i, row in df.iterrows():
                        questions.append(str(row[column_map["question"]]))
                        answers.append(str(row[column_map["answer"]]).strip().upper())
                        
                        items[i, 0] = float(row.get(column_map.get("a_param", "a"), 1.0))
                        items[i, 1] = float(row.get(column_map.get("b_param", "b"), 0.0))
                        items[i, 2] = float(row.get(column_map.get("c_param", "c"), 0.0)) if "c_param" in column_map else 0.0
                        items[i, 3] = float(row.get(column_map.get("d_param", "d"), 1.0)) if "d_param" in column_map else 1.0
                        items[i, 4] = 0.0
                    
                    item_bank = ItemBank(items, questions, answers)
                    
                    SessionManager.set_item_pool(item_bank, "Custom Item Pool")
                    st.success(f"✅ Item pool loaded successfully!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error creating item pool: {str(e)}")
    
    # Display current item pool stats
    if SessionManager.has_item_pool():
        st.markdown("---")
        st.markdown("### Current Item Pool Statistics")
        display_item_pool_stats(SessionManager.get_item_pool())
        
        if st.button("Clear Item Pool"):
            SessionManager.set_item_pool(None, None)
            st.rerun()


if __name__ == "__main__":
    main()
