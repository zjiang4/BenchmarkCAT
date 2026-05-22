import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
import logging
import chardet
import json

logger = logging.getLogger(__name__)

def detect_encoding(file_path: str) -> str:
    """
    Detect the encoding of a file using chardet.
    
    Args:
        file_path (str): Path to the file
        
    Returns:
        str: Detected encoding
    """
    # Read the first 10000 bytes to detect encoding
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)
    result = chardet.detect(raw_data)
    return result['encoding']

def load_item_bank(file_path: str, encoding: str = 'utf-8', column_map: Dict[str, str] = None, 
                  default_params: Dict[str, float] = None) -> Tuple[pd.DataFrame, np.ndarray, str]:
    """
    Load item bank from CSV file and process parameters.
    
    Args:
        file_path (str): Path to the CSV file
        encoding (str): File encoding
        column_map (dict): Mapping of column names
        default_params (dict): Default parameter values
    
    Returns:
        tuple: (items_df, item_parameters, irt_model)
    """
    # Set default column mapping
    if column_map is None:
        column_map = {
            "question": "Question",  # Question column
            "answer": "Key",         # Answer column
            "a_param": "a",          # Discrimination parameter column
            "b_param": "b",          # Difficulty parameter column
            "c_param": "c",          # Guessing parameter column
            "d_param": "d"           # Upper asymptote parameter column
        }
    
    # Set default parameters
    if default_params is None:
        default_params = {
            "a": 1.0,  # Default discrimination parameter
            "b": 0.0,  # Default difficulty parameter
            "c": 0.0,  # Default guessing parameter
            "d": 1.0,  # Default upper asymptote
            "exposure": 0.0  # Item exposure rate
        }
    
    # Read CSV file
    items_df = pd.read_csv(file_path, encoding=encoding)
    
    # Get number of items
    n_items = len(items_df)
    
    # Initialize item parameters as a numpy array for catsim compatibility
    # Format: [a, b, c, d, exposure]
    item_parameters = np.zeros((n_items, 5))
    
    # Load parameters from CSV file
    for i in range(n_items):
        # Load discrimination parameter (a)
        if column_map["a_param"] in items_df.columns:
            item_parameters[i, 0] = float(items_df.iloc[i][column_map["a_param"]])
        else:
            item_parameters[i, 0] = default_params["a"]
            
        # Load difficulty parameter (b)
        if column_map["b_param"] in items_df.columns:
            item_parameters[i, 1] = float(items_df.iloc[i][column_map["b_param"]])
        else:
            item_parameters[i, 1] = default_params["b"]
            
        # Load guessing parameter (c)
        if column_map["c_param"] in items_df.columns:
            item_parameters[i, 2] = float(items_df.iloc[i][column_map["c_param"]])
        else:
            item_parameters[i, 2] = default_params["c"]
            
        # Load upper asymptote (d)
        if column_map["d_param"] in items_df.columns:
            item_parameters[i, 3] = float(items_df.iloc[i][column_map["d_param"]])
        else:
            item_parameters[i, 3] = default_params["d"]
            
        # Set exposure rate
        item_parameters[i, 4] = default_params["exposure"]
    
    # Determine IRT model based on parameters
    if np.any(item_parameters[:, 2] > 0) or np.any(item_parameters[:, 3] < 1):
        irt_model = "4PL"
    elif np.any(item_parameters[:, 2] > 0):
        irt_model = "3PL"
    else:
        irt_model = "2PL"
    
    # Rename columns in items_df to match expected names
    items_df = items_df.rename(columns={
        column_map["question"]: "question",
        column_map["answer"]: "answer"
    })
    
    return items_df, item_parameters, irt_model

def validate_response(response: str, correct_answer: str) -> bool:
    """
    Validate the LLM's response against the correct answer.
    
    Args:
        response: JSON string from LLM containing the answer
        correct_answer: The correct answer option
        
    Returns:
        bool: Whether the response matches the correct answer
    """
    try:
        # Clean up response - remove markdown code block if present
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.endswith("```"):
            response = response[:-3]
        
        # Parse JSON response
        response_json = json.loads(response.strip())
        llm_answer = response_json.get("Answer", "").strip().upper()
        
        # Compare with correct answer
        correct_answer = correct_answer.strip().upper()
        
        return llm_answer == correct_answer
    except Exception as e:
        logger.error(f"Error validating response: {str(e)}")
        logger.error(f"Response: {response}")
        logger.error(f"Correct answer: {correct_answer}")
        return False 