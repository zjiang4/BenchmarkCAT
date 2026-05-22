"""
Item Bank Management for BenchmarkCAT

Handles loading, validation, and management of IRT item parameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json
import logging

from ..config.cat_config import ItemBankConfig

logger = logging.getLogger(__name__)


class ItemBank:
    """
    Manages the item bank for CAT testing.
    
    Attributes:
        items: numpy array of item parameters [a, b, c, d, exposure]
        questions: list of question texts
        answers: list of correct answers
        metadata: additional metadata for each item
    """
    
    def __init__(
        self,
        items: np.ndarray,
        questions: List[str],
        answers: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Initialize ItemBank with pre-loaded data.
        
        Args:
            items: Item parameters array [n_items, 5] (a, b, c, d, exposure)
            questions: List of question texts
            answers: List of correct answers
            metadata: Optional list of metadata dicts
        """
        self.items = items
        self.questions = questions
        self.answers = answers
        self.metadata = metadata or [{} for _ in range(len(questions))]
        
        self._validate()
    
    def _validate(self):
        """Validate item bank data."""
        n_items = len(self.questions)
        
        if self.items.shape[0] != n_items:
            raise ValueError(f"Items array has {self.items.shape[0]} rows but {n_items} questions")
        
        if len(self.answers) != n_items:
            raise ValueError(f"Answers has {len(self.answers)} entries but {n_items} questions")
        
        if len(self.metadata) != n_items:
            raise ValueError(f"Metadata has {len(self.metadata)} entries but {n_items} questions")
        
        if self.items.shape[1] != 5:
            raise ValueError(f"Items array must have 5 columns (a, b, c, d, exposure), got {self.items.shape[1]}")
    
    @classmethod
    def from_csv(
        cls,
        file_path: str,
        encoding: str = "utf-8",
        column_map: Optional[Dict[str, str]] = None,
        default_params: Optional[Dict[str, float]] = None
    ) -> "ItemBank":
        """
        Load item bank from CSV file.
        
        Args:
            file_path: Path to CSV file
            encoding: File encoding
            column_map: Mapping of expected columns to actual column names
            default_params: Default values for missing parameters
            
        Returns:
            ItemBank instance
        """
        default_params = default_params or {
            "a_param": 1.0,
            "b_param": 0.0,
            "c_param": 0.0,
            "d_param": 1.0,
            "exposure": 0.0
        }
        
        df = pd.read_csv(file_path, encoding=encoding)
        logger.info(f"Loaded {len(df)} items from {file_path}")
        
        # Auto-detect column names (case-insensitive)
        col_lower = {c.lower(): c for c in df.columns}
        
        if column_map is None:
            column_map = {}
            # Detect question column
            for candidate in ["question", "item_text", "text", "prompt", "stem"]:
                if candidate in col_lower:
                    column_map["question"] = col_lower[candidate]
                    break
            if "question" not in column_map:
                column_map["question"] = df.columns[0]
            
            # Detect answer column
            for candidate in ["correct_answer", "answer", "key", "correct", "solution"]:
                if candidate in col_lower:
                    column_map["answer"] = col_lower[candidate]
                    break
            if "answer" not in column_map:
                column_map["answer"] = df.columns[-1]
            
            # Detect IRT parameter columns
            for param, candidates in [
                ("a_param", ["discrimination", "a_param", "a"]),
                ("b_param", ["difficulty", "b_param", "b"]),
                ("c_param", ["guessing", "c_param", "c"]),
                ("d_param", ["upper_asymptote", "d_param", "d"]),
            ]:
                for candidate in candidates:
                    if candidate in col_lower:
                        column_map[param] = col_lower[candidate]
                        break
            
            logger.info(f"Auto-detected column mapping: {column_map}")
        
        n_items = len(df)
        items = np.zeros((n_items, 5))
        questions = []
        answers = []
        metadata = []
        
        for i, row in df.iterrows():
            questions.append(str(row[column_map["question"]]))
            answers.append(str(row[column_map["answer"]]).strip().upper())
            
            items[i, 0] = float(row.get(column_map.get("a_param", "a"), default_params["a_param"]))
            items[i, 1] = float(row.get(column_map.get("b_param", "b"), default_params["b_param"]))
            items[i, 2] = float(row.get(column_map.get("c_param", "c"), default_params["c_param"]))
            items[i, 3] = float(row.get(column_map.get("d_param", "d"), default_params["d_param"]))
            items[i, 4] = default_params["exposure"]
            
            meta = row.to_dict()
            meta.pop(column_map["question"], None)
            meta.pop(column_map["answer"], None)
            metadata.append(meta)
        
        return cls(items, questions, answers, metadata)
    
    @classmethod
    def from_json(cls, file_path: str) -> "ItemBank":
        """Load item bank from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        items_list = data["items"]
        n_items = len(items_list)
        
        items = np.zeros((n_items, 5))
        questions = []
        answers = []
        metadata = []
        
        for i, item in enumerate(items_list):
            questions.append(item["question"])
            answers.append(item["answer"].strip().upper())
            items[i, 0] = item.get("a", 1.0)
            items[i, 1] = item.get("b", 0.0)
            items[i, 2] = item.get("c", 0.0)
            items[i, 3] = item.get("d", 1.0)
            items[i, 4] = item.get("exposure", 0.0)
            
            meta = {k: v for k, v in item.items() 
                   if k not in ["question", "answer", "a", "b", "c", "d", "exposure"]}
            metadata.append(meta)
        
        return cls(items, questions, answers, metadata)
    
    @classmethod
    def from_config(cls, config: ItemBankConfig) -> "ItemBank":
        """Load item bank from configuration."""
        if config.format == "json":
            return cls.from_json(config.file_path)
        return cls.from_csv(
            config.file_path,
            encoding=config.encoding,
            column_map=config.column_map,
            default_params=config.default_params
        )
    
    def __len__(self) -> int:
        return len(self.questions)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str, str]:
        """Get item by index: returns (params, question, answer)"""
        return self.items[idx], self.questions[idx], self.answers[idx]
    
    def get_params(self, indices: List[int]) -> np.ndarray:
        """Get item parameters for given indices."""
        return self.items[indices]
    
    def get_available_mask(self, administered_indices: List[int]) -> np.ndarray:
        """Get boolean mask of available items."""
        mask = np.ones(len(self), dtype=bool)
        mask[administered_indices] = False
        return mask
    
    def get_irt_model(self) -> str:
        """Determine IRT model based on parameters."""
        if np.any(self.items[:, 2] > 0) and np.any(self.items[:, 3] < 1):
            return "4PL"
        elif np.any(self.items[:, 2] > 0):
            return "3PL"
        else:
            return "2PL"
    
    def update_exposure(self, idx: int, delta: float = 1.0):
        """Update exposure count for an item."""
        self.items[idx, 4] += delta
    
    def get_exposure_rates(self) -> np.ndarray:
        """Get exposure rates for all items."""
        return self.items[:, 4]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "n_items": len(self),
            "irt_model": self.get_irt_model(),
            "items": [
                {
                    "question": self.questions[i],
                    "answer": self.answers[i],
                    "a": float(self.items[i, 0]),
                    "b": float(self.items[i, 1]),
                    "c": float(self.items[i, 2]),
                    "d": float(self.items[i, 3]),
                    "exposure": float(self.items[i, 4]),
                    **self.metadata[i]
                }
                for i in range(len(self))
            ]
        }
    
    def save_json(self, file_path: str):
        """Save item bank to JSON file."""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved item bank to {file_path}")
    
    def summary(self) -> Dict[str, Any]:
        """Get summary statistics of the item bank."""
        return {
            "n_items": len(self),
            "irt_model": self.get_irt_model(),
            "a_mean": float(np.mean(self.items[:, 0])),
            "a_std": float(np.std(self.items[:, 0])),
            "b_mean": float(np.mean(self.items[:, 1])),
            "b_std": float(np.std(self.items[:, 1])),
            "c_mean": float(np.mean(self.items[:, 2])),
            "d_mean": float(np.mean(self.items[:, 3])),
        }
