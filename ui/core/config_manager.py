"""
Configuration Manager for BenchmarkCAT UI

Handles saving and loading of configurations to/from files.
"""

import json
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import asdict
import streamlit as st
from datetime import datetime

from benchmarkcat.config.cat_config import CATConfig
from benchmarkcat.config.llm_config import LLMConfig


class ConfigManager:
    """
    Manages configuration save/load operations.
    
    Supports:
    - YAML format
    - JSON format
    - Multiple configuration profiles
    """
    
    DEFAULT_CONFIG_DIR = Path("configs")
    
    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory to store configurations
        """
        self.config_dir = config_dir or self.DEFAULT_CONFIG_DIR
        self.config_dir.mkdir(parents=True, exist_ok=True)
    
    def save_llm_config(
        self,
        config: LLMConfig,
        name: str,
        format: str = "yaml"
    ) -> Path:
        """
        Save LLM configuration to file.
        
        Args:
            config: LLM configuration to save
            name: Configuration name
            format: File format (yaml or json)
            
        Returns:
            Path to saved file
        """
        config_data = {
            "name": name,
            "type": "llm_config",
            "created": datetime.now().isoformat(),
            "config": config.model_dump()
        }
        
        # Remove sensitive data for storage
        if "api_key" in config_data["config"]:
            config_data["config"]["api_key"] = "***"
        
        ext = ".yaml" if format == "yaml" else ".json"
        filepath = self.config_dir / f"llm_{name}{ext}"
        
        if format == "yaml":
            with open(filepath, 'w') as f:
                yaml.dump(config_data, f, default_flow_style=False)
        else:
            with open(filepath, 'w') as f:
                json.dump(config_data, f, indent=2)
        
        return filepath
    
    def load_llm_config(self, filepath: Path) -> Optional[LLMConfig]:
        """
        Load LLM configuration from file.
        
        Args:
            filepath: Path to configuration file
            
        Returns:
            LLMConfig or None if loading fails
        """
        try:
            if filepath.suffix == ".yaml":
                with open(filepath, 'r') as f:
                    data = yaml.safe_load(f)
            else:
                with open(filepath, 'r') as f:
                    data = json.load(f)
            
            config_data = data.get("config", data)
            return LLMConfig(**config_data)
        except Exception as e:
            st.error(f"Error loading config: {e}")
            return None
    
    def save_cat_config(
        self,
        config: CATConfig,
        name: str,
        format: str = "yaml"
    ) -> Path:
        """
        Save CAT configuration to file.
        
        Args:
            config: CAT configuration to save
            name: Configuration name
            format: File format (yaml or json)
            
        Returns:
            Path to saved file
        """
        config_data = {
            "name": name,
            "type": "cat_config",
            "created": datetime.now().isoformat(),
            "config": config.model_dump()
        }
        
        ext = ".yaml" if format == "yaml" else ".json"
        filepath = self.config_dir / f"cat_{name}{ext}"
        
        if format == "yaml":
            with open(filepath, 'w') as f:
                yaml.dump(config_data, f, default_flow_style=False)
        else:
            with open(filepath, 'w') as f:
                json.dump(config_data, f, indent=2)
        
        return filepath
    
    def load_cat_config(self, filepath: Path) -> Optional[CATConfig]:
        """
        Load CAT configuration from file.
        
        Args:
            filepath: Path to configuration file
            
        Returns:
            CATConfig or None if loading fails
        """
        try:
            if filepath.suffix == ".yaml":
                with open(filepath, 'r') as f:
                    data = yaml.safe_load(f)
            else:
                with open(filepath, 'r') as f:
                    data = json.load(f)
            
            config_data = data.get("config", data)
            return CATConfig(**config_data)
        except Exception as e:
            st.error(f"Error loading config: {e}")
            return None
    
    def list_llm_configs(self) -> List[Dict[str, Any]]:
        """
        List all saved LLM configurations.
        
        Returns:
            List of configuration info dictionaries
        """
        configs = []
        for filepath in self.config_dir.glob("llm_*"):
            try:
                if filepath.suffix == ".yaml":
                    with open(filepath, 'r') as f:
                        data = yaml.safe_load(f)
                else:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                
                configs.append({
                    "path": str(filepath),
                    "name": data.get("name", filepath.stem),
                    "created": data.get("created", "Unknown"),
                    "provider": data.get("config", {}).get("provider", "Unknown"),
                })
            except Exception:
                pass
        
        return sorted(configs, key=lambda x: x.get("created", ""), reverse=True)
    
    def list_cat_configs(self) -> List[Dict[str, Any]]:
        """
        List all saved CAT configurations.
        
        Returns:
            List of configuration info dictionaries
        """
        configs = []
        for filepath in self.config_dir.glob("cat_*"):
            try:
                if filepath.suffix == ".yaml":
                    with open(filepath, 'r') as f:
                        data = yaml.safe_load(f)
                else:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                
                configs.append({
                    "path": str(filepath),
                    "name": data.get("name", filepath.stem),
                    "created": data.get("created", "Unknown"),
                    "selector": data.get("config", {}).get("selector", {}).get("type", "Unknown"),
                    "estimator": data.get("config", {}).get("estimator", {}).get("method", "Unknown"),
                })
            except Exception:
                pass
        
        return sorted(configs, key=lambda x: x.get("created", ""), reverse=True)
    
    def delete_config(self, filepath: Path) -> bool:
        """
        Delete a configuration file.
        
        Args:
            filepath: Path to configuration file
            
        Returns:
            True if deletion successful
        """
        try:
            filepath.unlink()
            return True
        except Exception as e:
            st.error(f"Error deleting config: {e}")
            return False
    
    def export_all_configs(self, output_path: Path) -> bool:
        """
        Export all configurations to a single file.
        
        Args:
            output_path: Path for export file
            
        Returns:
            True if export successful
        """
        try:
            all_configs = {
                "exported": datetime.now().isoformat(),
                "llm_configs": [],
                "cat_configs": []
            }
            
            for config in self.list_llm_configs():
                filepath = Path(config["path"])
                with open(filepath, 'r') as f:
                    if filepath.suffix == ".yaml":
                        data = yaml.safe_load(f)
                    else:
                        data = json.load(f)
                all_configs["llm_configs"].append(data)
            
            for config in self.list_cat_configs():
                filepath = Path(config["path"])
                with open(filepath, 'r') as f:
                    if filepath.suffix == ".yaml":
                        data = yaml.safe_load(f)
                    else:
                        data = json.load(f)
                all_configs["cat_configs"].append(data)
            
            with open(output_path, 'w') as f:
                if output_path.suffix == ".yaml":
                    yaml.dump(all_configs, f, default_flow_style=False)
                else:
                    json.dump(all_configs, f, indent=2)
            
            return True
        except Exception as e:
            st.error(f"Error exporting configs: {e}")
            return False
