"""Configuration management for SMPC project."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from omegaconf import OmegaConf


class Config:
    """Configuration manager for SMPC project."""
    
    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize configuration.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        self.config_path = config_path or self._get_default_config_path()
        self.config = self._load_config()
        
    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        project_root = Path(__file__).parent.parent.parent.parent
        return str(project_root / "configs" / "default.yaml")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file."""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                if self.config_path.endswith('.yaml') or self.config_path.endswith('.yml'):
                    return yaml.safe_load(f)
                else:
                    return OmegaConf.load(f)
        else:
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "project": {
                "name": "Secure Multi-Party Computation",
                "version": "0.1.0",
                "description": "SMPC research and education project"
            },
            "data": {
                "synthetic": {
                    "n_parties": 3,
                    "n_samples": 1000,
                    "feature_dim": 10,
                    "noise_level": 0.1
                },
                "paths": {
                    "raw": "data/raw",
                    "processed": "data/processed",
                    "external": "data/external"
                }
            },
            "models": {
                "secret_sharing": {
                    "threshold": 2,
                    "n_shares": 3,
                    "field_size": 2**31 - 1
                },
                "secure_aggregation": {
                    "batch_size": 32,
                    "max_grad_norm": 1.0,
                    "noise_multiplier": 1.1
                },
                "encrypted_inference": {
                    "poly_modulus_degree": 8192,
                    "coeff_mod_bit_sizes": [40, 21, 21, 21, 21, 21, 21, 40]
                }
            },
            "training": {
                "epochs": 100,
                "learning_rate": 0.001,
                "batch_size": 32,
                "validation_split": 0.2,
                "random_seed": 42
            },
            "evaluation": {
                "metrics": ["accuracy", "privacy_budget", "communication_cost"],
                "cross_validation_folds": 5
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "file": "logs/smpc.log"
            },
            "device": {
                "prefer_cuda": True,
                "prefer_mps": True,
                "fallback_cpu": True
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None) -> None:
        """Save configuration to file.
        
        Args:
            path: Path to save configuration. If None, uses current config_path.
        """
        save_path = path or self.config_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.
        
        Returns:
            Configuration as dictionary
        """
        return self.config.copy()
