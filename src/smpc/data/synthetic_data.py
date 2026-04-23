"""Synthetic data generation for SMPC demonstrations."""

import random
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from ..utils.logging import get_logger

logger = get_logger(__name__)


class SyntheticDataGenerator:
    """Generate synthetic datasets for SMPC research and education."""
    
    def __init__(
        self,
        n_parties: int = 3,
        n_samples: int = 1000,
        feature_dim: int = 10,
        noise_level: float = 0.1,
        random_seed: int = 42
    ) -> None:
        """Initialize synthetic data generator.
        
        Args:
            n_parties: Number of parties for multi-party scenarios
            n_samples: Number of samples to generate
            feature_dim: Dimension of feature vectors
            noise_level: Level of noise to add to data
            random_seed: Random seed for reproducibility
        """
        self.n_parties = n_parties
        self.n_samples = n_samples
        self.feature_dim = feature_dim
        self.noise_level = noise_level
        self.random_seed = random_seed
        
        # Set random seeds for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        logger.info(f"Initialized synthetic data generator: {n_parties} parties, {n_samples} samples")
    
    def generate_federated_learning_data(
        self, 
        data_type: str = "classification",
        n_classes: int = 2,
        non_iid_ratio: float = 0.5
    ) -> Dict[str, Any]:
        """Generate federated learning dataset.
        
        Args:
            data_type: Type of data to generate ("classification" or "regression")
            n_classes: Number of classes for classification
            non_iid_ratio: Ratio of non-IID data distribution
            
        Returns:
            Dictionary containing federated dataset
        """
        if data_type == "classification":
            return self._generate_classification_data(n_classes, non_iid_ratio)
        elif data_type == "regression":
            return self._generate_regression_data(non_iid_ratio)
        else:
            raise ValueError(f"Unsupported data type: {data_type}")
    
    def _generate_classification_data(
        self, 
        n_classes: int, 
        non_iid_ratio: float
    ) -> Dict[str, Any]:
        """Generate classification dataset for federated learning."""
        # Generate global dataset
        X_global, y_global = self._generate_classification_samples(n_classes)
        
        # Split data among parties
        party_data = self._split_data_among_parties(
            X_global, y_global, non_iid_ratio
        )
        
        # Create metadata
        metadata = {
            "n_parties": self.n_parties,
            "n_samples": self.n_samples,
            "feature_dim": self.feature_dim,
            "n_classes": n_classes,
            "non_iid_ratio": non_iid_ratio,
            "data_type": "classification"
        }
        
        return {
            "party_data": party_data,
            "global_data": (X_global, y_global),
            "metadata": metadata
        }
    
    def _generate_regression_data(self, non_iid_ratio: float) -> Dict[str, Any]:
        """Generate regression dataset for federated learning."""
        # Generate global dataset
        X_global, y_global = self._generate_regression_samples()
        
        # Split data among parties
        party_data = self._split_data_among_parties(
            X_global, y_global, non_iid_ratio
        )
        
        # Create metadata
        metadata = {
            "n_parties": self.n_parties,
            "n_samples": self.n_samples,
            "feature_dim": self.feature_dim,
            "non_iid_ratio": non_iid_ratio,
            "data_type": "regression"
        }
        
        return {
            "party_data": party_data,
            "global_data": (X_global, y_global),
            "metadata": metadata
        }
    
    def _generate_classification_samples(
        self, 
        n_classes: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate classification samples."""
        # Generate features
        X = np.random.randn(self.n_samples, self.feature_dim)
        
        # Add noise
        X += np.random.normal(0, self.noise_level, X.shape)
        
        # Generate labels based on linear decision boundary
        weights = np.random.randn(self.feature_dim)
        # Ensure weights are not too large to avoid overflow
        weights = weights / np.linalg.norm(weights) * 0.1
        scores = X @ weights
        
        # Create class labels
        if n_classes == 2:
            y = (scores > 0).astype(int)
        else:
            # Multi-class classification
            thresholds = np.percentile(scores, np.linspace(0, 100, n_classes + 1))
            y = np.digitize(scores, thresholds) - 1
            y = np.clip(y, 0, n_classes - 1)
        
        return X, y
    
    def _generate_regression_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate regression samples."""
        # Generate features
        X = np.random.randn(self.n_samples, self.feature_dim)
        
        # Add noise
        X += np.random.normal(0, self.noise_level, X.shape)
        
        # Generate target values
        weights = np.random.randn(self.feature_dim)
        # Ensure weights are not too large to avoid overflow
        weights = weights / np.linalg.norm(weights) * 0.1
        y = X @ weights + np.random.normal(0, self.noise_level, self.n_samples)
        
        return X, y
    
    def _split_data_among_parties(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        non_iid_ratio: float
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Split data among parties with optional non-IID distribution."""
        party_data = {}
        
        if non_iid_ratio > 0:
            # Non-IID distribution: each party gets data from specific regions
            party_data = self._create_non_iid_split(X, y, non_iid_ratio)
        else:
            # IID distribution: random split
            party_data = self._create_iid_split(X, y)
        
        return party_data
    
    def _create_iid_split(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Create IID data split among parties."""
        party_data = {}
        
        # Randomly shuffle indices
        indices = np.random.permutation(len(X))
        
        # Split indices among parties
        party_size = len(X) // self.n_parties
        
        for i in range(self.n_parties):
            start_idx = i * party_size
            end_idx = start_idx + party_size if i < self.n_parties - 1 else len(X)
            
            party_indices = indices[start_idx:end_idx]
            party_data[i] = (X[party_indices], y[party_indices])
        
        return party_data
    
    def _create_non_iid_split(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        non_iid_ratio: float
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Create non-IID data split among parties."""
        party_data = {}
        
        # Sort data by first feature to create regions
        sorted_indices = np.argsort(X[:, 0])
        
        # Calculate split sizes
        iid_size = int(len(X) * (1 - non_iid_ratio))
        non_iid_size = len(X) - iid_size
        
        # IID portion: random split
        iid_indices = sorted_indices[:iid_size]
        iid_indices = np.random.permutation(iid_indices)
        
        # Non-IID portion: region-based split
        non_iid_indices = sorted_indices[iid_size:]
        
        # Split IID data
        iid_party_size = iid_size // self.n_parties
        for i in range(self.n_parties):
            start_idx = i * iid_party_size
            end_idx = start_idx + iid_party_size if i < self.n_parties - 1 else iid_size
            
            party_indices = iid_indices[start_idx:end_idx]
            party_data[i] = (X[party_indices], y[party_indices])
        
        # Add non-IID data to each party
        non_iid_party_size = non_iid_size // self.n_parties
        for i in range(self.n_parties):
            start_idx = i * non_iid_party_size
            end_idx = start_idx + non_iid_party_size if i < self.n_parties - 1 else non_iid_size
            
            non_iid_indices_party = non_iid_indices[start_idx:end_idx]
            
            # Combine with existing data
            existing_X, existing_y = party_data[i]
            new_X = np.vstack([existing_X, X[non_iid_indices_party]])
            new_y = np.concatenate([existing_y, y[non_iid_indices_party]])
            
            party_data[i] = (new_X, new_y)
        
        return party_data
    
    def generate_secret_sharing_data(
        self, 
        n_secrets: int = 100,
        secret_range: Tuple[int, int] = (0, 1000)
    ) -> Dict[str, Any]:
        """Generate data for secret sharing demonstrations.
        
        Args:
            n_secrets: Number of secrets to generate
            secret_range: Range of secret values
            
        Returns:
            Dictionary containing secret sharing data
        """
        # Generate random secrets
        secrets = np.random.randint(
            secret_range[0], secret_range[1], size=n_secrets
        )
        
        # Create metadata
        metadata = {
            "n_secrets": n_secrets,
            "secret_range": secret_range,
            "n_parties": self.n_parties
        }
        
        return {
            "secrets": secrets,
            "metadata": metadata
        }
    
    def generate_encrypted_inference_data(
        self, 
        model_input_size: int = 784,
        n_test_samples: int = 100
    ) -> Dict[str, Any]:
        """Generate data for encrypted inference demonstrations.
        
        Args:
            model_input_size: Size of model input
            n_test_samples: Number of test samples
            
        Returns:
            Dictionary containing encrypted inference data
        """
        # Generate test inputs
        test_inputs = np.random.randn(n_test_samples, model_input_size)
        
        # Add noise
        test_inputs += np.random.normal(0, self.noise_level, test_inputs.shape)
        
        # Create metadata
        metadata = {
            "model_input_size": model_input_size,
            "n_test_samples": n_test_samples,
            "noise_level": self.noise_level
        }
        
        return {
            "test_inputs": test_inputs,
            "metadata": metadata
        }
    
    def generate_privacy_utility_data(
        self, 
        noise_levels: List[float],
        n_samples_per_level: int = 100
    ) -> Dict[str, Any]:
        """Generate data for privacy-utility tradeoff analysis.
        
        Args:
            noise_levels: List of noise levels to test
            n_samples_per_level: Number of samples per noise level
            
        Returns:
            Dictionary containing privacy-utility data
        """
        privacy_metrics = []
        utility_metrics = []
        
        for noise_level in noise_levels:
            # Generate data with specific noise level
            X = np.random.randn(n_samples_per_level, self.feature_dim)
            X += np.random.normal(0, noise_level, X.shape)
            
            # Calculate privacy metric (simplified)
            privacy_metric = 1.0 / (1.0 + noise_level)
            privacy_metrics.append(privacy_metric)
            
            # Calculate utility metric (simplified)
            utility_metric = 1.0 / (1.0 + noise_level * 2)
            utility_metrics.append(utility_metric)
        
        # Create metadata
        metadata = {
            "noise_levels": noise_levels,
            "n_samples_per_level": n_samples_per_level,
            "feature_dim": self.feature_dim
        }
        
        return {
            "noise_levels": noise_levels,
            "privacy_metrics": privacy_metrics,
            "utility_metrics": utility_metrics,
            "metadata": metadata
        }
    
    def save_data(self, data: Dict[str, Any], filepath: str) -> None:
        """Save generated data to file.
        
        Args:
            data: Data dictionary to save
            filepath: Path to save file
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved data to {filepath}")
    
    def load_data(self, filepath: str) -> Dict[str, Any]:
        """Load data from file.
        
        Args:
            filepath: Path to data file
            
        Returns:
            Loaded data dictionary
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        logger.info(f"Loaded data from {filepath}")
        return data
