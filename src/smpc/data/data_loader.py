"""Data loading utilities for SMPC project."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from ..utils.logging import get_logger

logger = get_logger(__name__)


class SMPCDataset(Dataset):
    """Custom dataset class for SMPC data."""
    
    def __init__(
        self, 
        X: np.ndarray, 
        y: Optional[np.ndarray] = None,
        transform: Optional[callable] = None
    ) -> None:
        """Initialize dataset.
        
        Args:
            X: Input features
            y: Target labels (optional)
            transform: Optional transform to apply to data
        """
        self.X = X
        self.y = y
        self.transform = transform
        
        # Convert to tensors
        self.X_tensor = torch.FloatTensor(X)
        if y is not None:
            self.y_tensor = torch.LongTensor(y) if y.dtype == np.int64 else torch.FloatTensor(y)
        else:
            self.y_tensor = None
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Get item by index.
        
        Args:
            idx: Index of item to retrieve
            
        Returns:
            Tuple of (input, target) or (input, None) if no targets
        """
        x = self.X_tensor[idx]
        
        if self.transform:
            x = self.transform(x)
        
        if self.y_tensor is not None:
            y = self.y_tensor[idx]
            return x, y
        else:
            return x, None


class DataLoader:
    """Data loading utilities for SMPC project."""
    
    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> None:
        """Initialize data loader.
        
        Args:
            data_dir: Directory containing data files
            batch_size: Batch size for data loading
            shuffle: Whether to shuffle data
            num_workers: Number of worker processes
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized data loader: {data_dir}, batch_size={batch_size}")
    
    def create_dataloader(
        self, 
        dataset: SMPCDataset,
        batch_size: Optional[int] = None,
        shuffle: Optional[bool] = None
    ) -> torch.utils.data.DataLoader:
        """Create PyTorch DataLoader from dataset.
        
        Args:
            dataset: SMPC dataset
            batch_size: Batch size (uses self.batch_size if None)
            shuffle: Whether to shuffle (uses self.shuffle if None)
            
        Returns:
            PyTorch DataLoader
        """
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=shuffle if shuffle is not None else self.shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )
    
    def load_federated_data(
        self, 
        filepath: str
    ) -> Dict[str, Any]:
        """Load federated learning data.
        
        Args:
            filepath: Path to federated data file
            
        Returns:
            Dictionary containing federated data
        """
        import pickle
        
        full_path = self.data_dir / filepath
        
        if not full_path.exists():
            raise FileNotFoundError(f"Data file not found: {full_path}")
        
        with open(full_path, 'rb') as f:
            data = pickle.load(f)
        
        logger.info(f"Loaded federated data from {full_path}")
        return data
    
    def save_federated_data(
        self, 
        data: Dict[str, Any], 
        filepath: str
    ) -> None:
        """Save federated learning data.
        
        Args:
            data: Data to save
            filepath: Path to save file
        """
        import pickle
        
        full_path = self.data_dir / filepath
        
        # Ensure directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved federated data to {full_path}")
    
    def load_csv_data(
        self, 
        filepath: str,
        target_column: Optional[str] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load data from CSV file.
        
        Args:
            filepath: Path to CSV file
            target_column: Name of target column (optional)
            
        Returns:
            Tuple of (features, targets) or (features, None)
        """
        full_path = self.data_dir / filepath
        
        if not full_path.exists():
            raise FileNotFoundError(f"CSV file not found: {full_path}")
        
        df = pd.read_csv(full_path)
        
        if target_column:
            if target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found in CSV")
            
            X = df.drop(columns=[target_column]).values
            y = df[target_column].values
        else:
            X = df.values
            y = None
        
        logger.info(f"Loaded CSV data from {full_path}: {X.shape}")
        return X, y
    
    def save_csv_data(
        self, 
        X: np.ndarray, 
        filepath: str,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        target_name: str = "target"
    ) -> None:
        """Save data to CSV file.
        
        Args:
            X: Feature matrix
            y: Target vector (optional)
            filepath: Path to save file
            feature_names: Names of features (optional)
            target_name: Name of target column
        """
        full_path = self.data_dir / filepath
        
        # Ensure directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create DataFrame
        if feature_names:
            df = pd.DataFrame(X, columns=feature_names)
        else:
            df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        
        if y is not None:
            df[target_name] = y
        
        df.to_csv(full_path, index=False)
        logger.info(f"Saved CSV data to {full_path}: {df.shape}")
    
    def load_numpy_data(
        self, 
        filepath: str
    ) -> np.ndarray:
        """Load data from numpy file.
        
        Args:
            filepath: Path to numpy file
            
        Returns:
            Loaded numpy array
        """
        full_path = self.data_dir / filepath
        
        if not full_path.exists():
            raise FileNotFoundError(f"Numpy file not found: {full_path}")
        
        data = np.load(full_path)
        logger.info(f"Loaded numpy data from {full_path}: {data.shape}")
        return data
    
    def save_numpy_data(
        self, 
        data: np.ndarray, 
        filepath: str
    ) -> None:
        """Save data to numpy file.
        
        Args:
            data: Data to save
            filepath: Path to save file
        """
        full_path = self.data_dir / filepath
        
        # Ensure directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(full_path, data)
        logger.info(f"Saved numpy data to {full_path}: {data.shape}")
    
    def load_torch_data(
        self, 
        filepath: str
    ) -> torch.Tensor:
        """Load data from PyTorch file.
        
        Args:
            filepath: Path to PyTorch file
            
        Returns:
            Loaded PyTorch tensor
        """
        full_path = self.data_dir / filepath
        
        if not full_path.exists():
            raise FileNotFoundError(f"PyTorch file not found: {full_path}")
        
        data = torch.load(full_path)
        logger.info(f"Loaded PyTorch data from {full_path}: {data.shape}")
        return data
    
    def save_torch_data(
        self, 
        data: torch.Tensor, 
        filepath: str
    ) -> None:
        """Save data to PyTorch file.
        
        Args:
            data: Data to save
            filepath: Path to save file
        """
        full_path = self.data_dir / filepath
        
        # Ensure directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(data, full_path)
        logger.info(f"Saved PyTorch data to {full_path}: {data.shape}")
    
    def split_data(
        self, 
        X: np.ndarray, 
        y: Optional[np.ndarray] = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42
    ) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Split data into train/validation/test sets.
        
        Args:
            X: Feature matrix
            y: Target vector (optional)
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data
            test_ratio: Ratio of test data
            random_seed: Random seed for reproducibility
            
        Returns:
            Dictionary containing split data
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        np.random.seed(random_seed)
        n_samples = len(X)
        indices = np.random.permutation(n_samples)
        
        # Calculate split indices
        train_end = int(n_samples * train_ratio)
        val_end = train_end + int(n_samples * val_ratio)
        
        # Split indices
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        # Split data
        splits = {}
        splits["train"] = (X[train_indices], y[train_indices] if y is not None else None)
        splits["val"] = (X[val_indices], y[val_indices] if y is not None else None)
        splits["test"] = (X[test_indices], y[test_indices] if y is not None else None)
        
        logger.info(f"Split data: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")
        return splits
    
    def create_federated_dataloaders(
        self, 
        federated_data: Dict[str, Any],
        batch_size: Optional[int] = None
    ) -> Dict[int, torch.utils.data.DataLoader]:
        """Create DataLoaders for federated learning.
        
        Args:
            federated_data: Federated data dictionary
            batch_size: Batch size (uses self.batch_size if None)
            
        Returns:
            Dictionary of party ID to DataLoader mapping
        """
        dataloaders = {}
        
        for party_id, (X, y) in federated_data["party_data"].items():
            dataset = SMPCDataset(X, y)
            dataloader = self.create_dataloader(
                dataset, 
                batch_size=batch_size or self.batch_size
            )
            dataloaders[party_id] = dataloader
        
        logger.info(f"Created {len(dataloaders)} federated dataloaders")
        return dataloaders
