"""Metrics calculation for SMPC evaluation."""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, mean_squared_error,
    mean_absolute_error, r2_score
)
from ..utils.logging import get_logger

logger = get_logger(__name__)


class MetricsCalculator:
    """Calculate various metrics for SMPC evaluation."""
    
    def __init__(self, random_seed: int = 42) -> None:
        """Initialize metrics calculator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        logger.info("Initialized metrics calculator")
    
    def calculate_classification_metrics(
        self, 
        y_true: Union[np.ndarray, torch.Tensor],
        y_pred: Union[np.ndarray, torch.Tensor],
        y_prob: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> Dict[str, float]:
        """Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)
            
        Returns:
            Dictionary of classification metrics
        """
        # Convert to numpy if needed
        y_true = self._to_numpy(y_true)
        y_pred = self._to_numpy(y_pred)
        y_prob = self._to_numpy(y_prob) if y_prob is not None else None
        
        metrics = {}
        
        # Basic classification metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["f1_score"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        
        # ROC AUC and PR AUC (if probabilities available)
        if y_prob is not None:
            try:
                if len(np.unique(y_true)) == 2:  # Binary classification
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
                    metrics["pr_auc"] = average_precision_score(y_true, y_prob)
                else:  # Multi-class classification
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
                    metrics["pr_auc"] = average_precision_score(y_true, y_prob, average="weighted")
            except Exception as e:
                logger.warning(f"Could not calculate AUC metrics: {e}")
                metrics["roc_auc"] = 0.0
                metrics["pr_auc"] = 0.0
        
        # Confusion matrix metrics
        confusion_matrix = self._calculate_confusion_matrix(y_true, y_pred)
        metrics["confusion_matrix"] = confusion_matrix.tolist()
        
        # Per-class metrics
        unique_classes = np.unique(y_true)
        if len(unique_classes) > 2:
            per_class_metrics = {}
            for class_label in unique_classes:
                class_mask = y_true == class_label
                if np.sum(class_mask) > 0:
                    per_class_metrics[f"precision_class_{class_label}"] = precision_score(
                        y_true, y_pred, labels=[class_label], average="binary", zero_division=0
                    )
                    per_class_metrics[f"recall_class_{class_label}"] = recall_score(
                        y_true, y_pred, labels=[class_label], average="binary", zero_division=0
                    )
                    per_class_metrics[f"f1_class_{class_label}"] = f1_score(
                        y_true, y_pred, labels=[class_label], average="binary", zero_division=0
                    )
            
            metrics.update(per_class_metrics)
        
        logger.debug(f"Calculated classification metrics: {len(metrics)} metrics")
        return metrics
    
    def calculate_regression_metrics(
        self, 
        y_true: Union[np.ndarray, torch.Tensor],
        y_pred: Union[np.ndarray, torch.Tensor]
    ) -> Dict[str, float]:
        """Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of regression metrics
        """
        # Convert to numpy if needed
        y_true = self._to_numpy(y_true)
        y_pred = self._to_numpy(y_pred)
        
        metrics = {}
        
        # Basic regression metrics
        metrics["mse"] = mean_squared_error(y_true, y_pred)
        metrics["rmse"] = np.sqrt(metrics["mse"])
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["r2_score"] = r2_score(y_true, y_pred)
        
        # Additional metrics
        metrics["mape"] = self._calculate_mape(y_true, y_pred)
        metrics["smape"] = self._calculate_smape(y_true, y_pred)
        
        # Residual analysis
        residuals = y_true - y_pred
        metrics["residual_mean"] = np.mean(residuals)
        metrics["residual_std"] = np.std(residuals)
        
        logger.debug(f"Calculated regression metrics: {len(metrics)} metrics")
        return metrics
    
    def calculate_privacy_metrics(
        self, 
        original_data: Union[np.ndarray, torch.Tensor],
        private_data: Union[np.ndarray, torch.Tensor],
        epsilon: float,
        delta: float
    ) -> Dict[str, float]:
        """Calculate privacy metrics.
        
        Args:
            original_data: Original data
            private_data: Privacy-preserving data
            epsilon: Privacy parameter (epsilon)
            delta: Privacy parameter (delta)
            
        Returns:
            Dictionary of privacy metrics
        """
        # Convert to numpy if needed
        original_data = self._to_numpy(original_data)
        private_data = self._to_numpy(private_data)
        
        metrics = {}
        
        # Privacy budget
        metrics["epsilon"] = epsilon
        metrics["delta"] = delta
        
        # Data utility metrics
        metrics["mse"] = mean_squared_error(original_data, private_data)
        metrics["mae"] = mean_absolute_error(original_data, private_data)
        
        # Correlation preservation
        if original_data.ndim == 1 and private_data.ndim == 1:
            correlation = np.corrcoef(original_data, private_data)[0, 1]
            metrics["correlation"] = correlation if not np.isnan(correlation) else 0.0
        
        # Information loss
        metrics["information_loss"] = self._calculate_information_loss(original_data, private_data)
        
        # Privacy-utility tradeoff
        metrics["privacy_utility_ratio"] = epsilon / (1.0 + metrics["mse"])
        
        logger.debug(f"Calculated privacy metrics: {len(metrics)} metrics")
        return metrics
    
    def calculate_communication_metrics(
        self, 
        n_parties: int,
        data_size: int,
        rounds: int,
        bytes_per_round: int
    ) -> Dict[str, Any]:
        """Calculate communication metrics.
        
        Args:
            n_parties: Number of parties
            data_size: Size of data per party
            rounds: Number of communication rounds
            bytes_per_round: Bytes transmitted per round
            
        Returns:
            Dictionary of communication metrics
        """
        metrics = {}
        
        # Total communication
        total_bytes = rounds * bytes_per_round
        metrics["total_bytes"] = total_bytes
        metrics["total_mb"] = total_bytes / (1024 * 1024)
        metrics["total_gb"] = total_bytes / (1024 * 1024 * 1024)
        
        # Per-party communication
        metrics["bytes_per_party"] = total_bytes / n_parties
        metrics["mb_per_party"] = metrics["bytes_per_party"] / (1024 * 1024)
        
        # Communication efficiency
        metrics["communication_efficiency"] = data_size / total_bytes if total_bytes > 0 else 0
        metrics["rounds"] = rounds
        metrics["n_parties"] = n_parties
        
        # Bandwidth requirements (assuming 1 second per round)
        metrics["bandwidth_mbps"] = (bytes_per_round * 8) / (1024 * 1024)  # Convert to Mbps
        
        logger.debug(f"Calculated communication metrics: {len(metrics)} metrics")
        return metrics
    
    def calculate_computational_metrics(
        self, 
        computation_times: List[float],
        memory_usage: List[float],
        cpu_usage: List[float]
    ) -> Dict[str, float]:
        """Calculate computational performance metrics.
        
        Args:
            computation_times: List of computation times
            memory_usage: List of memory usage values
            cpu_usage: List of CPU usage values
            
        Returns:
            Dictionary of computational metrics
        """
        metrics = {}
        
        # Time metrics
        metrics["avg_computation_time"] = np.mean(computation_times)
        metrics["std_computation_time"] = np.std(computation_times)
        metrics["min_computation_time"] = np.min(computation_times)
        metrics["max_computation_time"] = np.max(computation_times)
        
        # Memory metrics
        metrics["avg_memory_usage"] = np.mean(memory_usage)
        metrics["std_memory_usage"] = np.std(memory_usage)
        metrics["max_memory_usage"] = np.max(memory_usage)
        
        # CPU metrics
        metrics["avg_cpu_usage"] = np.mean(cpu_usage)
        metrics["std_cpu_usage"] = np.std(cpu_usage)
        metrics["max_cpu_usage"] = np.max(cpu_usage)
        
        # Efficiency metrics
        metrics["throughput"] = 1.0 / metrics["avg_computation_time"] if metrics["avg_computation_time"] > 0 else 0
        metrics["memory_efficiency"] = metrics["avg_memory_usage"] / metrics["max_memory_usage"] if metrics["max_memory_usage"] > 0 else 0
        
        logger.debug(f"Calculated computational metrics: {len(metrics)} metrics")
        return metrics
    
    def calculate_federated_metrics(
        self, 
        party_metrics: Dict[int, Dict[str, float]],
        global_metrics: Dict[str, float]
    ) -> Dict[str, Any]:
        """Calculate federated learning specific metrics.
        
        Args:
            party_metrics: Metrics for each party
            global_metrics: Global metrics
            
        Returns:
            Dictionary of federated metrics
        """
        metrics = {}
        
        # Party-level analysis
        party_accuracies = [party_metrics[party_id].get("accuracy", 0) for party_id in party_metrics]
        party_losses = [party_metrics[party_id].get("loss", 0) for party_id in party_metrics]
        
        metrics["party_accuracy_mean"] = np.mean(party_accuracies)
        metrics["party_accuracy_std"] = np.std(party_accuracies)
        metrics["party_loss_mean"] = np.mean(party_losses)
        metrics["party_loss_std"] = np.std(party_losses)
        
        # Global vs local comparison
        global_accuracy = global_metrics.get("accuracy", 0)
        metrics["accuracy_gap"] = global_accuracy - metrics["party_accuracy_mean"]
        metrics["accuracy_consistency"] = 1.0 - metrics["party_accuracy_std"]
        
        # Fairness metrics
        metrics["fairness_score"] = self._calculate_fairness_score(party_accuracies)
        metrics["participation_ratio"] = len(party_metrics) / len(party_metrics)  # All parties participated
        
        # Convergence metrics
        metrics["convergence_rate"] = self._calculate_convergence_rate(party_losses)
        
        logger.debug(f"Calculated federated metrics: {len(metrics)} metrics")
        return metrics
    
    def _to_numpy(self, data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Convert data to numpy array.
        
        Args:
            data: Input data
            
        Returns:
            Numpy array
        """
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        elif isinstance(data, np.ndarray):
            return data
        else:
            return np.array(data)
    
    def _calculate_confusion_matrix(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> np.ndarray:
        """Calculate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix
        """
        from sklearn.metrics import confusion_matrix
        return confusion_matrix(y_true, y_pred)
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAPE value
        """
        mask = y_true != 0
        if np.sum(mask) == 0:
            return 0.0
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            SMAPE value
        """
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denominator != 0
        
        if np.sum(mask) == 0:
            return 0.0
        
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    def _calculate_information_loss(
        self, 
        original_data: np.ndarray, 
        private_data: np.ndarray
    ) -> float:
        """Calculate information loss between original and private data.
        
        Args:
            original_data: Original data
            private_data: Privacy-preserving data
            
        Returns:
            Information loss value
        """
        # Simplified information loss calculation
        mse = mean_squared_error(original_data, private_data)
        original_var = np.var(original_data)
        
        if original_var == 0:
            return 0.0
        
        return mse / original_var
    
    def _calculate_fairness_score(self, accuracies: List[float]) -> float:
        """Calculate fairness score based on accuracy distribution.
        
        Args:
            accuracies: List of accuracies
            
        Returns:
            Fairness score (higher is better)
        """
        if len(accuracies) == 0:
            return 0.0
        
        # Calculate coefficient of variation (lower is better)
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        
        if mean_acc == 0:
            return 0.0
        
        cv = std_acc / mean_acc
        return 1.0 / (1.0 + cv)  # Convert to fairness score
    
    def _calculate_convergence_rate(self, losses: List[float]) -> float:
        """Calculate convergence rate based on loss values.
        
        Args:
            losses: List of loss values
            
        Returns:
            Convergence rate
        """
        if len(losses) < 2:
            return 0.0
        
        # Calculate rate of change
        loss_changes = np.diff(losses)
        avg_change = np.mean(np.abs(loss_changes))
        
        # Higher change rate indicates faster convergence
        return avg_change
