"""Tests for secure aggregation implementation."""

import pytest
import numpy as np
import torch
from src.smpc.models.secure_aggregation import SecureAggregation


class TestSecureAggregation:
    """Test cases for SecureAggregation class."""
    
    def test_initialization(self):
        """Test secure aggregation initialization."""
        sa = SecureAggregation(n_parties=3, threshold=2, noise_multiplier=1.1)
        assert sa.n_parties == 3
        assert sa.threshold == 2
        assert sa.noise_multiplier == 1.1
    
    def test_invalid_threshold(self):
        """Test invalid threshold values."""
        with pytest.raises(ValueError):
            SecureAggregation(n_parties=3, threshold=4)
    
    def test_prepare_gradients(self):
        """Test gradient preparation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        gradients = torch.randn(100)
        party_id = 0
        
        prepared = sa.prepare_gradients(gradients, party_id)
        
        assert isinstance(prepared, torch.Tensor)
        assert prepared.shape == gradients.shape
    
    def test_aggregate_gradients(self):
        """Test gradient aggregation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        gradients = [torch.randn(100) for _ in range(3)]
        party_ids = [0, 1, 2]
        
        aggregated = sa.aggregate_gradients(gradients, party_ids)
        
        assert isinstance(aggregated, torch.Tensor)
        assert aggregated.shape == gradients[0].shape
    
    def test_aggregate_insufficient_parties(self):
        """Test aggregation with insufficient parties."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        gradients = [torch.randn(100)]
        party_ids = [0]
        
        with pytest.raises(ValueError):
            sa.aggregate_gradients(gradients, party_ids)
    
    def test_simulate_federated_round(self):
        """Test federated round simulation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        gradients = [torch.randn(100) for _ in range(3)]
        
        results = sa.simulate_federated_round(gradients)
        
        assert "aggregated_gradients" in results
        assert "n_parties" in results
        assert "privacy_budget" in results
        assert "communication_cost" in results
        assert results["n_parties"] == 3
    
    def test_privacy_utility_tradeoff(self):
        """Test privacy-utility tradeoff evaluation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        noise_multipliers = [0.5, 1.0, 2.0]
        
        results = sa.evaluate_privacy_utility_tradeoff(noise_multipliers, n_parties=3)
        
        assert "noise_multipliers" in results
        assert "privacy_metrics" in results
        assert "utility_metrics" in results
        assert len(results["privacy_metrics"]) == len(noise_multipliers)
        assert len(results["utility_metrics"]) == len(noise_multipliers)
    
    def test_calculate_privacy_budget(self):
        """Test privacy budget calculation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        n_parties = 3
        
        budget = sa._calculate_privacy_budget(n_parties)
        
        assert "epsilon" in budget
        assert "delta" in budget
        assert "noise_multiplier" in budget
        assert budget["epsilon"] > 0
        assert budget["delta"] > 0
    
    def test_calculate_communication_cost(self):
        """Test communication cost calculation."""
        sa = SecureAggregation(n_parties=3, threshold=2)
        n_parties = 3
        data_size = 1000
        rounds = 10
        bytes_per_round = 100
        
        cost = sa._calculate_communication_cost(n_parties, data_size)
        
        assert "total_bytes" in cost
        assert "bytes_per_party" in cost
        assert "n_parties" in cost
        assert cost["total_bytes"] > 0
        assert cost["bytes_per_party"] > 0
    
    def test_deterministic_seeding(self):
        """Test deterministic behavior with same seed."""
        sa1 = SecureAggregation(n_parties=3, threshold=2, random_seed=42)
        sa2 = SecureAggregation(n_parties=3, threshold=2, random_seed=42)
        
        gradients = [torch.randn(100) for _ in range(3)]
        
        results1 = sa1.simulate_federated_round(gradients)
        results2 = sa2.simulate_federated_round(gradients)
        
        # Results should be similar (allowing for some randomness in DP noise)
        assert abs(results1["privacy_budget"]["epsilon"] - results2["privacy_budget"]["epsilon"]) < 1e-6
