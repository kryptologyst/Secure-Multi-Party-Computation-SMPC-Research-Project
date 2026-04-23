"""Tests for encrypted inference implementation."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from src.smpc.models.encrypted_inference import EncryptedInference


class TestEncryptedInference:
    """Test cases for EncryptedInference class."""
    
    def test_initialization(self):
        """Test encrypted inference initialization."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        assert ei.poly_modulus_degree == 8192
        assert ei.coeff_mod_bit_sizes == [40, 21, 21, 21, 21, 21, 21, 40]
    
    def test_encrypt_tensor(self):
        """Test tensor encryption."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        tensor = torch.randn(100)
        
        encrypted = ei._encrypt_tensor(tensor)
        
        assert isinstance(encrypted, torch.Tensor)
        assert encrypted.shape[0] == ei.poly_modulus_degree
    
    def test_decrypt_tensor(self):
        """Test tensor decryption."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        tensor = torch.randn(100)
        
        encrypted = ei._encrypt_tensor(tensor)
        decrypted = ei._decrypt_tensor(encrypted)
        
        assert isinstance(decrypted, torch.Tensor)
        assert decrypted.shape[0] == ei.poly_modulus_degree
    
    def test_homomorphic_add(self):
        """Test homomorphic addition."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        a = torch.randn(100)
        b = torch.randn(100)
        
        encrypted_a = ei._encrypt_tensor(a)
        encrypted_b = ei._encrypt_tensor(b)
        
        result = ei._homomorphic_add(encrypted_a, encrypted_b)
        
        assert isinstance(result, torch.Tensor)
        assert result.shape == encrypted_a.shape
    
    def test_homomorphic_multiply(self):
        """Test homomorphic multiplication."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        a = torch.randn(100)
        b = torch.randn(100)
        
        encrypted_a = ei._encrypt_tensor(a)
        encrypted_b = ei._encrypt_tensor(b)
        
        result = ei._homomorphic_multiply(encrypted_a, encrypted_b)
        
        assert isinstance(result, torch.Tensor)
        assert result.shape == encrypted_a.shape
    
    def test_encrypt_model_weights(self):
        """Test model weight encryption."""
        # Create a simple model
        model = nn.Sequential(
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 10)
        )
        
        ei = EncryptedInference(poly_modulus_degree=8192)
        encrypted_weights = ei.encrypt_model_weights(model)
        
        assert isinstance(encrypted_weights, dict)
        assert len(encrypted_weights) > 0
        
        for name, weight in encrypted_weights.items():
            assert isinstance(weight, torch.Tensor)
    
    def test_perform_encrypted_inference(self):
        """Test encrypted inference pipeline."""
        # Create a simple model
        model = nn.Sequential(
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 10)
        )
        
        ei = EncryptedInference(model=model, poly_modulus_degree=8192)
        input_data = torch.randn(100)
        
        results = ei.perform_encrypted_inference(input_data)
        
        assert "encrypted_input" in results
        assert "encrypted_output" in results
        assert "decrypted_output" in results
        assert "inference_time" in results
        assert "communication_cost" in results
        assert results["inference_time"] > 0
        assert results["communication_cost"]["total_bytes"] > 0
    
    def test_benchmark_encryption_performance(self):
        """Test encryption performance benchmarking."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        input_sizes = [100, 1000]
        n_iterations = 5
        
        results = ei.benchmark_encryption_performance(input_sizes, n_iterations)
        
        assert "input_sizes" in results
        assert "encryption_times" in results
        assert "decryption_times" in results
        assert "n_iterations" in results
        assert len(results["encryption_times"]) == len(input_sizes)
        assert len(results["decryption_times"]) == len(input_sizes)
        assert results["n_iterations"] == n_iterations
    
    def test_estimate_inference_time(self):
        """Test inference time estimation."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        encrypted_input = torch.randn(100)
        encrypted_weights = {"weight1": torch.randn(100, 50), "weight2": torch.randn(50, 10)}
        
        time_estimate = ei._estimate_inference_time(encrypted_input, encrypted_weights)
        
        assert isinstance(time_estimate, float)
        assert time_estimate > 0
    
    def test_calculate_communication_cost(self):
        """Test communication cost calculation."""
        ei = EncryptedInference(poly_modulus_degree=8192)
        encrypted_input = torch.randn(100)
        encrypted_output = torch.randn(10)
        
        cost = ei._calculate_communication_cost(encrypted_input, encrypted_output)
        
        assert "input_bytes" in cost
        assert "output_bytes" in cost
        assert "total_bytes" in cost
        assert cost["total_bytes"] > 0
    
    def test_deterministic_seeding(self):
        """Test deterministic behavior with same seed."""
        ei1 = EncryptedInference(poly_modulus_degree=8192, random_seed=42)
        ei2 = EncryptedInference(poly_modulus_degree=8192, random_seed=42)
        
        tensor = torch.randn(100)
        
        encrypted1 = ei1._encrypt_tensor(tensor)
        encrypted2 = ei2._encrypt_tensor(tensor)
        
        # Check that encryption produces tensors of the same shape
        assert encrypted1.shape == encrypted2.shape
        assert encrypted1.shape[0] == ei1.poly_modulus_degree
