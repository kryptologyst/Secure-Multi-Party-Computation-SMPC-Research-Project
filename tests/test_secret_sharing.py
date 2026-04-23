"""Tests for secret sharing implementation."""

import pytest
import numpy as np
from src.smpc.models.secret_sharing import SecretSharing


class TestSecretSharing:
    """Test cases for SecretSharing class."""
    
    def test_initialization(self):
        """Test secret sharing initialization."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        assert ss.threshold == 2
        assert ss.n_shares == 3
        assert ss.field_size == 1000
    
    def test_invalid_threshold(self):
        """Test invalid threshold values."""
        with pytest.raises(ValueError):
            SecretSharing(threshold=1, n_shares=3)
        
        with pytest.raises(ValueError):
            SecretSharing(threshold=4, n_shares=3)
    
    def test_share_secret(self):
        """Test secret sharing."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secret = 42
        
        shares = ss.share_secret(secret)
        
        assert len(shares) == 3
        for x, y in shares:
            assert isinstance(x, int)
            assert isinstance(y, int)
            assert 0 <= y < ss.field_size
    
    def test_reconstruct_secret(self):
        """Test secret reconstruction."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secret = 42
        
        shares = ss.share_secret(secret)
        reconstructed = ss.reconstruct_secret(shares)
        
        assert reconstructed == secret
    
    def test_reconstruct_with_insufficient_shares(self):
        """Test reconstruction with insufficient shares."""
        ss = SecretSharing(threshold=3, n_shares=5, field_size=1000)
        secret = 42
        
        shares = ss.share_secret(secret)
        
        with pytest.raises(ValueError):
            ss.reconstruct_secret(shares[:2])  # Only 2 shares, need 3
    
    def test_verify_shares(self):
        """Test share verification."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secret = 42
        
        shares = ss.share_secret(secret)
        assert ss.verify_shares(shares) == True
        
        # Test with insufficient shares
        assert ss.verify_shares(shares[:1]) == False
    
    def test_add_shares(self):
        """Test homomorphic addition of shares."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secret1 = 30
        secret2 = 25
        
        shares1 = ss.share_secret(secret1)
        shares2 = ss.share_secret(secret2)
        
        sum_shares = ss.add_shares(shares1, shares2)
        sum_secret = ss.reconstruct_secret(sum_shares)
        
        assert sum_secret == (secret1 + secret2) % ss.field_size
    
    def test_multiply_by_constant(self):
        """Test multiplication by constant."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secret = 42
        constant = 3
        
        shares = ss.share_secret(secret)
        multiplied_shares = ss.multiply_by_constant(shares, constant)
        result = ss.reconstruct_secret(multiplied_shares)
        
        assert result == (secret * constant) % ss.field_size
    
    def test_list_secrets(self):
        """Test sharing multiple secrets."""
        ss = SecretSharing(threshold=2, n_shares=3, field_size=1000)
        secrets = [30, 45, 25]
        
        shares_list = ss.share_secret(secrets)
        
        assert len(shares_list) == len(secrets)
        for shares in shares_list:
            assert len(shares) == 3
    
    def test_deterministic_seeding(self):
        """Test deterministic behavior with same seed."""
        ss1 = SecretSharing(threshold=2, n_shares=3, field_size=1000, random_seed=42)
        ss2 = SecretSharing(threshold=2, n_shares=3, field_size=1000, random_seed=42)
        
        secret = 42
        shares1 = ss1.share_secret(secret)
        shares2 = ss2.share_secret(secret)
        
        # Check that reconstruction works the same
        reconstructed1 = ss1.reconstruct_secret(shares1)
        reconstructed2 = ss2.reconstruct_secret(shares2)
        
        assert reconstructed1 == reconstructed2 == secret
