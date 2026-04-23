"""
Secure Multi-Party Computation (SMPC) Research and Education Project.

This package provides implementations of various SMPC protocols for research
and educational purposes, focusing on privacy-preserving computation techniques.
"""

__version__ = "0.1.0"
__author__ = "Security Research Team"

from .models.secret_sharing import SecretSharing
from .models.secure_aggregation import SecureAggregation
from .models.encrypted_inference import EncryptedInference
from .utils.config import Config
from .utils.logging import setup_logging

__all__ = [
    "SecretSharing",
    "SecureAggregation", 
    "EncryptedInference",
    "Config",
    "setup_logging",
]
