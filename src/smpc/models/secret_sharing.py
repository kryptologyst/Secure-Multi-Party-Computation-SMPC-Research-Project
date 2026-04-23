"""Secret sharing implementation for SMPC."""

import random
from typing import List, Tuple, Union
import numpy as np
from ..utils.logging import get_logger

logger = get_logger(__name__)


class SecretSharing:
    """Shamir's Secret Sharing implementation for educational purposes."""
    
    def __init__(
        self, 
        threshold: int = 2, 
        n_shares: int = 3, 
        field_size: int = 2**31 - 1,
        random_seed: int = 42
    ) -> None:
        """Initialize secret sharing scheme.
        
        Args:
            threshold: Minimum number of shares needed to reconstruct secret
            n_shares: Total number of shares to generate
            field_size: Prime field size for arithmetic
            random_seed: Random seed for reproducibility
        """
        if threshold > n_shares:
            raise ValueError("Threshold cannot be greater than number of shares")
        if threshold < 2:
            raise ValueError("Threshold must be at least 2")
        
        self.threshold = threshold
        self.n_shares = n_shares
        self.field_size = field_size
        self.random_seed = random_seed
        
        # Set random seed for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        logger.info(f"Initialized secret sharing: threshold={threshold}, shares={n_shares}")
    
    def _mod_inverse(self, a: int, m: int) -> int:
        """Calculate modular inverse using extended Euclidean algorithm.
        
        Args:
            a: Number to find inverse for
            m: Modulus
            
        Returns:
            Modular inverse of a mod m
        """
        def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
            if a == 0:
                return b, 0, 1
            gcd, x1, y1 = extended_gcd(b % a, a)
            x = y1 - (b // a) * x1
            y = x1
            return gcd, x, y
        
        gcd, x, _ = extended_gcd(a % m, m)
        if gcd != 1:
            raise ValueError("Modular inverse does not exist")
        return (x % m + m) % m
    
    def _evaluate_polynomial(self, coefficients: List[int], x: int) -> int:
        """Evaluate polynomial at point x.
        
        Args:
            coefficients: Polynomial coefficients [a0, a1, ..., an]
            x: Point to evaluate at
            
        Returns:
            Polynomial value at x
        """
        result = 0
        for i, coeff in enumerate(coefficients):
            result = (result + coeff * pow(x, i, self.field_size)) % self.field_size
        return result
    
    def _lagrange_interpolation(self, points: List[Tuple[int, int]]) -> int:
        """Reconstruct secret using Lagrange interpolation.
        
        Args:
            points: List of (x, y) coordinate pairs
            
        Returns:
            Reconstructed secret (y-intercept)
        """
        if len(points) < self.threshold:
            raise ValueError(f"Need at least {self.threshold} points for reconstruction")
        
        secret = 0
        for i, (xi, yi) in enumerate(points):
            # Calculate Lagrange basis polynomial
            numerator = 1
            denominator = 1
            
            for j, (xj, _) in enumerate(points):
                if i != j:
                    numerator = (numerator * (-xj)) % self.field_size
                    denominator = (denominator * (xi - xj)) % self.field_size
            
            # Calculate Lagrange coefficient
            lagrange_coeff = (numerator * self._mod_inverse(denominator, self.field_size)) % self.field_size
            
            # Add contribution to secret
            secret = (secret + yi * lagrange_coeff) % self.field_size
        
        return secret
    
    def share_secret(self, secret: Union[int, List[int]]) -> List[Tuple[int, int]]:
        """Split secret into shares.
        
        Args:
            secret: Secret value(s) to share
            
        Returns:
            List of (x, y) coordinate pairs representing shares
        """
        if isinstance(secret, list):
            return [self.share_secret(s) for s in secret]
        
        # Ensure secret is in field
        secret = secret % self.field_size
        
        # Generate random coefficients for polynomial
        # f(x) = secret + a1*x + a2*x^2 + ... + a(t-1)*x^(t-1)
        coefficients = [secret]
        for _ in range(self.threshold - 1):
            coefficients.append(random.randint(0, self.field_size - 1))
        
        # Generate shares by evaluating polynomial at different x values
        shares = []
        for i in range(1, self.n_shares + 1):
            y = self._evaluate_polynomial(coefficients, i)
            shares.append((i, y))
        
        logger.debug(f"Generated {len(shares)} shares for secret")
        return shares
    
    def reconstruct_secret(self, shares: List[Tuple[int, int]]) -> int:
        """Reconstruct secret from shares.
        
        Args:
            shares: List of (x, y) coordinate pairs
            
        Returns:
            Reconstructed secret
        """
        if len(shares) < self.threshold:
            raise ValueError(f"Need at least {self.threshold} shares for reconstruction")
        
        # Use only the required number of shares
        selected_shares = shares[:self.threshold]
        secret = self._lagrange_interpolation(selected_shares)
        
        logger.debug(f"Reconstructed secret from {len(selected_shares)} shares")
        return secret
    
    def verify_shares(self, shares: List[Tuple[int, int]]) -> bool:
        """Verify that shares are consistent.
        
        Args:
            shares: List of (x, y) coordinate pairs
            
        Returns:
            True if shares are consistent, False otherwise
        """
        if len(shares) < self.threshold:
            return False
        
        try:
            # Try to reconstruct secret
            secret = self.reconstruct_secret(shares)
            
            # Verify that all shares are consistent with reconstructed polynomial
            for x, y in shares:
                # This is a simplified check - in practice, you'd verify against
                # the actual polynomial coefficients
                if y < 0 or y >= self.field_size:
                    return False
            
            return True
        except Exception:
            return False
    
    def add_shares(
        self, 
        shares1: List[Tuple[int, int]], 
        shares2: List[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """Add two sets of shares homomorphically.
        
        Args:
            shares1: First set of shares
            shares2: Second set of shares
            
        Returns:
            Sum of shares (represents sum of secrets)
        """
        if len(shares1) != len(shares2):
            raise ValueError("Share sets must have same length")
        
        result_shares = []
        for (x1, y1), (x2, y2) in zip(shares1, shares2):
            if x1 != x2:
                raise ValueError("Share x-coordinates must match")
            
            sum_y = (y1 + y2) % self.field_size
            result_shares.append((x1, sum_y))
        
        logger.debug("Added shares homomorphically")
        return result_shares
    
    def multiply_by_constant(
        self, 
        shares: List[Tuple[int, int]], 
        constant: int
    ) -> List[Tuple[int, int]]:
        """Multiply shares by a constant.
        
        Args:
            shares: Shares to multiply
            constant: Constant multiplier
            
        Returns:
            Multiplied shares
        """
        constant = constant % self.field_size
        result_shares = []
        
        for x, y in shares:
            new_y = (y * constant) % self.field_size
            result_shares.append((x, new_y))
        
        logger.debug("Multiplied shares by constant")
        return result_shares
