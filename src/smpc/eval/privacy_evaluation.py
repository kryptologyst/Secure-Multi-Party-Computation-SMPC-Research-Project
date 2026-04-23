"""Privacy evaluation for SMPC protocols."""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import torch
from ..utils.logging import get_logger

logger = get_logger(__name__)


class PrivacyEvaluator:
    """Evaluate privacy guarantees of SMPC protocols."""
    
    def __init__(self, random_seed: int = 42) -> None:
        """Initialize privacy evaluator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        logger.info("Initialized privacy evaluator")
    
    def evaluate_differential_privacy(
        self, 
        epsilon: float,
        delta: float,
        sensitivity: float = 1.0,
        n_queries: int = 1
    ) -> Dict[str, Any]:
        """Evaluate differential privacy guarantees.
        
        Args:
            epsilon: Privacy parameter (epsilon)
            delta: Privacy parameter (delta)
            sensitivity: Sensitivity of the query
            n_queries: Number of queries
            
        Returns:
            Dictionary containing DP evaluation results
        """
        results = {}
        
        # Basic DP parameters
        results["epsilon"] = epsilon
        results["delta"] = delta
        results["sensitivity"] = sensitivity
        results["n_queries"] = n_queries
        
        # Privacy budget analysis
        results["privacy_budget_used"] = epsilon * n_queries
        results["privacy_budget_remaining"] = max(0, 1.0 - results["privacy_budget_used"])
        
        # Privacy level classification
        if epsilon <= 0.1:
            results["privacy_level"] = "Very High"
        elif epsilon <= 1.0:
            results["privacy_level"] = "High"
        elif epsilon <= 10.0:
            results["privacy_level"] = "Medium"
        else:
            results["privacy_level"] = "Low"
        
        # Risk assessment
        results["privacy_risk"] = self._assess_privacy_risk(epsilon, delta)
        results["utility_privacy_ratio"] = self._calculate_utility_privacy_ratio(epsilon, sensitivity)
        
        # Composition analysis
        results["composition_bound"] = self._calculate_composition_bound(epsilon, n_queries)
        
        logger.debug(f"Evaluated DP: epsilon={epsilon}, delta={delta}")
        return results
    
    def evaluate_secret_sharing_privacy(
        self, 
        threshold: int,
        n_shares: int,
        field_size: int,
        n_secrets: int = 100
    ) -> Dict[str, Any]:
        """Evaluate privacy guarantees of secret sharing.
        
        Args:
            threshold: Minimum shares needed for reconstruction
            n_shares: Total number of shares
            field_size: Size of the finite field
            n_secrets: Number of secrets to test
            
        Returns:
            Dictionary containing secret sharing privacy evaluation
        """
        results = {}
        
        # Basic parameters
        results["threshold"] = threshold
        results["n_shares"] = n_shares
        results["field_size"] = field_size
        results["n_secrets"] = n_secrets
        
        # Privacy guarantees
        results["information_theoretic_security"] = True
        results["privacy_threshold"] = threshold - 1
        results["collusion_resistance"] = n_shares - threshold + 1
        
        # Security analysis
        results["security_level"] = self._assess_secret_sharing_security(threshold, n_shares)
        results["reconstruction_probability"] = self._calculate_reconstruction_probability(threshold, n_shares)
        
        # Field size impact
        results["field_size_adequacy"] = self._assess_field_size_adequacy(field_size, n_secrets)
        
        # Attack resistance
        results["brute_force_resistance"] = self._assess_brute_force_resistance(field_size)
        results["side_channel_resistance"] = self._assess_side_channel_resistance(threshold, n_shares)
        
        logger.debug(f"Evaluated secret sharing privacy: threshold={threshold}, shares={n_shares}")
        return results
    
    def evaluate_secure_aggregation_privacy(
        self, 
        n_parties: int,
        noise_multiplier: float,
        max_grad_norm: float,
        n_rounds: int = 10
    ) -> Dict[str, Any]:
        """Evaluate privacy guarantees of secure aggregation.
        
        Args:
            n_parties: Number of participating parties
            noise_multiplier: Noise multiplier for DP
            max_grad_norm: Maximum gradient norm
            n_rounds: Number of aggregation rounds
            
        Returns:
            Dictionary containing secure aggregation privacy evaluation
        """
        results = {}
        
        # Basic parameters
        results["n_parties"] = n_parties
        results["noise_multiplier"] = noise_multiplier
        results["max_grad_norm"] = max_grad_norm
        results["n_rounds"] = n_rounds
        
        # Privacy analysis
        results["per_round_epsilon"] = noise_multiplier / np.sqrt(n_parties)
        results["total_epsilon"] = results["per_round_epsilon"] * n_rounds
        results["delta"] = 1e-5  # Standard delta value
        
        # Privacy level
        results["privacy_level"] = self._classify_privacy_level(results["total_epsilon"])
        
        # Attack resistance
        results["membership_inference_resistance"] = self._assess_membership_inference_resistance(
            results["total_epsilon"], results["delta"]
        )
        results["model_inversion_resistance"] = self._assess_model_inversion_resistance(
            noise_multiplier, max_grad_norm
        )
        
        # Utility analysis
        results["utility_loss"] = self._calculate_utility_loss(noise_multiplier, n_parties)
        results["convergence_impact"] = self._assess_convergence_impact(noise_multiplier, n_rounds)
        
        # Scalability analysis
        results["scalability_privacy"] = self._assess_scalability_privacy(n_parties, noise_multiplier)
        
        logger.debug(f"Evaluated secure aggregation privacy: {n_parties} parties, {n_rounds} rounds")
        return results
    
    def evaluate_encrypted_inference_privacy(
        self, 
        poly_modulus_degree: int,
        coeff_mod_bit_sizes: List[int],
        n_operations: int = 100
    ) -> Dict[str, Any]:
        """Evaluate privacy guarantees of encrypted inference.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            n_operations: Number of operations to test
            
        Returns:
            Dictionary containing encrypted inference privacy evaluation
        """
        results = {}
        
        # Basic parameters
        results["poly_modulus_degree"] = poly_modulus_degree
        results["coeff_mod_bit_sizes"] = coeff_mod_bit_sizes
        results["n_operations"] = n_operations
        
        # Security analysis
        results["security_level"] = self._assess_he_security(poly_modulus_degree, coeff_mod_bit_sizes)
        results["noise_budget"] = self._calculate_noise_budget(coeff_mod_bit_sizes)
        results["multiplicative_depth"] = len(coeff_mod_bit_sizes) - 2
        
        # Privacy guarantees
        results["input_privacy"] = True
        results["model_privacy"] = True
        results["output_privacy"] = True
        
        # Attack resistance
        results["ciphertext_analysis_resistance"] = self._assess_ciphertext_analysis_resistance(
            poly_modulus_degree
        )
        results["side_channel_resistance"] = self._assess_he_side_channel_resistance(
            poly_modulus_degree, coeff_mod_bit_sizes
        )
        
        # Performance impact
        results["computation_overhead"] = self._calculate_computation_overhead(
            poly_modulus_degree, n_operations
        )
        results["memory_overhead"] = self._calculate_memory_overhead(poly_modulus_degree)
        
        # Scalability
        results["scalability_limits"] = self._assess_scalability_limits(
            poly_modulus_degree, coeff_mod_bit_sizes
        )
        
        logger.debug(f"Evaluated encrypted inference privacy: poly_modulus_degree={poly_modulus_degree}")
        return results
    
    def evaluate_privacy_utility_tradeoff(
        self, 
        privacy_metrics: List[float],
        utility_metrics: List[float],
        noise_levels: List[float]
    ) -> Dict[str, Any]:
        """Evaluate privacy-utility tradeoff.
        
        Args:
            privacy_metrics: List of privacy metric values
            utility_metrics: List of utility metric values
            noise_levels: List of noise levels
            
        Returns:
            Dictionary containing privacy-utility tradeoff analysis
        """
        results = {}
        
        # Basic data
        results["privacy_metrics"] = privacy_metrics
        results["utility_metrics"] = utility_metrics
        results["noise_levels"] = noise_levels
        
        # Correlation analysis
        if len(privacy_metrics) > 1 and len(utility_metrics) > 1:
            correlation = np.corrcoef(privacy_metrics, utility_metrics)[0, 1]
            results["privacy_utility_correlation"] = correlation if not np.isnan(correlation) else 0.0
        
        # Pareto frontier analysis
        results["pareto_frontier"] = self._find_pareto_frontier(privacy_metrics, utility_metrics)
        results["optimal_points"] = self._find_optimal_points(privacy_metrics, utility_metrics, noise_levels)
        
        # Tradeoff metrics
        results["privacy_utility_ratio"] = np.array(privacy_metrics) / np.array(utility_metrics)
        results["utility_privacy_ratio"] = np.array(utility_metrics) / np.array(privacy_metrics)
        
        # Efficiency analysis
        results["efficiency_score"] = self._calculate_efficiency_score(privacy_metrics, utility_metrics)
        results["tradeoff_quality"] = self._assess_tradeoff_quality(privacy_metrics, utility_metrics)
        
        logger.debug(f"Evaluated privacy-utility tradeoff: {len(privacy_metrics)} points")
        return results
    
    def _assess_privacy_risk(self, epsilon: float, delta: float) -> str:
        """Assess privacy risk level.
        
        Args:
            epsilon: Privacy parameter
            delta: Privacy parameter
            
        Returns:
            Risk level string
        """
        if epsilon <= 0.1 and delta <= 1e-6:
            return "Very Low"
        elif epsilon <= 1.0 and delta <= 1e-5:
            return "Low"
        elif epsilon <= 10.0 and delta <= 1e-4:
            return "Medium"
        else:
            return "High"
    
    def _calculate_utility_privacy_ratio(self, epsilon: float, sensitivity: float) -> float:
        """Calculate utility-privacy ratio.
        
        Args:
            epsilon: Privacy parameter
            sensitivity: Query sensitivity
            
        Returns:
            Utility-privacy ratio
        """
        if epsilon == 0:
            return 0.0
        
        return sensitivity / epsilon
    
    def _calculate_composition_bound(self, epsilon: float, n_queries: int) -> float:
        """Calculate composition bound for multiple queries.
        
        Args:
            epsilon: Privacy parameter per query
            n_queries: Number of queries
            
        Returns:
            Total privacy budget
        """
        return epsilon * n_queries
    
    def _assess_secret_sharing_security(self, threshold: int, n_shares: int) -> str:
        """Assess secret sharing security level.
        
        Args:
            threshold: Minimum shares needed
            n_shares: Total number of shares
            
        Returns:
            Security level string
        """
        if threshold >= n_shares * 0.8:
            return "Very High"
        elif threshold >= n_shares * 0.6:
            return "High"
        elif threshold >= n_shares * 0.4:
            return "Medium"
        else:
            return "Low"
    
    def _calculate_reconstruction_probability(self, threshold: int, n_shares: int) -> float:
        """Calculate probability of successful reconstruction.
        
        Args:
            threshold: Minimum shares needed
            n_shares: Total number of shares
            
        Returns:
            Reconstruction probability
        """
        if threshold > n_shares:
            return 0.0
        
        return threshold / n_shares
    
    def _assess_field_size_adequacy(self, field_size: int, n_secrets: int) -> bool:
        """Assess if field size is adequate.
        
        Args:
            field_size: Size of the finite field
            n_secrets: Number of secrets
            
        Returns:
            True if field size is adequate
        """
        return field_size > n_secrets * 1000  # Heuristic
    
    def _assess_brute_force_resistance(self, field_size: int) -> str:
        """Assess brute force resistance.
        
        Args:
            field_size: Size of the finite field
            
        Returns:
            Resistance level string
        """
        if field_size >= 2**128:
            return "Very High"
        elif field_size >= 2**64:
            return "High"
        elif field_size >= 2**32:
            return "Medium"
        else:
            return "Low"
    
    def _assess_side_channel_resistance(self, threshold: int, n_shares: int) -> str:
        """Assess side channel resistance.
        
        Args:
            threshold: Minimum shares needed
            n_shares: Total number of shares
            
        Returns:
            Resistance level string
        """
        if threshold >= n_shares * 0.7:
            return "High"
        elif threshold >= n_shares * 0.5:
            return "Medium"
        else:
            return "Low"
    
    def _classify_privacy_level(self, epsilon: float) -> str:
        """Classify privacy level based on epsilon.
        
        Args:
            epsilon: Privacy parameter
            
        Returns:
            Privacy level string
        """
        if epsilon <= 0.1:
            return "Very High"
        elif epsilon <= 1.0:
            return "High"
        elif epsilon <= 10.0:
            return "Medium"
        else:
            return "Low"
    
    def _assess_membership_inference_resistance(
        self, 
        epsilon: float, 
        delta: float
    ) -> str:
        """Assess membership inference attack resistance.
        
        Args:
            epsilon: Privacy parameter
            delta: Privacy parameter
            
        Returns:
            Resistance level string
        """
        if epsilon <= 1.0 and delta <= 1e-5:
            return "High"
        elif epsilon <= 10.0 and delta <= 1e-4:
            return "Medium"
        else:
            return "Low"
    
    def _assess_model_inversion_resistance(
        self, 
        noise_multiplier: float, 
        max_grad_norm: float
    ) -> str:
        """Assess model inversion attack resistance.
        
        Args:
            noise_multiplier: Noise multiplier
            max_grad_norm: Maximum gradient norm
            
        Returns:
            Resistance level string
        """
        if noise_multiplier >= 2.0 and max_grad_norm <= 1.0:
            return "High"
        elif noise_multiplier >= 1.0 and max_grad_norm <= 2.0:
            return "Medium"
        else:
            return "Low"
    
    def _calculate_utility_loss(self, noise_multiplier: float, n_parties: int) -> float:
        """Calculate utility loss due to privacy.
        
        Args:
            noise_multiplier: Noise multiplier
            n_parties: Number of parties
            
        Returns:
            Utility loss value
        """
        return noise_multiplier / np.sqrt(n_parties)
    
    def _assess_convergence_impact(self, noise_multiplier: float, n_rounds: int) -> str:
        """Assess impact on convergence.
        
        Args:
            noise_multiplier: Noise multiplier
            n_rounds: Number of rounds
            
        Returns:
            Impact level string
        """
        if noise_multiplier <= 1.0 and n_rounds <= 100:
            return "Low"
        elif noise_multiplier <= 2.0 and n_rounds <= 500:
            return "Medium"
        else:
            return "High"
    
    def _assess_scalability_privacy(self, n_parties: int, noise_multiplier: float) -> str:
        """Assess privacy scalability.
        
        Args:
            n_parties: Number of parties
            noise_multiplier: Noise multiplier
            
        Returns:
            Scalability level string
        """
        if n_parties >= 100 and noise_multiplier <= 1.0:
            return "High"
        elif n_parties >= 50 and noise_multiplier <= 2.0:
            return "Medium"
        else:
            return "Low"
    
    def _assess_he_security(self, poly_modulus_degree: int, coeff_mod_bit_sizes: List[int]) -> str:
        """Assess homomorphic encryption security.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            
        Returns:
            Security level string
        """
        total_bits = sum(coeff_mod_bit_sizes)
        
        if poly_modulus_degree >= 8192 and total_bits >= 200:
            return "Very High"
        elif poly_modulus_degree >= 4096 and total_bits >= 150:
            return "High"
        elif poly_modulus_degree >= 2048 and total_bits >= 100:
            return "Medium"
        else:
            return "Low"
    
    def _calculate_noise_budget(self, coeff_mod_bit_sizes: List[int]) -> float:
        """Calculate noise budget for homomorphic encryption.
        
        Args:
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            
        Returns:
            Noise budget value
        """
        return sum(coeff_mod_bit_sizes) / len(coeff_mod_bit_sizes)
    
    def _assess_ciphertext_analysis_resistance(self, poly_modulus_degree: int) -> str:
        """Assess ciphertext analysis resistance.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            
        Returns:
            Resistance level string
        """
        if poly_modulus_degree >= 8192:
            return "Very High"
        elif poly_modulus_degree >= 4096:
            return "High"
        elif poly_modulus_degree >= 2048:
            return "Medium"
        else:
            return "Low"
    
    def _assess_he_side_channel_resistance(
        self, 
        poly_modulus_degree: int, 
        coeff_mod_bit_sizes: List[int]
    ) -> str:
        """Assess homomorphic encryption side channel resistance.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            
        Returns:
            Resistance level string
        """
        if poly_modulus_degree >= 8192 and len(coeff_mod_bit_sizes) >= 6:
            return "High"
        elif poly_modulus_degree >= 4096 and len(coeff_mod_bit_sizes) >= 4:
            return "Medium"
        else:
            return "Low"
    
    def _calculate_computation_overhead(self, poly_modulus_degree: int, n_operations: int) -> float:
        """Calculate computation overhead.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            n_operations: Number of operations
            
        Returns:
            Computation overhead ratio
        """
        return poly_modulus_degree * n_operations / 1000.0  # Simplified
    
    def _calculate_memory_overhead(self, poly_modulus_degree: int) -> float:
        """Calculate memory overhead.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            
        Returns:
            Memory overhead ratio
        """
        return poly_modulus_degree / 1000.0  # Simplified
    
    def _assess_scalability_limits(
        self, 
        poly_modulus_degree: int, 
        coeff_mod_bit_sizes: List[int]
    ) -> str:
        """Assess scalability limits.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            
        Returns:
            Scalability level string
        """
        if poly_modulus_degree >= 8192 and len(coeff_mod_bit_sizes) >= 8:
            return "High"
        elif poly_modulus_degree >= 4096 and len(coeff_mod_bit_sizes) >= 6:
            return "Medium"
        else:
            return "Low"
    
    def _find_pareto_frontier(
        self, 
        privacy_metrics: List[float], 
        utility_metrics: List[float]
    ) -> List[Tuple[float, float]]:
        """Find Pareto frontier points.
        
        Args:
            privacy_metrics: Privacy metric values
            utility_metrics: Utility metric values
            
        Returns:
            List of Pareto frontier points
        """
        if len(privacy_metrics) != len(utility_metrics):
            return []
        
        points = list(zip(privacy_metrics, utility_metrics))
        pareto_points = []
        
        for i, (p1, u1) in enumerate(points):
            is_pareto = True
            for j, (p2, u2) in enumerate(points):
                if i != j and p2 >= p1 and u2 >= u1 and (p2 > p1 or u2 > u1):
                    is_pareto = False
                    break
            
            if is_pareto:
                pareto_points.append((p1, u1))
        
        return pareto_points
    
    def _find_optimal_points(
        self, 
        privacy_metrics: List[float], 
        utility_metrics: List[float],
        noise_levels: List[float]
    ) -> List[Dict[str, float]]:
        """Find optimal points in privacy-utility tradeoff.
        
        Args:
            privacy_metrics: Privacy metric values
            utility_metrics: Utility metric values
            noise_levels: Noise level values
            
        Returns:
            List of optimal points
        """
        if len(privacy_metrics) != len(utility_metrics) or len(privacy_metrics) != len(noise_levels):
            return []
        
        # Find points with best privacy-utility ratio
        ratios = [p / u if u > 0 else 0 for p, u in zip(privacy_metrics, utility_metrics)]
        best_indices = np.argsort(ratios)[-3:]  # Top 3 points
        
        optimal_points = []
        for idx in best_indices:
            optimal_points.append({
                "privacy": privacy_metrics[idx],
                "utility": utility_metrics[idx],
                "noise_level": noise_levels[idx],
                "ratio": ratios[idx]
            })
        
        return optimal_points
    
    def _calculate_efficiency_score(
        self, 
        privacy_metrics: List[float], 
        utility_metrics: List[float]
    ) -> float:
        """Calculate efficiency score.
        
        Args:
            privacy_metrics: Privacy metric values
            utility_metrics: Utility metric values
            
        Returns:
            Efficiency score
        """
        if len(privacy_metrics) == 0 or len(utility_metrics) == 0:
            return 0.0
        
        # Calculate harmonic mean of privacy and utility
        privacy_mean = np.mean(privacy_metrics)
        utility_mean = np.mean(utility_metrics)
        
        if privacy_mean == 0 or utility_mean == 0:
            return 0.0
        
        return 2 * privacy_mean * utility_mean / (privacy_mean + utility_mean)
    
    def _assess_tradeoff_quality(
        self, 
        privacy_metrics: List[float], 
        utility_metrics: List[float]
    ) -> str:
        """Assess quality of privacy-utility tradeoff.
        
        Args:
            privacy_metrics: Privacy metric values
            utility_metrics: Utility metric values
            
        Returns:
            Tradeoff quality string
        """
        if len(privacy_metrics) == 0 or len(utility_metrics) == 0:
            return "Poor"
        
        # Calculate coefficient of variation
        privacy_cv = np.std(privacy_metrics) / np.mean(privacy_metrics) if np.mean(privacy_metrics) > 0 else 0
        utility_cv = np.std(utility_metrics) / np.mean(utility_metrics) if np.mean(utility_metrics) > 0 else 0
        
        # Lower CV indicates better tradeoff
        avg_cv = (privacy_cv + utility_cv) / 2
        
        if avg_cv <= 0.1:
            return "Excellent"
        elif avg_cv <= 0.2:
            return "Good"
        elif avg_cv <= 0.3:
            return "Fair"
        else:
            return "Poor"
