#!/usr/bin/env python3
"""Demo script for SMPC project."""

import sys
import os
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

import numpy as np
import torch
from smpc.models.secret_sharing import SecretSharing
from smpc.models.secure_aggregation import SecureAggregation
from smpc.models.encrypted_inference import EncryptedInference
from smpc.data.synthetic_data import SyntheticDataGenerator
from smpc.eval.metrics import MetricsCalculator
from smpc.eval.privacy_evaluation import PrivacyEvaluator
from smpc.eval.performance_evaluation import PerformanceEvaluator
from smpc.viz.plots import PlotGenerator
from smpc.utils.logging import setup_logging

def main():
    """Run SMPC demo."""
    # Setup logging
    logger = setup_logging(level="INFO")
    logger.info("Starting SMPC demo")
    
    # Set random seed for reproducibility
    random_seed = 42
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    print("🔒 Secure Multi-Party Computation Demo")
    print("=" * 50)
    print("Research and Educational Purpose Only")
    print("See DISCLAIMER.md for important information")
    print()
    
    # 1. Secret Sharing Demo
    print("1. Secret Sharing Demo")
    print("-" * 30)
    
    # Initialize secret sharing
    ss = SecretSharing(threshold=2, n_shares=3, random_seed=random_seed)
    
    # Generate test secrets
    secrets = [30, 45, 25]
    print(f"Original secrets: {secrets}")
    
    # Create shares
    shares_list = []
    for secret in secrets:
        shares = ss.share_secret(secret)
        shares_list.append(shares)
        print(f"Secret {secret} shares: {shares}")
    
    # Reconstruct secrets
    reconstructed_secrets = []
    for shares in shares_list:
        reconstructed = ss.reconstruct_secret(shares)
        reconstructed_secrets.append(reconstructed)
        print(f"Reconstructed secret: {reconstructed}")
    
    # Verify reconstruction
    print(f"Reconstruction successful: {secrets == reconstructed_secrets}")
    print()
    
    # 2. Secure Aggregation Demo
    print("2. Secure Aggregation Demo")
    print("-" * 30)
    
    # Initialize secure aggregation
    sa = SecureAggregation(n_parties=3, threshold=2, random_seed=random_seed)
    
    # Generate test gradients
    gradients = [torch.randn(100) for _ in range(3)]
    print(f"Generated {len(gradients)} gradient vectors of size {gradients[0].shape}")
    
    # Simulate federated round
    results = sa.simulate_federated_round(gradients)
    print(f"Federated round completed with {results['n_parties']} parties")
    print(f"Privacy budget: ε={results['privacy_budget']['epsilon']:.3f}")
    print(f"Communication cost: {results['communication_cost']['total_bytes']} bytes")
    print()
    
    # 3. Encrypted Inference Demo
    print("3. Encrypted Inference Demo")
    print("-" * 30)
    
    # Create a simple model
    import torch.nn as nn
    model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 10)
    )
    
    # Initialize encrypted inference
    ei = EncryptedInference(model=model, random_seed=random_seed)
    
    # Generate test data
    test_input = torch.randn(100)
    print(f"Test input shape: {test_input.shape}")
    
    # Perform encrypted inference
    results = ei.perform_encrypted_inference(test_input)
    print(f"Encrypted inference completed")
    print(f"Inference time: {results['inference_time']:.3f} seconds")
    print(f"Communication cost: {results['communication_cost']['total_bytes']} bytes")
    print()
    
    # 4. Privacy Evaluation Demo
    print("4. Privacy Evaluation Demo")
    print("-" * 30)
    
    # Initialize privacy evaluator
    privacy_evaluator = PrivacyEvaluator(random_seed=random_seed)
    
    # Evaluate differential privacy
    dp_results = privacy_evaluator.evaluate_differential_privacy(
        epsilon=1.0, delta=1e-5, sensitivity=1.0, n_queries=1
    )
    print(f"Differential Privacy Evaluation:")
    print(f"  Privacy Level: {dp_results['privacy_level']}")
    print(f"  Privacy Risk: {dp_results['privacy_risk']}")
    print(f"  Privacy Budget Used: {dp_results['privacy_budget_used']:.3f}")
    print()
    
    # 5. Performance Evaluation Demo
    print("5. Performance Evaluation Demo")
    print("-" * 30)
    
    # Initialize performance evaluator
    perf_evaluator = PerformanceEvaluator(random_seed=random_seed)
    
    # Benchmark secret sharing
    ss_benchmark = perf_evaluator.benchmark_secret_sharing(
        n_secrets=100, secret_sizes=[1, 10, 100], thresholds=[2], n_shares=[3]
    )
    print(f"Secret Sharing Benchmark:")
    for config, results in ss_benchmark.items():
        print(f"  {config}: {results}")
    print()
    
    # 6. Visualization Demo
    print("6. Visualization Demo")
    print("-" * 30)
    
    # Initialize plot generator
    plot_generator = PlotGenerator(random_seed=random_seed)
    
    # Generate privacy-utility tradeoff plot
    noise_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
    privacy_metrics = [1.0 / (1.0 + noise) for noise in noise_levels]
    utility_metrics = [1.0 / (1.0 + noise * 2) for noise in noise_levels]
    
    fig = plot_generator.plot_privacy_utility_tradeoff(
        privacy_metrics, utility_metrics, noise_levels
    )
    
    # Save plot
    assets_dir = project_root / "assets" / "plots"
    assets_dir.mkdir(parents=True, exist_ok=True)
    plot_path = assets_dir / "privacy_utility_tradeoff.html"
    fig.write_html(str(plot_path))
    print(f"Privacy-utility tradeoff plot saved to: {plot_path}")
    print()
    
    # 7. Synthetic Data Generation Demo
    print("7. Synthetic Data Generation Demo")
    print("-" * 30)
    
    # Initialize data generator
    data_generator = SyntheticDataGenerator(random_seed=random_seed)
    
    # Generate federated learning data
    federated_data = data_generator.generate_federated_learning_data(
        data_type="classification", n_classes=2, non_iid_ratio=0.3
    )
    
    print(f"Generated federated learning data:")
    print(f"  Number of parties: {federated_data['metadata']['n_parties']}")
    print(f"  Number of samples: {federated_data['metadata']['n_samples']}")
    print(f"  Feature dimension: {federated_data['metadata']['feature_dim']}")
    print(f"  Non-IID ratio: {federated_data['metadata']['non_iid_ratio']}")
    
    # Show party data sizes
    for party_id, (X, y) in federated_data["party_data"].items():
        print(f"  Party {party_id}: {X.shape[0]} samples, {X.shape[1]} features")
    print()
    
    # 8. Metrics Calculation Demo
    print("8. Metrics Calculation Demo")
    print("-" * 30)
    
    # Initialize metrics calculator
    metrics_calculator = MetricsCalculator(random_seed=random_seed)
    
    # Generate test data
    y_true = np.random.randint(0, 2, size=100)
    y_pred = np.random.randint(0, 2, size=100)
    y_prob = np.random.rand(100)
    
    # Calculate classification metrics
    classification_metrics = metrics_calculator.calculate_classification_metrics(
        y_true, y_pred, y_prob
    )
    
    print(f"Classification Metrics:")
    for metric, value in classification_metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.3f}")
        else:
            print(f"  {metric}: {value}")
    print()
    
    print("Demo completed successfully!")
    print("=" * 50)
    print("For interactive demos, run:")
    print("  streamlit run demo/streamlit_app.py")
    print("  python demo/gradio_app.py")
    print()
    print("For more information, see README.md and DISCLAIMER.md")

if __name__ == "__main__":
    main()
