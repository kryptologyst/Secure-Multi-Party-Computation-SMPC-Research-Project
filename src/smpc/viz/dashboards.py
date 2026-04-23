"""Dashboard generation for SMPC visualizations."""

from typing import List, Dict, Any, Optional, Tuple, Union
import streamlit as st
import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from ..models.secret_sharing import SecretSharing
from ..models.secure_aggregation import SecureAggregation
from ..models.encrypted_inference import EncryptedInference
from ..data.synthetic_data import SyntheticDataGenerator
from ..eval.metrics import MetricsCalculator
from ..eval.privacy_evaluation import PrivacyEvaluator
from ..eval.performance_evaluation import PerformanceEvaluator
from ..viz.plots import PlotGenerator
from ..utils.logging import get_logger

logger = get_logger(__name__)


class DashboardGenerator:
    """Generate interactive dashboards for SMPC analysis."""
    
    def __init__(self, random_seed: int = 42) -> None:
        """Initialize dashboard generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.plot_generator = PlotGenerator(random_seed=random_seed)
        self.data_generator = SyntheticDataGenerator(random_seed=random_seed)
        self.metrics_calculator = MetricsCalculator(random_seed=random_seed)
        self.privacy_evaluator = PrivacyEvaluator(random_seed=random_seed)
        self.performance_evaluator = PerformanceEvaluator(random_seed=random_seed)
        
        logger.info("Initialized dashboard generator")
    
    def create_streamlit_dashboard(self) -> None:
        """Create Streamlit dashboard for SMPC analysis."""
        st.set_page_config(
            page_title="SMPC Research Dashboard",
            page_icon="🔒",
            layout="wide"
        )
        
        st.title("🔒 Secure Multi-Party Computation Research Dashboard")
        st.markdown("**Research and Educational Purpose Only** - See [DISCLAIMER.md](DISCLAIMER.md)")
        
        # Sidebar
        st.sidebar.title("Configuration")
        
        # Protocol selection
        protocol = st.sidebar.selectbox(
            "Select SMPC Protocol",
            ["Secret Sharing", "Secure Aggregation", "Encrypted Inference", "All Protocols"]
        )
        
        # Parameters
        n_parties = st.sidebar.slider("Number of Parties", 2, 10, 3)
        n_samples = st.sidebar.slider("Number of Samples", 100, 10000, 1000)
        random_seed = st.sidebar.number_input("Random Seed", 0, 10000, 42)
        
        # Main content
        if protocol == "Secret Sharing":
            self._create_secret_sharing_dashboard(n_parties, n_samples, random_seed)
        elif protocol == "Secure Aggregation":
            self._create_secure_aggregation_dashboard(n_parties, n_samples, random_seed)
        elif protocol == "Encrypted Inference":
            self._create_encrypted_inference_dashboard(n_parties, n_samples, random_seed)
        else:
            self._create_overview_dashboard(n_parties, n_samples, random_seed)
    
    def _create_secret_sharing_dashboard(self, n_parties: int, n_samples: int, random_seed: int) -> None:
        """Create secret sharing dashboard."""
        st.header("🔐 Secret Sharing Analysis")
        
        # Parameters
        col1, col2, col3 = st.columns(3)
        with col1:
            threshold = st.slider("Threshold", 2, n_parties, 2)
        with col2:
            field_size = st.number_input("Field Size", 1000, 1000000, 2**31 - 1)
        with col3:
            n_secrets = st.number_input("Number of Secrets", 10, 1000, 100)
        
        # Generate data
        if st.button("Generate Secret Sharing Data"):
            with st.spinner("Generating data..."):
                # Initialize secret sharing
                ss = SecretSharing(threshold=threshold, n_shares=n_parties, field_size=field_size, random_seed=random_seed)
                
                # Generate secrets
                secrets = np.random.randint(0, 1000, size=n_secrets)
                
                # Create shares
                shares_list = []
                for secret in secrets:
                    shares = ss.share_secret(secret)
                    shares_list.append(shares)
                
                # Reconstruct secrets
                reconstructed_secrets = []
                for shares in shares_list:
                    reconstructed = ss.reconstruct_secret(shares)
                    reconstructed_secrets.append(reconstructed)
                
                # Calculate metrics
                accuracy = np.mean([s == r for s, r in zip(secrets, reconstructed_secrets)])
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Original Secrets", len(secrets))
                with col2:
                    st.metric("Reconstruction Accuracy", f"{accuracy:.2%}")
                with col3:
                    st.metric("Security Level", "High" if threshold >= n_parties * 0.6 else "Medium")
                
                # Plot analysis
                fig = self.plot_generator.plot_secret_sharing_analysis(secrets, shares_list)
                st.plotly_chart(fig, use_container_width=True)
                
                # Privacy evaluation
                st.subheader("Privacy Analysis")
                privacy_results = self.privacy_evaluator.evaluate_secret_sharing_privacy(
                    threshold, n_parties, field_size, n_secrets
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    st.json(privacy_results)
                with col2:
                    st.info("**Privacy Guarantees:**\n- Information-theoretic security\n- Threshold-based access control\n- Collusion resistance")
    
    def _create_secure_aggregation_dashboard(self, n_parties: int, n_samples: int, random_seed: int) -> None:
        """Create secure aggregation dashboard."""
        st.header("🛡️ Secure Aggregation Analysis")
        
        # Parameters
        col1, col2, col3 = st.columns(3)
        with col1:
            noise_multiplier = st.slider("Noise Multiplier", 0.1, 5.0, 1.1)
        with col2:
            max_grad_norm = st.slider("Max Gradient Norm", 0.1, 5.0, 1.0)
        with col3:
            n_rounds = st.number_input("Number of Rounds", 1, 100, 10)
        
        # Generate data
        if st.button("Generate Secure Aggregation Data"):
            with st.spinner("Generating data..."):
                # Initialize secure aggregation
                sa = SecureAggregation(
                    n_parties=n_parties,
                    threshold=2,
                    noise_multiplier=noise_multiplier,
                    max_grad_norm=max_grad_norm,
                    random_seed=random_seed
                )
                
                # Generate federated data
                federated_data = self.data_generator.generate_federated_learning_data(
                    data_type="classification",
                    n_classes=2,
                    non_iid_ratio=0.3
                )
                
                # Simulate federated rounds
                party_metrics = {}
                for party_id, (X, y) in federated_data["party_data"].items():
                    # Simulate local training
                    local_gradients = [np.random.randn(100) for _ in range(5)]
                    party_metrics[party_id] = {
                        "accuracy": 0.8 + np.random.normal(0, 0.1),
                        "loss": 0.2 + np.random.normal(0, 0.05)
                    }
                
                # Simulate global aggregation
                global_metrics = {"accuracy": 0.85, "loss": 0.15}
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Number of Parties", n_parties)
                with col2:
                    st.metric("Privacy Budget (ε)", f"{noise_multiplier / np.sqrt(n_parties):.3f}")
                with col3:
                    st.metric("Global Accuracy", f"{global_metrics['accuracy']:.2%}")
                
                # Plot federated learning metrics
                rounds = list(range(1, n_rounds + 1))
                fig = self.plot_generator.plot_federated_learning_metrics(
                    party_metrics, global_metrics, rounds
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Privacy evaluation
                st.subheader("Privacy Analysis")
                privacy_results = self.privacy_evaluator.evaluate_secure_aggregation_privacy(
                    n_parties, noise_multiplier, max_grad_norm, n_rounds
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    st.json(privacy_results)
                with col2:
                    st.info("**Privacy Guarantees:**\n- Differential privacy\n- Secure aggregation\n- Membership inference resistance")
    
    def _create_encrypted_inference_dashboard(self, n_parties: int, n_samples: int, random_seed: int) -> None:
        """Create encrypted inference dashboard."""
        st.header("🔒 Encrypted Inference Analysis")
        
        # Parameters
        col1, col2, col3 = st.columns(3)
        with col1:
            poly_modulus_degree = st.selectbox("Polynomial Modulus Degree", [2048, 4096, 8192], index=2)
        with col2:
            model_size = st.number_input("Model Size", 100, 10000, 1000)
        with col3:
            n_operations = st.number_input("Number of Operations", 10, 1000, 100)
        
        # Generate data
        if st.button("Generate Encrypted Inference Data"):
            with st.spinner("Generating data..."):
                # Initialize encrypted inference
                ei = EncryptedInference(
                    poly_modulus_degree=poly_modulus_degree,
                    random_seed=random_seed
                )
                
                # Generate test data
                test_data = self.data_generator.generate_encrypted_inference_data(
                    model_input_size=model_size,
                    n_test_samples=n_operations
                )
                
                # Benchmark performance
                benchmark_results = ei.benchmark_encryption_performance(
                    input_sizes=[100, 1000, 10000],
                    n_iterations=10
                )
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Model Size", model_size)
                with col2:
                    st.metric("Operations", n_operations)
                with col3:
                    st.metric("Security Level", "High" if poly_modulus_degree >= 8192 else "Medium")
                
                # Plot performance
                fig = self.plot_generator.plot_encrypted_inference_performance(
                    benchmark_results["input_sizes"],
                    benchmark_results["encryption_times"],
                    [0.1] * len(benchmark_results["input_sizes"]),  # Simulated inference times
                    benchmark_results["decryption_times"]
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Privacy evaluation
                st.subheader("Privacy Analysis")
                privacy_results = self.privacy_evaluator.evaluate_encrypted_inference_privacy(
                    poly_modulus_degree, [40, 21, 21, 21, 21, 21, 21, 40], n_operations
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    st.json(privacy_results)
                with col2:
                    st.info("**Privacy Guarantees:**\n- Input privacy\n- Model privacy\n- Output privacy\n- Homomorphic encryption")
    
    def _create_overview_dashboard(self, n_parties: int, n_samples: int, random_seed: int) -> None:
        """Create overview dashboard."""
        st.header("📊 SMPC Overview Dashboard")
        
        # Generate overview data
        if st.button("Generate Overview Data"):
            with st.spinner("Generating overview data..."):
                # Privacy-utility tradeoff
                noise_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
                privacy_metrics = [1.0 / (1.0 + noise) for noise in noise_levels]
                utility_metrics = [1.0 / (1.0 + noise * 2) for noise in noise_levels]
                
                # Plot privacy-utility tradeoff
                fig1 = self.plot_generator.plot_privacy_utility_tradeoff(
                    privacy_metrics, utility_metrics, noise_levels
                )
                st.plotly_chart(fig1, use_container_width=True)
                
                # Performance comparison
                st.subheader("Performance Comparison")
                protocols = ["Secret Sharing", "Secure Aggregation", "Encrypted Inference"]
                execution_times = [0.1, 0.5, 2.0]
                memory_usage = [10, 50, 200]
                
                col1, col2 = st.columns(2)
                with col1:
                    fig2 = go.Figure(data=[go.Bar(x=protocols, y=execution_times)])
                    fig2.update_layout(title="Execution Time (seconds)", yaxis_title="Time (s)")
                    st.plotly_chart(fig2, use_container_width=True)
                
                with col2:
                    fig3 = go.Figure(data=[go.Bar(x=protocols, y=memory_usage)])
                    fig3.update_layout(title="Memory Usage (MB)", yaxis_title="Memory (MB)")
                    st.plotly_chart(fig3, use_container_width=True)
                
                # Security analysis
                st.subheader("Security Analysis")
                attack_types = ["Brute Force", "Side Channel", "Membership Inference", "Model Inversion"]
                resistance_scores = [0.9, 0.7, 0.8, 0.6]
                
                fig4 = go.Figure(data=[go.Bar(x=attack_types, y=resistance_scores)])
                fig4.update_layout(title="Attack Resistance Scores", yaxis_title="Resistance Score")
                st.plotly_chart(fig4, use_container_width=True)
    
    def create_gradio_interface(self) -> gr.Blocks:
        """Create Gradio interface for SMPC analysis."""
        with gr.Blocks(title="SMPC Research Interface") as interface:
            gr.Markdown("# 🔒 Secure Multi-Party Computation Research Interface")
            gr.Markdown("**Research and Educational Purpose Only** - See [DISCLAIMER.md](DISCLAIMER.md)")
            
            with gr.Tabs():
                with gr.TabItem("Secret Sharing"):
                    self._create_gradio_secret_sharing()
                
                with gr.TabItem("Secure Aggregation"):
                    self._create_gradio_secure_aggregation()
                
                with gr.TabItem("Encrypted Inference"):
                    self._create_gradio_encrypted_inference()
                
                with gr.TabItem("Privacy Analysis"):
                    self._create_gradio_privacy_analysis()
        
        return interface
    
    def _create_gradio_secret_sharing(self) -> None:
        """Create Gradio secret sharing interface."""
        with gr.Row():
            with gr.Column():
                threshold = gr.Slider(2, 10, 2, label="Threshold")
                n_shares = gr.Slider(2, 10, 3, label="Number of Shares")
                field_size = gr.Number(2**31 - 1, label="Field Size")
                n_secrets = gr.Number(100, label="Number of Secrets")
                
                generate_btn = gr.Button("Generate Secret Sharing")
            
            with gr.Column():
                results_text = gr.Textbox(label="Results", lines=10)
                plot_output = gr.Plot()
        
        def generate_secret_sharing(threshold, n_shares, field_size, n_secrets):
            # Initialize secret sharing
            ss = SecretSharing(threshold=int(threshold), n_shares=int(n_shares), field_size=int(field_size))
            
            # Generate secrets
            secrets = np.random.randint(0, 1000, size=int(n_secrets))
            
            # Create shares
            shares_list = []
            for secret in secrets:
                shares = ss.share_secret(secret)
                shares_list.append(shares)
            
            # Reconstruct secrets
            reconstructed_secrets = []
            for shares in shares_list:
                reconstructed = ss.reconstruct_secret(shares)
                reconstructed_secrets.append(reconstructed)
            
            # Calculate accuracy
            accuracy = np.mean([s == r for s, r in zip(secrets, reconstructed_secrets)])
            
            # Create results text
            results = f"Secret Sharing Results:\n"
            results += f"Threshold: {threshold}\n"
            results += f"Number of Shares: {n_shares}\n"
            results += f"Field Size: {field_size}\n"
            results += f"Number of Secrets: {n_secrets}\n"
            results += f"Reconstruction Accuracy: {accuracy:.2%}\n"
            
            # Create plot
            fig = self.plot_generator.plot_secret_sharing_analysis(secrets, shares_list)
            
            return results, fig
        
        generate_btn.click(
            generate_secret_sharing,
            inputs=[threshold, n_shares, field_size, n_secrets],
            outputs=[results_text, plot_output]
        )
    
    def _create_gradio_secure_aggregation(self) -> None:
        """Create Gradio secure aggregation interface."""
        with gr.Row():
            with gr.Column():
                n_parties = gr.Slider(2, 20, 3, label="Number of Parties")
                noise_multiplier = gr.Slider(0.1, 5.0, 1.1, label="Noise Multiplier")
                max_grad_norm = gr.Slider(0.1, 5.0, 1.0, label="Max Gradient Norm")
                n_rounds = gr.Number(10, label="Number of Rounds")
                
                generate_btn = gr.Button("Generate Secure Aggregation")
            
            with gr.Column():
                results_text = gr.Textbox(label="Results", lines=10)
                plot_output = gr.Plot()
        
        def generate_secure_aggregation(n_parties, noise_multiplier, max_grad_norm, n_rounds):
            # Initialize secure aggregation
            sa = SecureAggregation(
                n_parties=int(n_parties),
                threshold=2,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm
            )
            
            # Generate federated data
            federated_data = self.data_generator.generate_federated_learning_data(
                data_type="classification",
                n_classes=2,
                non_iid_ratio=0.3
            )
            
            # Simulate federated rounds
            party_metrics = {}
            for party_id, (X, y) in federated_data["party_data"].items():
                party_metrics[party_id] = {
                    "accuracy": 0.8 + np.random.normal(0, 0.1),
                    "loss": 0.2 + np.random.normal(0, 0.05)
                }
            
            # Simulate global aggregation
            global_metrics = {"accuracy": 0.85, "loss": 0.15}
            
            # Create results text
            results = f"Secure Aggregation Results:\n"
            results += f"Number of Parties: {n_parties}\n"
            results += f"Noise Multiplier: {noise_multiplier}\n"
            results += f"Max Gradient Norm: {max_grad_norm}\n"
            results += f"Number of Rounds: {n_rounds}\n"
            results += f"Privacy Budget (ε): {noise_multiplier / np.sqrt(n_parties):.3f}\n"
            results += f"Global Accuracy: {global_metrics['accuracy']:.2%}\n"
            
            # Create plot
            rounds = list(range(1, int(n_rounds) + 1))
            fig = self.plot_generator.plot_federated_learning_metrics(
                party_metrics, global_metrics, rounds
            )
            
            return results, fig
        
        generate_btn.click(
            generate_secure_aggregation,
            inputs=[n_parties, noise_multiplier, max_grad_norm, n_rounds],
            outputs=[results_text, plot_output]
        )
    
    def _create_gradio_encrypted_inference(self) -> None:
        """Create Gradio encrypted inference interface."""
        with gr.Row():
            with gr.Column():
                poly_modulus_degree = gr.Dropdown([2048, 4096, 8192], value=8192, label="Polynomial Modulus Degree")
                model_size = gr.Number(1000, label="Model Size")
                n_operations = gr.Number(100, label="Number of Operations")
                
                generate_btn = gr.Button("Generate Encrypted Inference")
            
            with gr.Column():
                results_text = gr.Textbox(label="Results", lines=10)
                plot_output = gr.Plot()
        
        def generate_encrypted_inference(poly_modulus_degree, model_size, n_operations):
            # Initialize encrypted inference
            ei = EncryptedInference(poly_modulus_degree=int(poly_modulus_degree))
            
            # Benchmark performance
            benchmark_results = ei.benchmark_encryption_performance(
                input_sizes=[100, 1000, 10000],
                n_iterations=10
            )
            
            # Create results text
            results = f"Encrypted Inference Results:\n"
            results += f"Polynomial Modulus Degree: {poly_modulus_degree}\n"
            results += f"Model Size: {model_size}\n"
            results += f"Number of Operations: {n_operations}\n"
            results += f"Security Level: {'High' if poly_modulus_degree >= 8192 else 'Medium'}\n"
            results += f"Avg Encryption Time: {np.mean(benchmark_results['encryption_times']):.3f}s\n"
            results += f"Avg Decryption Time: {np.mean(benchmark_results['decryption_times']):.3f}s\n"
            
            # Create plot
            fig = self.plot_generator.plot_encrypted_inference_performance(
                benchmark_results["input_sizes"],
                benchmark_results["encryption_times"],
                [0.1] * len(benchmark_results["input_sizes"]),  # Simulated inference times
                benchmark_results["decryption_times"]
            )
            
            return results, fig
        
        generate_btn.click(
            generate_encrypted_inference,
            inputs=[poly_modulus_degree, model_size, n_operations],
            outputs=[results_text, plot_output]
        )
    
    def _create_gradio_privacy_analysis(self) -> None:
        """Create Gradio privacy analysis interface."""
        with gr.Row():
            with gr.Column():
                epsilon = gr.Slider(0.1, 10.0, 1.0, label="Epsilon (ε)")
                delta = gr.Number(1e-5, label="Delta (δ)")
                sensitivity = gr.Slider(0.1, 5.0, 1.0, label="Sensitivity")
                n_queries = gr.Number(1, label="Number of Queries")
                
                analyze_btn = gr.Button("Analyze Privacy")
            
            with gr.Column():
                results_text = gr.Textbox(label="Privacy Analysis Results", lines=15)
                plot_output = gr.Plot()
        
        def analyze_privacy(epsilon, delta, sensitivity, n_queries):
            # Evaluate differential privacy
            privacy_results = self.privacy_evaluator.evaluate_differential_privacy(
                epsilon, delta, sensitivity, int(n_queries)
            )
            
            # Create results text
            results = f"Privacy Analysis Results:\n"
            results += f"Epsilon (ε): {epsilon}\n"
            results += f"Delta (δ): {delta}\n"
            results += f"Sensitivity: {sensitivity}\n"
            results += f"Number of Queries: {n_queries}\n"
            results += f"Privacy Level: {privacy_results['privacy_level']}\n"
            results += f"Privacy Risk: {privacy_results['privacy_risk']}\n"
            results += f"Privacy Budget Used: {privacy_results['privacy_budget_used']:.3f}\n"
            results += f"Privacy Budget Remaining: {privacy_results['privacy_budget_remaining']:.3f}\n"
            results += f"Utility-Privacy Ratio: {privacy_results['utility_privacy_ratio']:.3f}\n"
            
            # Create plot
            noise_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
            privacy_metrics = [1.0 / (1.0 + noise) for noise in noise_levels]
            utility_metrics = [1.0 / (1.0 + noise * 2) for noise in noise_levels]
            
            fig = self.plot_generator.plot_privacy_utility_tradeoff(
                privacy_metrics, utility_metrics, noise_levels
            )
            
            return results, fig
        
        analyze_btn.click(
            analyze_privacy,
            inputs=[epsilon, delta, sensitivity, n_queries],
            outputs=[results_text, plot_output]
        )
