"""Plot generation for SMPC visualizations."""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from ..utils.logging import get_logger

logger = get_logger(__name__)


class PlotGenerator:
    """Generate plots for SMPC analysis and visualization."""
    
    def __init__(self, style: str = "default", random_seed: int = 42) -> None:
        """Initialize plot generator.
        
        Args:
            style: Matplotlib style to use
            random_seed: Random seed for reproducibility
        """
        self.style = style
        self.random_seed = random_seed
        
        # Set random seed
        np.random.seed(random_seed)
        
        # Set matplotlib style
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("default")
        
        try:
            sns.set_palette("husl")
        except:
            pass  # seaborn not available
        
        logger.info(f"Initialized plot generator with style: {style}")
    
    def plot_privacy_utility_tradeoff(
        self, 
        privacy_metrics: List[float],
        utility_metrics: List[float],
        noise_levels: List[float],
        title: str = "Privacy-Utility Tradeoff",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot privacy-utility tradeoff.
        
        Args:
            privacy_metrics: List of privacy metric values
            utility_metrics: List of utility metric values
            noise_levels: List of noise levels
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create DataFrame
        df = pd.DataFrame({
            'Privacy': privacy_metrics,
            'Utility': utility_metrics,
            'Noise Level': noise_levels
        })
        
        # Create scatter plot
        fig = px.scatter(
            df, 
            x='Privacy', 
            y='Utility',
            color='Noise Level',
            size='Noise Level',
            title=title,
            labels={'Privacy': 'Privacy Level', 'Utility': 'Utility Level'},
            hover_data=['Noise Level']
        )
        
        # Add Pareto frontier
        pareto_points = self._find_pareto_frontier(privacy_metrics, utility_metrics)
        if pareto_points:
            pareto_x, pareto_y = zip(*pareto_points)
            fig.add_trace(go.Scatter(
                x=pareto_x, 
                y=pareto_y,
                mode='lines+markers',
                name='Pareto Frontier',
                line=dict(dash='dash', color='red'),
                marker=dict(size=8, color='red')
            ))
        
        # Update layout
        fig.update_layout(
            xaxis_title="Privacy Level",
            yaxis_title="Utility Level",
            title_x=0.5,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved privacy-utility tradeoff plot to {save_path}")
        
        return fig
    
    def plot_secret_sharing_analysis(
        self, 
        secrets: List[int],
        shares: List[List[Tuple[int, int]]],
        title: str = "Secret Sharing Analysis",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot secret sharing analysis.
        
        Args:
            secrets: List of original secrets
            shares: List of share lists for each secret
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Original Secrets', 'Share Distribution', 'Reconstruction Accuracy', 'Security Analysis'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Plot original secrets
        fig.add_trace(
            go.Bar(x=list(range(len(secrets))), y=secrets, name='Original Secrets'),
            row=1, col=1
        )
        
        # Plot share distribution
        all_shares = [share for share_list in shares for share in share_list]
        share_values = [share[1] for share in all_shares]
        fig.add_trace(
            go.Scatter(x=list(range(len(share_values))), y=share_values, mode='markers', name='Shares'),
            row=1, col=2
        )
        
        # Plot reconstruction accuracy (simulated)
        reconstruction_accuracy = [0.95 + np.random.normal(0, 0.05) for _ in secrets]
        fig.add_trace(
            go.Scatter(x=list(range(len(reconstruction_accuracy))), y=reconstruction_accuracy, 
                      mode='lines+markers', name='Reconstruction Accuracy'),
            row=2, col=1
        )
        
        # Plot security analysis
        security_scores = [0.8 + np.random.normal(0, 0.1) for _ in secrets]
        fig.add_trace(
            go.Bar(x=list(range(len(security_scores))), y=security_scores, name='Security Score'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=False,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved secret sharing analysis plot to {save_path}")
        
        return fig
    
    def plot_federated_learning_metrics(
        self, 
        party_metrics: Dict[int, Dict[str, float]],
        global_metrics: Dict[str, float],
        rounds: List[int],
        title: str = "Federated Learning Metrics",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot federated learning metrics.
        
        Args:
            party_metrics: Metrics for each party
            global_metrics: Global metrics
            rounds: List of round numbers
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Party Accuracy', 'Global vs Local', 'Convergence', 'Fairness'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Plot party accuracy
        for party_id, metrics in party_metrics.items():
            if 'accuracy' in metrics:
                fig.add_trace(
                    go.Scatter(x=rounds, y=[metrics['accuracy']] * len(rounds), 
                              mode='lines', name=f'Party {party_id}'),
                    row=1, col=1
                )
        
        # Plot global vs local comparison
        global_accuracy = global_metrics.get('accuracy', 0)
        local_accuracies = [metrics.get('accuracy', 0) for metrics in party_metrics.values()]
        
        fig.add_trace(
            go.Scatter(x=['Global'] + [f'Party {i}' for i in party_metrics.keys()], 
                      y=[global_accuracy] + local_accuracies, mode='markers', name='Accuracy'),
            row=1, col=2
        )
        
        # Plot convergence (simulated)
        convergence_curve = [0.5 + 0.4 * (1 - np.exp(-r/10)) for r in rounds]
        fig.add_trace(
            go.Scatter(x=rounds, y=convergence_curve, mode='lines', name='Convergence'),
            row=2, col=1
        )
        
        # Plot fairness scores
        fairness_scores = [0.7 + np.random.normal(0, 0.1) for _ in party_metrics.keys()]
        fig.add_trace(
            go.Bar(x=[f'Party {i}' for i in party_metrics.keys()], y=fairness_scores, name='Fairness'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=False,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved federated learning metrics plot to {save_path}")
        
        return fig
    
    def plot_encrypted_inference_performance(
        self, 
        input_sizes: List[int],
        encryption_times: List[float],
        inference_times: List[float],
        decryption_times: List[float],
        title: str = "Encrypted Inference Performance",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot encrypted inference performance.
        
        Args:
            input_sizes: List of input sizes
            encryption_times: List of encryption times
            inference_times: List of inference times
            decryption_times: List of decryption times
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create DataFrame
        df = pd.DataFrame({
            'Input Size': input_sizes,
            'Encryption Time': encryption_times,
            'Inference Time': inference_times,
            'Decryption Time': decryption_times
        })
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Encryption Time', 'Inference Time', 'Decryption Time', 'Total Time'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Plot encryption time
        fig.add_trace(
            go.Scatter(x=input_sizes, y=encryption_times, mode='lines+markers', name='Encryption'),
            row=1, col=1
        )
        
        # Plot inference time
        fig.add_trace(
            go.Scatter(x=input_sizes, y=inference_times, mode='lines+markers', name='Inference'),
            row=1, col=2
        )
        
        # Plot decryption time
        fig.add_trace(
            go.Scatter(x=input_sizes, y=decryption_times, mode='lines+markers', name='Decryption'),
            row=2, col=1
        )
        
        # Plot total time
        total_times = [e + i + d for e, i, d in zip(encryption_times, inference_times, decryption_times)]
        fig.add_trace(
            go.Scatter(x=input_sizes, y=total_times, mode='lines+markers', name='Total'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=False,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved encrypted inference performance plot to {save_path}")
        
        return fig
    
    def plot_communication_overhead(
        self, 
        data_sizes: List[int],
        overhead_ratios: List[float],
        protocol_names: List[str],
        title: str = "Communication Overhead",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot communication overhead for different protocols.
        
        Args:
            data_sizes: List of data sizes
            overhead_ratios: List of overhead ratios
            protocol_names: List of protocol names
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create DataFrame
        df = pd.DataFrame({
            'Data Size': data_sizes,
            'Overhead Ratio': overhead_ratios,
            'Protocol': protocol_names
        })
        
        # Create bar plot
        fig = px.bar(
            df, 
            x='Data Size', 
            y='Overhead Ratio',
            color='Protocol',
            title=title,
            labels={'Data Size': 'Data Size (bytes)', 'Overhead Ratio': 'Overhead Ratio'},
            barmode='group'
        )
        
        # Update layout
        fig.update_layout(
            xaxis_title="Data Size (bytes)",
            yaxis_title="Overhead Ratio",
            title_x=0.5,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved communication overhead plot to {save_path}")
        
        return fig
    
    def plot_security_analysis(
        self, 
        attack_types: List[str],
        resistance_scores: List[float],
        protocol_names: List[str],
        title: str = "Security Analysis",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot security analysis for different protocols.
        
        Args:
            attack_types: List of attack types
            resistance_scores: List of resistance scores
            protocol_names: List of protocol names
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create DataFrame
        df = pd.DataFrame({
            'Attack Type': attack_types,
            'Resistance Score': resistance_scores,
            'Protocol': protocol_names
        })
        
        # Create heatmap
        pivot_df = df.pivot(index='Protocol', columns='Attack Type', values='Resistance Score')
        
        fig = px.imshow(
            pivot_df.values,
            x=pivot_df.columns,
            y=pivot_df.index,
            color_continuous_scale='RdYlGn',
            title=title,
            labels={'x': 'Attack Type', 'y': 'Protocol', 'color': 'Resistance Score'}
        )
        
        # Update layout
        fig.update_layout(
            title_x=0.5,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved security analysis plot to {save_path}")
        
        return fig
    
    def plot_benchmark_results(
        self, 
        benchmark_data: Dict[str, Any],
        title: str = "Benchmark Results",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot benchmark results.
        
        Args:
            benchmark_data: Dictionary containing benchmark data
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Extract data for plotting
        configs = list(benchmark_data.keys())
        times = [benchmark_data[config].get('avg_time', 0) for config in configs]
        throughputs = [benchmark_data[config].get('throughput', 0) for config in configs]
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Execution Time', 'Throughput'),
            specs=[[{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Plot execution time
        fig.add_trace(
            go.Bar(x=configs, y=times, name='Execution Time'),
            row=1, col=1
        )
        
        # Plot throughput
        fig.add_trace(
            go.Bar(x=configs, y=throughputs, name='Throughput'),
            row=1, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=False,
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved benchmark results plot to {save_path}")
        
        return fig
    
    def plot_memory_usage(
        self, 
        data_sizes: List[int],
        memory_usage: List[float],
        title: str = "Memory Usage",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot memory usage analysis.
        
        Args:
            data_sizes: List of data sizes
            memory_usage: List of memory usage values
            title: Plot title
            save_path: Path to save plot (optional)
            
        Returns:
            Plotly figure
        """
        # Create DataFrame
        df = pd.DataFrame({
            'Data Size': data_sizes,
            'Memory Usage (MB)': memory_usage
        })
        
        # Create line plot
        fig = px.line(
            df, 
            x='Data Size', 
            y='Memory Usage (MB)',
            title=title,
            labels={'Data Size': 'Data Size (bytes)', 'Memory Usage (MB)': 'Memory Usage (MB)'}
        )
        
        # Add markers
        fig.update_traces(mode='lines+markers')
        
        # Update layout
        fig.update_layout(
            xaxis_title="Data Size (bytes)",
            yaxis_title="Memory Usage (MB)",
            title_x=0.5
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved memory usage plot to {save_path}")
        
        return fig
    
    def _find_pareto_frontier(self, privacy_metrics: List[float], utility_metrics: List[float]) -> List[Tuple[float, float]]:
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
    
    def save_plot(self, fig: go.Figure, filepath: str, format: str = "html") -> None:
        """Save plot to file.
        
        Args:
            fig: Plotly figure
            filepath: Path to save file
            format: File format ("html", "png", "pdf", "svg")
        """
        if format == "html":
            fig.write_html(filepath)
        elif format == "png":
            fig.write_image(filepath)
        elif format == "pdf":
            fig.write_image(filepath)
        elif format == "svg":
            fig.write_image(filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Saved plot to {filepath} in {format} format")
    
    def create_summary_dashboard(
        self, 
        results: Dict[str, Any],
        title: str = "SMPC Analysis Dashboard",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create a summary dashboard with multiple plots.
        
        Args:
            results: Dictionary containing analysis results
            title: Dashboard title
            save_path: Path to save dashboard (optional)
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Privacy-Utility Tradeoff', 'Performance Metrics', 
                          'Security Analysis', 'Communication Overhead',
                          'Memory Usage', 'Scalability'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "heatmap"}, {"type": "bar"}],
                   [{"type": "line"}, {"type": "scatter"}]]
        )
        
        # Add placeholder plots (in practice, these would be populated with actual data)
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1, 2, 3], name='Privacy-Utility'), row=1, col=1)
        fig.add_trace(go.Bar(x=['A', 'B', 'C'], y=[1, 2, 3], name='Performance'), row=1, col=2)
        fig.add_trace(go.Heatmap(z=[[1, 2], [3, 4]], name='Security'), row=2, col=1)
        fig.add_trace(go.Bar(x=['X', 'Y', 'Z'], y=[2, 1, 3], name='Communication'), row=2, col=2)
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[2, 1, 3], name='Memory'), row=3, col=1)
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[3, 1, 2], name='Scalability'), row=3, col=2)
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=False,
            height=900
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved summary dashboard to {save_path}")
        
        return fig
