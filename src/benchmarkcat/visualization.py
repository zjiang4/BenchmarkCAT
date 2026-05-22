"""
Visualization module for BenchmarkCAT

Provides plotting functions for CAT results using matplotlib.
"""

import logging
from typing import List, Optional, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("matplotlib not available. Install with: pip install matplotlib")

from ..core.result_analyzer import CATResult


class CATVisualizer:
    """Visualization tools for CAT results."""
    
    def __init__(self, figsize: tuple = (12, 8), style: str = "seaborn-v0_8-whitegrid"):
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size
            style: Matplotlib style
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for visualization")
        
        self.figsize = figsize
        try:
            plt.style.use(style)
        except:
            plt.style.use("default")
    
    def plot_theta_progress(
        self,
        result: CATResult,
        title: str = "Ability Estimation Progress",
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Plot theta estimates across test items.
        
        Args:
            result: CAT result
            title: Plot title
            save_path: Path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        items = list(range(1, len(result.theta_estimates) + 1))
        ax.plot(items, result.theta_estimates, 'b-o', linewidth=2, markersize=6)
        ax.fill_between(
            items,
            [t - 1.96 * s for t, s in zip(result.theta_estimates, result.sem_history)],
            [t + 1.96 * s for t, s in zip(result.theta_estimates, result.sem_history)],
            alpha=0.2,
            color='blue'
        )
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel("Item Number")
        ax.set_ylabel(r"Ability Estimate ($\theta$)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_sem_progress(
        self,
        result: CATResult,
        title: str = "Standard Error of Measurement",
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Plot SEM across test items.
        
        Args:
            result: CAT result
            title: Plot title
            save_path: Path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        items = list(range(1, len(result.sem_history) + 1))
        ax.plot(items, result.sem_history, 'r-o', linewidth=2, markersize=6)
        
        ax.set_xlabel("Item Number")
        ax.set_ylabel("Standard Error of Measurement")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_responses(
        self,
        result: CATResult,
        title: str = "Response Pattern",
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Plot response pattern.
        
        Args:
            result: CAT result
            title: Plot title
            save_path: Path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        items = list(range(1, len(result.responses) + 1))
        colors = ['green' if r == 1 else 'red' for r in result.responses]
        
        ax.bar(items, result.responses, color=colors, alpha=0.7)
        ax.set_ylim(-0.1, 1.1)
        ax.set_xlabel("Item Number")
        ax.set_ylabel("Response (0=Incorrect, 1=Correct)")
        ax.set_title(f"{title}\nAccuracy: {result.accuracy:.1%}")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Incorrect', 'Correct'])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def plot_combined(
        self,
        result: CATResult,
        title: str = "CAT Test Results",
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Create combined visualization.
        
        Args:
            result: CAT result
            title: Plot title
            save_path: Path to save figure
            show: Whether to display figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        # Plot 1: Theta progress
        ax1 = axes[0, 0]
        items = list(range(1, len(result.theta_estimates) + 1))
        ax1.plot(items, result.theta_estimates, 'b-o', linewidth=2)
        ax1.fill_between(
            items,
            [t - 1.96 * s for t, s in zip(result.theta_estimates, result.sem_history)],
            [t + 1.96 * s for t, s in zip(result.theta_estimates, result.sem_history)],
            alpha=0.2,
            color='blue'
        )
        ax1.set_xlabel("Item Number")
        ax1.set_ylabel(r"$\theta$")
        ax1.set_title("Ability Estimation")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: SEM progress
        ax2 = axes[0, 1]
        ax2.plot(items, result.sem_history, 'r-o', linewidth=2)
        ax2.set_xlabel("Item Number")
        ax2.set_ylabel("SEM")
        ax2.set_title("Standard Error of Measurement")
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Response pattern
        ax3 = axes[1, 0]
        colors = ['green' if r == 1 else 'red' for r in result.responses]
        ax3.bar(range(1, len(result.responses) + 1), result.responses, color=colors, alpha=0.7)
        ax3.set_xlabel("Item Number")
        ax3.set_ylabel("Response")
        ax3.set_title(f"Response Pattern (Accuracy: {result.accuracy:.1%})")
        ax3.set_ylim(-0.1, 1.1)
        
        # Plot 4: Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        summary_text = (
            f"Final θ: {result.final_theta:.3f}\n"
            f"95% CI: [{result.ci_lower:.3f}, {result.ci_upper:.3f}]\n"
            f"Final SEM: {result.final_sem:.3f}\n"
            f"Items Administered: {result.num_items}\n"
            f"Accuracy: {result.accuracy:.1%}\n"
            f"Duration: {result.test_duration:.1f}s\n"
            f"Stop Reason: {result.stop_reason}"
        )
        ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes,
                fontsize=12, verticalalignment='center',
                horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax4.set_title("Summary")
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig


def visualize_result(
    result: CATResult,
    plot_type: str = "combined",
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Convenience function for visualizing CAT results.
    
    Args:
        result: CAT result
        plot_type: "combined", "theta", "sem", or "responses"
        save_path: Path to save figure
        show: Whether to display figure
        
    Returns:
        Matplotlib figure
    """
    visualizer = CATVisualizer()
    
    if plot_type == "combined":
        return visualizer.plot_combined(result, save_path=save_path, show=show)
    elif plot_type == "theta":
        return visualizer.plot_theta_progress(result, save_path=save_path, show=show)
    elif plot_type == "sem":
        return visualizer.plot_sem_progress(result, save_path=save_path, show=show)
    elif plot_type == "responses":
        return visualizer.plot_responses(result, save_path=save_path, show=show)
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")
