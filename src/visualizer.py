import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional
from loguru import logger


class AnomalyVisualizer:
    @staticmethod
    def plot_scores(scores: np.ndarray, labels: np.ndarray, save_path=None):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(scores[labels == 0], bins=50, alpha=0.7, label="Normal", color="steelblue")
        ax1.hist(scores[labels == 1], bins=50, alpha=0.7, label="Anomaly", color="crimson")
        ax1.set_xlabel("Anomaly Score"); ax1.set_ylabel("Count")
        ax1.set_title("Anomaly Score Distribution"); ax1.legend()
        ax2.scatter(range(len(scores)), scores, c=labels, cmap="coolwarm", s=10, alpha=0.6)
        ax2.axhline(np.percentile(scores, 90), color="red", linestyle="--", label="90th percentile")
        ax2.set_xlabel("Sample Index"); ax2.set_ylabel("Anomaly Score")
        ax2.set_title("Score Scatter"); ax2.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_2d_projection(X, labels, save_path=None):
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        plt.figure(figsize=(8, 6))
        plt.scatter(X_2d[labels == 0, 0], X_2d[labels == 0, 1], c="steelblue", s=20, alpha=0.5, label="Normal")
        plt.scatter(X_2d[labels == 1, 0], X_2d[labels == 1, 1], c="crimson", s=40, alpha=0.8, label="Anomaly", edgecolors="black")
        plt.xlabel("PC1"); plt.ylabel("PC2")
        plt.title("PCA Projection — Normal vs Anomaly"); plt.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
