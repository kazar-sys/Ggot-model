# data_visualization.py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_gwd_curve(gwd_dict):
    """
    Affiche la courbe du Global Wasserstein Distance (GWD) selon les stades.
    """
    stages = sorted(gwd_dict.keys())
    values = [gwd_dict[s] for s in stages]
    plt.figure(figsize=(8, 5))
    plt.plot(stages, values, marker='o', linestyle='-', linewidth=2)
    plt.title("Global Wasserstein Distance par stade", fontsize=14)
    plt.xlabel("Stage")
    plt.ylabel("GWD")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_lwd_heatmap(lwd_scores, top_k=100):
    lwd_scores = np.array(lwd_scores)
    idx_top = np.argsort(-lwd_scores)[:top_k]
    values_top = lwd_scores[idx_top]

    plt.figure(figsize=(10, 4))
    sns.heatmap(values_top[np.newaxis, :],
                cmap='viridis', cbar=True,
                xticklabels=idx_top, yticklabels=['LWD'])
    plt.title(f"Top {top_k} Trigger Molecules (LWD scores)")
    plt.xlabel("Gene index")
    plt.tight_layout()
    plt.show()
