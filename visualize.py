import json
import logging
import os
import matplotlib
import sys

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [VIZ] %(message)s")
log = logging.getLogger(__name__)

PLOT_DIR = os.environ.get("PLOT_DIR", "results_plots")
RESULTS_BASE_DIR = "results"

C_FEDCM = "#2563EB"  # Blue
C_FEDAVG = "#DC2626" # Red
C_CLUSTER = "#7C3AED"
C_MIGR = "#0891B2"

def load_results(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def _save(fig, filename: str):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    log.info(f"  Saved -> {path}")

def plot_final_accuracy_comparison():
    """Bar chart comparing FedAvg vs FedCM on all datasets."""
    datasets = ["cifar10", "cifar100", "fashion_mnist", "svhn", "femnist"]
    labels = ["CIFAR-10", "CIFAR-100", "F-MNIST", "SVHN", "FEMNIST"]
    
    acc_avg = []
    acc_fedcm = []
    
    for ds in datasets:
        r_avg = load_results(os.path.join(RESULTS_BASE_DIR, f"{ds}_fedavg", "results.json"))
        r_cm = load_results(os.path.join(RESULTS_BASE_DIR, f"{ds}_fedcm", "results.json"))
        
        acc_avg.append((r_avg[-1].get("accuracy", 0) * 100) if r_avg else 0)
        acc_fedcm.append((r_cm[-1].get("accuracy", 0) * 100) if r_cm else 0)
            
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - width/2, acc_avg, width, label='FedAvg', color=C_FEDAVG)
    rects2 = ax.bar(x + width/2, acc_fedcm, width, label='FedCM', color=C_FEDCM)

    ax.set_ylabel('Final Test Accuracy (%)')
    ax.set_title('Performance Comparison Across All Datasets', fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _save(fig, "final_accuracy_comparison.png")
    plt.close(fig)

def plot_femnist_dynamics():
    """Two-panel plot for FedCM FEMNIST showing clusters and migrations over time."""
    res_fedcm = load_results(os.path.join(RESULTS_BASE_DIR, "femnist_fedcm", "results.json"))
    if not res_fedcm:
        log.warning("Missing FEMNIST results for dynamics plot.")
        return
        
    rounds = [r["round"] for r in res_fedcm]
    n_clusters = [r.get("num_clusters", 1) for r in res_fedcm]
    migrations = [r.get("migrations", 0) for r in res_fedcm]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("FedCM Dynamics on FEMNIST", fontweight="bold")
    
    # Clusters
    ax1.step(rounds, n_clusters, color=C_CLUSTER, linewidth=2, where="post")
    ax1.fill_between(rounds, n_clusters, alpha=0.1, color=C_CLUSTER, step="post")
    ax1.set_ylabel("# Clusters", color=C_CLUSTER, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    
    # Migrations
    width = max(1, rounds[-1] // max(len(rounds), 1))
    ax2.bar(rounds, migrations, color=C_MIGR, alpha=0.6, width=width)
    ax2.set_ylabel("Migrations per Round", color=C_MIGR, fontweight="bold")
    ax2.set_xlabel("Round")
    ax2.grid(True, linestyle="--", alpha=0.4)
    
    _save(fig, "femnist_dynamics.png")
    plt.close(fig)

def main():
    plot_final_accuracy_comparison()
    plot_femnist_dynamics()
    log.info("Visualization complete.")

if __name__ == "__main__":
    main()
