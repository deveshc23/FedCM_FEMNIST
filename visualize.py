"""
visualize.py — Generate comparison plots from FedCM / FedAvg results.

Plots produced:
  1. final_accuracy_comparison.png  — bar chart: FedAvg vs FedCM across all datasets
  2. accuracy_curves_{dataset}.png  — per-round accuracy curves for each dataset
  3. fedcm_dynamics_{dataset}.png   — FedCM cluster count + migrations over time

Usage:
    python visualize.py                     # all datasets
    python visualize.py --dataset femnist   # single dataset
"""

import argparse
import json
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [VIZ] %(message)s")
log = logging.getLogger(__name__)

RESULTS_DIR = "results"
PLOT_DIR = "results_plots"

# Colour palette
C_FEDCM  = "#2563EB"   # blue
C_FEDAVG = "#DC2626"   # red
C_CLUSTER = "#7C3AED"  # purple
C_MIGR   = "#0891B2"   # teal

DATASET_LABELS = {
    "cifar10":      "CIFAR-10",
    "cifar100":     "CIFAR-100",
    "fashion_mnist":"F-MNIST",
    "svhn":         "SVHN",
    "femnist":      "FEMNIST",
}

ALL_DATASETS = list(DATASET_LABELS.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _save(fig, filename: str):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    log.info(f"  Saved → {path}")
    plt.close(fig)


def _results_path(dataset: str, algorithm: str) -> str:
    return os.path.join(RESULTS_DIR, f"{dataset}_{algorithm}", "results.json")


# ---------------------------------------------------------------------------
# Plot 1: Final accuracy bar chart across all datasets
# ---------------------------------------------------------------------------

def plot_final_accuracy_comparison(datasets: list[str]):
    """Bar chart: FedAvg vs FedCM final accuracy across all datasets."""
    labels, acc_avg, acc_fedcm = [], [], []

    for ds in datasets:
        r_avg  = _load(_results_path(ds, "fedavg"))
        r_fedcm = _load(_results_path(ds, "fedcm"))
        if r_avg is None and r_fedcm is None:
            continue
        labels.append(DATASET_LABELS.get(ds, ds))
        acc_avg.append(r_avg[-1].get("accuracy", 0) * 100 if r_avg else 0)
        acc_fedcm.append(r_fedcm[-1].get("accuracy", 0) * 100 if r_fedcm else 0)

    if not labels:
        log.warning("No results found for final accuracy bar chart.")
        return

    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w / 2, acc_avg,   w, label="FedAvg", color=C_FEDAVG, alpha=0.9)
    ax.bar(x + w / 2, acc_fedcm, w, label="FedCM",  color=C_FEDCM,  alpha=0.9)

    for i, (a, b) in enumerate(zip(acc_avg, acc_fedcm)):
        if a > 0:
            ax.text(i - w / 2, a + 0.8, f"{a:.1f}%", ha="center", va="bottom", fontsize=8)
        if b > 0:
            ax.text(i + w / 2, b + 0.8, f"{b:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Final Test Accuracy (%)", fontsize=12)
    ax.set_title("FedCM vs FedAvg — Final Accuracy Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, "final_accuracy_comparison.png")


# ---------------------------------------------------------------------------
# Plot 2: Accuracy curves per dataset
# ---------------------------------------------------------------------------

def plot_accuracy_curves(dataset: str):
    """Round-by-round accuracy curves: FedAvg vs FedCM overlay."""
    r_avg   = _load(_results_path(dataset, "fedavg"))
    r_fedcm = _load(_results_path(dataset, "fedcm"))

    if r_avg is None and r_fedcm is None:
        log.warning(f"No results for {dataset} — skipping accuracy curve.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ds_label = DATASET_LABELS.get(dataset, dataset)

    if r_avg:
        rounds = [r["round"] for r in r_avg]
        accs   = [r["accuracy"] * 100 for r in r_avg]
        ax.plot(rounds, accs, color=C_FEDAVG, linewidth=2, label="FedAvg")

    if r_fedcm:
        rounds = [r["round"] for r in r_fedcm]
        accs   = [r["accuracy"] * 100 for r in r_fedcm]
        ax.plot(rounds, accs, color=C_FEDCM, linewidth=2, label="FedCM")

    ax.set_xlabel("Round", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title(f"{ds_label} — Accuracy over Rounds", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, f"accuracy_curves_{dataset}.png")


# ---------------------------------------------------------------------------
# Plot 3: FedCM dynamics (clusters + migrations)
# ---------------------------------------------------------------------------

def plot_fedcm_dynamics(dataset: str):
    """Two-panel: cluster count and migration events over rounds (FedCM only)."""
    res = _load(_results_path(dataset, "fedcm"))
    if not res:
        log.warning(f"No FedCM results for {dataset} — skipping dynamics plot.")
        return

    rounds     = [r["round"]       for r in res]
    n_clusters = [r.get("num_clusters", 1) for r in res]
    migrations = [r.get("migrations", 0)   for r in res]
    ds_label   = DATASET_LABELS.get(dataset, dataset)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle(f"FedCM Dynamics — {ds_label}", fontsize=12, fontweight="bold")

    ax1.step(rounds, n_clusters, color=C_CLUSTER, linewidth=2, where="post")
    ax1.fill_between(rounds, n_clusters, alpha=0.12, color=C_CLUSTER, step="post")
    ax1.set_ylabel("# Clusters", fontsize=10, color=C_CLUSTER)
    ax1.tick_params(axis="y", labelcolor=C_CLUSTER)
    ax1.grid(linestyle="--", alpha=0.4)

    bar_w = max(1, (rounds[-1] - rounds[0]) // max(len(rounds), 1)) if len(rounds) > 1 else 1
    ax2.bar(rounds, migrations, color=C_MIGR, alpha=0.7, width=bar_w)
    ax2.set_ylabel("Migrations / Round", fontsize=10, color=C_MIGR)
    ax2.set_xlabel("Round", fontsize=10)
    ax2.tick_params(axis="y", labelcolor=C_MIGR)
    ax2.grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save(fig, f"fedcm_dynamics_{dataset}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualise FedCM / FedAvg results.")
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Restrict to a single dataset (e.g. femnist). Default: all."
    )
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else ALL_DATASETS

    log.info("--- Plot 1: Final accuracy comparison ---")
    plot_final_accuracy_comparison(datasets)

    for ds in datasets:
        log.info(f"--- Plots for {ds} ---")
        plot_accuracy_curves(ds)
        plot_fedcm_dynamics(ds)

    log.info("Visualization complete.")


if __name__ == "__main__":
    main()
