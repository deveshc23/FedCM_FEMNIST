"""
run_experiments.py — Full experiment suite for the FedCM report.

Four tiers of experiments:
  Tier 1 — FedAvg baseline on every dataset.
  Tier 2 — FedCM (current best config, 200 rounds).
  Tier 3 — FedCM with exact paper hyperparameters (IJCAI-25 §5.1, 200 rounds).
  Tier 4 — FedCM Improved (bug-fixed + tuned: migrate_after=20 for stability).

Changes vs prior version:
    - P3.1: Added Tier 3 (paper-exact FedCM at 200 rounds).
    - P3.2: Added Tier 4 (improved FedCM with migrate_after=20).
    - P2.1: All tiers now explicitly pass --rounds (default was silently 300
            before; now it is 200 to match paper §5.1).

FEMNIST uses natural writer-based partitioning; all others use pathological.

Usage:
    python run_experiments.py                # full run (all 4 tiers)
    python run_experiments.py --dry_run      # 2-round smoke test
    python run_experiments.py --tier 1      # only FedAvg baselines
    python run_experiments.py --tier 2      # only FedCM current
    python run_experiments.py --tier 3      # only FedCM paper-exact
    python run_experiments.py --tier 4      # only FedCM improved
    python run_experiments.py --tier 1,3    # FedAvg + paper-exact
"""

import os
import subprocess
import sys
import argparse


# Set HF cache directory relative to this file.
os.environ["HF_DATASETS_CACHE"] = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hf_dataset_cache"
)

# Use the current python executable to launch subprocesses
PYTHON = sys.executable

BASE_DIR = "results"

# ---------------------------------------------------------------------------
# Shared flags applied to every experiment
# We will populate this dynamically in build_experiments based on argparse
COMMON = []

# ---------------------------------------------------------------------------
# Dataset → partition flag
# ---------------------------------------------------------------------------
def _partition_flag(dataset: str) -> list[str]:
    if dataset == "femnist":
        return ["--partition", "natural"]
    return []   # pathological is the default


def run_experiment(label: str, cmd: list[str], dry_run: bool = False):
    print("=" * 70)
    print(f"  {label}")
    print("=" * 70)

    if dry_run:
        cmd = cmd + ["--rounds", "2", "--warmup_rounds", "1",
                     "--clients_per_round", "2", "--eval_every", "1"]

    print("CMD:", " ".join(str(c) for c in cmd))
    try:
        subprocess.run(cmd, check=True)
        print(f"[SUCCESS] {label}\n")
    except subprocess.CalledProcessError as e:
        print(f"[FAILED]  {label}: {e}\n")


def build_experiments(num_cores: int, dry_run: bool = False) -> dict[int, list[tuple[str, list[str]]]]:
    """
    Returns a dict keyed by tier number, each value is a list of
    (label, cmd) tuples.

    Tier 1: FedAvg baseline
    Tier 2: FedCM (current best, 200 rounds)
    Tier 3: FedCM paper-exact (IJCAI-25 §5.1 hyperparams, 200 rounds)
    Tier 4: FedCM improved (bug-fixed + migrate_after=20 for direction stability)
    """
    os.makedirs(BASE_DIR, exist_ok=True)

    datasets = ["cifar10", "cifar100", "fashion_mnist", "svhn", "femnist"]

    # Add num_cores to common flags so every run gets it
    global COMMON
    COMMON = ["--num_cores", str(num_cores)]

    tiers: dict[int, list] = {1: [], 2: [], 3: [], 4: []}

    for ds in datasets:
        part_flag = _partition_flag(ds)
        out_base = os.path.join(BASE_DIR, ds)

        # ------------------------------------------------------------------
        # TIER 1 — FedAvg baseline
        # ------------------------------------------------------------------
        out_fedavg = f"{out_base}_fedavg"
        os.makedirs(out_fedavg, exist_ok=True)
        tiers[1].append((
            f"FedAvg | {ds}",
            [PYTHON, "main.py",
             "--dataset", ds,
             "--algorithm", "fedavg",
             "--rounds", "200",          # P2.1: explicit, matches paper §5.1
             "--out_dir", out_fedavg,
             ] + part_flag + COMMON
        ))

        # ------------------------------------------------------------------
        # TIER 2 — FedCM (current best config)
        # ------------------------------------------------------------------
        out_fedcm = f"{out_base}_fedcm"
        os.makedirs(out_fedcm, exist_ok=True)
        tiers[2].append((
            f"FedCM  | {ds}",
            [PYTHON, "main.py",
             "--dataset", ds,
             "--algorithm", "fedcm",
             "--rounds", "200",          # P2.1: explicit
             "--warmup_rounds", "5",
             "--local_epochs", "10",
             "--lr", "0.001",
             "--momentum", "0.9",
             "--num_clients", "100",
             "--clients_per_round", "10",
             "--migration_tau", "0.4",
             "--migrate_after", "0",
             "--similarity_threshold", "0.0",
             "--louvain_resolution", "1.0",
             "--cluster_ema", "0.0",
             "--out_dir", out_fedcm,
             ] + part_flag + COMMON
        ))

        # ------------------------------------------------------------------
        # TIER 3 — FedCM Paper-Exact (IJCAI-25 §5.1)    (P3.1)
        # Identical to Tier 2 — serves as the reproducible reference run
        # with all paper defaults explicitly stated.
        # ------------------------------------------------------------------
        out_fedcm_paper = f"{out_base}_fedcm_paper"
        os.makedirs(out_fedcm_paper, exist_ok=True)
        tiers[3].append((
            f"FedCM (paper) | {ds}",
            [PYTHON, "main.py",
             "--dataset", ds,
             "--algorithm", "fedcm",
             "--rounds", "200",          # paper §5.1
             "--warmup_rounds", "5",     # paper §5.1
             "--local_epochs", "10",     # paper §5.1
             "--lr", "0.001",            # paper §5.1
             "--momentum", "0.9",        # paper §5.1 (SGD with momentum)
             "--num_clients", "100",     # paper §5.1
             "--clients_per_round", "10",# paper §5.1
             "--migration_tau", "0.4",   # paper Eq.(8) threshold
             "--migrate_after", "0",     # active from round 1
             "--similarity_threshold", "0.0",   # paper §4.1 implicit
             "--louvain_resolution", "1.0",      # Louvain default
             "--cluster_ema", "0.0",             # no EMA (paper default)
             "--varrho", "0.20",         # paper §5.3 pathological label skew
             "--out_dir", out_fedcm_paper,
             ] + part_flag + COMMON
        ))

        # ------------------------------------------------------------------
        # TIER 4 — FedCM Improved                        (P3.2)
        # Includes the P1.1 bug fix (already in server.py) and delays
        # migration by 20 rounds to let θ̄_c stabilise before reassigning.
        # EMA=0.3 applied to θ̄_c for smoothing across sparse rounds.
        # ------------------------------------------------------------------
        out_fedcm_improved = f"{out_base}_fedcm_improved"
        os.makedirs(out_fedcm_improved, exist_ok=True)
        tiers[4].append((
            f"FedCM (improved) | {ds}",
            [PYTHON, "main.py",
             "--dataset", ds,
             "--algorithm", "fedcm",
             "--rounds", "200",
             "--warmup_rounds", "5",
             "--local_epochs", "10",
             "--lr", "0.001",
             "--momentum", "0.9",
             "--num_clients", "100",
             "--clients_per_round", "10",
             "--migration_tau", "0.4",
             "--migrate_after", "20",    # delay: let θ̄_c stabilise first
             "--similarity_threshold", "0.0",
             "--louvain_resolution", "1.0",
             "--cluster_ema", "0.3",     # 30% EMA smoothing on θ̄_c
             "--varrho", "0.20",
             "--out_dir", out_fedcm_improved,
             ] + part_flag + COMMON
        ))

    return tiers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true",
                        help="Quick 2-round smoke test for all experiments.")
    parser.add_argument("--tier", type=str, default="1,2,3,4",
                        help="Comma-separated tiers to run: 1=FedAvg, "
                             "2=FedCM, 3=FedCM-paper, 4=FedCM-improved. "
                             "Default: all.")
    parser.add_argument("--num_cores", type=int, default=32,
                        help="Number of CPU cores to use. Default: 32.")
    args = parser.parse_args()

    selected_tiers = {int(t.strip()) for t in args.tier.split(",") if t.strip()}
    tiers = build_experiments(num_cores=args.num_cores, dry_run=args.dry_run)

    tier_labels = {
        1: "TIER 1 — FedAvg Baselines",
        2: "TIER 2 — FedCM (Current Best)",
        3: "TIER 3 — FedCM Paper-Exact (IJCAI-25 §5.1)",
        4: "TIER 4 — FedCM Improved (migrate_after=20, EMA=0.3)",
    }

    for tier_num in sorted(selected_tiers):
        if tier_num not in tiers:
            print(f"Unknown tier {tier_num}, skipping.")
            continue
        print(f"\n{'#'*70}")
        print(f"  {tier_labels[tier_num]}")
        print(f"{'#'*70}\n")
        for label, cmd in tiers[tier_num]:
            run_experiment(label, cmd, dry_run=args.dry_run)

    print("\nAll selected experiments completed!")
    print("Run `python visualize.py` to generate comparison plots.")


if __name__ == "__main__":
    main()
