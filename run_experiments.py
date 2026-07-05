"""
run_experiments.py — Full experiment suite for the FedCM report (IJCAI-25).

Runs FedAvg and FedCM on all five datasets:
    cifar10, cifar100, fashion_mnist, svhn, femnist

FEMNIST uses natural (writer-based) partitioning; all others use pathological.

Usage:
    python run_experiments.py                  # all experiments
    python run_experiments.py --dry_run        # 2-round smoke test per experiment
    python run_experiments.py --tier 1         # FedAvg only
    python run_experiments.py --tier 2         # FedCM only
    python run_experiments.py --dataset femnist  # single dataset, both algorithms
"""

import argparse
import os
import subprocess
import sys

# Point HF cache to the project-local cache directory.
os.environ["HF_DATASETS_CACHE"] = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hf_dataset_cache"
)

PYTHON = sys.executable
RESULTS_DIR = "results"

# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

ALL_DATASETS = ["cifar10", "cifar100", "fashion_mnist", "svhn", "femnist"]


def _partition_flag(dataset: str) -> list[str]:
    """FEMNIST uses natural (writer-based) partitioning; others use pathological."""
    if dataset == "femnist":
        return ["--partition", "natural"]
    return []


# ---------------------------------------------------------------------------
# Experiment builder
# ---------------------------------------------------------------------------

def build_experiments(num_cores: int, datasets: list[str]) -> dict[int, list]:
    """
    Returns a dict keyed by tier:
        Tier 1: FedAvg baselines
        Tier 2: FedCM

    Each value is a list of (label, cmd) tuples.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    common = ["--num_cores", str(num_cores)]
    tiers: dict[int, list] = {1: [], 2: []}

    for ds in datasets:
        part = _partition_flag(ds)
        out_base = os.path.join(RESULTS_DIR, ds)

        # Use full dataset for FEMNIST
        if ds == "femnist":
            num_clients = "3597"
            clients_per_round = "35" # ~1% participation per round to keep speed reasonable
        else:
            num_clients = "100"
            clients_per_round = "10"

        # --- Tier 1: FedAvg ---
        out_fedavg = f"{out_base}_fedavg"
        os.makedirs(out_fedavg, exist_ok=True)
        tiers[1].append((
            f"FedAvg | {ds}",
            [PYTHON, "main.py",
             "--dataset",   ds,
             "--algorithm", "fedavg",
             "--rounds",    "200",
             "--num_clients", num_clients,
             "--clients_per_round", clients_per_round,
             "--out_dir",   out_fedavg,
             ] + part + common
        ))

        # --- Tier 2: FedCM ---
        out_fedcm = f"{out_base}_fedcm"
        os.makedirs(out_fedcm, exist_ok=True)
        tiers[2].append((
            f"FedCM  | {ds}",
            [PYTHON, "main.py",
             "--dataset",        ds,
             "--algorithm",      "fedcm",
             "--rounds",         "200",
             "--warmup_rounds",  "1",
             "--local_epochs",   "10",
             "--lr",             "0.01",
             "--momentum",       "0.9",
             "--num_clients",    num_clients,
             "--clients_per_round", clients_per_round,
             "--migration_tau",  "0.5",
             "--out_dir",        out_fedcm,
             ] + part + common
        ))

    return tiers


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(label: str, cmd: list[str], dry_run: bool = False):
    print("=" * 70)
    print(f"  {label}")
    print("=" * 70)

    if dry_run:
        # Build an override dict and reconstruct the command cleanly so that
        # flags already present in `cmd` (e.g. --rounds 200) are *replaced*
        # rather than duplicated.  argparse uses the last occurrence, but
        # duplicate flags are confusing and fragile.
        dry_overrides = {
            "--rounds":            "2",
            "--warmup_rounds":     "1",
            "--clients_per_round": "2",
            "--eval_every":        "1",
        }
        # Split cmd into [executable, script] prefix and [--flag value ...] body.
        prefix, body = cmd[:2], cmd[2:]
        # Parse body into an ordered list of (flag, value) pairs.
        pairs: list[tuple[str, str]] = []
        i = 0
        while i < len(body):
            if body[i].startswith("--") and i + 1 < len(body) and not body[i + 1].startswith("--"):
                pairs.append((body[i], body[i + 1]))
                i += 2
            else:
                pairs.append((body[i], None))  # boolean / positional flag
                i += 1
        # Replace values for keys in dry_overrides; append any that are missing.
        seen: set[str] = set()
        new_pairs: list[tuple[str, str | None]] = []
        for flag, val in pairs:
            if flag in dry_overrides:
                new_pairs.append((flag, dry_overrides[flag]))
                seen.add(flag)
            else:
                new_pairs.append((flag, val))
        for flag, val in dry_overrides.items():
            if flag not in seen:
                new_pairs.append((flag, val))
        # Reconstruct the flat command list.
        rebuilt: list[str] = []
        for flag, val in new_pairs:
            rebuilt.append(flag)
            if val is not None:
                rebuilt.append(val)
        cmd = prefix + rebuilt

    print("CMD:", " ".join(str(c) for c in cmd))
    try:
        subprocess.run(cmd, check=True)
        print(f"[SUCCESS] {label}\n")
    except subprocess.CalledProcessError as e:
        print(f"[FAILED]  {label}: {e}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run FedAvg and FedCM experiments across datasets."
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="2-round smoke test for every experiment."
    )
    parser.add_argument(
        "--tier", type=str, default="1,2",
        help="Comma-separated tiers to run: 1=FedAvg, 2=FedCM. Default: all."
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Restrict to a single dataset (e.g. femnist). Default: all datasets."
    )
    parser.add_argument(
        "--num_cores", type=int, default=32,
        help="Number of CPU cores for parallel client training."
    )
    args = parser.parse_args()

    selected_tiers = {int(t.strip()) for t in args.tier.split(",") if t.strip()}
    datasets = [args.dataset] if args.dataset else ALL_DATASETS

    tiers = build_experiments(num_cores=args.num_cores, datasets=datasets)

    tier_labels = {
        1: "TIER 1 — FedAvg Baselines",
        2: "TIER 2 — FedCM",
    }

    for tier_num in sorted(selected_tiers):
        if tier_num not in tiers:
            print(f"Unknown tier {tier_num}, skipping.")
            continue
        print(f"\n{'#' * 70}")
        print(f"  {tier_labels[tier_num]}")
        print(f"{'#' * 70}\n")
        for label, cmd in tiers[tier_num]:
            run_experiment(label, cmd, dry_run=args.dry_run)

    print("\nAll selected experiments completed.")
    print("Run `python visualize.py` to generate comparison plots.")


if __name__ == "__main__":
    main()
