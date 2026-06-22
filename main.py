"""
main.py — FedCM driver.

Canonical configuration matches IJCAI-25 §5.1:
    100 clients, 10 sampled per round, 200 rounds, 10 local epochs,
    LeNet-5, pathological label skew at ϱ=20%.

Per-client local test accuracy is the evaluation metric (Table 1 caption).

Changes vs prior version:
    - P2.1: default rounds corrected to 200 (paper §5.1; was incorrectly 300).
    - P2.2: added --similarity_threshold, --louvain_resolution, --cluster_ema
      args and wired them through to FedCMServer.
"""

# ---------------------------------------------------------------------
# Thread-count env vars MUST be set before importing numpy/torch/numexpr
# ---------------------------------------------------------------------
import os

os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import logging
import random
import time
import concurrent.futures

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("MAIN")

import argparse
from preprocess import load_and_split
from model import get_model
from server import FedCMServer
from client import FedCMClient


def parse_args():
    parser = argparse.ArgumentParser(description="FedCM vs FedAvg Runner")

    # --- Dataset / experiment ---
    parser.add_argument("--dataset", type=str, default="femnist")
    parser.add_argument("--algorithm", type=str, default="fedcm",
                        choices=["fedcm", "fedavg"])
    parser.add_argument("--varrho", type=float, default=0.20)
    parser.add_argument("--partition", type=str, default="pathological")

    # --- FL setup ---
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--clients_per_round", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200,      # P2.1: paper §5.1 = 200
                        help="Number of main FL rounds (paper §5.1 = 200).")
    parser.add_argument("--local_epochs", type=int, default=10)
    parser.add_argument("--warmup_rounds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)

    # --- Original FedCM migration ---
    parser.add_argument("--migration_tau", type=float, default=0.5,
                        help="\u03c4: client is outlier if cosine(\u03b8_i, \u03b8\u0304_c) < \u03c4. Paper uses predefined \u03c4; 0.5 is tighter.")
    parser.add_argument("--migrate_after", type=int, default=0)

    # --- Graph / clustering params (P2.2) ---
    parser.add_argument("--similarity_threshold", type=float, default=0.5,
                        help="Minimum S(i,j) to create a graph edge (paper \u00a74.2). "
                             "0.5 keeps only genuinely similar client pairs as neighbours.")
    parser.add_argument("--louvain_resolution", type=float, default=1.0,
                        help="Louvain community detection resolution γ (default 1.0). "
                             "Higher → more, smaller clusters; lower → fewer, larger clusters.")

    # --- EMA for cluster direction θ̄_c (P4.3) ---
    parser.add_argument("--cluster_ema", type=float, default=0.0,
                        help="EMA factor for cluster master direction θ̄_c smoothing. "
                             "0.0 = no EMA (paper default). E.g. 0.3 = 30%% old direction.")

    # --- Misc ---
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_cores", type=int, default=4)
    return parser.parse_args()


args = parse_args()

DATASET = args.dataset
ALGORITHM = args.algorithm
VARRHO = args.varrho
PARTITION = args.partition
NUM_CLIENTS = args.num_clients
CLIENTS_PER_ROUND = args.clients_per_round
ROUNDS = args.rounds
LOCAL_EPOCHS = args.local_epochs
WARMUP_ROUNDS = args.warmup_rounds if ALGORITHM == "fedcm" else 0
WARMUP_COHORT_SIZE = None
BATCH_SIZE = args.batch_size
LR = args.lr
MOMENTUM = args.momentum
MIGRATION_TAU = args.migration_tau
MIGRATE_AFTER = args.migrate_after
SIMILARITY_THRESHOLD = args.similarity_threshold
LOUVAIN_RESOLUTION = args.louvain_resolution
CLUSTER_EMA = args.cluster_ema
EVAL_EVERY = args.eval_every
SEED = args.seed
NUM_CORES = args.num_cores
torch.set_num_threads(1)

os.makedirs(args.out_dir, exist_ok=True)
CHECKPOINT_PATH = os.path.join(args.out_dir, "checkpoint.pt")
RESULTS_PATH = os.path.join(args.out_dir, "results.json")


# =====================================================================
def _set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    _set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device} | NUM_CORES={NUM_CORES}")
    log.info(
        f"Config: dataset={DATASET} algo={ALGORITHM} rounds={ROUNDS} "
        f"warmup={WARMUP_ROUNDS} tau={MIGRATION_TAU} migrate_after={MIGRATE_AFTER} "
        f"sim_thresh={SIMILARITY_THRESHOLD} louvain_res={LOUVAIN_RESOLUTION} "
        f"cluster_ema={CLUSTER_EMA}"
    )

    # ----- Dataset -----
    log.info(f"Loading dataset: {DATASET} (partition={PARTITION}, ϱ={VARRHO}) ...")
    client_train_loaders, client_test_loaders, _global_test, meta = load_and_split(
        dataset_name=DATASET,
        num_clients=NUM_CLIENTS,
        batch_size=BATCH_SIZE,
        varrho=VARRHO,
        partition=PARTITION,
        seed=SEED,
    )
    actual_clients = len(client_train_loaders)
    oracle_clusters = meta["oracle_clusters"]

    # ----- Model + server + clients -----
    base_model = get_model(num_classes=meta["num_classes"], input_shape=meta["input_shape"])
    server = FedCMServer(
        base_model=base_model,
        device=device,
        num_clients=actual_clients,
        migration_tau=MIGRATION_TAU,
        is_fedavg=(ALGORITHM == "fedavg"),
        similarity_threshold=SIMILARITY_THRESHOLD,   # P2.2
        louvain_resolution=LOUVAIN_RESOLUTION,        # P2.2
        cluster_ema=CLUSTER_EMA,                      # P4.3
    )
    clients = [
        FedCMClient(
            client_id=i,
            dataloader=client_train_loaders[i],
            device=device,
            lr=LR,
            momentum=MOMENTUM,
            local_epochs=LOCAL_EPOCHS,
        )
        for i in range(actual_clients)
    ]
    log.info(f"Initialized {actual_clients} clients.")

    # =================================================================
    # PHASE 1 — WARMUP  (Eq. 2-3: record per-epoch fc3 deltas)
    # =================================================================
    log.info("=== Phase 1: Warmup ===")
    t0 = time.perf_counter()

    warmup_cohort = (
        list(range(actual_clients))
        if WARMUP_COHORT_SIZE is None or WARMUP_COHORT_SIZE >= actual_clients
        else random.sample(range(actual_clients), WARMUP_COHORT_SIZE)
    )
    log.info(f"Warmup cohort size: {len(warmup_cohort)} / {actual_clients}")

    def _warmup_task(cid):
        weights = server.get_client_weights(cid)
        sd, n, path = clients[cid].train_with_path(weights)
        return cid, sd, n, path

    for rnd in range(1, WARMUP_ROUNDS + 1):
        updates = []
        last_states = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_CORES) as ex:
            futs = {ex.submit(_warmup_task, cid): cid for cid in warmup_cohort}
            for fut in concurrent.futures.as_completed(futs):
                cid, sd, n, path = fut.result()
                if n > 0:
                    updates.append((sd, n))
                    last_states[cid] = sd
                    server.store_warmup_path(cid, path)

        server.warmup_aggregate(updates)
        server.persist_personal_weights(last_states)
        log.info(f"Warmup {rnd:2d}/{WARMUP_ROUNDS} | {len(updates)} clients")

    log.info(f"Phase 1 done in {time.perf_counter() - t0:.1f}s.")

    # =================================================================
    # PHASE 2 — CLUSTER DISCOVERY  (Eq. 4 + Algorithm 1)
    # =================================================================
    log.info("=== Phase 2: Cluster Discovery ===")
    t0 = time.perf_counter()
    S_matrix, valid_clients = server.discover_clusters(warmup_cohort)
    log.info(f"Phase 2 done in {time.perf_counter() - t0:.1f}s.")

    quality = server.clustering_quality(oracle_clusters)
    log.info(f"Clustering quality vs oracle: ARI={quality['ari']} | NMI={quality['nmi']}")

    # =================================================================
    # PHASE 3 — MAIN FEDERATED TRAINING  (Eqs. 6-9)
    # =================================================================
    log.info("=== Phase 3: Main Federated Training ===")
    t0 = time.perf_counter()
    results = []

    def _main_task(cid):
        weights = server.get_client_weights(cid)
        sd, n, delta_w = clients[cid].train(weights)
        return cid, sd, n, delta_w

    for rnd in range(1, ROUNDS + 1):
        if CLIENTS_PER_ROUND is not None and CLIENTS_PER_ROUND < actual_clients:
            selected = random.sample(range(actual_clients), CLIENTS_PER_ROUND)
        else:
            selected = list(range(actual_clients))

        # Assign any unassigned client (rare with N=100 warmup cohort).
        for cid in selected:
            if server.client_clusters[cid] == -1:
                server.assign_unassigned_client(cid)

        # --- Parallel local training ---
        train_t0 = time.perf_counter()
        updates = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_CORES) as ex:
            futs = {ex.submit(_main_task, cid): cid for cid in selected}
            for fut in concurrent.futures.as_completed(futs):
                cid, sd, n, delta_w = fut.result()
                if n > 0:
                    updates.append((cid, sd, n, delta_w))
        train_t = time.perf_counter() - train_t0

        # --- Aggregation + migration ---
        agg_t0 = time.perf_counter()
        migrations = server.aggregate_and_migrate(updates, migrate_after=MIGRATE_AFTER)
        num_clusters = len(server.cluster_models) if server.cluster_models else 1
        agg_t = time.perf_counter() - agg_t0

        # --- Periodic evaluation ---
        if rnd % EVAL_EVERY == 0 or rnd == ROUNDS:
            eval_t0 = time.perf_counter()
            metrics = server.evaluate(client_test_loaders)
            eval_t = time.perf_counter() - eval_t0

            quality = server.clustering_quality(oracle_clusters)
            log.info(
                f"Rnd {rnd:4d}/{ROUNDS} | Clstrs: {num_clusters} | Migr: {migrations:2d} "
                f"| Acc: {metrics['accuracy']*100:5.2f}% | Loss: {metrics['loss']:.4f} "
                f"| ARI: {quality['ari']} "
                f"| t(train/agg/eval): {train_t:.1f}/{agg_t:.1f}/{eval_t:.1f}s"
            )
            results.append({
                "round": rnd,
                "num_clusters": num_clusters,
                "migrations": migrations,
                "accuracy": metrics["accuracy"],
                "loss": metrics["loss"],
                "n_clients_evaluated": metrics["n_clients"],
                "ari": quality["ari"],
                "nmi": quality["nmi"],
                "per_cluster_acc": metrics.get("per_cluster_acc", {}),
                "time_train_s": round(train_t, 2),
                "time_agg_s": round(agg_t, 2),
                "time_eval_s": round(eval_t, 2),
            })
            server.save_checkpoint(CHECKPOINT_PATH)
        else:
            log.info(
                f"Rnd {rnd:4d}/{ROUNDS} | Clstrs: {num_clusters} | Migr: {migrations:2d} "
                f"| t(train/agg): {train_t:.1f}/{agg_t:.1f}s"
            )

    log.info(f"Phase 3 done in {time.perf_counter() - t0:.1f}s.")

    # ----- Persist results -----
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
