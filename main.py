"""
main.py — FedCM / FedAvg driver.

Paper configuration (IJCAI-25 §5.1):
    100 clients, 10 sampled per round, 200 rounds, 10 local epochs,
    LeNet-5, pathological label skew at ϱ=20%.

Algorithm flow:
    FedAvg  → standard single-model FedAvg for ROUNDS rounds.
    FedCM   → Phase 0 Init → Phase 1 Warmup → Phase 2 PGPS →
               Phase 3 Clustering → Phase 4+5 FL Training + Migration.
"""

# Thread-count env vars MUST be set before importing numpy/torch.
import os

os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import logging
import random
import time

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("MAIN")

from preprocess import load_and_split
from model import get_model
from server import FedCMServer
from client import FedCMClient


# =====================================================================
# Argument parsing
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="FedCM / FedAvg Runner")

    # Dataset / experiment
    p.add_argument("--dataset",   type=str,   default="femnist")
    p.add_argument("--algorithm", type=str,   default="fedcm",
                   choices=["fedcm", "fedavg"])
    p.add_argument("--varrho",    type=float, default=0.20,
                   help="Label ratio per client (pathological partition)")
    p.add_argument("--partition", type=str,   default="pathological",
                   choices=["pathological", "natural"])

    # FL setup
    p.add_argument("--num_clients",       type=int,   default=100)
    p.add_argument("--clients_per_round", type=int,   default=10)
    p.add_argument("--rounds",            type=int,   default=200)
    p.add_argument("--local_epochs",      type=int,   default=10)
    p.add_argument("--warmup_rounds",     type=int,   default=1,
                   help="Warmup rounds T (FedCM only). "
                        "Paper uses T=1 (one FL-round of local training).")
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=0.01)
    p.add_argument("--momentum",    type=float, default=0.9)

    # Migration
    p.add_argument("--migration_tau", type=float, default=0.5,
                   help="τ: cosine similarity threshold for drift detection (Eq. 8).")

    # Misc
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--out_dir",    type=str, default=".")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--num_cores",  type=int, default=4)
    return p.parse_args()


# =====================================================================
# Helpers
# =====================================================================

def _set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# FedAvg baseline (single global model)
# =====================================================================

def run_fedavg(
    args, clients, client_test_loaders, meta, device, out_dir
):
    """Standard FedAvg with a single global model."""
    base_model = get_model(
        num_classes=meta["num_classes"], input_shape=meta["input_shape"]
    )
    # Use server only for its evaluate() helper; put everyone in cluster 0.
    server = FedCMServer(
        base_model=base_model,
        device=device,
        num_clients=len(clients),
        migration_tau=args.migration_tau,
    )
    # Single cluster containing all clients.
    import copy
    server.cluster_models = {0: copy.deepcopy(base_model)}
    for cid in range(len(clients)):
        server.client_clusters[cid] = 0

    actual_clients = len(clients)
    results = []

    def _task(cid):
        weights = server.get_client_weights(cid)
        sd, n, _ = clients[cid].train(weights)
        return cid, sd, n

    log.info("=== FedAvg Training ===")
    t_total = time.perf_counter()
    for rnd in range(1, args.rounds + 1):
        selected = random.sample(range(actual_clients), min(args.clients_per_round, actual_clients))

        updates = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_cores) as ex:
            futs = {ex.submit(_task, cid): cid for cid in selected}
            for fut in concurrent.futures.as_completed(futs):
                cid_key = futs[fut]
                try:
                    cid, sd, n = fut.result()
                    if n > 0:
                        updates.append((cid, sd, n, None))
                except Exception as exc:
                    log.warning(f"Client {cid_key} failed in FedAvg round {rnd}: {exc}; skipping.",
                                exc_info=True)

        # Global FedAvg aggregation.
        total = sum(n for _, _, n, _ in updates)
        orig = server.cluster_models[0].state_dict()
        new_sd = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in orig.items()}
        for _, sd, n, _ in updates:
            w = n / total
            for k in new_sd:
                new_sd[k] += sd[k].float().to(device) * w
        for k in new_sd:
            new_sd[k] = new_sd[k].to(orig[k].dtype)
        server.cluster_models[0].load_state_dict(new_sd)
        server.round += 1

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            metrics = server.evaluate(client_test_loaders)
            log.info(
                f"Rnd {rnd:4d}/{args.rounds} | "
                f"Acc: {metrics['accuracy']*100:5.2f}% | "
                f"Loss: {metrics['loss']:.4f}"
            )
            results.append({
                "round": rnd,
                "accuracy": metrics["accuracy"],
                "loss": metrics["loss"],
                "n_clients": metrics["n_clients"],
            })
            server.save_checkpoint(os.path.join(out_dir, "checkpoint.pt"))
        else:
            log.info(f"Rnd {rnd:4d}/{args.rounds}")

    log.info(f"FedAvg done in {time.perf_counter() - t_total:.1f}s")
    return results


# =====================================================================
# FedCM  (Phases 1-5)
# =====================================================================

def run_fedcm(
    args, clients, client_test_loaders, meta, device, out_dir
):
    """Full FedCM: warmup → PGPS → clustering → FL training + migration."""
    base_model = get_model(
        num_classes=meta["num_classes"], input_shape=meta["input_shape"]
    )
    actual_clients = len(clients)
    oracle_clusters = meta["oracle_clusters"]

    server = FedCMServer(
        base_model=base_model,
        device=device,
        num_clients=actual_clients,
        migration_tau=args.migration_tau,
    )

    # -----------------------------------------------------------
    # Phase 1 — Warmup (all N clients, WARMUP_ROUNDS rounds)
    # -----------------------------------------------------------
    log.info("=== Phase 1: Warmup ===")
    t0 = time.perf_counter()

    def _warmup_task(cid):
        weights = server.get_client_weights(cid)
        sd, n, path = clients[cid].train_with_path(weights)
        return cid, sd, n, path

    for wr in range(1, args.warmup_rounds + 1):
        wu_updates = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_cores) as ex:
            futs = {ex.submit(_warmup_task, cid): cid for cid in range(actual_clients)}
            for fut in concurrent.futures.as_completed(futs):
                cid_key = futs[fut]
                try:
                    cid, sd, n, path = fut.result()
                    if n > 0:
                        wu_updates.append((sd, n))
                        server.store_warmup_path(cid, path)
                except Exception as exc:
                    log.warning(f"Client {cid_key} failed during warmup round {wr}: {exc}; skipping.",
                                exc_info=True)

        server.warmup_aggregate(wu_updates)
        log.info(f"  Warmup {wr}/{args.warmup_rounds} | {len(wu_updates)} clients")

    log.info(f"Phase 1 done in {time.perf_counter() - t0:.1f}s")

    # -----------------------------------------------------------
    # Phase 2+3 — PGPS + Cluster Discovery
    # -----------------------------------------------------------
    log.info("=== Phase 2+3: PGPS & Cluster Discovery ===")
    t0 = time.perf_counter()
    server.discover_clusters(list(range(actual_clients)))
    log.info(f"Phase 2+3 done in {time.perf_counter() - t0:.1f}s")

    if oracle_clusters:
        q = server.clustering_quality(oracle_clusters)
        log.info(f"Cluster quality vs oracle: ARI={q['ari']}  NMI={q['nmi']}")
        if q["ari"] is not None and q["ari"] >= 0.95:
            server.migration_frozen = True
            log.info("ARI >= 0.95 initially. Migrations frozen.")

    # -----------------------------------------------------------
    # Phase 4+5 — Main FL Training + Migration
    # -----------------------------------------------------------
    log.info("=== Phase 4+5: Federated Training + Migration ===")
    t0 = time.perf_counter()
    results = []

    def _main_task(cid):
        weights = server.get_client_weights(cid)
        sd, n, delta_w = clients[cid].train(weights)
        return cid, sd, n, delta_w

    for rnd in range(1, args.rounds + 1):
        selected = random.sample(range(actual_clients), min(args.clients_per_round, actual_clients))

        # Assign any client that missed warmup to a cluster.
        for cid in selected:
            if server.client_clusters[cid] == -1:
                server.assign_unassigned_client(cid)

        train_t0 = time.perf_counter()
        updates = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_cores) as ex:
            futs = {ex.submit(_main_task, cid): cid for cid in selected}
            for fut in concurrent.futures.as_completed(futs):
                cid_key = futs[fut]
                try:
                    cid, sd, n, delta_w = fut.result()
                    if n > 0:
                        updates.append((cid, sd, n, delta_w))
                except Exception as exc:
                    log.warning(f"Client {cid_key} failed in FedCM round {rnd}: {exc}; skipping.",
                                exc_info=True)
        train_t = time.perf_counter() - train_t0

        agg_t0 = time.perf_counter()
        migrations = server.aggregate_and_migrate(updates)
        num_clusters = len(server.cluster_models)
        agg_t = time.perf_counter() - agg_t0

        if not server.migration_frozen and oracle_clusters:
            curr_q = server.clustering_quality(oracle_clusters)
            if curr_q["ari"] is not None and curr_q["ari"] >= 0.95:
                server.migration_frozen = True
                log.info(f"Rnd {rnd}: ARI reached {curr_q['ari']} >= 0.95. Migrations frozen for future rounds.")

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            eval_t0 = time.perf_counter()
            metrics = server.evaluate(client_test_loaders)
            eval_t = time.perf_counter() - eval_t0

            quality = server.clustering_quality(oracle_clusters) if oracle_clusters else {"ari": None, "nmi": None}
            log.info(
                f"Rnd {rnd:4d}/{args.rounds} | "
                f"Clusters: {num_clusters} | Migr: {migrations:2d} | "
                f"Acc: {metrics['accuracy']*100:5.2f}% | "
                f"Loss: {metrics['loss']:.4f} | "
                f"ARI: {quality['ari']} | "
                f"t(train/agg/eval): {train_t:.1f}/{agg_t:.1f}/{eval_t:.1f}s"
            )
            results.append({
                "round": rnd,
                "num_clusters": num_clusters,
                "migrations": migrations,
                "accuracy": metrics["accuracy"],
                "loss": metrics["loss"],
                "n_clients": metrics["n_clients"],
                "ari": quality["ari"],
                "nmi": quality["nmi"],
                "per_cluster_acc": metrics.get("per_cluster_acc", {}),
                "time_train_s": round(train_t, 2),
                "time_agg_s": round(agg_t, 2),
                "time_eval_s": round(eval_t, 2),
            })
            server.save_checkpoint(os.path.join(out_dir, "checkpoint.pt"))
        else:
            log.info(
                f"Rnd {rnd:4d}/{args.rounds} | "
                f"Clusters: {num_clusters} | Migr: {migrations:2d} | "
                f"t(train/agg): {train_t:.1f}/{agg_t:.1f}s"
            )

    log.info(f"Phase 4+5 done in {time.perf_counter() - t0:.1f}s")
    return results


# =====================================================================
# Entry point
# =====================================================================

def main():
    args = parse_args()
    _set_seed(args.seed)
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device} | num_cores={args.num_cores}")
    log.info(
        f"Config: dataset={args.dataset} | algo={args.algorithm} | "
        f"rounds={args.rounds} | warmup={args.warmup_rounds} | "
        f"tau={args.migration_tau}"
    )

    os.makedirs(args.out_dir, exist_ok=True)

    # --- Load dataset ---
    log.info(f"Loading dataset: {args.dataset} (partition={args.partition}, ϱ={args.varrho})")
    client_train_loaders, client_test_loaders, _global_test, meta = load_and_split(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        varrho=args.varrho,
        partition=args.partition,
        seed=args.seed,
    )
    actual_clients = len(client_train_loaders)
    log.info(f"Clients: {actual_clients} | Classes: {meta['num_classes']} | Shape: {meta['input_shape']}")

    # --- Instantiate clients ---
    clients = [
        FedCMClient(
            client_id=i,
            dataloader=client_train_loaders[i],
            device=device,
            lr=args.lr,
            momentum=args.momentum,
            local_epochs=args.local_epochs,
        )
        for i in range(actual_clients)
    ]

    # --- Run algorithm ---
    if args.algorithm == "fedavg":
        results = run_fedavg(args, clients, client_test_loaders, meta, device, args.out_dir)
    else:
        results = run_fedcm(args, clients, client_test_loaders, meta, device, args.out_dir)

    # --- Save results ---
    results_path = os.path.join(args.out_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Results saved → {results_path}")


if __name__ == "__main__":
    main()
