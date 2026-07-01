"""
server.py — FedCM server: paper-exact implementation (IJCAI-25, Wang et al.)

Phases implemented here:
  Phase 1 (warmup)   : warmup_aggregate(), store_warmup_path()
  Phase 2 (PGPS)     : _build_similarity_matrix()
  Phase 3 (clustering): discover_clusters()  — Louvain on similarity graph
  Phase 4 (FL train)  : aggregate_and_migrate()  — per-cluster FedAvg
  Phase 5 (migration) : inside aggregate_and_migrate()  — Eqs. (6)-(9)
"""

import copy
import logging
from collections import defaultdict

import networkx as nx
import networkx.algorithms.community as nx_comm
import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class FedCMServer:
    """
    Paper-faithful FedCM server.

    Parameters
    ----------
    base_model        : nn.Module  — shared initial model θ⁰
    device            : torch.device
    num_clients       : int        — total N
    migration_tau     : float      — τ in Eq. (8): cosine threshold below which
                                     a client is considered an outlier
    """

    def __init__(
        self,
        base_model: nn.Module,
        device: torch.device,
        num_clients: int,
        migration_tau: float = 0.5,
    ):
        self.base_model = base_model.to(device)
        self.device = device
        self.num_clients = num_clients
        self.migration_tau = migration_tau

        self.criterion = nn.CrossEntropyLoss()
        self.round = 0
        self.migration_frozen = False

        # -1 means unassigned (before clustering).
        self.client_clusters: dict[int, int] = {i: -1 for i in range(num_clients)}

        # Cluster models keyed by cluster id.
        self.cluster_models: dict[int, nn.Module] = {}

        # Per-client gradient-path matrices accumulated during warmup.
        # Each list entry is one warmup-round's [T_epochs, D_fc3] tensor.
        self.client_grad_paths: dict[int, list[torch.Tensor]] = {
            i: [] for i in range(num_clients)
        }

        # Per-cluster dominant update direction θ̄_c^t (Eq. 7), updated each round.
        self.cluster_directions: dict[int, torch.Tensor] = {}

    # ==================================================================
    # CLIENT WEIGHT DISTRIBUTION
    # ==================================================================

    def get_client_weights(self, client_id: int) -> dict:
        """Return a deep copy of the client's assigned cluster model (or base model)."""
        c = self.client_clusters[client_id]
        model = (
            copy.deepcopy(self.cluster_models[c])
            if (c != -1 and c in self.cluster_models)
            else copy.deepcopy(self.base_model)
        )
        return {"model": model}

    # ==================================================================
    # PHASE 1 — WARMUP
    # ==================================================================

    def warmup_aggregate(self, updates: list):
        """
        Standard FedAvg on the global base model using warmup updates.

        updates : list[(state_dict, n_samples)]
        """
        valid = [(sd, n) for sd, n in updates if n > 0]
        if not valid:
            return
        total = sum(n for _, n in valid)
        orig = self.base_model.state_dict()
        new = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in orig.items()}
        for sd, n in valid:
            w = n / total
            for k in new:
                new[k] += sd[k].float().to(self.device) * w
        for k in new:
            new[k] = new[k].to(orig[k].dtype)
        self.base_model.load_state_dict(new)

    def store_warmup_path(self, client_id: int, path_matrix: torch.Tensor):
        """
        Accumulate the [T_epochs, D_fc3] gradient-path tensor from one warmup round.
        Multiple warmup rounds are concatenated row-wise at cluster-discovery time.

        NOTE (Bug 3 — multi-round path discontinuity): When warmup_rounds > 1 each
        round re-initialises w_prev from fresh incoming weights, so the concatenated
        tensor is *not* a mathematically continuous gradient path across rounds.
        For the paper's default (warmup_rounds=1) this has no effect.  For larger
        values the PGPS similarity scores will be approximate; document this
        limitation in any ablation study.
        """
        if path_matrix is not None:
            self.client_grad_paths[client_id].append(path_matrix.cpu().clone())

    # ==================================================================
    # PHASE 2 — PGPS: Personalized Gradient Path Similarity  (Eq. 4)
    # ==================================================================

    def _build_similarity_matrix(
        self, path_tensors: dict[int, torch.Tensor]
    ) -> tuple:
        """
        Compute the N×N cosine similarity matrix over flattened gradient paths.

        path_tensors : {cid: [T, D] tensor}
        Returns      : (S_numpy [N,N], ordered_cids)
        """
        valid_cids = [
            c for c, p in path_tensors.items() if p is not None and p.shape[0] > 0
        ]
        if len(valid_cids) < 2:
            return None, valid_cids

        client_P = [path_tensors[c].to(self.device) for c in valid_cids]
        T_min = min(p.shape[0] for p in client_P)
        if T_min == 0:
            return None, valid_cids

        # [N, T, D]
        P = torch.stack([p[:T_min] for p in client_P], dim=0)

        # Eq. (4): cosine similarity over the full flattened gradient path.
        # numerator:  Σ_{t,l} Δw_{i,t,l} · Δw_{j,t,l}
        inner = torch.einsum("itd,jtd->ij", P, P)           # [N, N]
        sq_norms = (P * P).sum(dim=(1, 2))                   # [N]
        denom = (
            torch.sqrt(sq_norms).unsqueeze(0)
            * torch.sqrt(sq_norms).unsqueeze(1)
        )
        S = (inner / (denom + 1e-12)).clamp(-1.0, 1.0).cpu()
        return S.numpy(), valid_cids

    # ==================================================================
    # PHASE 3 — ADAPTIVE GRAPH-BASED CLUSTER DETECTION  (Algorithm 1)
    # ==================================================================

    def discover_clusters(self, active_clients: list):
        """
        One-shot clustering after warmup.

        1. Concatenate per-round path matrices into P_i ∈ R^{T × D}.
        2. Compute Eq. (4) pairwise similarity → N×N matrix S.
        3. Build undirected weighted graph G (w_ij = s_ij, including negatives).
        4. Run Louvain community detection (modularity maximisation — Algorithm 1).
        5. Initialise per-cluster models from base_model.
        """
        path_map: dict[int, torch.Tensor] = {}
        for c in active_clients:
            paths = self.client_grad_paths.get(c, [])
            if paths:
                path_map[c] = torch.cat(paths, dim=0)

        valid = list(path_map.keys())
        if len(valid) < 2:
            log.warning(
                "[Discovery] <2 clients with gradient paths; placing all in one cluster."
            )
            self._init_single_cluster(active_clients)
            return None, []

        log.info(
            f"[Discovery] N={len(valid)} clients | "
            f"T={list(path_map.values())[0].shape[0]} steps | "
            f"D={list(path_map.values())[0].shape[1]} fc3 params"
        )

        S_np, ordered = self._build_similarity_matrix(path_map)
        if S_np is None:
            log.warning("[Discovery] Empty paths after trimming; single cluster fallback.")
            self._init_single_cluster(active_clients)
            return None, []

        # Diagnostic: log similarity distribution.
        S_t = torch.tensor(S_np)
        triu = torch.triu_indices(len(ordered), len(ordered), offset=1)
        off_diag = S_t[triu[0], triu[1]]
        log.info(
            f"[Discovery] S off-diagonal: "
            f"mean={off_diag.mean().item():.4f}  "
            f"std={off_diag.std().item():.4f}  "
            f"min={off_diag.min().item():.4f}  "
            f"max={off_diag.max().item():.4f}"
        )

        # --- Build graph (paper §4.2): edge weight = s_ij for all i≠j ---
        # The paper builds a *complete* weighted graph where w_ij = s_ij,
        # including negative values.  Negative edges discourage Louvain from
        # co-clustering dissimilar clients.  This is paper-faithful.
        # Note: networkx ≥3.x louvain_communities handles negative weights
        # correctly; pin networkx>=3.0 in requirements if this is a concern.
        G = nx.Graph()
        G.add_nodes_from(range(len(ordered)))
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                w = float(S_np[i, j])
                G.add_edge(i, j, weight=w)

        # --- Algorithm 1: Louvain modularity maximisation ---
        communities = nx_comm.louvain_communities(G, weight="weight", seed=42)
        log.info(f"[Discovery] Louvain → {len(communities)} cluster(s)")

        # Initialise one model per cluster (copy of base_model = θ⁰).
        self.cluster_models = {}
        for cluster_id, comm in enumerate(communities):
            self.cluster_models[cluster_id] = copy.deepcopy(self.base_model)
            for node_idx in comm:
                cid = ordered[node_idx]
                self.client_clusters[cid] = cluster_id

        return S_np, ordered

    def _init_single_cluster(self, clients: list):
        self.cluster_models = {0: copy.deepcopy(self.base_model)}
        for c in clients:
            self.client_clusters[c] = 0

    def assign_unassigned_client(self, client_id: int):
        """Fallback: assign a client that missed warmup to the smallest cluster.

        WARNING (Bug 2): This uses pure load-balancing (fewest clients), *not*
        gradient-path similarity, so the assigned cluster may be wrong.  Once
        assigned the client receives a real cluster ID and will be included in
        ARI/NMI calculations, potentially skewing clustering-quality metrics.
        Consider tracking these assignments separately if clustering quality
        matters for the missed-warmup cohort.
        """
        if not self.cluster_models:
            return
        loads = {c: 0 for c in self.cluster_models}
        for cid, c in self.client_clusters.items():
            if c in loads:
                loads[c] += 1
        assigned = min(loads, key=loads.get)
        log.warning(
            f"[assign_unassigned] Client {client_id} missed warmup; assigned to "
            f"cluster {assigned} by load-balancing (not similarity). "
            "ARI/NMI for this client may be inaccurate."
        )
        self.client_clusters[client_id] = assigned

    # ==================================================================
    # PHASE 4 + 5 — PER-ROUND: FEDAVG WITHIN CLUSTERS + MIGRATION
    # ==================================================================

    def aggregate_and_migrate(self, client_updates: list) -> int:
        """
        One complete server-side round:

        client_updates : list[(cid, state_dict, n_samples, delta_w)]
            delta_w = w_after_fc3 - w_before_fc3  (raw, un-normalised Δw)

        Returns: number of client migrations this round.

        NOTE (Bug 4 — migration ordering, paper-faithful): Phase 4 (per-cluster
        FedAvg aggregation) runs *before* Phase 5 (migration).  A client that
        migrates has already contributed its gradient to its *old* cluster's
        model update; its new cluster's model is updated without that gradient.
        This is consistent with the paper's Algorithm 1 (migrate-after-aggregate)
        but means migrating clients have a one-round delay before their gradient
        aligns with their new cluster model.
        """
        # ---- Phase 4: Per-cluster FedAvg (full model, paper §4.3 / Eq. 10) ----
        cluster_groups: dict[int, list] = defaultdict(list)
        for cid, sd, n, _ in client_updates:
            c = self.client_clusters[cid]
            if c != -1 and n > 0 and c in self.cluster_models:
                cluster_groups[c].append((sd, n))

        for c, ups in cluster_groups.items():
            total = sum(n for _, n in ups)
            orig = self.cluster_models[c].state_dict()
            new = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in orig.items()}
            for sd, n in ups:
                w = n / total
                for k in new:
                    new[k] += sd[k].float().to(self.device) * w
            for k in new:
                new[k] = new[k].to(orig[k].dtype)
            self.cluster_models[c].load_state_dict(new)

        # ---- Phase 5a: Eq. (6) — compute per-client update angle θ_k^t ----
        client_theta: dict[int, torch.Tensor] = {}
        client_norm: dict[int, float] = {}
        for cid, _, n, delta_w in client_updates:
            if n > 0 and delta_w is not None:
                nm = float(delta_w.norm(p=2).item())
                if nm > 1e-9:
                    client_theta[cid] = (delta_w / nm).to(self.device)
                    client_norm[cid] = nm

        # ---- Phase 5b: Eq. (7) — cluster dominant direction θ̄_c^t ----
        # θ̄_c^t = normalize( Σ_{j∈A_c} ||Δw_j|| · θ_j )
        cluster_bar: dict[int, torch.Tensor] = {}
        for c in self.cluster_models:
            accum = None
            for cid, theta in client_theta.items():
                if self.client_clusters[cid] == c:
                    weighted = client_norm[cid] * theta
                    accum = weighted if accum is None else accum + weighted
            if accum is not None:
                nm = accum.norm(p=2)
                if nm > 1e-9:
                    cluster_bar[c] = accum / nm
        self.cluster_directions = cluster_bar

        # ---- Phase 5c: Eqs. (8)-(9) — outlier detection + greedy migration ----
        migrations = 0
        if not self.migration_frozen and len(self.cluster_models) > 1:
            for cid, theta in client_theta.items():
                c = self.client_clusters[cid]
                if c not in cluster_bar:
                    continue

                sim_own = float(torch.dot(theta, cluster_bar[c]).item())

                if sim_own < self.migration_tau:
                    # Eq. (9): migrate to argmax_{c' ≠ c} dot(θ_k, θ̄_{c'})
                    # FIX: Baseline is sim_own, preventing migration to worse clusters
                    best_c, best_sim = c, sim_own
                    for k, bar_k in cluster_bar.items():
                        if k == c:
                            continue
                        s = float(torch.dot(theta, bar_k).item())
                        if s > best_sim:
                            best_sim, best_c = s, k
                    if best_c != c:
                        log.debug(
                            f"  Migrate client {cid}: cluster {c}→{best_c} "
                            f"(sim_own={sim_own:.3f}, sim_new={best_sim:.3f})"
                        )
                        self.client_clusters[cid] = best_c
                        migrations += 1

        self.round += 1
        return migrations

    # ==================================================================
    # EVALUATION
    # ==================================================================

    def evaluate(self, client_test_loaders: dict) -> dict:
        """
        Evaluate each client using its assigned cluster model on the local test set.
        Returns mean accuracy and mean loss across all evaluated clients.
        """
        per_client_acc: list[float] = []
        per_client_loss: list[float] = []
        per_cluster_acc: dict[int, list[float]] = defaultdict(list)

        skipped_unassigned = 0
        for cid, test_loader in client_test_loaders.items():
            c = self.client_clusters.get(cid, -1)
            if c == -1 or c not in self.cluster_models:
                skipped_unassigned += 1
                continue
            if len(test_loader) == 0:
                continue

            model = copy.deepcopy(self.cluster_models[c]).to(self.device)
            model.eval()
            correct, total, loss_sum = 0, 0, 0.0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    logits = model(images)
                    loss_sum += self.criterion(logits, labels).item() * labels.size(0)
                    correct += (logits.argmax(1) == labels).sum().item()
                    total += labels.size(0)

            if total > 0:
                acc = correct / total
                per_client_acc.append(acc)
                per_client_loss.append(loss_sum / total)
                per_cluster_acc[c].append(acc)

        if skipped_unassigned > 0:
            log.warning(
                f"[Evaluate] {skipped_unassigned} client(s) with cluster=-1 or missing "
                "cluster model were excluded from accuracy/loss. "
                "Reported metrics may be inflated if weak clients are consistently unassigned."
            )

        if not per_client_acc:
            return {"accuracy": 0.0, "loss": float("inf"), "n_clients": 0, "per_cluster_acc": {}}

        return {
            "accuracy": float(np.mean(per_client_acc)),
            "loss": float(np.mean(per_client_loss)),
            "n_clients": len(per_client_acc),
            "per_cluster_acc": {c: float(np.mean(a)) for c, a in per_cluster_acc.items()},
        }

    # ==================================================================
    # CLUSTERING QUALITY (ARI / NMI vs oracle)
    # ==================================================================

    def clustering_quality(self, oracle_clusters: dict) -> dict:
        """Compare discovered clusters vs ground-truth using ARI and NMI."""
        try:
            from sklearn.metrics import (
                adjusted_rand_score,
                normalized_mutual_info_score,
            )
        except ImportError:
            return {"ari": None, "nmi": None}

        cids = [
            c
            for c, k in self.client_clusters.items()
            if k != -1 and c in oracle_clusters
        ]
        if len(cids) < 2:
            return {"ari": None, "nmi": None}

        pred = [self.client_clusters[c] for c in cids]
        true = [oracle_clusters[c] for c in cids]
        return {
            "ari": round(float(adjusted_rand_score(true, pred)), 4),
            "nmi": round(float(normalized_mutual_info_score(true, pred)), 4),
        }

    # ==================================================================
    # CHECKPOINTING
    # ==================================================================

    def save_checkpoint(self, path: str):
        # FIX (Warning): include client_grad_paths so that a crash between
        # warmup and clustering can be resumed without re-running warmup.
        torch.save(
            {
                "round": self.round,
                "base_model": self.base_model.state_dict(),
                "cluster_models": {c: m.state_dict() for c, m in self.cluster_models.items()},
                "client_clusters": self.client_clusters,
                "migration_frozen": self.migration_frozen,
                "cluster_directions": {c: d.cpu() for c, d in self.cluster_directions.items()},
                "client_grad_paths": {
                    cid: [t.cpu() for t in tensors]
                    for cid, tensors in self.client_grad_paths.items()
                    if tensors
                },
            },
            path,
        )

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.base_model.load_state_dict(ckpt["base_model"])
        self.round = ckpt["round"]
        self.client_clusters = ckpt["client_clusters"]
        self.migration_frozen = ckpt.get("migration_frozen", False)
        self.cluster_directions = {
            c: d.to(self.device) for c, d in ckpt.get("cluster_directions", {}).items()
        }
        self.cluster_models = {}
        for c, sd in ckpt["cluster_models"].items():
            m = copy.deepcopy(self.base_model)
            m.load_state_dict(sd)
            self.cluster_models[c] = m
        # Restore warmup paths (saved since checkpoint fix).
        if "client_grad_paths" in ckpt:
            for cid, tensors in ckpt["client_grad_paths"].items():
                self.client_grad_paths[cid] = [t.to(self.device) for t in tensors]
            log.info(
                f"[Checkpoint] Restored grad paths for {len(ckpt['client_grad_paths'])} client(s)."
            )
