"""
server.py — FedCM server implementing the paper exactly.

Original paper algorithms (Eqs. 2-9) are preserved exactly.

Changes vs prior version:
    - P1.1 CRITICAL BUG FIX: Cluster FedAvg now skips personal_keys (fc3).
      Previously, fc3 was averaged into the cluster model on every round —
      violating the paper's "fc3 is never aggregated" requirement.
    - P2.2: similarity_threshold and louvain_resolution are now configurable
      __init__ params (passed from main.py CLI args).
    - P4.3: Optional EMA smoothing for θ̄_c (cluster_ema=0.0 = no EMA,
      matching paper default; non-zero enables running average for ablation).
"""

import copy
import logging
from collections import defaultdict

import networkx as nx
import networkx.algorithms.community as nx_comm
import numpy as np
import torch
import torch.nn as nn

from model import CLASSIFIER_KEYS

# Re-export for downstream imports
PERSONAL_KEYS = CLASSIFIER_KEYS

log = logging.getLogger(__name__)


class FedCMServer:
    def __init__(
        self,
        base_model: nn.Module,
        device: torch.device,
        num_clients: int,
        migration_tau: float = 0.5,          # τ: outlier if cosine(θ_i, θ̄_c) < 0.5
        is_fedavg: bool = False,
        similarity_threshold: float = 0.5,   # min S(i,j) to add graph edge (Eq 4→graph)
        louvain_resolution: float = 1.0,
        cluster_ema: float = 0.0,
    ):
        self.base_model = base_model.to(device)
        self.device = device
        self.num_clients = num_clients
        self.migration_tau = migration_tau       # τ for Eqs. (8)-(9): outlier if sim < τ
        self.is_fedavg = is_fedavg
        self.personal_keys = set() if is_fedavg else PERSONAL_KEYS

        # Graph / community detection params
        # similarity_threshold=0.5: only add edge if S(i,j)>=0.5 (paper §4.2 graph build)
        self.similarity_threshold = similarity_threshold   # min S(i,j) to add edge
        self.louvain_resolution = louvain_resolution       # Louvain γ param

        # EMA factor for θ̄_c smoothing (P4.3); 0.0 = no EMA (paper default)
        self.cluster_ema = cluster_ema

        self.criterion = nn.CrossEntropyLoss()
        self.round = 0

        # Cluster assignments: -1 means unassigned.
        self.client_clusters: dict[int, int] = {i: -1 for i in range(num_clients)}
        # Cluster models keyed by cluster id (int).
        self.cluster_models: dict[int, nn.Module] = {}
        # Per-client personalized layer weights (fc3).
        self.client_personal_w: dict[int, dict | None] = {
            i: None for i in range(num_clients)
        }
        # Per-client gradient paths during warmup. Each entry is a list of
        # [T_round, |fc3|] tensors; concatenated for Eq. (4) at discovery time.
        self.client_grad_paths: dict[int, list[torch.Tensor]] = {
            i: [] for i in range(num_clients)
        }
        # Per-cluster master update direction θ̄_c (Eq. 7), recomputed each round.
        self.cluster_angles: dict[int, torch.Tensor] = {}

    # ==================================================================
    # CLIENT WEIGHT DISTRIBUTION
    # ==================================================================
    def get_client_weights(self, client_id: int) -> dict:
        """
        Return a copy of the client's current model: cluster body + personal fc3.

        - Body (non-personalized layers) come from the client's cluster model,
          or base_model if not yet clustered.
        - fc3 comes from the client's persisted personal weights, if any.
        """
        c = self.client_clusters[client_id]
        if c == -1 or c not in self.cluster_models:
            model = copy.deepcopy(self.base_model)
        else:
            model = copy.deepcopy(self.cluster_models[c])

        if self.client_personal_w[client_id] is not None:
            state = model.state_dict()
            for k, v in self.client_personal_w[client_id].items():
                state[k] = v.clone().to(self.device)
            model.load_state_dict(state)

        return {"model": model}

    # ==================================================================
    # WARMUP
    # ==================================================================
    def warmup_aggregate(self, updates: list):
        """
        FedAvg-style aggregation of the non-personalized layers of the
        base model, weighted by client sample count. fc3 (personal) is
        kept untouched on the base model.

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
                if k not in self.personal_keys:
                    new[k] += sd[k].float().to(self.device) * w

        # Personalized layers: keep base init unchanged.
        for k in new:
            if k in self.personal_keys:
                new[k] = orig[k].clone()
            else:
                new[k] = new[k].to(orig[k].dtype)
        self.base_model.load_state_dict(new)

    def store_warmup_path(self, client_id: int, path_matrix: torch.Tensor):
        """
        Store the RAW [T, |fc3|] gradient-path matrix from one warmup round
        (Eq. 3). Across multiple warmup rounds, the rows are stacked at
        discovery time.

        IMPORTANT: do NOT normalize per-step. Eq. (4) uses raw Δw with a
        single global denominator.
        """
        if path_matrix is None:
            return
        self.client_grad_paths[client_id].append(path_matrix.cpu().clone())

    def persist_personal_weights(self, warmup_states: dict):
        """Save each client's final fc3 weights from the latest warmup round."""
        for cid, sd in warmup_states.items():
            self.client_personal_w[cid] = {
                k: v.cpu().clone() for k, v in sd.items() if k in self.personal_keys
            }

    # ==================================================================
    # CLUSTER DISCOVERY  (paper §4.1 + §4.2)
    # ==================================================================
    def _build_similarity_matrix(self, path_tensors: dict[int, torch.Tensor]):
        """
        Core Eq. (4) computation.  path_tensors maps cid -> [T, D] tensor.
        Trims all to minimum T.  Returns (S_numpy, ordered_cids).
        """
        valid_cids = [c for c, p in path_tensors.items() if p is not None and p.shape[0] > 0]
        if len(valid_cids) < 2:
            return None, valid_cids

        client_P = [path_tensors[c].to(self.device) for c in valid_cids]
        T_min = min(p.shape[0] for p in client_P)
        if T_min == 0:
            return None, valid_cids

        P = torch.stack([p[:T_min] for p in client_P], dim=0)  # [N, T, D]
        N, T, D = P.shape

        # ----- Eq. (4) vectorized -----
        inner = torch.einsum("itd,jtd->ij", P, P)          # [N, N]
        sq_norms = (P * P).sum(dim=(1, 2))                  # [N]
        denom = (
            torch.sqrt(sq_norms).unsqueeze(0) *
            torch.sqrt(sq_norms).unsqueeze(1)
        )
        S = (inner / (denom + 1e-12)).clamp(-1.0, 1.0).cpu()
        return S.numpy(), valid_cids

    def discover_clusters(self, active_clients: list):
        """
        One-shot clustering after warmup (paper §4.1 + §4.2).

        1. Concatenate per-round warmup path matrices into P_i ∈ R^{T×|fc3|}.
        2. Compute Eq. (4) similarity matrix.
        3. Louvain community detection at configured resolution (default 1.0).

        Uses self.similarity_threshold to filter edges (default 0.0 = all
        positive-similarity pairs, matching the paper's implicit choice).
        Uses self.louvain_resolution for Louvain γ parameter.
        """
        path_map = {}
        for c in active_clients:
            paths = self.client_grad_paths.get(c, [])
            if paths:
                path_map[c] = torch.cat(paths, dim=0).to(self.device)

        valid = list(path_map.keys())
        if len(valid) < 2:
            log.warning("[Discovery] <2 clients with paths; placing all in one cluster.")
            self.cluster_models[0] = copy.deepcopy(self.base_model)
            for c in active_clients:
                self.client_clusters[c] = 0
            return None, []

        log.info(
            f"[Discovery] N={len(valid)} clients | "
            f"T={list(path_map.values())[0].shape[0]} steps | "
            f"D={list(path_map.values())[0].shape[1]} fc3 params"
        )

        S_np, ordered = self._build_similarity_matrix(path_map)
        if S_np is None:
            log.warning("[Discovery] Empty paths after trim.")
            self.cluster_models[0] = copy.deepcopy(self.base_model)
            for c in active_clients:
                self.client_clusters[c] = 0
            return None, []

        S = torch.tensor(S_np)
        triu = torch.triu_indices(len(ordered), len(ordered), offset=1)
        off_diag = S[triu[0], triu[1]]
        log.info(
            f"[Discovery] S off-diagonal: mean={off_diag.mean().item():.4f} "
            f"std={off_diag.std().item():.4f} "
            f"min={off_diag.min().item():.4f} "
            f"max={off_diag.max().item():.4f} "
            f"| edge_threshold={self.similarity_threshold}"
        )

        # Build graph + Louvain
        # P2.2: use self.similarity_threshold (default 0.0 = same as before)
        G = nx.Graph()
        G.add_nodes_from(range(len(ordered)))
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                w = float(S_np[i, j])
                if w > self.similarity_threshold:   # configurable threshold (P2.2)
                    G.add_edge(i, j, weight=w)

        # P2.2: use self.louvain_resolution (default 1.0 = library default)
        communities = nx_comm.louvain_communities(
            G, weight="weight", seed=42, resolution=self.louvain_resolution
        )
        log.info(
            f"[Discovery] Louvain found {len(communities)} cluster(s) "
            f"(resolution={self.louvain_resolution})."
        )

        # Materialize cluster models from base_model.
        self.cluster_models = {}
        for cluster_id, comm in enumerate(communities):
            self.cluster_models[cluster_id] = copy.deepcopy(self.base_model)
            for node_idx in comm:
                cid = ordered[node_idx]
                self.client_clusters[cid] = cluster_id

        return S_np, ordered

    def assign_unassigned_client(self, client_id: int):
        """
        Fallback for clients that did not participate in warmup. Assign to
        the smallest cluster by current membership.
        """
        if not self.cluster_models:
            return
        loads = {c: 0 for c in self.cluster_models}
        for cid, c in self.client_clusters.items():
            if c in loads:
                loads[c] += 1
        best = min(loads, key=loads.get)
        self.client_clusters[client_id] = best

    # ==================================================================
    # MAIN FL ROUND — aggregation + migration (Eqs. 6-9)
    # ==================================================================
    def aggregate_and_migrate(self, client_updates: list, migrate_after: int = 0):
        """
        client_updates : list[(cid, sd, n, delta_w)] where delta_w is RAW
                         (un-normalized) Δw_fc3 per Eq. (6) input.
        """
        # 1. Persist personalized fc3 per client.
        for cid, sd, n, _ in client_updates:
            if n > 0:
                self.client_personal_w[cid] = {
                    k: v.cpu().clone() for k, v in sd.items() if k in self.personal_keys
                }

        # 2. Per-cluster FedAvg of non-personalized layers ONLY.
        #    P1.1 BUG FIX: paper says fc3 is never aggregated — skip personal_keys.
        #    Previously, all keys were averaged, meaning fc3 was blended across
        #    cluster members. Now the cluster model's body is updated, fc3 is
        #    preserved as-is (it is overwritten per-client by get_client_weights).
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
                    if k not in self.personal_keys:   # ← P1.1: skip fc3
                        new[k] += sd[k].float().to(self.device) * w
            for k in new:
                if k in self.personal_keys:
                    new[k] = orig[k].clone()          # ← keep cluster fc3 intact
                else:
                    new[k] = new[k].to(orig[k].dtype)
            self.cluster_models[c].load_state_dict(new)
            log.debug(
                f"Cluster {c}: FedAvg over {len(ups)} clients "
                f"(body only, fc3 excluded per paper §4.1)"
            )

        # 3. Eq. (6): θ_i^t = Δw_i^t / ‖Δw_i^t‖₂
        client_theta: dict[int, torch.Tensor] = {}
        client_norm: dict[int, float] = {}
        for cid, _, n, delta_w in client_updates:
            if n > 0 and delta_w is not None:
                nm = float(delta_w.norm(p=2).item())
                if nm > 1e-9:
                    client_theta[cid] = (delta_w / nm).to(self.device)
                    client_norm[cid] = nm

        # 4. Eq. (7): θ̄_c = normalize(Σ_j∈c ‖Δw_j‖·θ_j).
        #    P4.3: optional EMA smoothing (cluster_ema=0.0 → no EMA = paper default).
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
                    raw_dir = accum / nm
                    # P4.3: apply EMA if configured (default 0.0 = disabled)
                    if self.cluster_ema > 0.0 and c in self.cluster_angles:
                        old = self.cluster_angles[c]
                        blended = (1.0 - self.cluster_ema) * raw_dir + self.cluster_ema * old
                        bnm = blended.norm(p=2)
                        raw_dir = blended / bnm if bnm > 1e-9 else raw_dir
                    cluster_bar[c] = raw_dir
        self.cluster_angles = cluster_bar

        # 5. Eqs. (8)-(9): outlier detection + reassignment.
        migrations = 0
        if self.round >= migrate_after and len(cluster_bar) > 1:
            for cid, theta in client_theta.items():
                c = self.client_clusters[cid]
                if c not in cluster_bar:
                    continue

                tau_eff = self.migration_tau

                sim_own = float(torch.dot(theta, cluster_bar[c]).item())
                if sim_own < tau_eff:
                    # Outlier: search for a BETTER cluster among the others.
                    best_c, best_sim = c, sim_own
                    for k, bar_k in cluster_bar.items():
                        if k == c:
                            continue
                        s = float(torch.dot(theta, bar_k).item())
                        if s > best_sim:
                            best_sim, best_c = s, k
                    if best_c != c:
                        self.client_clusters[cid] = best_c
                        migrations += 1

        self.round += 1
        return migrations

    # ==================================================================
    # EVALUATION — paper protocol (Table 1 caption)
    # ==================================================================
    def evaluate(self, client_test_loaders: dict) -> dict:
        """
        Per Table 1 caption: "the average of final local test accuracy over
        all clients." Each client uses its assigned cluster model + its
        persisted fc3 to evaluate on its own local test set.

        Returns mean accuracy and mean loss across clients (unweighted).
        Also returns per-cluster accuracy breakdown for diagnostics.
        """
        per_client_acc = []
        per_client_loss = []
        per_cluster_acc = defaultdict(list)

        for cid, test_loader in client_test_loaders.items():
            c = self.client_clusters.get(cid, -1)
            if c == -1 or c not in self.cluster_models:
                continue
            if len(test_loader) == 0:
                continue

            # Build full personalized model.
            model = copy.deepcopy(self.cluster_models[c]).to(self.device)
            if self.client_personal_w.get(cid) is not None:
                state = model.state_dict()
                for k, v in self.client_personal_w[cid].items():
                    state[k] = v.to(self.device)
                model.load_state_dict(state)
            model.eval()

            correct, total, loss_sum = 0, 0, 0.0
            with torch.no_grad():
                for images, labels in test_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    logits = model(images)
                    loss_sum += self.criterion(logits, labels).item() * labels.size(0)
                    correct += (logits.argmax(1) == labels).sum().item()
                    total += labels.size(0)

            if total > 0:
                acc = correct / total
                per_client_acc.append(acc)
                per_client_loss.append(loss_sum / total)
                per_cluster_acc[c].append(acc)

        if not per_client_acc:
            return {"accuracy": 0.0, "loss": float("inf"), "n_clients": 0}

        return {
            "accuracy": float(np.mean(per_client_acc)),
            "loss": float(np.mean(per_client_loss)),
            "n_clients": len(per_client_acc),
            "per_cluster_acc": {c: float(np.mean(a)) for c, a in per_cluster_acc.items()},
        }

    # ==================================================================
    # DIAGNOSTICS
    # ==================================================================
    def clustering_quality(self, oracle_clusters: dict) -> dict:
        """
        Compute Adjusted Rand Index between discovered clusters and ground
        truth. Requires sklearn (optional — silently returns None if absent).
        """
        try:
            from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        except ImportError:
            log.warning("sklearn unavailable — skipping ARI/NMI.")
            return {"ari": None, "nmi": None}

        cids = [c for c, k in self.client_clusters.items() if k != -1 and c in oracle_clusters]
        if len(cids) < 2:
            return {"ari": None, "nmi": None}
        pred = [self.client_clusters[c] for c in cids]
        true = [oracle_clusters[c] for c in cids]
        return {
            "ari": float(adjusted_rand_score(true, pred)),
            "nmi": float(normalized_mutual_info_score(true, pred)),
        }

    # ==================================================================
    # CHECKPOINTING
    # ==================================================================
    def save_checkpoint(self, path: str):
        torch.save(
            {
                "round": self.round,
                "base_model": self.base_model.state_dict(),
                "cluster_models": {c: m.state_dict() for c, m in self.cluster_models.items()},
                "client_clusters": self.client_clusters,
                "client_personal_w": self.client_personal_w,
                "cluster_angles": {c: a.cpu() for c, a in self.cluster_angles.items()},
            },
            path,
        )

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.base_model.load_state_dict(ckpt["base_model"])
        self.round = ckpt["round"]
        self.client_clusters = ckpt["client_clusters"]
        self.client_personal_w = ckpt["client_personal_w"]
        self.cluster_angles = {
            c: a.to(self.device) for c, a in ckpt.get("cluster_angles", {}).items()
        }
        self.cluster_models = {}
        for c, sd in ckpt["cluster_models"].items():
            m = copy.deepcopy(self.base_model)
            m.load_state_dict(sd)
            self.cluster_models[c] = m
