# FedCM: Complete Algorithm Documentation

> **Source Paper:** *FedCM: Client Clustering and Migration in Federated Learning via Gradient Path Similarity and Update Direction Deviation* — IJCAI-25 (Wang et al., Sichuan University)

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Notation & Symbol Reference](#2-notation--symbol-reference)
3. [High-Level Architecture](#3-high-level-architecture)
4. [Phase 0 — Initialization](#4-phase-0--initialization)
5. [Phase 1 — Warm-Up Training & Gradient Path Collection](#5-phase-1--warm-up-training--gradient-path-collection)
6. [Phase 2 — Personalized Gradient Path Similarity (PGPS)](#6-phase-2--personalized-gradient-path-similarity-pgps)
7. [Phase 3 — Adaptive Graph-Based Cluster Detection](#7-phase-3--adaptive-graph-based-cluster-detection)
8. [Phase 4 — Federated Training Loop](#8-phase-4--federated-training-loop)
9. [Phase 5 — Migration Strategy Based on Update Angles](#9-phase-5--migration-strategy-based-on-update-angles)
10. [Per-Round Full Execution Flow](#10-per-round-full-execution-flow)
11. [Aggregation Within Clusters](#11-aggregation-within-clusters)
12. [Data Flow & Tensor Shapes](#12-data-flow--tensor-shapes)
13. [Hyperparameters & Configuration](#13-hyperparameters--configuration)
14. [Edge Cases & Implementation Notes](#14-edge-cases--implementation-notes)
15. [Complexity Analysis](#15-complexity-analysis)
16. [Component Dependency Map](#16-component-dependency-map)

---

## 1. System Overview

FedCM is a **two-stage adaptive clustered federated learning (CFL) framework** designed to simultaneously solve two orthogonal problems that cripple standard FL:

| Problem | Root Cause | FedCM Solution |
|---|---|---|
| **Statistical Heterogeneity** | Non-IID data across clients → local updates deviate from global objective | Personalized Gradient Path Similarity + Adaptive Graph Clustering |
| **Data Distribution Drift** | Client data distribution shifts over time → local model mismatches cluster model | Update Angle Deviation Monitoring + Greedy Migration |

The two stages map cleanly onto the training lifecycle:

```
[Warm-Up Phase]  →  [One-Shot Initial Clustering]  →  [Federated Training with Online Migration]
     PGPS               Graph Clustering                    Update Angle Monitoring
```

**Key design decisions and their justifications:**

- **Why personalized (classification) layers only?** The classification head adapts most strongly to local data distribution. Using full-model gradients dilutes the signal — the feature extractor learns shared representations, so its gradient path looks similar across heterogeneous clients, masking the true divergence.
- **Why gradient *paths* instead of gradient *snapshots*?** A single gradient snapshot is noisy. The *trajectory* of gradients over multiple training steps encodes the optimization geometry of the local loss landscape, which is a stable fingerprint of the underlying data distribution.
- **Why graph-based clustering instead of K-means?** K-means requires pre-specifying K. Hierarchical clustering requires a distance threshold. Both are brittle across datasets. Modularity-maximizing community detection on the similarity graph automatically discovers the number and composition of clusters.
- **Why update angle deviation for drift detection instead of Wasserstein distance?** Wasserstein distance requires access to raw local data (privacy violation) and is computationally expensive. Update angles use only gradients already uploaded during normal FL operation — zero extra cost and zero privacy leakage.

---

## 2. Notation & Symbol Reference

| Symbol | Type | Description |
|---|---|---|
| $N$ | int | Total number of clients |
| $K$ | int | Number of clusters (auto-discovered, not pre-set) |
| $T$ | int | Number of warm-up local training rounds (for PGPS) |
| $R$ | int | Total number of global federated training rounds |
| $E$ | int | Number of local training epochs per global round |
| $\eta$ | float | Local SGD learning rate |
| $\tau$ | float | Migration threshold (cosine similarity cutoff) |
| $k$ | int | Client index, $k \in \{1, \ldots, N\}$ |
| $\mathcal{D}_k$ | dataset | Local dataset of client $k$, drawn from distribution $P_k$ |
| $\theta$ | vector | Global model parameters, $\theta \in \mathbb{R}^d$ |
| $\theta_k^{(t,e)}$ | vector | Parameters of client $k$ after epoch $e$ of global round $t$ |
| $L$ | int | Number of personalized (classification) layers |
| $w_{k,l}^{(t)}$ | vector | Parameters of personalized layer $l$ of client $k$ after local training round $t$ |
| $\Delta w_{k,l}^{(t)}$ | vector | Gradient step of personalized layer $l$ at training round $t$: $w_{k,l}^{(t)} - w_{k,l}^{(t-1)}$ |
| $\mathbf{P}_k$ | matrix | Gradient path matrix for client $k$: shape $T \times L$ (of vectors) |
| $s_{ij}$ | float | Gradient path similarity between clients $i$ and $j$, $\in [-1, 1]$ |
| $G = (V, E)$ | graph | Undirected client similarity graph; $V$ = clients, $E$ = weighted edges |
| $w_{ij}$ | float | Edge weight between nodes $i$ and $j$ = similarity $s_{ij}$ |
| $k_i$ | float | Weighted degree of node $i$: $\sum_j w_{ij}$ |
| $m$ | float | Total edge weight: $\frac{1}{2}\sum_{ij} w_{ij}$ |
| $Q$ | float | Modularity of the current cluster partition |
| $\Delta Q(v_i, c_j)$ | float | Change in modularity from moving client $v_i$ to cluster $c_j$ |
| $C$ | set | Current cluster partition: $\{c_1, c_2, \ldots, c_K\}$ |
| $\boldsymbol{\theta}_i^t$ | unit vector | Update angle of client $i$ at global round $t$ (normalized parameter delta) |
| $\bar{\boldsymbol{\theta}}_c^t$ | unit vector | Dominant (weighted average) update direction of cluster $c$ at round $t$ |
| $S(\boldsymbol{\theta}_i^t, \bar{\boldsymbol{\theta}}_c^t)$ | float | Cosine similarity between client $i$'s update angle and cluster $c$'s dominant direction |
| $p_k$ | float | Weight of client $k$ in global aggregation (typically $\|\mathcal{D}_k\| / \sum \|\mathcal{D}_j\|$) |
| $\ell$ | function | Loss function (e.g., cross-entropy) |

---

## 3. High-Level Architecture

```
+---------------------------------------------------------------------+
|                            SERVER                                   |
|                                                                     |
|  +---------------+    +------------------+    +-------------------+ |
|  |  Global       |    |  Cluster         |    |  Migration        | |
|  |  Model theta  |    |  Partition C     |    |  Monitor          | |
|  |  (shared      |    |  {c1, c2,...,cK} |    |  (update angles)  | |
|  |  init)        |    |                  |    |                   | |
|  +-------+-------+    +--------+---------+    +--------+----------+ |
|          |                     |                        |            |
+----------+---------------------+------------------------+-----------+
           |                     |                        |
           v                     v                        v
+---------------------------------------------------------------------+
|                     COMMUNICATION PROTOCOL                          |
|  Server -> Client: cluster model parameters                         |
|  Client -> Server: gradient updates (personalized layers for PGPS)  |
+-------------------------------+-------------------------------------+
                                |
           +--------------------|--------------------+
           v                    v                    v
+------------------+  +------------------+  +------------------+
|   Client 1       |  |   Client 2       |  |   Client N       |
|   D_1 ~ P_1      |  |   D_2 ~ P_2      |  |   D_N ~ P_N      |
|   Local SGD      |  |   Local SGD      |  |   Local SGD      |
|   Track DW_{1,l} |  |   Track DW_{2,l} |  |   Track DW_{N,l} |
+------------------+  +------------------+  +------------------+
```

---

## 4. Phase 0 — Initialization

### 4.1 Global Model Initialization

```
θ⁰ ← random_init()   # or pretrained weights
for k = 1 to N:
    θ_k ← θ⁰          # all clients receive the SAME initial parameters
```

This is critical: all clients must start from **identical parameters** so that the gradient paths observed during warm-up reflect *only* the local data distribution, not initialization noise.

### 4.2 Cluster Partition Initialization

At this point, no clustering has occurred. Each client is in its own singleton cluster:

```
C ← { {1}, {2}, ..., {N} }    # N singletons
```

This is the starting state for the modularity-based clustering algorithm (Algorithm 1).

### 4.3 Data Distribution (Heterogeneity Setup)

Depending on the experimental setting:

- **Standard (Random) Label Skew:** Each client $k$ holds data from $\varrho\%$ of total classes, randomly drawn. Distributions overlap between clients.
- **Pathological Label Skew:** Each client's accessible label set is **mutually exclusive** from other clients' label sets. This is the harder case — no shared label space.

The server has *no knowledge* of which client holds which data distribution.

---

## 5. Phase 1 — Warm-Up Training & Gradient Path Collection

**Goal:** Run a short burst of local training on every client using the shared initial model, recording the *trajectory* of personalized layer parameter updates at each step.

**When it runs:** Once, before any federated training begins (one-shot).

### 5.1 Warm-Up Training Loop (per client)

For each client $k \in \{1, \ldots, N\}$, independently and in parallel:

```
INPUT:  θ⁰              (shared initial model)
        D_k             (local dataset)
        T               (number of warm-up rounds)
        L               (number of personalized layers)

Initialize:
    w_{k,l}^{(0)} ← θ⁰[personalized_layer_l]  for l = 1..L

For t = 1 to T:
    For each mini-batch (x_i, y_i) from D_k:
        # Forward pass
        ŷ = f(x_i; θ_k^{(t-1)})
        loss = ℓ(ŷ, y_i)

        # Backward pass — compute gradient across ALL layers
        ∇θ ← backprop(loss)

        # SGD step on ALL layers
        θ_k^{(t)} ← θ_k^{(t-1)} - η · ∇θ

    # After each round t, record personalized layer deltas
    For l = 1 to L:
        Δw_{k,l}^{(t)} ← w_{k,l}^{(t)} - w_{k,l}^{(t-1)}    # Equation (2)
```

**Important:** The "warm-up rounds" $T$ here refer to $T$ passes through the local data (or $T$ mini-batch steps, depending on implementation). The paper uses it as $T$ local SGD steps over the personalized layers. In typical implementations, $T$ equals the number of local epochs used in subsequent FL rounds.

### 5.2 Gradient Path Matrix Construction

After warm-up, for each client $k$, assemble the gradient path matrix:

```
         Layer_1          Layer_2         ...     Layer_L
Round 1: Δw_{k,1}^{(1)}, Δw_{k,2}^{(1)}, ..., Δw_{k,L}^{(1)}
Round 2: Δw_{k,1}^{(2)}, Δw_{k,2}^{(2)}, ..., Δw_{k,L}^{(2)}
  ...
Round T: Δw_{k,1}^{(T)}, Δw_{k,2}^{(T)}, ..., Δw_{k,L}^{(T)}
```

Formally (Equation 3):

$$\mathbf{P}_k = \begin{bmatrix} \Delta w_{k,1}^{(1)} & \cdots & \Delta w_{k,L}^{(1)} \\ \vdots & \ddots & \vdots \\ \Delta w_{k,1}^{(T)} & \cdots & \Delta w_{k,L}^{(T)} \end{bmatrix}$$

Each entry $\Delta w_{k,l}^{(t)}$ is itself a *vector* (the parameter vector of layer $l$). The full gradient path is obtained by **flattening** $\mathbf{P}_k$ into a single long vector for similarity computation.

**Upload to server:** Each client $k$ sends $\mathbf{P}_k$ (or its flattened version) to the server. No raw data leaves the client — only gradient information.

---

## 6. Phase 2 — Personalized Gradient Path Similarity (PGPS)

**Goal:** Compute an $N \times N$ pairwise similarity matrix $S$ where $S[i][j] = s_{ij}$ measures how similar clients $i$ and $j$ are in terms of their local data distributions, as reflected by their gradient optimization trajectories.

**Where it runs:** On the server, after receiving all $\mathbf{P}_k$.

### 6.1 Flattening the Gradient Path Matrix

For client $i$, flatten $\mathbf{P}_i$ into a long vector by concatenating all layer deltas across all rounds:

```
flat_P_i = concat([Δw_{i,1}^{(1)}, ..., Δw_{i,L}^{(1)},
                   Δw_{i,1}^{(2)}, ..., Δw_{i,L}^{(2)},
                   ...
                   Δw_{i,1}^{(T)}, ..., Δw_{i,L}^{(T)}])
```

Alternatively, the similarity formula (Equation 4) works directly on the un-flattened form by summing over both $t$ and $l$:

### 6.2 Computing Pairwise Similarity

For every pair $(i, j)$ with $i \neq j$ (Equation 4):

$$s_{ij} = \frac{\sum_{t=1}^{T} \sum_{l=1}^{L} \Delta w_{i,l}^{(t)} \cdot \Delta w_{j,l}^{(t)}}{\sqrt{\sum_{t=1}^{T} \sum_{l=1}^{L} \|\Delta w_{i,l}^{(t)}\|_2^2} \cdot \sqrt{\sum_{t=1}^{T} \sum_{l=1}^{L} \|\Delta w_{j,l}^{(t)}\|_2^2}}$$

This is cosine similarity over the flattened gradient path vectors. Key properties:

- $s_{ij} \in [-1, 1]$
- $s_{ij} = 1$ → clients $i$ and $j$ have perfectly aligned gradient trajectories (similar data distributions)
- $s_{ij} \approx 0$ → gradient paths are orthogonal (unrelated data distributions)
- $s_{ij} < 0$ → gradient paths point in opposite directions (adversarial distributions)
- $s_{ii} = 1$ by definition (diagonal)

### 6.3 Building the Similarity Matrix

```python
S = zeros(N, N)
for i in range(N):
    for j in range(N):
        if i == j:
            S[i][j] = 1.0
        else:
            numerator = sum over t,l of dot(ΔW[i,t,l], ΔW[j,t,l])
            denom_i   = sqrt(sum over t,l of norm(ΔW[i,t,l])^2)
            denom_j   = sqrt(sum over t,l of norm(ΔW[j,t,l])^2)
            S[i][j]   = numerator / (denom_i * denom_j)
```

**Note:** $S$ is symmetric: $s_{ij} = s_{ji}$.

**Why this is better than alternatives (per paper Section 5.4):**

| Similarity Metric | Visualization Pattern | Issue |
|---|---|---|
| **Full-model gradient path** (non-personalized) | Near-random, low similarity everywhere | Feature extractor gradients are distribution-agnostic |
| **Personalized layer gradient** (snapshot, not path) | Blurry cluster boundaries | Single snapshot is noisy |
| **Full-model gradient** (snapshot) | Near-random | Both problems combined |
| **Personalized layer gradient path** ← FedCM | Sharp, stable cluster boundaries | ✓ Captures adaptation trajectory |

---

## 7. Phase 3 — Adaptive Graph-Based Cluster Detection

**Goal:** Given the similarity matrix $S$, discover the cluster partition $C^*$ that maximizes **modularity** — a measure of how well-separated the clusters are relative to a random graph baseline. No hyperparameters (number of clusters, distance threshold) are required.

**Where it runs:** On the server, after computing $S$.

### 7.1 Graph Construction

Build an undirected weighted graph $G = (V, E)$:

```
V = {1, 2, ..., N}          # one node per client
E: edge (i, j) exists for all i ≠ j
   weight w_{ij} = s_{ij}   # cosine similarity from Phase 2
```

Since $s_{ij}$ can be negative, edge weights can be negative. The algorithm handles this naturally — negative-weight edges discourage grouping clients into the same cluster.

### 7.2 Modularity Definition

Modularity $Q$ quantifies the quality of a cluster partition $C$ (Equation 5):

$$Q = \frac{1}{2m} \sum_{c \in C} \left( \sum_{i,j \in c} w_{ij} - \frac{1}{2m} \left( \sum_{i \in c} k_i \right)^2 \right)$$

Where:
- $m = \frac{1}{2} \sum_{i,j} w_{ij}$ — total weight of all edges (normalizing constant)
- $k_i = \sum_j w_{ij}$ — weighted degree of node $i$ (sum of all edge weights incident to $i$)
- The first term $\sum_{i,j \in c} w_{ij}$ rewards having high-similarity edges **within** a cluster
- The second term $\frac{1}{2m}(\sum_{i \in c} k_i)^2$ penalizes assigning high-degree nodes to the same cluster (expected edges under a null random graph model)

High modularity ($Q$ close to 1) → cluster structure is strong. $Q = 0$ → no better than random.

### 7.3 Modularity Gain Computation

When considering moving client $v_i$ from its current cluster to cluster $c_j$, the change in modularity is:

$$\Delta Q(v_i, c_j) = Q(C_{\text{new}}) - Q(C_{\text{current}})$$

This can be computed **incrementally** (without re-computing $Q$ from scratch) by tracking:
- The sum of internal edge weights of each cluster
- The sum of degrees of nodes within each cluster

The incremental formula (derived from Equation 5):

```
ΔQ(v_i → c_j) = (sum of w_{v_i, u} for u in c_j) / m
                 - k_{v_i} * k_{c_j} / (2m²)
```

where $k_{c_j} = \sum_{u \in c_j} k_u$ is the total degree of cluster $c_j$.

### 7.4 Adaptive Graph Clustering Algorithm (Algorithm 1)

```
INPUT:  G = (V, E)         # client similarity graph
OUTPUT: C*                 # optimal cluster partition

# --- Initialization ---
C ← { {v} | v ∈ V }       # each client is its own cluster (N singletons)

# Compute initial modularity
m ← (1/2) * sum_{i,j} w_{ij}
k_i ← sum_j w_{ij}   for each i         # weighted degrees
Q(C) ← (1/2m) * sum_{c in C} [
          sum_{i,j in c} w_{ij}
          - (1/2m) * (sum_{i in c} k_i)^2
        ]

# --- Main Loop ---
repeat:
    changed ← False

    for each client v_i in V:
        # Find best destination cluster
        best_cluster ← None
        best_delta   ← 0           # only move if Q improves

        for each cluster c_j in C (c_j ≠ current cluster of v_i):
            delta ← Q(C with v_i moved to c_j) - Q(C)
            if delta > best_delta:
                best_delta   ← delta
                best_cluster ← c_j

        if best_cluster is not None:       # i.e., best_delta > 0
            Move v_i to best_cluster
            Update C
            Update Q(C)
            changed ← True

until changed == False        # convergence: no single move improves Q

return C*  ← C
```

**Convergence guarantee:** Each accepted move strictly increases $Q$. Since $Q$ is bounded above (by 1), the algorithm must terminate. In practice, convergence is fast — typically within a few passes over all nodes.

**Important subtlety — order of iteration:** The order in which clients $v_i$ are iterated affects which local optimum is found. The paper does not specify a fixed order; random shuffling per outer loop iteration is standard practice in Louvain-style algorithms to avoid order bias.

**What happens to empty clusters?** If all clients leave a cluster (singleton gets merged), it is removed from $C$. The final $K$ is the number of non-empty clusters in $C^*$.

### 7.5 Output of Phase 3

After Algorithm 1 converges:

```
C* = { c_1, c_2, ..., c_K }    # K clusters, each a set of client indices
K = |C*|                        # auto-discovered number of clusters
```

The server now assigns each client to a cluster and initializes **per-cluster model parameters:**

```
for c in C*:
    θ_c ← θ⁰    # all cluster models start from the same global init
```

---

## 8. Phase 4 — Federated Training Loop

**Goal:** Train $K$ separate cluster models, one per cluster. Each cluster aggregates only the updates from its member clients.

**When it runs:** For $R$ global rounds, after one-shot clustering.

### 8.1 Global Round Structure

```
For round t = 1 to R:

    # 1. Client Selection
    S_t ← random_sample(clients, size=n)      # n clients selected per round
    #    (paper uses n=10 out of N=100)

    # 2. Distribute cluster model to each selected client
    for k in S_t:
        c ← cluster_of(k)
        send θ_c to client k

    # 3. Local Training (parallel, on each client)
    for k in S_t:
        θ_k ← local_train(θ_c, D_k, E, η)    # E local epochs

    # 4. Clients upload updates to server
    for k in S_t:
        send (θ_k - θ_c) to server             # gradient update

    # 5. Server aggregates within each cluster
    for c in C*:
        active_clients_c ← S_t ∩ c
        if active_clients_c is not empty:
            θ_c ← fedavg_aggregate(θ_c, {θ_k : k in active_clients_c})

    # 6. Migration Check (Phase 5)
    for k in S_t:
        check_and_migrate(k, t)
```

### 8.2 Local Training (per client)

```
FUNCTION local_train(θ_init, D_k, E, η):
    θ ← θ_init
    for epoch e = 1 to E:
        for mini-batch (x_i, y_i) in D_k:
            ŷ  ← f(x_i; θ)
            L  ← ℓ(ŷ, y_i)
            θ  ← θ - η * ∇_θ L
    return θ
```

### 8.3 FedAvg Aggregation Within Clusters

For cluster $c$ after round $t$:

$$\theta_c^{(t+1)} = \sum_{k \in S_t \cap c} \frac{|\mathcal{D}_k|}{\sum_{j \in S_t \cap c} |\mathcal{D}_j|} \cdot \theta_k^{(t)}$$

```
FUNCTION fedavg_aggregate(θ_c_current, client_updates):
    total_data ← sum(|D_k| for k in client_updates)
    θ_c_new ← zeros_like(θ_c_current)
    for k in client_updates:
        weight ← |D_k| / total_data
        θ_c_new ← θ_c_new + weight * θ_k
    return θ_c_new
```

**Note:** This is standard FedAvg applied *within* each cluster independently. Clients in different clusters never contribute to each other's cluster model (until a migration event).

---

## 9. Phase 5 — Migration Strategy Based on Update Angles

**Goal:** Detect clients whose local data distribution has shifted (drifted), and migrate them to the cluster whose model now better matches their data.

**When it runs:** Every global round $t$, for each participating client.

**Privacy guarantee:** The entire migration decision is made using only gradient information already uploaded by clients. No access to raw local data.

### 9.1 Computing the Client Update Angle

After round $t$, for each selected client $k$, compute its **update angle** — the *direction* (not magnitude) of the parameter change in the personalized layers (Equation 6):

$$\boldsymbol{\theta}_k^t = \frac{\mathbf{w}_k^t - \mathbf{w}_k^{t-1}}{\|\mathbf{w}_k^t - \mathbf{w}_k^{t-1}\|_2}$$

Where:
- $\mathbf{w}_k^t$ = personalized layer parameters of client $k$ after round $t$ local training
- $\mathbf{w}_k^{t-1}$ = parameters received from the cluster model at the start of round $t$
- The denominator normalizes to unit length → $\boldsymbol{\theta}_k^t$ is a unit vector on the hypersphere

```python
def compute_update_angle(w_after, w_before):
    delta = w_after - w_before
    norm  = ||delta||_2
    if norm < epsilon:             # guard against zero updates
        return None                # client did not update (skip)
    return delta / norm
```

**Intuition:** If client $k$'s data distribution is consistent with its cluster, its update angle should point in roughly the same direction as other cluster members. If it has drifted, its update angle will point in a radically different direction.

### 9.2 Computing the Cluster Dominant Update Direction

For each cluster $c$, compute the **weighted average update direction** across all active clients in that cluster during round $t$ (Equation 7):

$$\bar{\boldsymbol{\theta}}_c^t = \frac{\sum_{j \in C_c^t} \|\Delta \mathbf{w}_j^t\|_2 \cdot \boldsymbol{\theta}_j^t}{\left\|\sum_{j \in C_c^t} \|\Delta \mathbf{w}_j^t\|_2 \cdot \boldsymbol{\theta}_j^t\right\|_2}$$

Where:
- $C_c^t$ = set of active clients in cluster $c$ during round $t$ (i.e., $S_t \cap c$)
- $\|\Delta \mathbf{w}_j^t\|_2$ = the L2 norm of client $j$'s parameter update (used as weight)
- The outer normalization ensures $\bar{\boldsymbol{\theta}}_c^t$ is a unit vector

```python
def compute_cluster_dominant_direction(active_clients_in_cluster):
    weighted_sum = zeros(param_dim)
    for j in active_clients_in_cluster:
        delta_w_j = w_j_after - w_j_before
        norm_j    = ||delta_w_j||_2
        angle_j   = delta_w_j / norm_j          # unit vector
        weighted_sum += norm_j * angle_j         # weight by update magnitude
    dominant = weighted_sum / ||weighted_sum||_2  # re-normalize
    return dominant
```

**Why weight by update magnitude?** Clients with larger parameter updates are adapting more to their local data. Their direction is a stronger signal about the cluster's "consensus update direction" and should have more influence in computing the representative direction.

### 9.3 Computing Cosine Similarity (Deviation Score)

For each active client $k$ in cluster $c$ at round $t$ (Equation 8):

$$S(\boldsymbol{\theta}_k^t, \bar{\boldsymbol{\theta}}_c^t) = (\boldsymbol{\theta}_k^t)^\top \bar{\boldsymbol{\theta}}_c^t$$

Since both vectors are unit vectors, this is exactly their cosine similarity:
- $S = 1.0$ → client's update direction perfectly aligns with the cluster consensus
- $S \approx 0.5$ → moderate alignment (45° angle between directions)
- $S \approx 0.0$ → client's update is perpendicular to cluster consensus (90° angle)
- $S < 0$ → client's update opposes the cluster consensus (>90° angle)

### 9.4 Migration Decision

```
FUNCTION check_and_migrate(client k, round t):
    c ← current_cluster_of(k)
    θ_k^t ← compute_update_angle(w_k_after, w_k_before)

    if θ_k^t is None:
        return    # skip if no update

    θ̄_c^t ← compute_cluster_dominant_direction(active_clients_in(c))
    similarity ← dot(θ_k^t, θ̄_c^t)

    if similarity < τ:              # client is an outlier
        # Greedy migration: find best cluster
        best_cluster ← argmax_{c' in C*} dot(θ_k^t, θ̄_{c'}^t)   # Equation (9)
        migrate(k, from=c, to=best_cluster)
```

**Migration logic (Equation 9):**

$$c' = \arg\max_{k \in \{1, \ldots, K\}} (\boldsymbol{\theta}_i^t)^\top \bar{\boldsymbol{\theta}}_k^t$$

Client $k$ is reassigned to the cluster whose dominant update direction is most similar to its own update direction. This is a **greedy** assignment — no global optimization is attempted, but it is computationally efficient and works well in practice.

### 9.5 Post-Migration Steps

After migration of client $k$ from $c$ to $c'$:

1. Client $k$ is **immediately** assigned to cluster $c'$
2. In the **next round**, client $k$ receives the model parameters of $c'$ (not $c$)
3. The cluster dominant direction calculations are updated to reflect the new membership
4. The migration is **permanent until the next drift event** — no hysteresis or cooldown mentioned in the paper

```
FUNCTION migrate(k, from_cluster, to_cluster):
    C*[from_cluster].remove(k)
    C*[to_cluster].add(k)
    # Update cluster model assignment for client k
    client_cluster_map[k] ← to_cluster
```

**Edge case — What if the outlier's best match is its own current cluster?** This cannot happen by definition: if $\text{similarity} < \tau$, then the current cluster's $\bar{\boldsymbol{\theta}}_c^t$ is already below threshold. The $\arg\max$ over all clusters (including the current one) would only assign back to the same cluster if it is actually the best option — in that case the threshold comparison already failed, so migration still happens to whatever cluster scores highest, even if that is the same cluster. In practice implementations should exclude the current cluster from the $\arg\max$ to force an actual cluster change.

---

## 10. Per-Round Full Execution Flow

Putting it all together, here is the complete per-round pseudocode integrating all phases:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FedCM: Complete Per-Round Execution (Global Round t)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SERVER:
  1. Select n clients: S_t ← random_sample({1..N}, n)

  2. For each k ∈ S_t:
       c_k ← client_cluster_map[k]
       Send θ_{c_k}^{t-1} to client k

CLIENT k (parallel, for each k ∈ S_t):
  3. Receive θ_{c_k}^{t-1}
     Record w_k_before ← θ_{c_k}^{t-1}[personalized_layers]

  4. Run local SGD for E epochs on D_k:
       θ_k^t ← local_train(θ_{c_k}^{t-1}, D_k, E, η)

  5. Compute and upload to server:
       (a) Full parameter update: Δθ_k^t = θ_k^t - θ_{c_k}^{t-1}
       (b) Personalized layer update: Δw_k^t = w_k^t - w_k_before
       (c) ||Δw_k^t||_2 (update magnitude, for weighting in Eq. 7)

SERVER:
  6. For each cluster c with active clients A_c = S_t ∩ c:

       # --- Aggregation ---
       θ_c^t ← FedAvg({ θ_k^t : k ∈ A_c })

       # --- Compute cluster dominant update direction (Eq. 7) ---
       θ̄_c^t ← normalize( sum_{j ∈ A_c} ||Δw_j^t||_2 * normalize(Δw_j^t) )

  7. For each k ∈ S_t:

       # --- Compute update angle (Eq. 6) ---
       θ_k^t ← normalize(Δw_k^t)

       # --- Compute deviation score (Eq. 8) ---
       c_k ← client_cluster_map[k]
       score ← dot(θ_k^t, θ̄_{c_k}^t)

       # --- Migration decision ---
       if score < τ:
           best_c ← argmax_{c' ≠ c_k} dot(θ_k^t, θ̄_{c'}^t)    # Eq. 9
           client_cluster_map[k] ← best_c
           log("Client %d migrated from cluster %d to %d" % (k, c_k, best_c))

  8. End of round t.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 11. Aggregation Within Clusters

### 11.1 Standard FedAvg Within Cluster

Each cluster runs FedAvg over its active members:

$$\theta_c^{(t)} = \sum_{k \in A_c} \frac{|\mathcal{D}_k|}{\sum_{j \in A_c} |\mathcal{D}_j|} \theta_k^{(t)}$$

### 11.2 Handling Clusters with No Active Clients in Round $t$

If no client from cluster $c$ is selected in round $t$ (possible since selection is random with $n \ll N$):

```
if A_c is empty:
    θ_c^t ← θ_c^{t-1}    # cluster model unchanged this round
```

### 11.3 New Cluster Initialization After Migration

When a client $k$ migrates to cluster $c'$:
- Client $k$ will receive $\theta_{c'}$ at the next round (the current model of cluster $c'$)
- No special initialization is needed — the cluster model absorbs the new member in the next aggregation round

---

## 12. Data Flow & Tensor Shapes

### 12.1 Warm-Up Phase Data Flow

```
Per client k:
  Input  : θ⁰ ∈ ℝ^d
  Output : P_k ∈ ℝ^{T × (sum of personalized layer param dims)}

  Specifically, if personalized layers have dims [d_1, d_2, ..., d_L]:
    Δw_{k,l}^{(t)} ∈ ℝ^{d_l}   for each t, l
    P_k flattened   ∈ ℝ^{T * (d_1 + d_2 + ... + d_L)}
```

### 12.2 Similarity Matrix

```
S ∈ ℝ^{N × N}
  Symmetric, diagonal = 1
  Range: [-1, 1]
```

### 12.3 Graph Edge Weights

```
w_{ij} = S[i][j]   for i ≠ j
w_{ii} = 0         (self-loops excluded from modularity)
```

### 12.4 Update Angle Vectors

```
Δw_k^t     ∈ ℝ^{d_personalized}   (raw update)
θ_k^t      ∈ ℝ^{d_personalized}   (unit vector, |θ_k^t| = 1)
θ̄_c^t     ∈ ℝ^{d_personalized}   (unit vector, cluster dominant direction)
```

Where $d_{\text{personalized}} = d_1 + d_2 + \cdots + d_L$ (total personalized layer params).

---

## 13. Hyperparameters & Configuration

| Parameter | Symbol | Typical Value (Paper) | Role |
|---|---|---|---|
| Number of clients | $N$ | 100 | Total federation size |
| Clients per round | $n$ | 10 | Participation fraction |
| Global rounds | $R$ | 200 | Total training budget |
| Local epochs | $E$ | 10 | Local SGD steps per round |
| Learning rate | $\eta$ | (not specified) | SGD step size |
| Warm-up rounds | $T$ | (not specified, matches $E$) | PGPS collection window |
| Migration threshold | $\tau$ | (not specified) | Cosine similarity cutoff for drift detection |
| Personalized layers | $L$ | 1 (classification head) | Which layers to track for PGPS |
| Label ratio | $\varrho$ | 20% | Data heterogeneity level |

**Note on $\tau$:** The migration threshold is the only real hyperparameter in the migration component. It controls sensitivity to drift: low $\tau$ → frequent migrations (sensitive), high $\tau$ → rare migrations (conservative). The paper does not specify an exact value, implying it is tuned per-dataset or set to a reasonable default like 0.5.

**Note on $T$:** The warm-up rounds equal the local epochs $E$ in most natural implementations — the warm-up is simply one "FL round worth" of local training with gradient path logging enabled.

---

## 14. Edge Cases & Implementation Notes

### 14.1 Zero-Norm Update Guard

```python
if ||Δw_k^t||_2 < epsilon:
    # Client's parameters barely moved — skip migration check
    # Do not compute update angle (division by zero)
    continue
```

This can happen when a client's local data has very low loss against the cluster model (already well-fitted) or learning rate is very small.

### 14.2 Cluster Collapse Prevention

After multiple migration rounds, it is theoretically possible for all clients to migrate into a single cluster. Implementation should log cluster sizes per round and optionally enforce a minimum cluster size.

### 14.3 New Client Onboarding (not in paper, but implied)

If a new client $k_{\text{new}}$ joins mid-training:
1. Run the warm-up (Phase 1) on $k_{\text{new}}$ alone
2. Compute $s_{k_{\text{new}}, j}$ for all existing clients $j$
3. Use the migration rule: assign $k_{\text{new}}$ to the cluster with the highest similarity

### 14.4 Handling Negative Similarities in Clustering

The modularity formulation naturally handles negative edge weights. Negative similarities between two clients actively discourage placing them in the same cluster, which is the correct behavior.

### 14.5 Clients Not Selected in a Round

Clients not in $S_t$ do not:
- Update their local model
- Have their update angle computed
- Participate in migration decisions

Their cluster assignment persists unchanged until they are selected.

### 14.6 Communication Cost

FedCM adds to standard FedAvg communication:
- **Extra during warm-up:** Clients send gradient path matrices $\mathbf{P}_k$ (size: $T \times d_{\text{personalized}}$). This is a one-time cost.
- **Extra per round:** Clients send $\|\Delta w_k^t\|_2$ (a scalar) and the server uses already-uploaded personalized layer updates (no extra upload needed — the gradient path for migration is computed from the same $\Delta w_k^t$ uploaded for FedAvg).
- **Net extra per round:** Essentially zero — only one extra scalar per client.

---

## 15. Complexity Analysis

### 15.1 Warm-Up Phase

| Operation | Complexity |
|---|---|
| Per-client warm-up training | $O(T \cdot |\mathcal{D}_k| \cdot d)$ per client |
| Total gradient path storage | $O(N \cdot T \cdot d_{\text{personalized}})$ |
| Pairwise similarity computation | $O(N^2 \cdot T \cdot d_{\text{personalized}})$ |

The similarity computation is the bottleneck: it scales quadratically with $N$. For $N=100$, this is 4950 pairs — trivially fast. For larger $N$ (e.g., $N=10,000$), approximate nearest-neighbor methods would be needed.

### 15.2 Cluster Detection (Algorithm 1)

| Operation | Complexity |
|---|---|
| Initialization | $O(N^2)$ — build graph from similarity matrix |
| Per-iteration (one pass over all nodes) | $O(N^2)$ — each node checks all clusters |
| Total iterations until convergence | $O(N^2 \cdot I)$ where $I$ is empirically small |

Modularity maximization is NP-hard in general, but the greedy Louvain-style approach converges quickly in practice. For $N=100$, this is negligible.

### 15.3 Per-Round (Migration)

| Operation | Complexity |
|---|---|
| Compute update angle per client | $O(d_{\text{personalized}})$ |
| Compute cluster dominant direction | $O(|A_c| \cdot d_{\text{personalized}})$ |
| Compute deviation score | $O(d_{\text{personalized}})$ |
| Migration $\arg\max$ over clusters | $O(K \cdot d_{\text{personalized}})$ |
| Total per round | $O(n \cdot K \cdot d_{\text{personalized}})$ |

This is very cheap relative to the FedAvg aggregation itself.

---

## 16. Component Dependency Map

```
+--------------------------------------------------------------------+
|                        FedCM COMPONENTS                            |
+--------------------------------------------------------------------+
|                                                                    |
|  [Phase 0: Init]                                                   |
|   theta^0 -------------------------------------------------------->|
|                                                                    |
|  [Phase 1: Warm-Up]                                                |
|   theta^0 -> local train (T rounds) -> record {Dw_{k,l}^{(t)}}   |
|   -> upload P_k to server                                          |
|         |                                                          |
|         v                                                          |
|  [Phase 2: PGPS]                                                   |
|   {P_k} -> cosine similarity (Eq. 4) -> S in R^{NxN}             |
|         |                                                          |
|         v                                                          |
|  [Phase 3: Graph Clustering]                                       |
|   S -> build G=(V,E) -> Algorithm 1 (modularity maximization)     |
|   -> C* = {c_1,...,c_K}   [ONE-SHOT, runs once]                   |
|         |                                                          |
|         v                                                          |
|  [Phase 4: FL Training Loop]  <--------------------+              |
|   For each round t = 1..R:                         |              |
|     Select S_t                                     |              |
|     Distribute cluster models {theta_c}            |              |
|     Clients: local SGD -> upload Dtheta_k^t, Dw_k^t              |
|     Server: FedAvg within each cluster             |              |
|         |                                          |              |
|         v                                          |              |
|  [Phase 5: Migration]  ---- if migrated ---------->|              |
|   Compute theta_k^t (Eq. 6)                        |              |
|   Compute theta_bar_c^t (Eq. 7)                    |              |
|   Compute similarity (Eq. 8)                       |              |
|   If < tau: migrate to argmax cluster (Eq. 9)      |              |
|   Update C*                                        |              |
|         |                                                          |
|         +----------------------- next round ---------------------->|
|                                                                    |
+--------------------------------------------------------------------+
```

### 16.1 Summary of What Each Component Needs

| Component | Input | Output | Runs |
|---|---|---|---|
| Initialization | — | $\theta^0$, singleton $C$ | Once |
| Warm-Up Training | $\theta^0$, $\mathcal{D}_k$, $T$, $L$ | $\mathbf{P}_k$ for each $k$ | Once |
| PGPS | $\{\mathbf{P}_k\}$ | $S \in \mathbb{R}^{N \times N}$ | Once |
| Graph Clustering | $S$ | $C^* = \{c_1, \ldots, c_K\}$ | Once |
| FL Training | $C^*$, $\{\theta_c\}$, $\mathcal{D}_k$ | Updated $\{\theta_c\}$ | Every round |
| Migration | $\Delta w_k^t$, $\tau$, $C^*$ | Updated $C^*$ | Every round |

---

*End of FedCM Algorithm Documentation*
