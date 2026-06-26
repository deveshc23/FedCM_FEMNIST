"""
test_smoke.py — Quick logic validation of the paper-exact FedCM implementation.

Run with:
    <your_conda_env_python> test_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import get_model
from server import FedCMServer
from client import FedCMClient

print(f"Python : {sys.version}")
print(f"PyTorch: {torch.__version__}")
print()

# -----------------------------------------------------------------------
# Shared fixtures
# -----------------------------------------------------------------------
DEVICE     = torch.device("cpu")
NUM_CLASSES = 10
INPUT_SHAPE = (1, 28, 28)

model = get_model(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)

# fc3 has 84*10 weights + 10 biases = 850 params.
FC3_DIM = sum(p.numel() for p in [model.fc3.weight, model.fc3.bias])
print(f"fc3 dim = {FC3_DIM}")

# Tiny synthetic dataloader: 32 samples, batch=8.
X  = torch.randn(32, *INPUT_SHAPE)
y  = torch.randint(0, NUM_CLASSES, (32,))
dl = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

# -----------------------------------------------------------------------
# TEST 1: Server — warmup, discovery, aggregate_and_migrate, checkpoint
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 1: Server — warmup → discovery → aggregate_and_migrate")
print("=" * 60)

server = FedCMServer(
    base_model=model,
    device=DEVICE,
    num_clients=6,
    migration_tau=0.4,
)

# Phase 1: store fake warmup paths (T=3 epochs, D=FC3_DIM)
for cid in range(6):
    path = torch.randn(3, FC3_DIM)
    server.store_warmup_path(cid, path)

fake_sd = {k: v.clone() for k, v in model.state_dict().items()}
server.warmup_aggregate([(fake_sd, 100)] * 6)

# Phase 2+3: cluster discovery
S_np, valid = server.discover_clusters(list(range(6)))
assert len(server.cluster_models) >= 1, "No clusters formed"
assert all(server.client_clusters[c] != -1 for c in range(6)), \
    "Some clients unassigned after discovery"
print(f"  discover_clusters OK: {len(server.cluster_models)} cluster(s), {len(valid)} valid clients")

# Phase 4+5: aggregate_and_migrate
delta_w = torch.randn(FC3_DIM)
updates = [(cid, fake_sd, 100, delta_w.clone()) for cid in range(6)]
mig = server.aggregate_and_migrate(updates)
assert isinstance(mig, int), "migrations should be int"
print(f"  aggregate_and_migrate OK: migrations={mig}")

# Checkpoint round-trip
ckpt_path = os.path.join(os.path.dirname(__file__), "_test_ckpt.pt")
server.save_checkpoint(ckpt_path)
server.load_checkpoint(ckpt_path)
os.remove(ckpt_path)
print("  checkpoint save/load OK")

print()

# -----------------------------------------------------------------------
# TEST 2: Client — train_with_path and train
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 2: Client — train_with_path and train")
print("=" * 60)

fresh_model = get_model(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)

client = FedCMClient(
    client_id=0,
    dataloader=dl,
    device=DEVICE,
    lr=0.01,
    momentum=0.9,
    local_epochs=3,
)

# Warmup path: shape should be [T=3, D=FC3_DIM]
sd, n, path = client.train_with_path({"model": fresh_model})
assert path is not None,            "path_matrix should not be None"
assert path.ndim == 2,              f"Expected 2D path, got {path.ndim}D"
assert path.shape[0] == 3,         f"Expected T=3, got {path.shape[0]}"
assert path.shape[1] == FC3_DIM,   f"Expected D={FC3_DIM}, got {path.shape[1]}"
assert n == 32,                     f"Expected 32 samples, got {n}"
print(f"  train_with_path OK: path.shape={tuple(path.shape)}, n={n}")

# Main train: delta_w should be 1-D with length FC3_DIM
fresh_model2 = get_model(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
sd2, n2, dw = client.train({"model": fresh_model2})
assert dw.ndim == 1,              f"Expected 1D delta_w, got {dw.ndim}D"
assert dw.shape[0] == FC3_DIM,   f"Expected D={FC3_DIM}, got {dw.shape[0]}"
assert n2 == 32,                   f"Expected 32 samples, got {n2}"
print(f"  train OK: delta_w.shape={tuple(dw.shape)}, n={n2}")

print()

# -----------------------------------------------------------------------
# TEST 3: evaluate() — returns expected keys and sensible values
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 3: evaluate()")
print("=" * 60)

# Re-use server from TEST 1 (has cluster 0 for all 6 clients).
test_loaders = {i: dl for i in range(6)}
metrics = server.evaluate(test_loaders)
assert "accuracy" in metrics and "loss" in metrics and "n_clients" in metrics, \
    f"Missing keys in metrics: {metrics.keys()}"
assert 0.0 <= metrics["accuracy"] <= 1.0, f"accuracy out of range: {metrics['accuracy']}"
assert metrics["n_clients"] > 0, "n_clients should be > 0"
print(f"  evaluate OK: acc={metrics['accuracy']*100:.1f}%  n_clients={metrics['n_clients']}")

print()

# -----------------------------------------------------------------------
# TEST 4: clustering_quality() with known oracle
# -----------------------------------------------------------------------
print("=" * 60)
print("TEST 4: clustering_quality()")
print("=" * 60)

oracle = {i: 0 for i in range(6)}   # all in same true cluster
q = server.clustering_quality(oracle)
assert "ari" in q and "nmi" in q, f"Missing keys: {q.keys()}"
print(f"  clustering_quality OK: ARI={q['ari']}  NMI={q['nmi']}")

print()
print("=" * 60)
print("ALL SMOKE TESTS PASSED")
print("=" * 60)
