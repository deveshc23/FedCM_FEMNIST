"""
preprocess.py — Dataset loading + paper-faithful pathological label skew
partitioner (§5.3).

Pathological label skew at ϱ:
    - Each client gets ϱ·C labels (e.g., ϱ=0.20, C=10 → 2 labels/client).
    - Labels are MUTUALLY EXCLUSIVE across client groups. With 100 clients
      and 5 disjoint label groups of size 2, each group has 20 clients.

Why this matters: the random fallback in the previous implementation
produced near-IID partitions, eliminating the very heterogeneity that
FedCM's similarity metric (Eq. 4) is designed to detect. Cluster
discovery on near-IID data trivially produces 3 spurious communities
forever (the dashboard symptom).

The partitioner also returns `oracle_clusters`: the ground-truth client→group
mapping, used to compute Adjusted Rand Index against FedCM's discovered
clusters as a clustering-quality sanity check.
"""

import logging
import os
import random
from collections import defaultdict

# Strict offline: HPC node has no internet, must use HF cache only.
# Set BEFORE importing `datasets` — these env vars are read at HF import time.
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

log = logging.getLogger(__name__)

TRAIN_SPLIT = 0.8

# Map our canonical dataset names to HF dataset identifiers + column names.
_DATASET_REGISTRY = {
    "fmnist": ("fashion_mnist", None, "image", "label"),
    "fashion_mnist": ("fashion_mnist", None, "image", "label"),
    "mnist": ("mnist", None, "image", "label"),
    "cifar10": ("cifar10", None, "img", "label"),
    "cifar100": ("cifar100", None, "img", "fine_label"),
    # FEMNIST (Federated EMNIST) — 62 classes, grouped by writer_id.
    # The flwrlabs/femnist HF dataset uses 'character' as label.
    "femnist": ("flwrlabs/femnist", None, "image", "character"),
    "flwrlabs/femnist": ("flwrlabs/femnist", None, "image", "character"),
    "svhn": ("svhn", "cropped_digits", "image", "label"),
}


class IndexedImageDataset(Dataset):
    """
    Lazy dataset that reads samples from an HF Arrow-backed dataset by index.
    Normalizes to float32 in [0, 1] and reshapes to (C, H, W).
    """

    def __init__(self, hf_dataset, indices, img_col, lbl_col):
        self.hf_dataset = hf_dataset
        self.indices = list(indices)
        self.img_col = img_col
        self.lbl_col = lbl_col

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        sample = self.hf_dataset[real_idx]

        image = np.array(sample[self.img_col], dtype=np.float32) / 255.0
        if image.ndim == 2:  # (H, W) grayscale
            image = torch.from_numpy(image).unsqueeze(0)
        elif image.ndim == 3:  # (H, W, C) RGB
            image = torch.from_numpy(image).permute(2, 0, 1)
        else:
            raise ValueError(f"Unexpected image ndim={image.ndim}")

        label = torch.tensor(int(sample[self.lbl_col]), dtype=torch.long)
        return image, label


def _resolve_columns(ds):
    """Best-effort column resolution for unknown HF datasets."""
    cols = ds.column_names
    img_col = next((c for c in ("image", "img") if c in cols), cols[0])
    lbl_col = next(
        (c for c in ("label", "fine_label", "labels", "character") if c in cols),
        cols[-1],
    )
    return img_col, lbl_col


def _infer_meta(ds, img_col, lbl_col, hf_name: str = ""):
    sample_img = np.array(ds[0][img_col])
    if sample_img.ndim == 2:
        input_shape = (1, sample_img.shape[0], sample_img.shape[1])
    else:
        input_shape = (sample_img.shape[2], sample_img.shape[0], sample_img.shape[1])

    # Known dataset → use canonical class count (avoids relying on max(label)
    # which can under-count if any class happens to be missing post-split).
    KNOWN_CLASSES = {
        "fashion_mnist": 10,
        "mnist": 10,
        "cifar10": 10,
        "cifar100": 100,
        "flwrlabs/femnist": 62,
        "svhn": 10,
    }
    if hf_name in KNOWN_CLASSES:
        return input_shape, KNOWN_CLASSES[hf_name]

    feat = ds.features[lbl_col]
    if hasattr(feat, "num_classes"):
        num_classes = feat.num_classes
    else:
        num_classes = int(max(ds[lbl_col])) + 1
    return input_shape, num_classes


def pathological_partition(
    train_labels: np.ndarray,
    num_clients: int,
    num_classes: int,
    varrho: float = 0.20,
    seed: int = 42,
):
    """
    Pathological label-skew partitioner per §5.3.

    Each of `num_clients` clients gets data from exactly k = round(ϱ·C) labels.
    Labels are partitioned into `num_classes // k` disjoint groups, and
    `num_clients // num_groups` clients are assigned to each group.

    Returns:
        client_indices: {cid: list[int]} — train-dataset row indices per client
        oracle_clusters: {cid: int} — ground-truth cluster (= label group index)
        label_groups: list[list[int]] — actual label assignments per group
    """
    rng = np.random.RandomState(seed)
    labels_per_client = max(1, int(round(varrho * num_classes)))
    num_groups = num_classes // labels_per_client
    assert num_groups >= 1, "varrho too large given num_classes"

    clients_per_group = num_clients // num_groups
    leftover_clients = num_clients - clients_per_group * num_groups

    # 1. Form disjoint label groups. Distribute leftover labels (when
    #    num_classes is not divisible by labels_per_client) round-robin
    #    across the first few groups so no labels are wasted.
    perm = rng.permutation(num_classes).tolist()
    leftover_labels = num_classes - num_groups * labels_per_client
    label_groups = []
    cursor = 0
    for g in range(num_groups):
        size = labels_per_client + (1 if g < leftover_labels else 0)
        label_groups.append(perm[cursor : cursor + size])
        cursor += size

    # 2. Build per-label index pools.
    by_label = {lab: np.where(train_labels == lab)[0].tolist() for lab in range(num_classes)}
    for lab in by_label:
        rng.shuffle(by_label[lab])

    # 3. Assign indices to clients within each group.
    client_indices = {}
    oracle_clusters = {}
    cid = 0
    for group_idx, labs in enumerate(label_groups):
        pool = []
        for lab in labs:
            pool.extend(by_label[lab])
        rng.shuffle(pool)

        n_in_group = clients_per_group + (1 if group_idx < leftover_clients else 0)
        chunk = max(1, len(pool) // n_in_group)
        for k in range(n_in_group):
            start = k * chunk
            stop = (k + 1) * chunk if k < n_in_group - 1 else len(pool)
            client_indices[cid] = pool[start:stop]
            oracle_clusters[cid] = group_idx
            cid += 1

    log.info(
        f"[Partition] pathological ϱ={varrho} | classes={num_classes} | "
        f"labels/client={labels_per_client} | groups={num_groups} | "
        f"clients/group≈{clients_per_group} | label_groups={label_groups}"
    )
    return client_indices, oracle_clusters, label_groups


def natural_partition(
    train_ds,
    num_clients: int,
    seed: int = 42,
):
    """
    Natural partitioner for datasets with a 'writer_id' column (like FEMNIST).
    
    Groups indices by writer_id, randomly samples `num_clients` unique writers,
    and assigns all data from one writer to exactly one client.
    
    Returns:
        client_indices: {cid: list[int]}
        oracle_clusters: {} (no ground truth clusters for natural partition)
        label_groups: []
    """
    rng = random.Random(seed)
    
    # Extract writer_id for all examples
    writer_ids = train_ds['writer_id']
    
    # Group indices by writer_id
    by_writer = defaultdict(list)
    for idx, wid in enumerate(writer_ids):
        by_writer[wid].append(idx)
        
    unique_writers = list(by_writer.keys())
    
    if len(unique_writers) < num_clients:
        raise ValueError(f"Requested {num_clients} clients, but dataset only has {len(unique_writers)} writers.")
        
    # Sample writers
    rng.shuffle(unique_writers)
    sampled_writers = unique_writers[:num_clients]
    
    client_indices = {}
    for cid, wid in enumerate(sampled_writers):
        client_indices[cid] = by_writer[wid]
        
    log.info(
        f"[Partition] natural | clients={num_clients} | "
        f"sampled {num_clients} writers out of {len(unique_writers)}"
    )
    
    # No artificial oracle clusters or label groups exist
    return client_indices, {}, []


def load_and_split(
    dataset_name: str,
    num_clients: int,
    batch_size: int,
    varrho: float = 0.20,
    partition: str = "pathological",
    seed: int = 42,
):
    """
    Load dataset + build per-client train/test loaders + a global test loader.

    Returns:
        client_train_loaders : list[DataLoader]
        client_test_loaders  : dict[int, DataLoader]
        global_test_loader   : DataLoader
        meta                 : dict with num_classes, input_shape, oracle_clusters,
                               label_groups
    """
    if dataset_name.lower() in _DATASET_REGISTRY:
        hf_name, config_name, img_col, lbl_col = _DATASET_REGISTRY[dataset_name.lower()]
    else:
        hf_name, config_name, img_col, lbl_col = dataset_name, None, None, None

    try:
        if config_name:
            ds_all = load_dataset(hf_name, config_name, download_mode="reuse_dataset_if_exists")
        else:
            ds_all = load_dataset(hf_name, download_mode="reuse_dataset_if_exists")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load '{hf_name}' from HF cache (offline mode). "
            f"Verify the dataset is cached under $HF_DATASETS_CACHE or "
            f"~/.cache/huggingface/datasets/. Original error: {e}"
        ) from e

    train_ds = ds_all["train"] if "train" in ds_all else ds_all[list(ds_all.keys())[0]]
    if "test" in ds_all:
        test_ds = ds_all["test"]
    else:
        split = train_ds.train_test_split(test_size=0.2, seed=seed)
        train_ds, test_ds = split["train"], split["test"]

    if img_col is None or lbl_col is None:
        img_col, lbl_col = _resolve_columns(train_ds)

    input_shape, num_classes = _infer_meta(train_ds, img_col, lbl_col, hf_name=hf_name)
    log.info(
        f"[Dataset] {hf_name} | train={len(train_ds)} | test={len(test_ds)} | "
        f"classes={num_classes} | shape={input_shape}"
    )

    # Extract label array once (fast on Arrow backend).
    train_labels = np.asarray(train_ds[lbl_col], dtype=np.int64)

    # Partition.
    if partition == "pathological":
        client_indices, oracle_clusters, label_groups = pathological_partition(
            train_labels, num_clients, num_classes, varrho=varrho, seed=seed
        )
    elif partition == "natural":
        client_indices, oracle_clusters, label_groups = natural_partition(
            train_ds, num_clients, seed=seed
        )
    else:
        raise ValueError(f"Unsupported partition type: {partition}")

    # Build per-client loaders with local 80/20 train/test split.
    rng = random.Random(seed)
    client_train_loaders = []
    client_test_loaders = {}

    for cid in range(num_clients):
        idxs = list(client_indices[cid])
        rng.shuffle(idxs)
        cut = int(len(idxs) * TRAIN_SPLIT)
        train_idxs, test_idxs = idxs[:cut], idxs[cut:]

        train_loader = DataLoader(
            IndexedImageDataset(train_ds, train_idxs, img_col, lbl_col),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        client_train_loaders.append(train_loader)

        if test_idxs:
            test_loader = DataLoader(
                IndexedImageDataset(train_ds, test_idxs, img_col, lbl_col),
                batch_size=batch_size,
                shuffle=False,
            )
            client_test_loaders[cid] = test_loader

    # Global test loader (rarely used; per-client eval is the paper metric).
    global_test_loader = DataLoader(
        IndexedImageDataset(test_ds, list(range(len(test_ds))), img_col, lbl_col),
        batch_size=batch_size,
        shuffle=False,
    )

    meta = {
        "num_classes": num_classes,
        "input_shape": input_shape,
        "oracle_clusters": oracle_clusters,
        "label_groups": label_groups,
    }
    return client_train_loaders, client_test_loaders, global_test_loader, meta
