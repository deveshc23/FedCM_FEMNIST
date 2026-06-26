"""
client.py — FedCM client with two training modes.

  train_with_path()  : Phase 1 (warmup). Records Δw_{k,l}^{(t)} = w^{(t)} - w^{(t-1)}
                       for the personalized layer (fc3) after each local epoch,
                       and stacks them into a gradient-path matrix P_k (Eq. 2-3).

  train()            : Phase 4 (main FL rounds). Standard local SGD; returns the
                       full state-dict and the raw Δw_k over the whole round,
                       used by the server for Eqs. (6)-(9).
"""

import logging

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class FedCMClient:
    def __init__(
        self,
        client_id: int,
        dataloader,
        device: torch.device,
        lr: float = 0.01,
        momentum: float = 0.9,
        local_epochs: int = 10,
    ):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.lr = lr
        self.momentum = momentum
        self.local_epochs = local_epochs
        self.criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _optimizer(self, model: nn.Module) -> torch.optim.SGD:
        return torch.optim.SGD(
            model.parameters(), lr=self.lr, momentum=self.momentum
        )

    def _run_one_epoch(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> float:
        model.train()
        loss_sum, n_batches = 0.0, 0
        for images, labels in self.dataloader:
            images, labels = images.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            loss = self.criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
        return loss_sum / max(n_batches, 1)

    # ------------------------------------------------------------------
    # WARMUP — Eqs. (2)-(3): gradient path collection
    # ------------------------------------------------------------------

    def train_with_path(self, global_weights: dict):
        """
        Warmup training that records the trajectory of the personalized layer.

        After each local epoch t, records:
            Δw_{k,l}^{(t)} = w_{k,l}^{(t)} − w_{k,l}^{(t−1)}    (Eq. 2)

        All T deltas are stacked into a path matrix P_k ∈ R^{T × D}  (Eq. 3).

        Returns
        -------
        sd          : full state_dict (CPU)
        n_samples   : int — number of local training samples
        path_matrix : Tensor [T, D] — gradient path over all local epochs
        """
        if len(self.dataloader) == 0:
            model = global_weights["model"]
            return (
                {k: v.cpu().clone() for k, v in model.state_dict().items()},
                0,
                None,
            )

        model = global_weights["model"].to(self.device)
        optimizer = self._optimizer(model)

        path: list[torch.Tensor] = []
        w_prev = model.get_classifier_flat()   # w_{k,l}^{(0)}

        for _ in range(self.local_epochs):
            self._run_one_epoch(model, optimizer)
            w_curr = model.get_classifier_flat()
            path.append((w_curr - w_prev).detach().cpu().clone())
            w_prev = w_curr

        path_matrix = torch.stack(path, dim=0)   # [T, D]
        sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        return sd, len(self.dataloader.dataset), path_matrix

    # ------------------------------------------------------------------
    # MAIN FL ROUNDS — Phase 4 local training
    # ------------------------------------------------------------------

    def train(self, global_weights: dict):
        """
        Standard local training for the main federated training phase.

        Returns
        -------
        sd        : full state_dict (CPU)
        n_samples : int
        delta_w   : raw Δw of the personalized layer (w_after − w_before),
                    used by the server to compute the update angle (Eq. 6).
        """
        if len(self.dataloader) == 0:
            model = global_weights["model"]
            zero_w = torch.zeros_like(model.get_classifier_flat()).cpu()
            return (
                {k: v.cpu().clone() for k, v in model.state_dict().items()},
                0,
                zero_w,
            )

        model = global_weights["model"].to(self.device)
        w_before = model.get_classifier_flat()

        optimizer = self._optimizer(model)
        avg_loss = 0.0
        for _ in range(self.local_epochs):
            avg_loss = self._run_one_epoch(model, optimizer)

        w_after = model.get_classifier_flat()
        delta_w = (w_after - w_before).detach().cpu()

        log.debug(
            f"Client {self.client_id:4d} | loss={avg_loss:.4f} "
            f"| ‖Δw‖={delta_w.norm().item():.4f}"
        )
        return (
            {k: v.cpu().clone() for k, v in model.state_dict().items()},
            len(self.dataloader.dataset),
            delta_w,
        )
