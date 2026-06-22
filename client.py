"""
client.py — FedCM client implementing two training modes:

    1. train_with_path(): WARMUP. Records the FULL gradient path of the
       personalized (fc3) layer per Eq. (2)-(3): one RAW Δw vector per local
       epoch, stacked into a [T, |fc3|] matrix P_i.

    2. train(): MAIN FL ROUNDS. Standard local training, returns one
       end-of-round Δw for Eq. (6) per-round update angle θ_i^t.

Key fixes vs. original:
    - Path is recorded per-epoch (not just one delta per warmup round) so
      Eq. (3) actually has a path to stack.
    - Δw values are returned RAW (not pre-normalized). Server applies the
      single global denominator from Eq. (4).
    - Grad clipping and weight_decay removed: they suppressed the cluster-
      direction variance the algorithm depends on. Paper just uses SGD.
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
        lr: float = 0.001,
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
    # internal helpers
    # ------------------------------------------------------------------
    def _new_optimizer(self, model, lr=None):
        """SGD (paper §3.1, §5.1). No weight_decay, no grad clipping."""
        effective_lr = lr if lr is not None else self.lr
        return torch.optim.SGD(
            model.parameters(), lr=effective_lr, momentum=self.momentum
        )

    def _run_one_epoch(self, model, optimizer):
        model.train()
        n_batches = 0
        epoch_loss = 0.0
        for images, labels in self.dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            optimizer.zero_grad()
            loss = self.criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        return epoch_loss / max(n_batches, 1)

    # ------------------------------------------------------------------
    # WARMUP — implements Eq. (2)-(3) of the paper
    # ------------------------------------------------------------------
    def train_with_path(self, global_weights: dict):
        """
        Warmup training. Returns:
            sd          : full state_dict (CPU) after warmup
            n_samples   : number of training samples
            path_matrix : tensor of shape [T, |fc3|] = stack of RAW Δw per epoch,
                          where T = self.local_epochs. This IS P_i (Eq. 3).
        """
        if len(self.dataloader) == 0:
            log.warning(f"Client {self.client_id}: empty dataloader — skip warmup.")
            model = global_weights["model"]
            sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return sd, 0, None

        model = global_weights["model"].to(self.device)
        optimizer = self._new_optimizer(model)

        path = []
        w_prev = model.get_classifier_flat()   # w_{i,L}^(0)
        for t in range(self.local_epochs):
            self._run_one_epoch(model, optimizer)
            w_curr = model.get_classifier_flat()   # w_{i,L}^(t)
            # Eq. (2): Δw_{i,L}^(t) = w_{i,L}^(t) - w_{i,L}^(t-1). RAW.
            path.append((w_curr - w_prev).detach().cpu().clone())
            w_prev = w_curr

        path_matrix = torch.stack(path, dim=0)   # [T, |fc3|]
        sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        n_samples = len(self.dataloader.dataset)
        return sd, n_samples, path_matrix

    # ------------------------------------------------------------------
    # MAIN FL ROUNDS — implements Eq. (6) per-round update angle
    # ------------------------------------------------------------------
    def train(self, global_weights: dict):
        """
        Standard local training for the main FL phase. Returns:
            sd        : full state_dict (CPU)
            n_samples : number of training samples
            delta_w   : RAW (w_after - w_before) of fc3 — used by server to
                        compute θ_i^t per Eq. (6).

        Always uses base lr (not the warmup boost).
        """
        if len(self.dataloader) == 0:
            log.warning(f"Client {self.client_id}: empty dataloader — skip.")
            model = global_weights["model"]
            sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            zero = torch.zeros_like(model.get_classifier_flat()).cpu()
            return sd, 0, zero

        model = global_weights["model"].to(self.device)
        w_before = model.get_classifier_flat()

        optimizer = self._new_optimizer(model)   # base lr
        avg_loss = 0.0
        for _ in range(self.local_epochs):
            avg_loss = self._run_one_epoch(model, optimizer)

        w_after = model.get_classifier_flat()
        delta_w = (w_after - w_before).detach().cpu()

        sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        log.debug(
            f"Client {self.client_id:4d} | epochs={self.local_epochs} | "
            f"avg_loss={avg_loss:.4f} | ‖Δw_fc3‖={delta_w.norm().item():.4f}"
        )
        n_samples = len(self.dataloader.dataset)
        return sd, n_samples, delta_w
