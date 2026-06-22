"""
model.py — Canonical LeNet-5 (LeCun et al., 1998) used in FedCM paper §5.1.

Personalized layer = fc3 (final FC), per §4.1 ("we utilize the classification
layer as the personalized layer to construct our gradient-path similarity
metric").

No LayerNorm, no BatchNorm, no bottleneck. These additions in the previous
implementation broke Eq. (7), which weights cluster master directions by the
L2 norm of per-client updates — LayerNorm normalizes that magnitude away.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

# Personalized layer keys — used by server.py to (a) skip during global
# aggregation, (b) persist per-client, (c) track for Eq. (2) gradient paths.
CLASSIFIER_KEYS = {"fc3.weight", "fc3.bias"}


class LeNet5(nn.Module):
    """
    Canonical LeNet-5 for 28×28 (FMNIST/MNIST) or 32×32 (CIFAR/SVHN) inputs.

    Architecture (28×28 input):
        Conv(1→6, 5×5, valid) → ReLU → AvgPool(2)   :  28→24→12
        Conv(6→16, 5×5, valid) → ReLU → AvgPool(2)  :  12→8→4
        FC(16·4·4=256 → 120) → ReLU
        FC(120 → 84) → ReLU
        FC(84 → num_classes)                        :  personalized layer (fc3)

    For 32×32 input: spatial dims become 32→28→14→10→5, so flatten=16·5·5=400.
    """

    def __init__(self, num_classes: int = 10, input_shape: tuple = (1, 28, 28)):
        super().__init__()
        ch, h, w = input_shape

        self.conv1 = nn.Conv2d(ch, 6, kernel_size=5)
        self.pool = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        # Spatial dims after (conv5 valid -> pool2) twice
        h2 = ((h - 4) // 2 - 4) // 2
        w2 = ((w - 4) // 2 - 4) // 2
        flat = 16 * h2 * w2

        self.fc1 = nn.Linear(flat, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)  # <-- personalized layer

        self._flat = flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def get_classifier_flat(self) -> torch.Tensor:
        """
        Flat fc3 parameters as a single 1-D tensor.

        Used by the client to compute Eq. (2) deltas Δw_{i,L}^(t) =
        w_{i,L}^(t) − w_{i,L}^(t-1) for the personalized (final) layer L.
        """
        return torch.cat([
            self.fc3.weight.detach().clone().flatten(),
            self.fc3.bias.detach().clone().flatten(),
        ])


def get_model(num_classes: int = 10, input_shape: tuple = (1, 28, 28)) -> LeNet5:
    model = LeNet5(num_classes=num_classes, input_shape=input_shape)
    n_params = sum(p.numel() for p in model.parameters())
    n_personal = sum(p.numel() for p in [model.fc3.weight, model.fc3.bias])
    log.info(
        f"LeNet-5 | input={input_shape} | classes={num_classes} | "
        f"params={n_params:,} | personalized(fc3)={n_personal:,}"
    )
    return model
