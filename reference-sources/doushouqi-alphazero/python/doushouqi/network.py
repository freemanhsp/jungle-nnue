"""ResNet policy + value network for Dou Shou Qi."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import Config


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class DoushouqiNet(nn.Module):
    def __init__(self, config: Config | None = None):
        super().__init__()
        if config is None:
            config = Config()

        c = config.num_filters
        rows, cols = config.board_rows, config.board_cols

        # Input block
        self.conv_in = nn.Conv2d(config.num_input_planes, c, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(c)

        # Residual tower
        self.res_blocks = nn.Sequential(
            *[ResBlock(c) for _ in range(config.num_res_blocks)]
        )

        # Policy head: conv 1x1 → BN → ReLU → flatten → FC → 1008 logits
        self.policy_conv = nn.Conv2d(c, 2, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * rows * cols, config.num_actions)

        # Value head: conv 1x1 → BN → ReLU → flatten → FC → ReLU → FC → tanh
        self.value_conv = nn.Conv2d(c, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(rows * cols, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (batch, 23, 9, 7) state tensor

        Returns:
            policy_logits: (batch, 1008) raw logits
            value: (batch, 1) in [-1, 1]
        """
        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.res_blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))

        return p, v


@torch.no_grad()
def predict(network: DoushouqiNet, state_tensor: torch.Tensor,
            legal_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Single-state inference for MCTS.

    Args:
        network: the policy+value network
        state_tensor: (23, 9, 7) encoded state
        legal_mask: (1008,) binary mask of legal moves

    Returns:
        policy: (1008,) probability distribution (0 for illegal moves)
        value: scalar in [-1, 1]
    """
    network.eval()
    x = state_tensor.unsqueeze(0)
    logits, value = network(x)
    logits = logits.squeeze(0)

    # Mask illegal moves
    logits[legal_mask == 0] = float("-inf")
    policy = F.softmax(logits, dim=0)

    return policy, value.item()
