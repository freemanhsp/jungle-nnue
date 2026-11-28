"""Training loop and replay buffer for AlphaZero self-play."""

import os
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .network import DoushouqiNet
from .selfplay_cpp import run_selfplay


class ReplayBuffer:
    """Fixed-size buffer storing (state, policy, value) training examples."""

    def __init__(self, capacity: int):
        self._buffer = deque(maxlen=capacity)

    def __len__(self):
        return len(self._buffer)

    def extend_numpy(self, states: np.ndarray, policies: np.ndarray,
                     values: np.ndarray):
        """Add examples from C++ selfplay numpy arrays."""
        for i in range(len(values)):
            self._buffer.append((
                torch.from_numpy(states[i].copy()),
                policies[i].copy(),
                float(values[i]),
            ))

    def sample_dataset(self, batch_size: int) -> DataLoader:
        """Create a DataLoader over all buffered examples."""
        states = torch.stack([s for s, _, _ in self._buffer])
        policies = torch.tensor(
            np.array([p for _, p, _ in self._buffer]), dtype=torch.float32
        )
        values = torch.tensor(
            [v for _, _, v in self._buffer], dtype=torch.float32
        ).unsqueeze(1)

        dataset = TensorDataset(states, policies, values)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def train_epoch(network: DoushouqiNet, optimizer: optim.Optimizer,
                dataloader: DataLoader, device: torch.device
                ) -> tuple[float, float, float]:
    """Run one training epoch.

    Returns:
        (total_loss, policy_loss, value_loss) averaged over batches
    """
    network.train()
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    num_batches = 0

    for states, target_policies, target_values in dataloader:
        states = states.to(device)
        target_policies = target_policies.to(device)
        target_values = target_values.to(device)

        # Forward
        policy_logits, pred_values = network(states)

        # Policy loss: cross-entropy with MCTS distribution
        log_probs = F.log_softmax(policy_logits, dim=1)
        policy_loss = -torch.sum(target_policies * log_probs, dim=1).mean()

        # Value loss: MSE
        value_loss = F.mse_loss(pred_values, target_values)

        # Combined loss
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        policy_loss_sum += policy_loss.item()
        value_loss_sum += value_loss.item()
        num_batches += 1

    n = max(num_batches, 1)
    return total_loss_sum / n, policy_loss_sum / n, value_loss_sum / n


def save_checkpoint(network: DoushouqiNet, optimizer: optim.Optimizer,
                    iteration: int, path: str):
    torch.save({
        "iteration": iteration,
        "model_state_dict": network.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)


def load_checkpoint(path: str, network: DoushouqiNet,
                    optimizer: optim.Optimizer | None = None
                    ) -> int:
    """Load checkpoint. Returns the iteration number."""
    checkpoint = torch.load(path, weights_only=True)
    network.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("iteration", 0)


def training_loop(config: Config | None = None, checkpoint_dir: str = "checkpoints",
                  num_iterations: int = 100, resume_from: str | None = None):
    """Main AlphaZero training loop.

    Args:
        config: hyperparameters (uses defaults if None)
        checkpoint_dir: directory to save model checkpoints
        num_iterations: number of self-play + train iterations
        resume_from: path to checkpoint to resume from
    """
    if config is None:
        config = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    network = DoushouqiNet(config).to(device)
    optimizer = optim.SGD(
        network.parameters(),
        lr=config.learning_rate,
        momentum=0.9,
        weight_decay=config.weight_decay,
    )

    replay_buffer = ReplayBuffer(config.replay_buffer_size)
    start_iteration = 0

    if resume_from and os.path.exists(resume_from):
        start_iteration = load_checkpoint(resume_from, network, optimizer)
        print(f"Resumed from iteration {start_iteration}")

    os.makedirs(checkpoint_dir, exist_ok=True)

    for iteration in range(start_iteration, start_iteration + num_iterations):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration + 1}")
        print(f"{'='*60}")

        # Self-play: generate training data via C++ engine
        print(f"\nSelf-play: generating {config.num_self_play_games} games...")
        result = run_selfplay(
            network,
            device=str(device),
            num_games=config.num_self_play_games,
            num_simulations=config.num_simulations,
            c_puct=config.c_puct,
            dirichlet_alpha=config.dirichlet_alpha,
            dirichlet_epsilon=config.dirichlet_epsilon,
            max_game_length=config.max_game_length,
            temperature_threshold=config.temperature_threshold,
        )

        replay_buffer.extend_numpy(
            result["states"], result["policies"], result["values"]
        )
        print(f"  {result['num_games']} games, "
              f"{len(result['values'])} positions, "
              f"buffer size: {len(replay_buffer)}")

        # Training
        print(f"\nTraining for {config.num_epochs} epochs...")
        dataloader = replay_buffer.sample_dataset(config.batch_size)

        for epoch in range(config.num_epochs):
            total_loss, p_loss, v_loss = train_epoch(
                network, optimizer, dataloader, device
            )
            print(f"  Epoch {epoch + 1}/{config.num_epochs}: "
                  f"loss={total_loss:.4f} "
                  f"(policy={p_loss:.4f}, value={v_loss:.4f})")

        # Save checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f"model_{iteration + 1:04d}.pt")
        save_checkpoint(network, optimizer, iteration + 1, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    training_loop()
