"""Python driver for C++ self-play with batched NN inference.

Usage:
    from doushouqi.selfplay_cpp import run_selfplay
    from doushouqi.network import DoushouqiNet

    net = DoushouqiNet()
    result = run_selfplay(net, device="cpu", num_games=10, num_simulations=100)
    # result["states"]: numpy [N, 23, 9, 7]
    # result["policies"]: numpy [N, 1008]
    # result["values"]: numpy [N]
"""

import numpy as np
import torch


def make_eval_fn(network: torch.nn.Module, device: str = "cpu"):
    """Create a batched eval function for the C++ engine to call back into.

    The returned callable takes a numpy array [B, 23, 9, 7] and returns
    (policy_logits [B, 1008], values [B]) as numpy arrays.
    """
    network = network.to(device)
    network.eval()

    @torch.no_grad()
    def eval_fn(states_np: np.ndarray):
        states = torch.from_numpy(np.ascontiguousarray(states_np)).to(device)
        policy_logits, value = network(states)
        return (
            policy_logits.cpu().numpy().astype(np.float32),
            value.squeeze(-1).cpu().numpy().astype(np.float32),
        )

    return eval_fn


def run_selfplay(
    network: torch.nn.Module,
    device: str = "cpu",
    num_games: int = 100,
    num_simulations: int = 800,
    max_batch_size: int = 64,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    max_game_length: int = 300,
    temperature_threshold: int = 30,
) -> dict:
    """Run multi-threaded C++ self-play with batched NN inference.

    Returns dict with keys: states, policies, values, num_games.
    """
    try:
        import doushouqi_cpp
    except ImportError as e:
        raise ImportError(
            "doushouqi_cpp extension not found. Build it with:\n"
            "  pip install pybind11\n"
            "  mkdir build && cd build\n"
            "  cmake .. -Dpybind11_DIR=$(python -c "
            '"import pybind11; print(pybind11.get_cmake_dir())")\n'
            "  make -j$(nproc)"
        ) from e

    eval_fn = make_eval_fn(network, device)

    result = doushouqi_cpp.play_games(
        eval_fn=eval_fn,
        num_games=num_games,
        num_simulations=num_simulations,
        max_batch_size=max_batch_size,
        c_puct=c_puct,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        max_game_length=max_game_length,
        temperature_threshold=temperature_threshold,
    )

    return result
