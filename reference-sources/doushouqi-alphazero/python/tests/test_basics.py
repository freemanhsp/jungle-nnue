"""Tests for network, config, and C++ self-play integration."""

import pytest
import torch
import numpy as np

from doushouqi.config import Config
from doushouqi.network import DoushouqiNet, predict


@pytest.fixture
def config():
    return Config()


# --- Network ---

class TestNetwork:
    def test_forward_shapes(self, config):
        net = DoushouqiNet(config)
        x = torch.randn(1, 23, 9, 7)
        policy_logits, value = net(x)
        assert policy_logits.shape == (1, 1008)
        assert value.shape == (1, 1)

    def test_value_in_range(self, config):
        net = DoushouqiNet(config)
        x = torch.randn(4, 23, 9, 7)
        _, value = net(x)
        assert torch.all(value >= -1.0) and torch.all(value <= 1.0)

    def test_batch_forward(self, config):
        net = DoushouqiNet(config)
        batch = torch.randn(8, 23, 9, 7)
        p, v = net(batch)
        assert p.shape == (8, 1008)
        assert v.shape == (8, 1)

    def test_predict_masks_illegal(self, config):
        net = DoushouqiNet(config)
        state_tensor = torch.randn(23, 9, 7)
        # Create a mask with only 5 legal moves
        mask = torch.zeros(1008)
        mask[0] = 1
        mask[10] = 1
        mask[100] = 1
        mask[500] = 1
        mask[999] = 1

        policy, value = predict(net, state_tensor, mask)
        assert policy.shape == (1008,)
        assert -1.0 <= value <= 1.0
        assert abs(policy.sum().item() - 1.0) < 1e-5
        assert torch.all(policy[mask == 0] == 0.0)


# --- Config ---

class TestConfig:
    def test_defaults(self):
        cfg = Config()
        assert cfg.board_rows == 9
        assert cfg.board_cols == 7
        assert cfg.num_squares == 63
        assert cfg.num_actions == 1008
        assert cfg.num_input_planes == 23

    def test_no_engine_path(self):
        """engine_path should no longer exist on Config."""
        cfg = Config()
        assert not hasattr(cfg, "engine_path")


# --- C++ Self-play Integration ---

class TestCppSelfplay:
    @pytest.fixture
    def cpp_module(self):
        try:
            import doushouqi_cpp
            return doushouqi_cpp
        except ImportError:
            pytest.skip("doushouqi_cpp not built; run cmake && make first")

    def test_module_loads(self, cpp_module):
        assert hasattr(cpp_module, "play_games")

    def test_single_game(self, cpp_module):
        net = DoushouqiNet()
        net.eval()

        @torch.no_grad()
        def eval_fn(states_np):
            states = torch.from_numpy(np.ascontiguousarray(states_np))
            p, v = net(states)
            return p.numpy().astype(np.float32), v.squeeze(-1).numpy().astype(np.float32)

        result = cpp_module.play_games(
            eval_fn=eval_fn,
            num_games=1,
            num_simulations=10,
            max_batch_size=8,
        )

        N = len(result["values"])
        assert N > 0
        assert result["states"].shape == (N, 23, 9, 7)
        assert result["policies"].shape == (N, 1008)
        assert result["values"].shape == (N,)
        assert result["num_games"] == 1

    def test_policies_sum_to_one(self, cpp_module):
        net = DoushouqiNet()
        net.eval()

        @torch.no_grad()
        def eval_fn(states_np):
            states = torch.from_numpy(np.ascontiguousarray(states_np))
            p, v = net(states)
            return p.numpy().astype(np.float32), v.squeeze(-1).numpy().astype(np.float32)

        result = cpp_module.play_games(
            eval_fn=eval_fn,
            num_games=1,
            num_simulations=10,
            max_batch_size=8,
        )

        sums = result["policies"].sum(axis=1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-4)

    def test_values_valid(self, cpp_module):
        net = DoushouqiNet()
        net.eval()

        @torch.no_grad()
        def eval_fn(states_np):
            states = torch.from_numpy(np.ascontiguousarray(states_np))
            p, v = net(states)
            return p.numpy().astype(np.float32), v.squeeze(-1).numpy().astype(np.float32)

        result = cpp_module.play_games(
            eval_fn=eval_fn,
            num_games=2,
            num_simulations=10,
            max_batch_size=8,
        )

        # All values should be -1, 0, or 1
        for v in result["values"]:
            assert v in (-1.0, 0.0, 1.0), f"Unexpected value: {v}"

    def test_multiple_games(self, cpp_module):
        net = DoushouqiNet()
        net.eval()

        @torch.no_grad()
        def eval_fn(states_np):
            states = torch.from_numpy(np.ascontiguousarray(states_np))
            p, v = net(states)
            return p.numpy().astype(np.float32), v.squeeze(-1).numpy().astype(np.float32)

        result = cpp_module.play_games(
            eval_fn=eval_fn,
            num_games=3,
            num_simulations=10,
            max_batch_size=8,
        )

        assert result["num_games"] == 3
        assert len(result["values"]) > 0
