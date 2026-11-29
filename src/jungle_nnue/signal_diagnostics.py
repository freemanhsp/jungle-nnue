"""Isolated branch-gain intervention and optimizer-step diagnostics."""

import hashlib
import math

import torch

from .pikafish_model import PikaNetwork
from .training import weighted_loss

CHECKPOINT_SCHEMA = "jungle-signal-diagnostic-v1"


class SignalNetwork(PikaNetwork):
    def __init__(self, spec, gain=1.0):
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be positive and finite")
        if spec["architecture"] not in ("single", "pika_tail"):
            raise ValueError("unsupported diagnostic architecture")
        if spec["architecture"] == "single" and gain != 1:
            raise ValueError("F1 control must remain unchanged")
        super().__init__(spec)
        self.gain = float(gain)

    def signals(self, ids, mask, context, heads):
        raw = (self.pieces(ids) * mask.unsqueeze(-1)).sum(2) + self.hidden_bias
        globals_value = self.context(context)
        if self.spec["architecture"] == "single":
            board = raw[:, 0]
            value = (board + globals_value).clamp(0, 1)
            logits = self.output(value)
        else:
            clipped = raw.clamp(0, 2)
            half = self.spec["hidden"] // 2
            board = (clipped[:, :, :half] * clipped[:, :, half:] / 4).flatten(1) * self.gain
            value = board + globals_value
            logits = self.tail(value, heads)
        return logits, raw, board, globals_value

    def forward(self, *inputs):
        return self.signals(*inputs)[0]


def rms(value):
    return float(value.detach().double().square().mean().sqrt())


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().numpy().tobytes())
    return digest.hexdigest()


def probe(model, inputs, targets, weights):
    """autograd.grad leaves optimizer, parameter .grad, and RNG untouched."""
    logits, raw, board, context = model.signals(*inputs)
    loss = weighted_loss(logits, targets, weights, batch_mean=True)
    piece_grad, context_grad, raw_grad = torch.autograd.grad(
        loss, (model.pieces.weight, model.context.weight, raw))
    active = torch.unique(inputs[0][inputs[1].bool()])
    with torch.no_grad():
        masked = model(inputs[0], torch.zeros_like(inputs[1]), inputs[2], inputs[3]).softmax(1)
        delta = (logits.softmax(1) - masked).abs()
    return {"board_rms": rms(board), "context_rms": rms(context),
            "board_context_ratio": rms(board) / rms(context) if rms(context) else None,
            "board_zero_fraction": float((board == 0).float().mean()),
            "accumulator_ge_two_fraction": float((raw >= 2).float().mean()),
            "piece_grad_rms_active_ids": rms(piece_grad[active]),
            "piece_grad_nonzero_fraction_active_ids": float((piece_grad[active] != 0).float().mean()),
            "context_grad_rms": rms(context_grad), "accumulator_grad_rms": rms(raw_grad),
            "mean_probability_change_without_pieces": float(delta.double().mean()),
            "max_probability_change_without_pieces": float(delta.max()),
            "probe_loss_mean_train_weight": float(loss.detach()), "active_ids": len(active)}


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("unexpected diagnostic checkpoint")
    model = SignalNetwork(saved["spec"], saved["gain"])
    model.load_state_dict(saved["state"], strict=True)
    return model, saved
