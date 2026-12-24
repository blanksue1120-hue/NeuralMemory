"""Tensor-only 65d module: unchanged 65c write operator plus bounded-RBF ProjectorV3 for closed-thought reader wiring."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from exp_operator_65c import (
    BANKS,
    COUNT_CAP,
    D_MAX,
    D_MIN,
    FEATURES,
    GATE_LAYER,
    HEADS,
    N_PROTOS,
    SPLIT_RATIO,
    STATE_BYTES,
    STATE_SHAPE,
    UNIQUE_LAYERS,
    WIDTH,
    ExperienceOperator65c,
    smooth_norm,
)


class ProjectorV3(nn.Module):
    """Independent bounded-RBF option projector; exact zero increment on zero state and saturation-free for all finite scores."""

    MODES = ("P-scalar-rbf-bounded", "P-scalar-rbf")

    def __init__(self, mode, c, c_z, alpha, hidden=2560):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("projector mode")
        self.mode = mode
        self.register_buffer("c", torch.as_tensor(c, dtype=torch.float32).detach().clone())
        self.register_buffer("c_z", torch.as_tensor(c_z, dtype=torch.float32).detach().clone())
        self.register_buffer("centers", torch.linspace(-3.0, 3.0, 16))
        self.raw_alpha = nn.Parameter(
            torch.tensor(alpha + math.log(-math.expm1(-alpha)), dtype=torch.float32)
        )
        self.down = nn.Linear(18, 256, bias=False)
        self.up = nn.Linear(256, 4 * hidden, bias=False)
        self.g = nn.Parameter(torch.ones(()))
        nn.init.normal_(self.up.weight, std=0.02)

    def features(self, e, score, axes):
        s = score.float() / self.c
        s_eff = 3.0 * (s / 2.0).tanh()
        b = (-0.5 * ((s_eff[:, None] - self.centers) / 0.35).square()).exp()
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
        parts = [b, s.tanh()[:, None], (s_eff / 3.0)[:, None]]
        present = (F.softplus(self.raw_alpha) * smooth_norm(e)).tanh()
        return present[:, None] * torch.cat(parts, dim=-1)

    def forward(self, option):
        return (self.g * self.up(F.silu(self.down(self.features(*option))))).unflatten(-1, (4, -1))

    def increments(self, a, b):
        return torch.cat((self(a), self(b)), dim=1)

    @contextmanager
    def inject(self, layer, a, b, sites):
        delta = self.increments(a, b)

        def add(_module, _args, hidden):
            return (
                hidden
                if hidden.shape[1] == 1
                else hidden.scatter_add(1, sites[..., None].expand_as(delta), delta.to(hidden.dtype))
            )

        handle = layer.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()
