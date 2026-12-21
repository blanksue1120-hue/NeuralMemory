"""Tensor-only experience update and continuous readout."""

from contextlib import contextmanager
from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from memory_interface_64 import Slot, State, place, reset, swap


LAYERS = (2, 5, 8, 12)
HEADS, WIDTH, RANK = 8, 64, 16
STATE_SHAPE = (len(LAYERS), HEADS, WIDTH + 1, WIDTH)
STATE_BYTES = math.prod(STATE_SHAPE) * 2


def unit(x):
    x = x.float()
    scaled = x / x.abs().amax(-1, keepdim=True).clamp_min(1.0)
    return scaled * (scaled.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


class LayerOperator(nn.Module):
    def __init__(self, hidden, basis):
        super().__init__()
        self.register_buffer("basis", basis)
        self.pool = nn.Parameter(torch.zeros(HEADS, hidden))
        self.a = nn.Parameter(torch.empty(HEADS, RANK, hidden))
        self.b = nn.Parameter(torch.zeros(HEADS, WIDTH, RANK))
        self.g_k = nn.Parameter(torch.full((HEADS, 1), 0.08))
        nn.init.normal_(self.a, std=hidden ** -0.5)
        self.c0 = nn.Parameter(torch.zeros(HEADS, WIDTH))
        self.f = nn.Linear(hidden, 128, bias=False)
        self.v = nn.Linear(128, HEADS * WIDTH, bias=False)
        self.eta = nn.Linear(WIDTH + hidden, 1)
        rates = torch.tensor([0.85, 0.90, 0.93, 0.95, 0.965, 0.975, 0.982, 0.988])
        self.rho_logit = nn.Parameter(torch.logit((rates - 0.50) / 0.49))

    def keys(self, x, mask):
        attention = torch.einsum("btd,hd->bht", x, self.pool) / math.sqrt(x.shape[-1])
        weights = attention.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        z = torch.einsum("bht,btd->bhd", weights, x)
        base = torch.einsum("hkd,bhd->bhk", self.basis, z)
        low = torch.einsum("hrd,bhd->bhr", self.a, z)
        residual = self.g_k * torch.einsum("hkr,bhr->bhk", self.b, low)
        # Bound the learned perturbation to half of the fixed component norm.
        norm = base.norm(dim=-1, keepdim=True)
        residual = residual * (0.5 * norm / residual.norm(dim=-1, keepdim=True)
                               .clamp_min(1e-6)).clamp_max(1)
        ratio = residual.norm(dim=-1) / (norm.squeeze(-1) + 1e-6)
        raw = base + residual
        return F.normalize(raw, dim=-1), raw, ratio

    def centered_key(self, raw, mu):
        active = mu.float().abs().amax(dim=-1, keepdim=True) > 0
        ref = torch.where(active, mu.float(), self.c0[None])
        return F.normalize(raw - ref, dim=-1), active

    def values(self, pooled):
        return 2 * (self.v(F.silu(self.f(pooled))).unflatten(-1, (HEADS, WIDTH)) / 2).tanh()

    def feedback_pool(self, y, mask):
        x = unit(y)
        indices = torch.arange(mask.shape[-1], device=mask.device).expand_as(mask)
        last = indices.masked_fill(~mask, -1).amax(-1)
        return ((x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                + x[torch.arange(len(x), device=x.device), last]) * 0.5

    def advance(self, state, raw, pooled, value, delta):
        matrix = state[:, :, :WIDTH, :]
        mu = state[:, :, WIDTH, :]
        key, active = self.centered_key(raw, mu)
        # Strictly causal EMA centering in key space; bounded across arbitrary turn counts.
        mu_new = torch.where(active, 0.875 * mu.float() + 0.125 * raw, raw)
        retained = (0.50 + 0.49 * self.rho_logit.sigmoid())[None, :, None, None] * matrix.float()
        eta = self.eta(torch.cat((key, pooled[:, None].expand(-1, HEADS, -1)), -1)).sigmoid()
        innovation = value
        if delta:
            innovation = value - torch.einsum("bhkv,bhk->bhv", retained, key)
        updated = retained + torch.einsum("bhk,bhv->bhkv", key, eta * innovation)
        return torch.cat((updated, mu_new.unsqueeze(-2)), dim=-2)


class ExperienceOperator(nn.Module):
    def __init__(self, hidden=2560, *, delta=True, basis_seed=651211, basis=None):
        super().__init__()
        if hidden < WIDTH:
            raise ValueError("hidden width")
        self.delta = delta
        if basis is None:
            rng = torch.Generator(device="cpu").manual_seed(basis_seed)
            samples = torch.randn(len(LAYERS), HEADS, hidden, WIDTH, generator=rng)
            basis = torch.linalg.qr(samples, mode="reduced").Q.transpose(-1, -2).contiguous()
        self.layers = nn.ModuleList(LayerOperator(hidden, p.clone()) for p in basis)
        features = len(LAYERS) * HEADS * WIDTH
        # Unit-norm shared feedback axis prevents V(y)->0 collapse and generalizes OOD.
        self.w_val = nn.Parameter(torch.randn(1, features) / math.sqrt(features))
        self.head_scale = nn.Parameter(torch.ones(len(LAYERS) * HEADS))
        self.res_pred = nn.Sequential(nn.Linear(features, 64, bias=False), nn.SiLU(),
                                      nn.Linear(64, 1, bias=False))
        nn.init.zeros_(self.res_pred[2].weight)

    def initial(self, batch, device, state_dtype=torch.bfloat16):
        return torch.zeros(batch, *STATE_SHAPE, device=device, dtype=state_dtype)

    @staticmethod
    def normalize_hidden(x):
        return tuple(unit(h) for h in x)

    def pool_feedback(self, y, mask):
        return torch.stack([layer.feedback_pool(h, mask)
                            for layer, h in zip(self.layers, y, strict=True)], dim=1)

    def key_features(self, normalized_x, mask):
        return tuple(layer.keys(h, mask) for layer, h in zip(self.layers, normalized_x, strict=True))

    def encode_feedback(self, pooled):
        return torch.stack([layer.values(pooled[:, i]) for i, layer in enumerate(self.layers)], dim=1)

    def retrieve(self, state, keys):
        outputs = []
        for i, (layer, (_, raw, _)) in enumerate(zip(self.layers, keys, strict=True)):
            matrix = state[:, i, :, :WIDTH, :]
            mu = state[:, i, :, WIDTH, :]
            key, _ = layer.centered_key(raw, mu)
            outputs.append(torch.einsum("bhkv,bhk->bhv", matrix.float(), key))
        return torch.stack(outputs, dim=1).flatten(1)

    def read(self, state, x, mask):
        return self.retrieve(state, self.key_features(self.normalize_hidden(x), mask))

    def update_features(self, state, keys, pooled, values):
        return torch.stack([layer.advance(state[:, i], raw, pooled[:, i], values[:, i], self.delta)
                            for i, (layer, (_, raw, _)) in
                            enumerate(zip(self.layers, keys, strict=True))], dim=1).to(state.dtype)

    def update(self, state, x, mask_x, y, mask_y):
        keys = self.key_features(self.normalize_hidden(x), mask_x)
        feedback = self.pool_feedback(y, mask_y)
        return self.update_features(state, keys, feedback, self.encode_feedback(feedback))

    def predict(self, readout):
        axis = (F.normalize(self.w_val, dim=-1) * 3.0).view(len(LAYERS) * HEADS, WIDTH)
        heads = readout.view(len(readout), len(LAYERS) * HEADS, WIDTH)
        base = ((heads * axis[None]).sum(-1) * self.head_scale[None]).sum(-1)
        return base + 0.1 * self.res_pred(readout).squeeze(-1)

    def reconstruct(self, values):
        axis = F.normalize(self.w_val, dim=-1) * 3.0
        return F.linear(values.flatten(1), axis).squeeze(-1)

    @staticmethod
    def diagnostics(readout):
        layer = readout.view(len(readout), len(LAYERS), -1)
        return (layer.abs().amax((0, 2)),
                unit(layer).isfinite().all(dim=(0, 2)),
                (layer == 0).all(-1).float().mean(0))


class PMid(nn.Module):
    def __init__(self, hidden=2560, rank=64):
        super().__init__()
        self.down = nn.Linear(len(LAYERS) * HEADS * WIDTH, rank, bias=False)
        self.up = nn.Linear(rank, 4 * hidden, bias=False)
        self.g_mem = nn.Parameter(torch.tensor(1.0))
        nn.init.normal_(self.up.weight, std=0.1)

    def forward(self, e):
        return (self.g_mem * self.up(F.silu(self.down(e)))).unflatten(-1, (4, -1))

    @contextmanager
    def inject(self, layer, a, b, sites):
        delta = torch.cat((self(a), self(b)), dim=1)

        def add(_layer, _args, hidden):
            if hidden.shape[1] <= 1:
                return hidden
            indices = sites[..., None].expand_as(delta)
            return hidden.scatter_add(1, indices, delta.to(hidden.dtype))

        handle = layer.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()


class ExpMemoryAdapter65b:
    def __init__(self, operator):
        self.operator = operator

    @staticmethod
    def initial():
        return State()

    def update(self, state, target, x, mask_x, y, mask_y, *, enable_neural=True):
        if not enable_neural:
            return state
        slot = state.slot(target) or Slot(("",), subjects=("",), ranks=(0,))
        old = self.operator.initial(len(mask_x), mask_x.device) if slot.neural is None else slot.neural.unsqueeze(0)
        if len(old) != 1 or len(mask_x) != 1:
            raise ValueError("one stream per slot")
        fresh = self.operator.update(old, x, mask_x, y, mask_y)
        return place(state, target, replace(slot, neural=fresh.squeeze(0)))

    def read(self, state, target, x, mask, *, enable_neural=True, enable_explicit=True):
        slot = state.slot(target)
        neural = slot.neural if enable_neural and slot is not None else None
        if neural is None:
            neural = self.operator.initial(len(mask), mask.device)
        else:
            neural = neural.unsqueeze(0)
        note = slot.notes if enable_explicit and slot is not None else ()
        return self.operator.read(neural, x, mask), note

    reset = staticmethod(reset)
    swap = staticmethod(swap)
