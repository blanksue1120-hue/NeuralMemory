"""Bounded tensor write/read operators and the two-track state adapter."""

import math
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from memory_interface_64 import STABLE, Slot, State, limited, place, reset, swap


LAYERS = (17, 22, 27, 31)
HEADS, WIDTH, BOTTLENECK = 8, 64, 256
SHAPE = (len(LAYERS), HEADS, WIDTH, WIDTH)
STATE_BYTES = math.prod(SHAPE) * 2


def project(module, hidden):
    return F.linear(hidden, module.weight.to(hidden.dtype))


def unit(hidden):
    x = hidden.float()
    return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)).to(hidden.dtype)


class MemoryLayer(nn.Module):
    def __init__(self, hidden_size, heads, width, bottleneck):
        super().__init__()
        self.heads, self.width = heads, width
        channels = heads * width
        self.write_in = nn.Linear(hidden_size, bottleneck, bias=False)
        self.key = nn.Linear(bottleneck, channels, bias=False)
        self.value = nn.Linear(2 * bottleneck, channels, bias=False)
        self.salience = nn.Linear(bottleneck, 2 * heads, bias=False)
        self.pool = nn.Linear(bottleneck, 1, bias=False)
        self.retention = nn.Linear(bottleneck, heads, bias=False)
        self.read_in = nn.Linear(hidden_size, bottleneck, bias=False)
        self.query = nn.Linear(bottleneck, channels, bias=False)
        self.g_q = nn.Parameter(torch.tensor(0.1))
        self.out = nn.Linear(channels, hidden_size, bias=False)
        self.g_out = nn.Parameter(torch.tensor(0.1))
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.retention.weight)

    def keys(self, vectors):
        return F.normalize(vectors.float().unflatten(-1, (self.heads, self.width)), dim=-1)

    def values(self, local, context, *, nonlinear=True):
        vectors = project(self.value, torch.cat((local, context), dim=-1))
        vectors = vectors.float()
        bounded = 4.0 * (vectors * 0.25).tanh() if nonlinear else vectors
        return bounded.unflatten(-1, (self.heads, self.width))

    def add(self, state, key, value, beta, retain):
        outer = torch.einsum("bthk,bthv,bth->bhkv", key, value, beta)
        return retain[..., None, None] * state.float() + outer

    def causal(self, state, hidden, mask):
        # Closed form of sequential token writes. Each token's transition sees
        # only its own causal activation. The suffix product applies later
        # *retention* to earlier writes without conditioning what was written.
        local = project(self.write_in, unit(hidden))
        key = self.keys(project(self.key, local))
        value = self.values(local, local, nonlinear=False)
        u, v = project(self.salience, local).float().chunk(2, dim=-1)
        beta = ((u + v + project(self.pool, local).float()).sigmoid()
                * mask[..., None] / math.sqrt(self.width))
        log_retain = F.logsigmoid(project(self.retention, local).float() + 2.5) / self.width
        log_retain = log_retain * mask[..., None]
        reverse = log_retain.flip(1).cumsum(1).flip(1)
        return self.add(state, key, value, beta * (reverse - log_retain).exp(),
                        log_retain.sum(dim=1).exp())

    def feedback(self, state, hidden, mask, use_delta):
        local = F.silu(project(self.write_in, unit(hidden)))
        logits = project(self.pool, local).float().squeeze(-1)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(dim=1)
        pooled = (weights[..., None] * local.float()).sum(dim=1)
        indices = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        last = indices.masked_fill(~mask, -1).amax(dim=1)
        endpoint = local[torch.arange(len(local), device=local.device), last]
        summary = ((endpoint.float() + pooled) * 0.5).to(local.dtype)
        key = self.keys(project(self.key, local))
        value = self.values(local, summary[:, None, :].expand_as(local))
        u, v = project(self.salience, local).float().chunk(2, dim=-1)
        if use_delta:
            guess = torch.einsum("bhkv,bthk->bthv", state.float(), key)
            value = value - v.sigmoid()[..., None] * guess
        beta = ((u + v) * 0.5).sigmoid()
        beta = beta * mask[..., None] / mask.sum(dim=1).sqrt()[:, None, None]
        retain = (project(self.retention, summary).float() + 2.5).sigmoid()
        return self.add(state, key, value, beta, retain)

    def read(self, state, hidden):
        normed = unit(hidden)
        shared = project(self.key, F.silu(project(self.write_in, normed))).float()
        delta_q = project(self.query, F.silu(project(self.read_in, normed))).float()
        query = self.keys(shared + self.g_q.float() * delta_q)
        recovered = torch.einsum("bhkv,bthk->bthv", state.float(), query)
        flat = recovered.flatten(-2)
        normalized = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-6)
        delta = project(self.out, normalized.to(hidden.dtype))
        return (self.g_out.float() * delta.float()).to(hidden.dtype)


class ExperienceOperator(nn.Module):
    def __init__(self, hidden_size, *, heads=HEADS, width=WIDTH, bottleneck=BOTTLENECK,
                 layers=LAYERS):
        super().__init__()
        self.layers = tuple(layers)
        self.shape = (len(self.layers), heads, width, width)
        self.blocks = nn.ModuleList(MemoryLayer(hidden_size, heads, width, bottleneck)
                                    for _ in self.layers)

    def initial(self, batch, device):
        return torch.zeros((batch, *self.shape), dtype=torch.bfloat16, device=device)

    def advance(self, state, hidden, mask):
        # Mask and hidden states describe one completed turn per row. Rows
        # presented to this method always contain at least one valid token.
        updates = [self.transition(block, state[:, i], hidden[i], mask)
                   for i, block in enumerate(self.blocks)]
        return torch.stack(updates, dim=1).to(torch.bfloat16)

    @contextmanager
    def inject(self, layers, state):
        handles = []

        def callback(block, memory):
            def add_residual(_layer, _inputs, hidden):
                return hidden + block.read(memory, hidden)
            return add_residual

        try:
            for i, layer in enumerate(self.layers):
                handles.append(layers[layer].register_forward_hook(callback(self.blocks[i], state[:, i])))
            yield
        finally:
            for handle in handles:
                handle.remove()


class CausalLinearMemOp(ExperienceOperator):
    def transition(self, block, state, hidden, mask):
        return block.causal(state, hidden, mask)


class FeedbackDeltaExpOp(ExperienceOperator):
    def __init__(self, hidden_size, *, use_delta=True, **geometry):
        super().__init__(hidden_size, **geometry)
        self.use_delta = use_delta

    def transition(self, block, state, hidden, mask):
        return block.feedback(state, hidden, mask, self.use_delta)


class ExpMemoryAdapter:
    """Select a bounded slot while leaving the explicit track independently usable."""

    def __init__(self, operator):
        self.operator = operator

    @staticmethod
    def update_state(state, *, target=STABLE, neural=None, explicit=None):
        slot = state.slot(target) or Slot(("",), subjects=("",), ranks=(0,))
        if neural is not None:
            if neural.dtype != torch.bfloat16:
                raise TypeError("persistent memory requires BF16")
            slot = replace(slot, neural=neural.detach().contiguous())
        if explicit is not None:
            slot = replace(slot, notes=(limited(explicit, 80), *slot.notes[1:]))
        return place(state, target, slot)

    def update(self, state: State, experience, *, enable_explicit=True, enable_neural=True,
               explicit=None, target=STABLE):
        if enable_neural:
            hidden, mask = experience
            previous, _ = self.read(state, target=target, enable_explicit=False)
            if previous is None:
                previous = self.operator.initial(1, mask.device)[0]
            with torch.no_grad():
                neural = self.operator.advance(previous.to(mask.device)[None], hidden, mask)[0]
        else:
            neural = None
        note = explicit if enable_explicit else None
        if neural is None and note is None:
            return state
        return self.update_state(state, target=target, neural=neural, explicit=note)

    @staticmethod
    def read(state: State, query=None, *, enable_explicit=True, enable_neural=True, target=STABLE):
        # The query is handled by the frozen reader. This method exposes only
        # the chosen tracks for that read.
        slot = state.slot(target)
        return (slot.neural if slot and enable_neural else None,
                slot.notes if slot and enable_explicit else ())

    reset = staticmethod(reset)
    swap = staticmethod(swap)
