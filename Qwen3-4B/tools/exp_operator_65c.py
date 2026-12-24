"""Tensor-only 65c operator (Neural Boundary-Barrier Symmetric Bilinear + Shift-Invariant L2 4-Prototype Causal Centering) and closed-thought reader projections."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from exp_operator_65b import unit


# (content_layer, feedback_layer) per bank; all 4 banks share a single 5.1K-param L14 neural syntax gate.
BANKS = ((0, 12), (2, 14), (4, 16), (5, 18))
GATE_LAYER = 14
UNIQUE_LAYERS = (0, 2, 4, 5, 12, 14, 16, 18)
HEADS, WIDTH = 8, 64
D_MIN, D_MAX = 3, 12
N_PROTOS = 4
SPLIT_RATIO = 1.35
COUNT_CAP = 50.0
STATE_SHAPE = (len(BANKS), HEADS, WIDTH + N_PROTOS + 1, WIDTH)
STATE_BYTES = 2 * math.prod(STATE_SHAPE)
FEATURES = len(BANKS) * HEADS * WIDTH


def orthogonal_rows(hidden, generator):
    q = torch.linalg.qr(torch.randn(HEADS, hidden, WIDTH, generator=generator), mode="reduced").Q
    return q.transpose(-2, -1).contiguous()


class SymmetricBarrierBank(nn.Module):
    """Fixed orthogonal symmetric bilinear binding with learned bandpass kernel, feedback encoder, and Delta rates."""

    def __init__(self, hidden, seed):
        super().__init__()
        self.register_buffer("basis_u", orthogonal_rows(hidden, torch.Generator().manual_seed(seed)))
        self.dist_logit = nn.Parameter(torch.zeros(D_MAX - D_MIN + 1))
        self.register_buffer("running_mu", torch.zeros(HEADS, WIDTH))
        self.register_buffer("has_mu", torch.tensor(False))
        self.f = nn.Linear(hidden, 128, bias=False)
        self.v = nn.Linear(128, HEADS * WIDTH, bias=False)
        self.eta = nn.Linear(WIDTH + hidden, 1)
        nn.init.zeros_(self.eta.weight)
        nn.init.zeros_(self.eta.bias)
        rates = torch.tensor([.85, .90, .93, .95, .965, .975, .982, .988])
        self.rho_logit = nn.Parameter(torch.logit((rates - .50) / .49))

    def raw_features(self, content, seg_aff, sal, pair_mask, d_idx, mask):
        cf = content.float()
        u = F.linear(cf, self.basis_u.float().flatten(0, 1)).unflatten(-1, (HEADS, WIDTH))
        dw_vec = F.softplus(self.dist_logit)
        dw = dw_vec[d_idx]
        A = (sal[:, :, None] * sal[:, None, :]) * seg_aff * dw[None] * pair_mask.float()
        A_norm = A / A.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        linked = torch.einsum("bts,bshk->bthk", A_norm, u)
        features = (u * linked).sum(dim=1).float()
        if self.training:
            with torch.no_grad():
                batch_mu = features.detach().float().mean(0)
                updated = torch.lerp(self.running_mu, batch_mu, .05)
                self.running_mu.copy_(torch.where(self.has_mu, updated, batch_mu))
                self.has_mu.fill_(True)
        suppressed = (1.0 - (sal * mask.float()).sum(-1) / mask.float().sum(-1).clamp_min(1.0))[:, None].expand(-1, HEADS)
        return features, suppressed

    def feedback(self, h, mask):
        positions = torch.arange(mask.shape[1], device=mask.device)[None].expand_as(mask)
        last = positions.masked_fill(~mask, -1).amax(-1)
        pooled = ((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                  + h[torch.arange(len(h), device=h.device), last]) * .5
        value = 2 * (self.v(F.silu(self.f(pooled))).float().unflatten(-1, (HEADS, WIDTH)) / 2).tanh()
        return pooled, value

    def rates(self, keys, pooled):
        eta_input = torch.cat((keys, pooled[:, None].expand(-1, HEADS, -1)), -1)
        eta = .05 + .90 * self.eta(eta_input).float().sigmoid()
        rho = .50 + .49 * self.rho_logit.sigmoid()
        return eta, rho


class ExperienceOperator65c(nn.Module):
    """Pure-neural boundary-barrier symmetric bilinear Delta operator with fixed 276 KiB BF16 state per stream."""

    def __init__(self, train_mean, *, delta=True, seed=653211):
        super().__init__()
        if train_mean.ndim != 2 or train_mean.shape[0] != len(UNIQUE_LAYERS):
            raise ValueError("training mean geometry")
        hidden = train_mean.shape[-1]
        self.delta = delta
        self.register_buffer("train_mean", train_mean.detach().float().clone())
        self.register_buffer("running_sigma2", torch.tensor(25.0))
        self.register_buffer("has_sigma2", torch.tensor(False))

        # Single shared neural syntax gate on GATE_LAYER (5,122 params total; zero vocab memorization)
        self.barrier = nn.Linear(hidden, 1, bias=True)
        self.salience = nn.Linear(hidden, 1, bias=True)
        nn.init.zeros_(self.barrier.weight)
        nn.init.constant_(self.barrier.bias, -2.0)
        nn.init.zeros_(self.salience.weight)
        nn.init.zeros_(self.salience.bias)

        self.banks = nn.ModuleList(SymmetricBarrierBank(hidden, seed + 10 * i) for i in range(len(BANKS)))
        self.content_ids = tuple(UNIQUE_LAYERS.index(c) for c, _ in BANKS)
        self.fb_ids = tuple(UNIQUE_LAYERS.index(fb) for _, fb in BANKS)
        self.gate_id = UNIQUE_LAYERS.index(GATE_LAYER)

        # Per-bank normalized readout axis so every bank retains equal L2 budget (total norm = 3.0)
        self.w_val = nn.Parameter(torch.randn(len(BANKS), HEADS * WIDTH) / math.sqrt(FEATURES))
        self.head_scale = nn.Parameter(torch.ones(len(BANKS) * HEADS))
        self.res_pred = nn.Sequential(nn.Linear(FEATURES, 64, bias=False), nn.SiLU(),
                                      nn.Linear(64, 1, bias=False))
        nn.init.zeros_(self.res_pred[-1].weight)

    def _norm_w_val(self):
        return (3.0 / math.sqrt(len(BANKS))) * F.normalize(self.w_val, dim=-1)

    def initial(self, batch, device, state_dtype=torch.bfloat16):
        return torch.zeros(batch, *STATE_SHAPE, device=device, dtype=state_dtype)

    def gate_profiles(self, gate_hidden, mask):
        rf = gate_hidden.float()
        beta = F.softplus(self.barrier(rf).squeeze(-1)) * mask.float()
        sal = torch.sigmoid(self.salience(rf).squeeze(-1)) * mask.float()
        return beta, sal

    def raw_key_features(self, hidden, mask, *, normalized=False):
        normalized_hidden = hidden if normalized else tuple(unit(h) for h in hidden)
        centered = tuple(h - mu for h, mu in zip(normalized_hidden, self.train_mean, strict=True))
        gate_h = centered[self.gate_id]
        beta, sal = self.gate_profiles(gate_h, mask)
        Bsz, T = beta.shape
        device = beta.device
        csum = torch.cat((torch.zeros(Bsz, 1, device=device, dtype=torch.float32), beta.cumsum(dim=1)), dim=1)
        idx = torch.arange(T, device=device)
        lo = torch.minimum(idx[:, None], idx[None, :])
        hi = torch.maximum(idx[:, None], idx[None, :])
        d = hi - lo
        band = (d >= D_MIN) & (d <= D_MAX)
        lo_p1 = (lo + 1).clamp_max(T)
        between = (csum[:, hi] - csum[:, lo_p1]).clamp_min(0.0)
        seg_aff = torch.exp(-between)
        d_idx = (d - D_MIN).clamp(0, D_MAX - D_MIN)
        pair_mask = mask[:, :, None] & mask[:, None, :] & band[None]

        result = [b.raw_features(centered[c], seg_aff, sal, pair_mask, d_idx, mask)
                  for b, c in zip(self.banks, self.content_ids, strict=True)]
        return tuple(torch.stack(x, 1) for x in zip(*result, strict=True))

    def key_features(self, hidden, mask, *, normalized=False):
        raw, mass = self.raw_key_features(hidden, mask, normalized=normalized)
        mu = torch.stack([b.running_mu for b in self.banks], dim=0)[None]
        return F.normalize(raw - mu, dim=-1), mass

    def _match_proto(self, state, raw, *, allow_claim=False):
        """Shift-invariant Euclidean L2 online prototype routing (zero topic labels, strictly causal)."""
        protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
        counts = state[:, 0, 0, WIDTH + N_PROTOS, :N_PROTOS].float()
        run_mu = torch.stack([b.running_mu for b in self.banks], dim=0)[None].float()

        diff = raw.float().unsqueeze(3) - protos
        d2 = diff.square().sum(dim=(1, 2, 4))
        adj_factor = 1.0 + 1.0 / counts.clamp_min(1.0)
        d2_adj = d2 / adj_factor

        used = counts > 0
        if not allow_claim:
            ge2 = counts >= 2
            eligible = torch.where(ge2.any(dim=-1, keepdim=True), ge2, used)
            _, slot = d2.masked_fill(~eligible, 1e12).min(dim=-1)
            matched_active = used.any(dim=-1)
        else:
            best_d2_adj, best_idx = d2_adj.masked_fill(~used, 1e12).min(dim=-1)
            has_empty = (~used).any(dim=-1)
            first_empty = (~used).float().argmax(dim=-1)
            need_new = has_empty & ((~used.any(dim=-1)) | (best_d2_adj > SPLIT_RATIO * self.running_sigma2))
            slot = torch.where(need_new, first_empty, best_idx)
            matched_active = (~need_new) & used.any(dim=-1)
            if self.training and matched_active.any():
                with torch.no_grad():
                    b_sig = best_d2_adj[matched_active].detach().mean()
                    if self.has_sigma2:
                        self.running_sigma2.lerp_(b_sig, 0.02)
                    else:
                        self.running_sigma2.copy_(b_sig)
                        self.has_sigma2.fill_(True)

        gather_idx = slot[:, None, None, None, None].expand(-1, len(BANKS), HEADS, 1, WIDTH)
        sel_proto = protos.gather(dim=3, index=gather_idx).squeeze(3)
        mu = torch.where(matched_active[:, None, None, None], sel_proto, run_mu)
        return slot, matched_active, mu

    def centered_keys(self, state, raw, *, allow_claim=False):
        slot, active, mu = self._match_proto(state, raw, allow_claim=allow_claim)
        return F.normalize(raw.float() - mu, dim=-1), slot, active

    def feedback_features(self, hidden, mask):
        standardized = tuple(unit(h) for h in hidden)
        out = [b.feedback(standardized[fb], mask) for b, fb in zip(self.banks, self.fb_ids, strict=True)]
        return tuple(torch.stack(x, dim=1) for x in zip(*out, strict=True))

    def rates(self, keys, pooled):
        rates = [b.rates(keys[:, i], pooled[:, i]) for i, b in enumerate(self.banks)]
        eta, rho = zip(*rates, strict=True)
        return torch.stack(eta, dim=1), torch.stack(rho, dim=0)

    def update_raw(self, state, raw, pooled, value, *, return_details=False):
        # Strictly causal damped prototype mean: gamma_p = max(1/n_p, 1/50 = 0.02); count 0..50 exact in BF16.
        with torch.autocast(state.device.type, enabled=False):
            key, slot, _ = self.centered_keys(state, raw, allow_claim=True)
            eta, rho = self.rates(key, pooled)
            matrix = state[:, :, :, :WIDTH, :].float()
            protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
            crow = state[:, :, :, WIDTH + N_PROTOS, :].float()
            retained = matrix * rho.float()[None, ..., None, None]
            error = value.float()
            if self.delta:
                error = error - torch.einsum("bghkv,bghk->bghv", retained, key.float())
            mat_new = retained + key.float().unsqueeze(-1) * (eta.float() * error).unsqueeze(-2)

            one_hot = F.one_hot(slot, num_classes=N_PROTOS).float()
            counts_old = crow[:, 0, 0, :N_PROTOS]
            counts_new = (counts_old + one_hot).clamp_max(COUNT_CAP)
            sel_cnt = (counts_new * one_hot).sum(dim=-1)
            gamma = (1.0 / sel_cnt.clamp_min(1.0))[:, None, None, None, None]
            oh_5 = one_hot[:, None, None, :, None]
            raw_5 = raw.float().unsqueeze(3)
            was_empty = (counts_old == 0).float()[:, None, None, :, None]
            updated_slot = was_empty * raw_5 + (1.0 - was_empty) * ((1.0 - gamma) * protos + gamma * raw_5)
            protos_new = protos * (1.0 - oh_5) + updated_slot * oh_5
            crow_new = torch.zeros_like(crow)
            crow_new[..., :N_PROTOS] = counts_new[:, None, None, :]
            result = torch.cat((mat_new, protos_new, crow_new.unsqueeze(-2)), dim=-2)
        fresh = result.to(state.dtype)
        if return_details:
            return fresh, key, eta, rho
        return fresh

    def update(self, state, x, mask_x, y, mask_y, *, diagnostics=False):
        raw, null = self.raw_key_features(x, mask_x)
        pooled, value = self.feedback_features(y, mask_y)
        fresh, _, eta, _ = self.update_raw(state, raw, pooled, value, return_details=True)
        if diagnostics:
            return fresh, self.write_diagnostics(state, fresh, eta, null, value)
        return fresh

    def read_raw(self, state, raw):
        with torch.autocast(state.device.type, enabled=False):
            key, _, _ = self.centered_keys(state, raw, allow_claim=False)
            matrix = state[:, :, :, :WIDTH, :].float()
            return torch.einsum("bghkv,bghk->bghv", matrix, key.float()).flatten(1)

    def read(self, state, x, mask):
        return self.read_raw(state, self.raw_key_features(x, mask)[0])

    def axis_heads(self, readout):
        axis = self._norm_w_val().reshape(-1, WIDTH)
        return (readout.unflatten(-1, (-1, WIDTH)) * axis).sum(-1) * self.head_scale

    def predict(self, readout):
        return self.axis_heads(readout).sum(-1) + .1 * self.res_pred(readout).squeeze(-1)

    def predict_per_bank(self, readout):
        return len(BANKS) * self.axis_heads(readout).unflatten(-1, (len(BANKS), HEADS)).sum(-1)

    def reconstruct(self, value):
        return F.linear(value.flatten(-3), self._norm_w_val().reshape(1, -1)).squeeze(-1)

    def reconstruct_per_bank(self, value):
        w = self._norm_w_val()
        return len(BANKS) * (value.flatten(-2) * w).sum(-1)

    @staticmethod
    def write_diagnostics(old, fresh, eta, null, value):
        mat_diff = fresh[:, :, :, :WIDTH, :].float() - old[:, :, :, :WIDTH, :].float()
        return dict(eta=eta.mean((0, 2, 3)), null_mass=null.mean((0, 2)),
                    value_norm=value.flatten(-2).norm(dim=-1).mean(0),
                    delta_state_norm=mat_diff.flatten(-3).norm(dim=-1).mean(0))

    @staticmethod
    def read_diagnostics(readout):
        return readout.unflatten(-1, (len(BANKS), -1)).norm(dim=-1).mean(0)

    def grad_norm_per_bank(self):
        return [math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in b.parameters()
                              if p.grad is not None)) for b in self.banks]


def smooth_norm(e):
    x = e.float()
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1.0)
    sq = (x / scale).square().sum(-1)
    denom_eps = 1e-4 / scale.squeeze(-1)
    return scale.squeeze(-1) * (sq / ((sq + denom_eps.square()).sqrt() + denom_eps))


class ProjectorV2(nn.Module):
    """One independent mapping for either option; a zero state injects exact zero."""

    MODES = ("P-axis-v2", "P-scalar-rbf")

    def __init__(self, mode, c, c_z, alpha, hidden=2560):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("projector mode")
        self.mode = mode
        self.register_buffer("c", torch.as_tensor(c, dtype=torch.float32).detach().clone())
        self.register_buffer("c_z", torch.as_tensor(c_z, dtype=torch.float32).detach().clone())
        self.register_buffer("centers", torch.linspace(-3., 3., 16))
        self.raw_alpha = nn.Parameter(torch.tensor(alpha + math.log(-math.expm1(-alpha)), dtype=torch.float32))
        self.low = nn.Linear(FEATURES, 16, bias=False) if mode == self.MODES[0] else None
        self.down = nn.Linear(66 if self.low is not None else 18, 256, bias=False)
        self.up = nn.Linear(256, 4 * hidden, bias=False)
        self.g = nn.Parameter(torch.ones(()))
        nn.init.normal_(self.up.weight, std=.02)

    def features(self, e, score, axes):
        s = score.float() / self.c
        b = (-.5 * ((s[:, None] - self.centers) / .35).square()).exp()
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
        parts = [b, s.tanh()[:, None], (s / 3).tanh()[:, None]]
        if self.low is not None:
            parts += [.2 * (axes.float() / self.c_z).tanh(), .1 * self.low(e.float())]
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
            return (hidden if hidden.shape[1] == 1 else
                    hidden.scatter_add(1, sites[..., None].expand_as(delta), delta.to(hidden.dtype)))

        handle = layer.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()
