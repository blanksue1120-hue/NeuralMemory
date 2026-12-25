"""Tensor-only 66 Gate-0 module: zero-byte crow Bayesian prototype routing/familiarity and zero-[M] K-agnostic ProjectorV4."""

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

AGE_CAP = 1024.0
SIGMA2_FLOOR_SCALE = 0.25
PRIOR_BETA = 0.15


def _inv_softplus(value):
    x = float(value)
    if x <= 0.0:
        raise ValueError("positive parameter required")
    return x if x >= 20.0 else (x + math.log(-math.expm1(-x)))


class ExperienceOperator66Gate0(ExperienceOperator65c):
    """Zero-byte crow variance/age tracking with Bayesian count-prior routing and single-option familiarity."""

    def __init__(self, train_mean, *, delta=True, seed=653211, prior_beta=PRIOR_BETA):
        super().__init__(train_mean, delta=delta, seed=seed)
        self.prior_beta = float(prior_beta)

    def _match_proto_fam(self, state, raw, *, allow_claim=False):
        protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
        crow = state[:, 0, 0, WIDTH + N_PROTOS, :].float()
        counts = crow[:, :N_PROTOS]
        sigma2 = crow[:, N_PROTOS:2 * N_PROTOS]
        run_mu = torch.stack([b.running_mu for b in self.banks], dim=0)[None].float()

        diff = raw.float().unsqueeze(3) - protos
        d2 = diff.square().sum(dim=(1, 2, 4))
        adj_factor = 1.0 + 1.0 / counts.clamp_min(1.0)
        d2_adj = d2 / adj_factor

        used = counts > 0
        sigma2_floor = SIGMA2_FLOOR_SCALE * self.running_sigma2.float()
        sigma2_eff = sigma2.clamp_min(sigma2_floor)
        tau = d2_adj / sigma2_eff

        if not allow_claim:
            energy = tau - self.prior_beta * counts.clamp_min(1.0).log()
            matched_active = used.any(dim=-1)
            _, slot = energy.masked_fill(~used, 1e12).min(dim=-1)
            tau_raw = tau.masked_fill(~used, 1e12).min(dim=-1).values
            tau_min = torch.where(matched_active, tau_raw, torch.zeros_like(tau_raw))
        else:
            best_d2_adj, best_idx = d2_adj.masked_fill(~used, 1e12).min(dim=-1)
            has_empty = (~used).any(dim=-1)
            first_empty = (~used).float().argmax(dim=-1)
            need_new = has_empty & ((~used.any(dim=-1)) | (best_d2_adj > SPLIT_RATIO * self.running_sigma2))
            slot = torch.where(need_new, first_empty, best_idx)
            matched_active = (~need_new) & used.any(dim=-1)
            tau_min = torch.zeros_like(best_d2_adj)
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
        cos_sim = F.cosine_similarity(raw.float().flatten(1), sel_proto.flatten(1), dim=-1, eps=1e-6)
        cos_dist = torch.where(matched_active, 1.0 - cos_sim, torch.zeros_like(cos_sim))
        mu = torch.where(matched_active[:, None, None, None], sel_proto, run_mu)
        return slot, matched_active, mu, tau_min, cos_dist

    def _match_proto(self, state, raw, *, allow_claim=False):
        slot, matched_active, mu, _, _ = self._match_proto_fam(state, raw, allow_claim=allow_claim)
        return slot, matched_active, mu

    def update_raw(self, state, raw, pooled, value, *, return_details=False):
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
            sigma2_old = crow[:, 0, 0, N_PROTOS:2 * N_PROTOS]
            age_old = crow[:, 0, 0, 2 * N_PROTOS:3 * N_PROTOS]

            counts_new = (counts_old + one_hot).clamp_max(COUNT_CAP)
            sel_cnt = (counts_new * one_hot).sum(dim=-1)
            gamma = (1.0 / sel_cnt.clamp_min(1.0))[:, None, None, None, None]
            oh_5 = one_hot[:, None, None, :, None]
            raw_5 = raw.float().unsqueeze(3)

            diff_old = raw_5 - protos
            d2_old = diff_old.square().sum(dim=(1, 2, 4))
            d2_adj_old = d2_old / (1.0 + 1.0 / counts_old.clamp_min(1.0))
            gamma_s = (1.0 / counts_new.clamp_min(1.0)).clamp_min(1.0 / COUNT_CAP)
            was_empty_s = (counts_old == 0).float()
            sigma2_cand = was_empty_s * self.running_sigma2.float() + (1.0 - was_empty_s) * (
                (1.0 - gamma_s) * sigma2_old + gamma_s * d2_adj_old
            )
            sigma2_new = sigma2_old * (1.0 - one_hot) + sigma2_cand * one_hot

            was_active_s = (counts_old > 0).float()
            age_new = (age_old + was_active_s).clamp_max(AGE_CAP) * (1.0 - one_hot)

            was_empty = was_empty_s[:, None, None, :, None]
            updated_slot = was_empty * raw_5 + (1.0 - was_empty) * ((1.0 - gamma) * protos + gamma * raw_5)
            protos_new = protos * (1.0 - oh_5) + updated_slot * oh_5

            crow_new = torch.zeros_like(crow)
            crow_new[..., :N_PROTOS] = counts_new[:, None, None, :]
            crow_new[..., N_PROTOS:2 * N_PROTOS] = sigma2_new[:, None, None, :]
            crow_new[..., 2 * N_PROTOS:3 * N_PROTOS] = age_new[:, None, None, :]
            result = torch.cat((mat_new, protos_new, crow_new.unsqueeze(-2)), dim=-2)
        fresh = result.to(state.dtype)
        if return_details:
            return fresh, key, eta, rho
        return fresh

    def read_raw_with_fam(self, state, raw):
        with torch.autocast(state.device.type, enabled=False):
            _, active, mu, tau_min, cos_dist = self._match_proto_fam(state, raw, allow_claim=False)
            key = F.normalize(raw.float() - mu, dim=-1)
            matrix = state[:, :, :, :WIDTH, :].float()
            readout = torch.einsum("bghkv,bghk->bghv", matrix, key).flatten(1)
            return readout, tau_min, cos_dist, active

    def read_with_fam(self, state, x, mask):
        return self.read_raw_with_fam(state, self.raw_key_features(x, mask)[0])

    def read_raw(self, state, raw):
        return self.read_raw_with_fam(state, raw)[0]

    def read(self, state, x, mask):
        return self.read_with_fam(state, x, mask)[0]


class ProjectorV4(nn.Module):
    """Zero-[M] K-agnostic 1-token span-end option projector with single-option familiarity gate and S=0 exact zero."""

    MODES = ("P-span-end-v4",)

    def __init__(
        self,
        mode,
        c,
        c_z,
        alpha,
        tau_init,
        cos_init,
        hidden=2560,
        *,
        fam_bias=0.0,
        fam_w_tau=2.0,
        fam_w_cos=2.0,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError("projector mode")
        self.mode = mode
        self.register_buffer("c", torch.as_tensor(c, dtype=torch.float32).detach().clone())
        self.register_buffer("c_z", torch.as_tensor(c_z, dtype=torch.float32).detach().clone())
        self.register_buffer("centers", torch.linspace(-3.0, 3.0, 16))
        self.register_buffer("tau_init", torch.as_tensor(tau_init, dtype=torch.float32).detach().clone())
        self.register_buffer("cos_init", torch.as_tensor(cos_init, dtype=torch.float32).detach().clone())
        self.raw_alpha = nn.Parameter(torch.tensor(_inv_softplus(alpha), dtype=torch.float32))
        self.fam_bias = nn.Parameter(torch.tensor(float(fam_bias), dtype=torch.float32))
        self.fam_w_tau = nn.Parameter(torch.tensor(_inv_softplus(fam_w_tau), dtype=torch.float32))
        self.fam_w_cos = nn.Parameter(torch.tensor(_inv_softplus(fam_w_cos), dtype=torch.float32))
        self.down = nn.Linear(18, 256, bias=False)
        self.up = nn.Linear(256, hidden, bias=False)
        self.g = nn.Parameter(torch.ones(()))
        nn.init.normal_(self.up.weight, std=0.02)

    def familiarity(self, tau_min, cos_dist, active):
        logit = (
            self.fam_bias
            - F.softplus(self.fam_w_tau) * (tau_min.float() - self.tau_init)
            - F.softplus(self.fam_w_cos) * (cos_dist.float() - self.cos_init)
        )
        return torch.where(active.bool(), torch.sigmoid(logit), torch.zeros_like(logit))

    def features(self, e, score, axes, tau_min, cos_dist, active):
        s = score.float() / self.c
        s_eff = 3.0 * (s / 2.0).tanh()
        b = (-0.5 * ((s_eff[:, None] - self.centers) / 0.35).square()).exp()
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
        parts = [b, s.tanh()[:, None], (s_eff / 3.0)[:, None]]
        f_proto = self.familiarity(tau_min, cos_dist, active)
        present = (F.softplus(self.raw_alpha) * smooth_norm(e)).tanh() * f_proto
        return present[:, None] * torch.cat(parts, dim=-1)

    def forward(self, option):
        return (self.g * self.up(F.silu(self.down(self.features(*option))))).unsqueeze(1)

    def increments_k(self, options):
        return torch.cat([self(opt) for opt in options], dim=1)

    def increments(self, a, b):
        return self.increments_k((a, b))

    @contextmanager
    def inject(self, layer, options, sites):
        delta = self.increments_k(options)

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
