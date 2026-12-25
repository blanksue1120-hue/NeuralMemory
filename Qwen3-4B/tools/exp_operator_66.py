"""Tensor-only 66 Span-Free operator: 276 KiB BF16 state, D=1..16 causal bilinear+unary address, 4-abs+4-rel dual-timescale heads, and R3_log_var routing."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from exp_operator_65b import unit
from exp_operator_65c import COUNT_CAP, FEATURES, HEADS, N_PROTOS, SPLIT_RATIO, STATE_BYTES, STATE_SHAPE, WIDTH, orthogonal_rows

N_BANKS = 4
D_MIN = 1
D_MAX = 16
SIGMA2_FLOOR_SCALE = 0.25
PRIOR_BETA = 0.15
CAUSAL_EPS = 5e-7
LAMBDA_MIN = 0.05
REL_CENTER_CAP = 0.80
AGE_MAX = 65535.0
ABS_HEAD_MASK = (True, True, False, False, True, True, False, False)
ETA_MAX_PER_HEAD = (0.80, 0.80, 0.80, 0.80, 0.20, 0.20, 0.20, 0.20)
ETA_BIAS_INIT = (1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5)
TAU_S_INIT = 4.0
FAST_RHO_INIT = (0.975, 0.982, 0.988, 0.992)
SLOW_RHO_INIT = (0.9990, 0.9993, 0.9996, 0.9998)


def _inv_sigmoid(val):
    x = float(val)
    return math.log(x / (1.0 - x))


def _inv_softplus(val):
    x = float(val)
    return x if x >= 20.0 else (x + math.log(-math.expm1(-x)))


class DualTimescaleBank66(nn.Module):
    """Fixed orthogonal bilinear + unary bank with sign-symmetric magnitude-rectified dual-timescale rates."""

    def __init__(self, hidden, seed):
        super().__init__()
        self.register_buffer("basis_u", orthogonal_rows(hidden, torch.Generator().manual_seed(seed)))
        self.register_buffer("basis_unary", orthogonal_rows(hidden, torch.Generator().manual_seed(seed + 100)))
        self.dist_logit = nn.Parameter(torch.zeros(D_MAX - D_MIN + 1))
        self.raw_unary_scale = nn.Parameter(torch.tensor(_inv_softplus(0.15), dtype=torch.float32))
        self.register_buffer("running_mu", torch.zeros(HEADS, WIDTH))
        self.register_buffer("has_mu", torch.tensor(False))

        self.f = nn.Linear(hidden, 128, bias=False)
        self.v = nn.Linear(128, HEADS * WIDTH, bias=False)

        # Sign-symmetric magnitude-rectified step size (depends ONLY on ||v_h||, NEVER signed polarity of v!)
        self.eta_bias = nn.Parameter(torch.tensor(ETA_BIAS_INIT, dtype=torch.float32))
        self.eta_v_w = nn.Parameter(torch.zeros(HEADS, dtype=torch.float32))
        self.raw_tau_s = nn.Parameter(torch.full((HEADS,), _inv_softplus(TAU_S_INIT), dtype=torch.float32))

        # Dual-timescale retention: fast heads [0.97, 0.995], slow heads [0.95, 1.0] initialized in [0.999, 0.9998]
        fast_l = torch.tensor([_inv_sigmoid((r - 0.97) / 0.025) for r in FAST_RHO_INIT], dtype=torch.float32)
        slow_l = torch.tensor([_inv_sigmoid((r - 0.95) / 0.05) for r in SLOW_RHO_INIT], dtype=torch.float32)
        self.rho_fast_logit = nn.Parameter(fast_l)
        self.rho_slow_logit = nn.Parameter(slow_l)

    def rho_vec(self):
        r_fast = 0.97 + 0.025 * torch.sigmoid(self.rho_fast_logit)
        r_slow = 0.95 + 0.05 * torch.sigmoid(self.rho_slow_logit)
        return torch.cat((r_fast, r_slow), dim=0)

    def encode_value(self, pooled):
        raw_v = self.v(F.silu(self.f(pooled))).float().unflatten(-1, (HEADS, WIDTH))
        return 2.0 * (raw_v / 2.0).tanh()

    def rates(self, value, error):
        # Strictly sign-symmetric: eta(k, +v) == eta(k, -v) under global sign flip (M, v) -> (-M, -v)
        v_mag = value.float().norm(dim=-1, keepdim=True)
        err_sq = error.float().square().mean(dim=-1, keepdim=True)
        tau_s = F.softplus(self.raw_tau_s)[None, :, None]
        damp = 1.0 / (1.0 + err_sq / (tau_s.square() + 1e-4))
        base = torch.sigmoid(self.eta_bias[None, :, None] + self.eta_v_w[None, :, None] * v_mag)
        eta_max = torch.tensor(ETA_MAX_PER_HEAD, device=value.device, dtype=torch.float32)[None, :, None]
        eta = eta_max * base * damp
        return eta, self.rho_vec()


class ExperienceOperator66(nn.Module):
    """Span-Free causal Delta operator with 276 KiB BF16 state, D=1..16 + unary address, 4-abs+4-rel dual-timescale heads, and R3_log_var routing."""

    def __init__(
        self,
        train_mean,
        *,
        content_ids=(0, 1, 2, 3),
        syntax_ids=(3, 5),
        value_ids=(4, 5, 6, 7),
        delta=True,
        unary_only=False,
        seed=660211,
        kappa_init=0.25,
        prior_beta=PRIOR_BETA,
    ):
        super().__init__()
        if train_mean.ndim != 2 or len(content_ids) != N_BANKS or len(syntax_ids) != 2 or len(value_ids) != N_BANKS:
            raise ValueError("operator layer geometry")
        hidden = train_mean.shape[-1]
        self.delta = bool(delta)
        self.unary_only = bool(unary_only)
        self.prior_beta = float(prior_beta)
        self.content_ids = tuple(int(i) for i in content_ids)
        self.syntax_ids = tuple(int(i) for i in syntax_ids)
        self.value_ids = tuple(int(i) for i in value_ids)

        self.register_buffer("train_mean", train_mean.detach().float().clone())
        self.register_buffer("running_sigma2", torch.tensor(13.541, dtype=torch.float32))
        self.register_buffer("has_sigma2", torch.tensor(False))
        self.register_buffer("abs_head_mask", torch.tensor(ABS_HEAD_MASK, dtype=torch.bool))
        self.register_buffer("kappa", torch.tensor(float(kappa_init), dtype=torch.float32))

        # Compact shared syntax trunk [h_syn0, h_syn1] -> 128 -> SiLU + 6 orthogonal causal heads
        self.syntax_trunk = nn.Sequential(nn.Linear(2 * hidden, 128, bias=True), nn.SiLU())
        self.head_beta = nn.Linear(128, 1, bias=True)
        self.head_sal_addr = nn.Linear(128, 1, bias=True)
        self.head_sal_val = nn.Linear(128, 1, bias=True)
        self.head_reset = nn.Linear(128, 1, bias=True)
        self.head_write = nn.Linear(128, 1, bias=True)
        self.head_read = nn.Linear(128, 1, bias=True)
        self.read_refractory = nn.Parameter(torch.tensor(_inv_softplus(1.5), dtype=torch.float32))
        self.write_refractory = nn.Parameter(torch.tensor(_inv_softplus(1.5), dtype=torch.float32))

        nn.init.zeros_(self.head_beta.weight)
        nn.init.constant_(self.head_beta.bias, -2.0)
        nn.init.zeros_(self.head_sal_addr.weight)
        nn.init.zeros_(self.head_sal_addr.bias)
        nn.init.zeros_(self.head_sal_val.weight)
        nn.init.zeros_(self.head_sal_val.bias)
        nn.init.zeros_(self.head_reset.weight)
        nn.init.constant_(self.head_reset.bias, 4.0)
        nn.init.zeros_(self.head_write.weight)
        nn.init.constant_(self.head_write.bias, -2.0)
        nn.init.zeros_(self.head_read.weight)
        nn.init.constant_(self.head_read.bias, -2.0)

        self.banks = nn.ModuleList(DualTimescaleBank66(hidden, seed + 10 * i) for i in range(N_BANKS))

        self.w_val = nn.Parameter(torch.randn(N_BANKS, HEADS * WIDTH) / math.sqrt(FEATURES))
        self.head_scale = nn.Parameter(torch.ones(N_BANKS * HEADS))
        self.res_pred = nn.Sequential(nn.Linear(FEATURES, 64, bias=False), nn.SiLU(), nn.Linear(64, 1, bias=False))
        nn.init.zeros_(self.res_pred[-1].weight)

    def _norm_w_val(self):
        return (3.0 / math.sqrt(N_BANKS)) * F.normalize(self.w_val, dim=-1)

    def initial(self, batch, device, state_dtype=torch.bfloat16):
        return torch.zeros(batch, *STATE_SHAPE, device=device, dtype=state_dtype)

    @staticmethod
    def decode_age(state):
        crow = state[:, 0, 0, WIDTH + N_PROTOS, :].float()
        return crow[:, 2 * N_PROTOS:3 * N_PROTOS] + 256.0 * crow[:, 3 * N_PROTOS:4 * N_PROTOS]

    @staticmethod
    def advance_turn_age(state):
        with torch.autocast(state.device.type, enabled=False):
            fresh = state.float().clone()
            crow = fresh[:, :, :, WIDTH + N_PROTOS, :]
            counts = crow[:, 0, 0, :N_PROTOS]
            active = (counts > 0).float()
            lo = crow[:, 0, 0, 2 * N_PROTOS:3 * N_PROTOS]
            hi = crow[:, 0, 0, 3 * N_PROTOS:4 * N_PROTOS]
            total = (lo + 256.0 * hi + active).clamp_max(AGE_MAX)
            new_hi = torch.floor(total / 256.0)
            new_lo = total - 256.0 * new_hi
            crow[..., 2 * N_PROTOS:3 * N_PROTOS] = new_lo[:, None, None, :]
            crow[..., 3 * N_PROTOS:4 * N_PROTOS] = new_hi[:, None, None, :]
        return fresh.to(state.dtype)

    def syntax_gates(self, centered, mask):
        syn = torch.cat((centered[self.syntax_ids[0]].float(), centered[self.syntax_ids[1]].float()), dim=-1)
        trunk = self.syntax_trunk(syn)
        mask_f = mask.float()
        beta = F.softplus(self.head_beta(trunk).squeeze(-1)) * mask_f
        sal_addr = torch.sigmoid(self.head_sal_addr(trunk).squeeze(-1)) * mask_f
        sal_val = torch.sigmoid(self.head_sal_val(trunk).squeeze(-1)) * mask_f
        f_gate = torch.sigmoid(self.head_reset(trunk).squeeze(-1))

        # Strictly causal refractory traces for sparse write-commit & read-release gates (ZERO future t+1 access)
        base_w = self.head_write(trunk).squeeze(-1)
        base_r = self.head_read(trunk).squeeze(-1)
        w_refr = F.softplus(self.write_refractory)
        r_refr = F.softplus(self.read_refractory)
        bsz, seq_len = mask.shape
        w_trace = torch.zeros(bsz, device=trunk.device, dtype=torch.float32)
        r_trace = torch.zeros(bsz, device=trunk.device, dtype=torch.float32)
        w_steps, r_steps = [], []
        for t in range(seq_len):
            gw_t = torch.sigmoid(base_w[:, t] - w_refr * w_trace) * mask_f[:, t]
            gr_t = torch.sigmoid(base_r[:, t] - r_refr * r_trace) * mask_f[:, t]
            w_steps.append(gw_t)
            r_steps.append(gr_t)
            w_trace = 0.75 * w_trace + gw_t
            r_trace = 0.80 * r_trace + gr_t
        g_write = torch.stack(w_steps, dim=1)
        g_read = torch.stack(r_steps, dim=1)
        return dict(
            beta=beta,
            sal_addr=sal_addr,
            sal_val=sal_val,
            f_gate=f_gate,
            g_write=g_write,
            g_read=g_read,
            base_write_logit=base_w,
            base_read_logit=base_r,
        )

    def scan_sequence(self, hidden, mask, *, normalized=False, unary_only=None):
        """Strictly causal O(T*D_max) scan returning per-token address R_seq, value v_seq, and syntax gates."""
        use_unary_only = self.unary_only if unary_only is None else bool(unary_only)
        with torch.autocast(mask.device.type, enabled=False):
            norm_h = tuple(h.float() for h in hidden) if normalized else tuple(unit(h).float() for h in hidden)
            centered = tuple(h - mu.float() for h, mu in zip(norm_h, self.train_mean, strict=True))
            gates = self.syntax_gates(centered, mask)
            beta = gates["beta"]
            sal_addr = gates["sal_addr"]
            sal_val = gates["sal_val"]
            f_gate = gates["f_gate"]
            bsz, seq_len = mask.shape
            device = mask.device
            mask_f = mask.float()

            # Project content layers into bilinear u_all and unary u1_all
            u_list, u1_list, dw_list = [], [], []
            for bank, cid in zip(self.banks, self.content_ids, strict=True):
                cf = centered[cid]
                u_list.append(F.linear(cf, bank.basis_u.float().flatten(0, 1)).unflatten(-1, (HEADS, WIDTH)))
                u_sc = F.softplus(bank.raw_unary_scale)
                u1_list.append(u_sc * F.linear(cf, bank.basis_unary.float().flatten(0, 1)).unflatten(-1, (HEADS, WIDTH)))
                dw_list.append(F.softplus(bank.dist_logit.float()))
            u_all = torch.stack(u_list, dim=1)     # (B, 4, T, H, W)
            u1_all = torch.stack(u1_list, dim=1)   # (B, 4, T, H, W)
            dw_all = torch.stack(dw_list, dim=0)   # (4, 16)

            # Strictly causal O(T*D_max) bilinear increments with cross-reset pair damping even at D_MIN=1
            reset_log = -torch.log(f_gate.clamp_min(1e-4)) * mask_f
            b_csum = torch.cat((torch.zeros(bsz, 1, device=device), beta.cumsum(dim=1)), dim=1)
            r_csum = torch.cat((torch.zeros(bsz, 1, device=device), reset_log.cumsum(dim=1)), dim=1)

            b_inc = torch.zeros(bsz, N_BANKS, seq_len, HEADS, WIDTH, device=device)
            m_inc = torch.zeros(bsz, N_BANKS, seq_len, device=device)
            if not use_unary_only:
                for idx_d, d in enumerate(range(D_MIN, D_MAX + 1)):
                    if d >= seq_len:
                        break
                    pair_valid = (mask[:, d:] & mask[:, :-d]).float()
                    between_b = (b_csum[:, d:seq_len] - b_csum[:, 1:seq_len - d + 1]).clamp_min(0.0)
                    cross_r = (r_csum[:, d + 1:seq_len + 1] - r_csum[:, 1:seq_len - d + 1]).clamp_min(0.0)
                    aff = sal_addr[:, d:] * sal_addr[:, :-d] * torch.exp(-(between_b + cross_r)) * pair_valid
                    w_aff = aff[:, None, :] * dw_all[None, :, idx_d, None]
                    m_inc[:, :, d:] = m_inc[:, :, d:] + w_aff
                    b_inc[:, :, d:, :, :] = b_inc[:, :, d:, :, :] + w_aff[..., None, None] * (
                        u_all[:, :, d:, :, :] * u_all[:, :, :-d, :, :]
                    )

            # Streaming causal scan for bilinear (N, Z), unary (Un, Ud), and value pool (Vp_n, Vp_d)
            val_in = torch.stack([norm_h[vid] for vid in self.value_ids], dim=1)  # (B, 4, T, hidden)
            n_cur = torch.zeros(bsz, N_BANKS, HEADS, WIDTH, device=device)
            z_cur = torch.zeros(bsz, N_BANKS, device=device)
            un_cur = torch.zeros(bsz, N_BANKS, HEADS, WIDTH, device=device)
            ud_cur = torch.zeros(bsz, device=device)
            vp_cur = torch.zeros(bsz, N_BANKS, val_in.shape[-1], device=device)
            vd_cur = torch.zeros(bsz, device=device)

            r_steps, z_steps, lam_steps, vp_steps = [], [], [], []
            kap = self.kappa.float().clamp_min(1e-4)
            for t in range(seq_len):
                ft = f_gate[:, t]
                sa_t = sal_addr[:, t]
                sv_t = sal_val[:, t]
                n_cur = ft[:, None, None, None] * n_cur + b_inc[:, :, t]
                z_cur = ft[:, None] * z_cur + m_inc[:, :, t]
                un_cur = ft[:, None, None, None] * un_cur + sa_t[:, None, None, None] * u1_all[:, :, t]
                ud_cur = ft * ud_cur + sa_t
                vp_cur = ft[:, None, None] * vp_cur + sv_t[:, None, None] * val_in[:, :, t]
                vd_cur = ft * vd_cur + sv_t

                b_tilde = n_cur / z_cur.clamp_min(CAUSAL_EPS)[..., None, None]
                u_tilde = un_cur / ud_cur.clamp_min(1e-5)[:, None, None, None]
                if use_unary_only:
                    lam = torch.ones_like(z_cur)
                    r_t = u_tilde
                else:
                    lam = LAMBDA_MIN + (1.0 - LAMBDA_MIN) * (kap / (z_cur + kap))
                    r_t = (1.0 - lam)[..., None, None] * b_tilde + lam[..., None, None] * u_tilde
                r_steps.append(r_t)
                z_steps.append(z_cur)
                lam_steps.append(lam)
                vp_steps.append(vp_cur / vd_cur.clamp_min(1e-5)[:, None, None])

            r_seq = torch.stack(r_steps, dim=1)    # (B, T, 4, H, W)
            z_seq = torch.stack(z_steps, dim=1)    # (B, T, 4)
            lam_seq = torch.stack(lam_steps, dim=1)
            vp_seq = torch.stack(vp_steps, dim=1)  # (B, T, 4, hidden)
            v_banks = [
                bank.encode_value(vp_seq[:, :, i].reshape(bsz * seq_len, -1)).reshape(bsz, seq_len, HEADS, WIDTH)
                for i, bank in enumerate(self.banks)
            ]
            v_seq = torch.stack(v_banks, dim=2)    # (B, T, 4, H, W)
            return dict(
                r_seq=r_seq,
                z_seq=z_seq,
                lam_seq=lam_seq,
                v_seq=v_seq,
                **gates,
            )

    def _run_mu(self):
        return torch.stack([b.running_mu for b in self.banks], dim=0)[None].float()  # (1, 4, H, W)

    def _center_heads(self, raw_f, sel_proto, sel_cnt, active):
        """4 Absolute (0,1,4,5) + 4 Relative (2,3,6,7) head centering with a_p = 0.8*(1 - 1/n_p); identical for write & read."""
        run_mu = self._run_mu()
        # raw_f: (..., 4, H, W), sel_proto: (..., 4, H, W), sel_cnt: (...), active: (...)
        a_p = REL_CENTER_CAP * (1.0 - 1.0 / sel_cnt.clamp_min(1.0))
        a_p = torch.where(active, a_p, torch.zeros_like(a_p))
        while a_p.ndim < raw_f.ndim:
            a_p = a_p.unsqueeze(-1)
        while run_mu.ndim < raw_f.ndim:
            run_mu = run_mu.unsqueeze(1)
        mu_rel = run_mu + a_p * (sel_proto - run_mu)
        abs_shape = [1] * raw_f.ndim
        abs_shape[-2] = HEADS
        abs_m = self.abs_head_mask.view(*abs_shape)
        mu_head = torch.where(abs_m, run_mu, mu_rel)
        return F.normalize(raw_f - mu_head, dim=-1)

    def _match_write_slot(self, state, raw_f):
        protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
        crow = state[:, 0, 0, WIDTH + N_PROTOS, :].float()
        counts = crow[:, :N_PROTOS]
        diff = raw_f.unsqueeze(3) - protos
        d2 = diff.square().sum(dim=(1, 2, 4))
        d2_adj = d2 / (1.0 + 1.0 / counts.clamp_min(1.0))
        used = counts > 0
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
        gather_idx = slot[:, None, None, None, None].expand(-1, N_BANKS, HEADS, 1, WIDTH)
        sel_proto = protos.gather(dim=3, index=gather_idx).squeeze(3)
        sel_cnt = counts.gather(dim=-1, index=slot.unsqueeze(-1)).squeeze(-1)
        return slot, matched_active, sel_proto, sel_cnt, d2_adj

    def update_event(self, state, raw, value, commit_weight, *, return_details=False):
        """Event-level causal update; exact bit-for-bit no-op when commit_weight == 0."""
        with torch.autocast(state.device.type, enabled=False):
            q = commit_weight.float().clamp(0.0, 1.0)
            active_q = q > 0.0
            if not active_q.any():
                if return_details:
                    return state, torch.zeros_like(raw.float()), torch.zeros(raw.shape[0], N_BANKS, HEADS, 1, device=raw.device)
                return state

            raw_f = raw.float()
            if self.training:
                with torch.no_grad():
                    w_sum = q.sum().clamp_min(1e-6)
                    b_mu = (raw_f.detach() * q[:, None, None, None]).sum(dim=0) / w_sum
                    for i, bank in enumerate(self.banks):
                        upd = torch.lerp(bank.running_mu, b_mu[i], 0.05)
                        bank.running_mu.copy_(torch.where(bank.has_mu, upd, b_mu[i]))
                        bank.has_mu.fill_(True)

            slot, matched_active, sel_proto, sel_cnt, d2_adj_old = self._match_write_slot(state, raw_f)
            key = self._center_heads(raw_f, sel_proto, sel_cnt, matched_active)

            matrix = state[:, :, :, :WIDTH, :].float()
            protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
            crow = state[:, :, :, WIDTH + N_PROTOS, :].float()

            rhos = torch.stack([b.rho_vec() for b in self.banks], dim=0)  # (4, 8)
            rho_eff = 1.0 - q[:, None, None] * (1.0 - rhos[None])
            retained = matrix * rho_eff[..., None, None]
            error = value.float()
            if self.delta:
                error = error - torch.einsum("bghkv,bghk->bghv", retained, key)

            etas = torch.stack([b.rates(value[:, i], error[:, i])[0] for i, b in enumerate(self.banks)], dim=1)
            eta_eff = q[:, None, None, None] * etas
            mat_new = retained + key.unsqueeze(-1) * (eta_eff * error).unsqueeze(-2)

            one_hot = F.one_hot(slot, num_classes=N_PROTOS).float()
            counts_old = crow[:, 0, 0, :N_PROTOS]
            sigma2_old = crow[:, 0, 0, N_PROTOS:2 * N_PROTOS]
            age_lo_old = crow[:, 0, 0, 2 * N_PROTOS:3 * N_PROTOS]
            age_hi_old = crow[:, 0, 0, 3 * N_PROTOS:4 * N_PROTOS]

            q_col = q[:, None]
            counts_new = (counts_old + q_col * one_hot).clamp_max(COUNT_CAP)
            sel_cnt_new = (counts_new * one_hot).sum(dim=-1).clamp_min(1e-5)
            gamma = (q / sel_cnt_new).clamp_max(1.0)[:, None, None, None, None]
            oh_5 = one_hot[:, None, None, :, None]
            raw_5 = raw_f.unsqueeze(3)
            was_empty_s = (counts_old == 0).float()
            was_empty_5 = was_empty_s[:, None, None, :, None]
            updated_slot = was_empty_5 * raw_5 + (1.0 - was_empty_5) * ((1.0 - gamma) * protos + gamma * raw_5)
            protos_new = protos * (1.0 - oh_5) + updated_slot * oh_5

            gamma_s = (q_col / counts_new.clamp_min(1e-5)).clamp_max(1.0)
            sigma2_cand = was_empty_s * self.running_sigma2.float() + (1.0 - was_empty_s) * (
                (1.0 - gamma_s) * sigma2_old + gamma_s * d2_adj_old
            )
            sigma2_new = sigma2_old * (1.0 - one_hot) + sigma2_cand * one_hot

            # Reset updated slot's dialogue age to 0; other slots' age preserved (advanced per dialogue turn via advance_turn_age)
            keep_age = 1.0 - (q_col >= 0.5).float() * one_hot
            age_lo_new = age_lo_old * keep_age
            age_hi_new = age_hi_old * keep_age

            crow_new = torch.zeros_like(crow)
            crow_new[..., :N_PROTOS] = counts_new[:, None, None, :]
            crow_new[..., N_PROTOS:2 * N_PROTOS] = sigma2_new[:, None, None, :]
            crow_new[..., 2 * N_PROTOS:3 * N_PROTOS] = age_lo_new[:, None, None, :]
            crow_new[..., 3 * N_PROTOS:4 * N_PROTOS] = age_hi_new[:, None, None, :]
            result = torch.cat((mat_new, protos_new, crow_new.unsqueeze(-2)), dim=-2).to(state.dtype)
            fresh = torch.where(active_q[:, None, None, None, None], result, state)
        if return_details:
            return fresh, key, eta_eff
        return fresh

    def update_sequence(self, state, hidden, mask, *, hard_write_thresh=None, normalized=False, unary_only=None):
        """Run causal scan and commit events along the sequence; returns updated state and scan outputs."""
        scan = self.scan_sequence(hidden, mask, normalized=normalized, unary_only=unary_only)
        r_seq = scan["r_seq"]
        v_seq = scan["v_seq"]
        g_write = scan["g_write"]
        seq_len = r_seq.shape[1]
        cur = state
        for t in range(seq_len):
            qt = g_write[:, t]
            if hard_write_thresh is not None:
                qt = (qt >= float(hard_write_thresh)).float()
            if bool((qt > 0.0).any()):
                cur = self.update_event(cur, r_seq[:, t], v_seq[:, t], qt)
        return cur, scan

    def read_seq_from_single_state(self, state, raw_seq, *, prior_beta=None):
        """Batched single-state reading with R3_log_var routing, 4-abs+4-rel centering, and unified (tau_sel, cos_sel)."""
        beta_val = self.prior_beta if prior_beta is None else float(prior_beta)
        with torch.autocast(state.device.type, enabled=False):
            rf = raw_seq.float()
            bsz, seq_len, _, _, _ = rf.shape
            matrix = state[:, :, :, :WIDTH, :].float()
            protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
            crow = state[:, 0, 0, WIDTH + N_PROTOS, :].float()
            counts = crow[:, :N_PROTOS]
            sigma2 = crow[:, N_PROTOS:2 * N_PROTOS]

            diff = rf.unsqueeze(4) - protos[:, None, :, :, :, :]
            d2 = diff.square().sum(dim=(2, 3, 5))
            used = counts > 0
            active = used.any(dim=-1)

            adj_factor = 1.0 + 1.0 / counts.clamp_min(1.0)
            sigma2_floor = SIGMA2_FLOOR_SCALE * self.running_sigma2.float()
            sigma2_eff = sigma2.clamp_min(sigma2_floor)
            tau_unbiased = d2 / (adj_factor[:, None, :] * sigma2_eff[:, None, :])
            eff_var = adj_factor * sigma2_eff
            log_var_term = (eff_var / self.running_sigma2.float().clamp_min(1e-6)).log()[:, None, :]
            energy = tau_unbiased + log_var_term - beta_val * counts.clamp_min(1.0).log()[:, None, :]
            slot = energy.masked_fill(~used[:, None, :], 1e12).argmin(dim=-1)

            slot_idx = slot.unsqueeze(-1)
            tau_sel_raw = tau_unbiased.gather(dim=-1, index=slot_idx).squeeze(-1)
            tau_sel = torch.where(active[:, None], tau_sel_raw, torch.zeros_like(tau_sel_raw))

            p_exp = protos[:, None, :, :, :, :].expand(-1, seq_len, -1, -1, -1, -1)
            g_idx = slot[:, :, None, None, None, None].expand(-1, -1, N_BANKS, HEADS, 1, WIDTH)
            sel_proto = p_exp.gather(dim=4, index=g_idx).squeeze(4)
            cos_sim = F.cosine_similarity(rf.flatten(2), sel_proto.flatten(2), dim=-1, eps=1e-6)
            cos_sel = torch.where(active[:, None], 1.0 - cos_sim, torch.zeros_like(cos_sim))

            sel_cnt = counts.gather(dim=-1, index=slot)
            act_2d = active[:, None].expand(-1, seq_len)
            key_seq = self._center_heads(rf, sel_proto, sel_cnt, act_2d)
            readout_seq = torch.einsum("bghkv,btghk->btghv", matrix, key_seq).flatten(2)
            score_seq = self.predict(readout_seq.reshape(bsz * seq_len, FEATURES)).reshape(bsz, seq_len)
            return readout_seq, score_seq, tau_sel, cos_sel, slot, active

    def read_single(self, state, raw, *, prior_beta=None):
        ro, sc, ts, cs, sl, act = self.read_seq_from_single_state(state, raw.unsqueeze(1), prior_beta=prior_beta)
        return ro.squeeze(1), sc.squeeze(1), ts.squeeze(1), cs.squeeze(1), sl.squeeze(1), act

    def axis_heads(self, readout):
        axis = self._norm_w_val().reshape(-1, WIDTH)
        return (readout.unflatten(-1, (-1, WIDTH)) * axis).sum(-1) * self.head_scale

    def predict(self, readout):
        return self.axis_heads(readout).sum(-1) + 0.1 * self.res_pred(readout).squeeze(-1)

    def predict_per_bank(self, readout):
        return N_BANKS * self.axis_heads(readout).unflatten(-1, (N_BANKS, HEADS)).sum(-1)

    def reconstruct(self, value):
        return F.linear(value.flatten(-3), self._norm_w_val().reshape(1, -1)).squeeze(-1)

    def reconstruct_per_bank(self, value):
        w = self._norm_w_val()
        return N_BANKS * (value.flatten(-2) * w).sum(-1)
