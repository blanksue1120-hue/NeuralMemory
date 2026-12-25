"""Tensor-only 66 Gate-0b causal module: O(T*D_max) causal bilinear scan, single-state batched reading, and unified routing/familiarity."""

import torch
from torch.nn import functional as F

from exp_operator_65b import unit
from exp_operator_66_gate0 import (
    AGE_CAP,
    BANKS,
    COUNT_CAP,
    D_MAX,
    D_MIN,
    FEATURES,
    GATE_LAYER,
    HEADS,
    N_PROTOS,
    PRIOR_BETA,
    SIGMA2_FLOOR_SCALE,
    SPLIT_RATIO,
    STATE_BYTES,
    STATE_SHAPE,
    UNIQUE_LAYERS,
    WIDTH,
    ExperienceOperator66Gate0,
    smooth_norm,
)

ROUTING_MODES = ("ge2", "gate0_bug", "no_discount", "log_var")
CAUSAL_EPS = 5e-7


class ExperienceOperator66Causal(ExperienceOperator66Gate0):
    """Strictly causal O(T*D_max) bilinear reader over a single shared BF16 state tensor with selectable routing."""

    def _gate_and_proj(self, hidden, mask, *, normalized=False, dtype=None):
        calc_dtype = torch.float32 if dtype is None else dtype
        if normalized:
            norm_h = tuple(h.to(calc_dtype) for h in hidden)
        elif calc_dtype == torch.float64:
            norm_h = tuple(
                (h.double() - h.double().mean(dim=-1, keepdim=True))
                / h.double().var(dim=-1, unbiased=False, keepdim=True).add(1e-5).sqrt()
                for h in hidden
            )
        else:
            norm_h = tuple(unit(h).to(calc_dtype) for h in hidden)
        centered = tuple(h - mu.to(calc_dtype) for h, mu in zip(norm_h, self.train_mean, strict=True))
        gate_h = centered[self.gate_id]
        beta = F.softplus(
            F.linear(gate_h, self.barrier.weight.to(calc_dtype), self.barrier.bias.to(calc_dtype)).squeeze(-1)
        ) * mask.to(calc_dtype)
        sal = torch.sigmoid(
            F.linear(gate_h, self.salience.weight.to(calc_dtype), self.salience.bias.to(calc_dtype)).squeeze(-1)
        ) * mask.to(calc_dtype)
        u_list = []
        dw_list = []
        for bank, cid in zip(self.banks, self.content_ids, strict=True):
            cf = centered[cid]
            u_b = F.linear(cf, bank.basis_u.to(calc_dtype).flatten(0, 1)).unflatten(-1, (HEADS, WIDTH))
            u_list.append(u_b)
            dw_list.append(F.softplus(bank.dist_logit.to(calc_dtype)))
        u_all = torch.stack(u_list, dim=1)
        dw_all = torch.stack(dw_list, dim=0)
        return u_all, dw_all, beta, sal

    def causal_increments(self, hidden, mask, *, normalized=False, reset_log_decay=None, dtype=None):
        calc_dtype = torch.float32 if dtype is None else dtype
        u_all, dw_all, beta, sal = self._gate_and_proj(hidden, mask, normalized=normalized, dtype=calc_dtype)
        bsz, n_banks, seq_len, _, _ = u_all.shape
        device = u_all.device
        csum = torch.cat((torch.zeros(bsz, 1, device=device, dtype=calc_dtype), beta.cumsum(dim=1)), dim=1)
        if reset_log_decay is not None:
            r_dec = reset_log_decay.to(calc_dtype) * mask.to(calc_dtype)
            rcsum = torch.cat((torch.zeros(bsz, 1, device=device, dtype=calc_dtype), r_dec.cumsum(dim=1)), dim=1)
        else:
            rcsum = None

        b_inc = torch.zeros(bsz, n_banks, seq_len, HEADS, WIDTH, device=device, dtype=calc_dtype)
        m_inc = torch.zeros(bsz, n_banks, seq_len, device=device, dtype=calc_dtype)
        for idx_d, d in enumerate(range(D_MIN, D_MAX + 1)):
            if d >= seq_len:
                break
            pair_valid = (mask[:, d:] & mask[:, :-d]).to(calc_dtype)
            between = (csum[:, d:seq_len] - csum[:, 1:seq_len - d + 1]).clamp_min(0.0)
            if rcsum is not None:
                # Damp pairs crossing any soft-reset event in (t - d, t].
                cross_r = (rcsum[:, d + 1:seq_len + 1] - rcsum[:, 1:seq_len - d + 1]).clamp_min(0.0)
                between = between + cross_r
            base_aff = sal[:, d:] * sal[:, :-d] * torch.exp(-between) * pair_valid
            w_aff = base_aff[:, None, :] * dw_all[None, :, idx_d, None]
            m_inc[:, :, d:] = m_inc[:, :, d:] + w_aff
            prod = u_all[:, :, d:, :, :] * u_all[:, :, :-d, :, :]
            b_inc[:, :, d:, :, :] = b_inc[:, :, d:, :, :] + w_aff[..., None, None] * prod
        return b_inc, m_inc, beta, sal

    def causal_raw_key_full(self, hidden, mask, *, normalized=False, dtype=None):
        b_inc, m_inc, _, _ = self.causal_increments(hidden, mask, normalized=normalized, dtype=dtype)
        n_tot = b_inc.sum(dim=2)
        z_tot = m_inc.sum(dim=2)
        raw = n_tot / z_tot.clamp_min(CAUSAL_EPS)[..., None, None]
        return raw, z_tot

    def causal_span_raw_key(self, hidden, span_mask, *, normalized=False, dtype=None):
        return self.causal_raw_key_full(hidden, span_mask, normalized=normalized, dtype=dtype)

    @staticmethod
    def causal_scan_reset(b_inc, m_inc, retain=None, *, eps=CAUSAL_EPS):
        if retain is None:
            n_seq = b_inc.cumsum(dim=2)
            z_seq = m_inc.cumsum(dim=2)
            r_seq = n_seq / z_seq.clamp_min(eps)[..., None, None]
            return r_seq.permute(0, 2, 1, 3, 4).contiguous(), z_seq.permute(0, 2, 1).contiguous()
        bsz, n_banks, seq_len, heads, width = b_inc.shape
        n_cur = torch.zeros(bsz, n_banks, heads, width, device=b_inc.device, dtype=b_inc.dtype)
        z_cur = torch.zeros(bsz, n_banks, device=m_inc.device, dtype=m_inc.dtype)
        r_steps = []
        z_steps = []
        f_seq = retain.to(b_inc.dtype)
        for t in range(seq_len):
            ft = f_seq[:, t]
            n_cur = ft[:, None, None, None] * n_cur + b_inc[:, :, t]
            z_cur = ft[:, None] * z_cur + m_inc[:, :, t]
            r_steps.append(n_cur / z_cur.clamp_min(eps)[..., None, None])
            z_steps.append(z_cur)
        return torch.stack(r_steps, dim=1), torch.stack(z_steps, dim=1)

    @staticmethod
    def causal_sliding_window(b_inc, m_inc, window, *, eps=CAUSAL_EPS):
        if window <= 0:
            raise ValueError("positive window required")
        bsz, n_banks, seq_len, heads, width = b_inc.shape
        device = b_inc.device
        out_dtype = b_inc.dtype
        # Accumulate in float64 to eliminate sliding-window prefix subtraction drift.
        b64 = b_inc.double()
        m64 = m_inc.double()
        pb = torch.cat((torch.zeros(bsz, n_banks, 1, heads, width, device=device, dtype=torch.float64), b64.cumsum(dim=2)), dim=2)
        pm = torch.cat((torch.zeros(bsz, n_banks, 1, device=device, dtype=torch.float64), m64.cumsum(dim=2)), dim=2)
        hi = torch.arange(1, seq_len + 1, device=device)
        lo = (hi - window).clamp_min(0)
        n_win = pb.index_select(2, hi) - pb.index_select(2, lo)
        z_win = (pm.index_select(2, hi) - pm.index_select(2, lo)).clamp_min(0.0)
        r_win = (n_win / z_win.clamp_min(eps)[..., None, None]).to(out_dtype)
        return r_win.permute(0, 2, 1, 3, 4).contiguous(), z_win.to(out_dtype).permute(0, 2, 1).contiguous()

    def read_seq_from_single_state(
        self,
        state,
        raw_seq,
        *,
        routing_mode="no_discount",
        prior_beta=None,
        n1_align_running_mu=False,
    ):
        if routing_mode not in ROUTING_MODES:
            raise ValueError("routing mode")
        beta_val = self.prior_beta if prior_beta is None else float(prior_beta)
        with torch.autocast(state.device.type, enabled=False):
            rf = raw_seq.float()
            bsz, seq_len, _, _, _ = rf.shape
            matrix = state[:, :, :, :WIDTH, :].float()
            protos = state[:, :, :, WIDTH:WIDTH + N_PROTOS, :].float()
            crow = state[:, 0, 0, WIDTH + N_PROTOS, :].float()
            counts = crow[:, :N_PROTOS]
            sigma2 = crow[:, N_PROTOS:2 * N_PROTOS]
            run_mu = torch.stack([b.running_mu for b in self.banks], dim=0)[None].float()

            diff = rf.unsqueeze(4) - protos[:, None, :, :, :, :]
            d2 = diff.square().sum(dim=(2, 3, 5))
            used = counts > 0
            active = used.any(dim=-1)

            adj_factor = 1.0 + 1.0 / counts.clamp_min(1.0)
            sigma2_floor = SIGMA2_FLOOR_SCALE * self.running_sigma2.float()
            sigma2_eff = sigma2.clamp_min(sigma2_floor)
            tau_unbiased = d2 / (adj_factor[:, None, :] * sigma2_eff[:, None, :])
            tau_nodisc = d2 / sigma2_eff[:, None, :]
            log_n = counts.clamp_min(1.0).log()[:, None, :]

            if routing_mode == "ge2":
                ge2 = counts >= 2
                elig = torch.where(ge2.any(dim=-1, keepdim=True), ge2, used)
                slot = d2.masked_fill(~elig[:, None, :], 1e12).argmin(dim=-1)
            elif routing_mode == "gate0_bug":
                energy = tau_unbiased - beta_val * log_n
                slot = energy.masked_fill(~used[:, None, :], 1e12).argmin(dim=-1)
            elif routing_mode == "no_discount":
                energy = tau_nodisc - beta_val * log_n
                slot = energy.masked_fill(~used[:, None, :], 1e12).argmin(dim=-1)
            else:
                eff_var = adj_factor * sigma2_eff
                log_var_term = (eff_var / self.running_sigma2.float().clamp_min(1e-6)).log()[:, None, :]
                energy = tau_unbiased + log_var_term - beta_val * log_n
                slot = energy.masked_fill(~used[:, None, :], 1e12).argmin(dim=-1)

            slot_idx = slot.unsqueeze(-1)
            tau_sel_raw = tau_unbiased.gather(dim=-1, index=slot_idx).squeeze(-1)
            tau_sel = torch.where(active[:, None], tau_sel_raw, torch.zeros_like(tau_sel_raw))
            tau_min_raw = tau_unbiased.masked_fill(~used[:, None, :], 1e12).min(dim=-1).values
            tau_min = torch.where(active[:, None], tau_min_raw, torch.zeros_like(tau_min_raw))

            p_exp = protos[:, None, :, :, :, :].expand(-1, seq_len, -1, -1, -1, -1)
            g_idx = slot[:, :, None, None, None, None].expand(-1, -1, len(BANKS), HEADS, 1, WIDTH)
            sel_proto = p_exp.gather(dim=4, index=g_idx).squeeze(4)
            cos_sim = F.cosine_similarity(rf.flatten(2), sel_proto.flatten(2), dim=-1, eps=1e-6)
            cos_sel = torch.where(active[:, None], 1.0 - cos_sim, torch.zeros_like(cos_sim))

            sel_cnt = counts.gather(dim=-1, index=slot)
            if n1_align_running_mu:
                use_proto = active[:, None] & (sel_cnt >= 2.0)
            else:
                use_proto = active[:, None].expand(-1, seq_len)
            mu_read = torch.where(use_proto[:, :, None, None, None], sel_proto, run_mu[:, None, :, :, :])
            key_seq = F.normalize(rf - mu_read, dim=-1)
            readout_seq = torch.einsum("bghkv,btghk->btghv", matrix, key_seq).flatten(2)
            score_seq = self.predict(readout_seq.reshape(bsz * seq_len, FEATURES)).reshape(bsz, seq_len)
            return readout_seq, score_seq, tau_sel, cos_sel, tau_min, slot, active

    def read_raw_mode(
        self,
        state,
        raw,
        *,
        routing_mode="no_discount",
        prior_beta=None,
        n1_align_running_mu=False,
    ):
        ro, sc, ts, cs, tm, sl, act = self.read_seq_from_single_state(
            state,
            raw.unsqueeze(1),
            routing_mode=routing_mode,
            prior_beta=prior_beta,
            n1_align_running_mu=n1_align_running_mu,
        )
        return ro.squeeze(1), sc.squeeze(1), ts.squeeze(1), cs.squeeze(1), tm.squeeze(1), sl.squeeze(1), act
