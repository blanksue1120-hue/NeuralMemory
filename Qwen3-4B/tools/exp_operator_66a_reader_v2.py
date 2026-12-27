"""Tensor-only 66a-v3 span-free Reader-v2: decoupled release familiarity scale and unsigned causal existence channel."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from exp_operator_65c import FEATURES, N_PROTOS, STATE_BYTES, STATE_SHAPE, WIDTH, smooth_norm
from exp_operator_66 import ExperienceOperator66, SIGMA2_FLOOR_SCALE
from exp_operator_66a_reader import (
    CONTENT_IDS_66A,
    DEFAULT_INJECT_LAYERS,
    DEFAULT_REL_CAP,
    LAYER_SPEC_66A,
    READ_CAPTURE_LAYERS,
    SYNTAX_IDS_66A,
    VALUE_IDS_66A,
)

DEFAULT_RELEASE_LAMBDA = 1.0
DEFAULT_EXIST_GAMMA = 0.95
DEFAULT_EXIST_CAP = 0.06
DEFAULT_EXIST_INIT = 0.02


def _inv_softplus(val):
    x = float(val)
    if x <= 0.0:
        raise ValueError("positive parameter required")
    return x if x >= 20.0 else (x + math.log(-math.expm1(-x)))


def _inv_sigmoid(val):
    x = float(val)
    if not (0.0 < x < 1.0):
        raise ValueError("unit interval parameter required")
    return math.log(x / (1.0 - x))


def scan_read_single_pass_v2(operator, read_hidden_6, attention_mask, experience_state):
    """Run causal scan and single-state read from strictly pre-L16 layers, also extracting selected slot effective variance."""
    zero_h = torch.zeros_like(read_hidden_6[0])
    hidden_9 = (
        read_hidden_6[0],
        read_hidden_6[1],
        read_hidden_6[2],
        read_hidden_6[3],
        read_hidden_6[4],
        zero_h,
        read_hidden_6[5],
        zero_h,
        zero_h,
    )
    mask_b = attention_mask.bool()
    scan = operator.scan_sequence(hidden_9, mask_b)
    readout_seq, score_seq, tau_sel, cos_sel, slot, active = operator.read_seq_from_single_state(
        experience_state, scan["r_seq"]
    )
    with torch.autocast(experience_state.device.type, enabled=False):
        crow = experience_state[:, 0, 0, WIDTH + N_PROTOS, :].float()
        counts = crow[:, :N_PROTOS]
        sigma2 = crow[:, N_PROTOS:2 * N_PROTOS]
        run_sigma2 = operator.running_sigma2.float().clamp_min(1e-6)
        eff_var_all = (1.0 + 1.0 / counts.clamp_min(1.0)) * sigma2.clamp_min(SIGMA2_FLOOR_SCALE * run_sigma2)
        sel_eff_var = eff_var_all.gather(dim=-1, index=slot)
        sel_eff_var = torch.where(active.bool().unsqueeze(-1), sel_eff_var, torch.zeros_like(sel_eff_var))
    return dict(
        readout_seq=readout_seq,
        score_seq=score_seq,
        tau_sel=tau_sel,
        cos_sel=cos_sel,
        slot=slot,
        active=active,
        g_read=scan["g_read"],
        r_seq=scan["r_seq"],
        f_gate=scan["f_gate"],
        sel_eff_var=sel_eff_var,
        run_sigma2=run_sigma2,
    )


class SpanFreeProjector66aV2(nn.Module):
    """Span-free bounded-RBF projector with decoupled release familiarity scale and unsigned causal existence channel."""

    def __init__(
        self,
        c,
        alpha,
        tau_init,
        cos_init,
        hidden=2560,
        *,
        inject_layers=DEFAULT_INJECT_LAYERS,
        rel_cap=DEFAULT_REL_CAP,
        fam_bias=0.0,
        fam_w_tau=1.0,
        fam_w_cos=1.0,
        release_lambda=DEFAULT_RELEASE_LAMBDA,
        exist_gamma=DEFAULT_EXIST_GAMMA,
        exist_cap=DEFAULT_EXIST_CAP,
        exist_init=DEFAULT_EXIST_INIT,
    ):
        super().__init__()
        layers = tuple(int(li) for li in inject_layers)
        if not layers or len(set(layers)) != len(layers) or any(li <= 14 for li in layers):
            raise ValueError("inject_layers")
        if not (0.0 < float(rel_cap) <= 0.5):
            raise ValueError("rel_cap")
        if float(c) <= 0.0 or float(alpha) <= 0.0 or float(fam_w_tau) <= 0.0 or float(fam_w_cos) <= 0.0:
            raise ValueError("positive parameter required")
        if float(release_lambda) <= 0.0 or not (0.0 <= float(exist_gamma) < 1.0):
            raise ValueError("release or existence hyperparameter out of bounds")
        if not (0.0 < float(exist_init) < float(exist_cap) <= float(rel_cap)):
            raise ValueError("exist_cap or exist_init out of bounds")

        self.inject_layers = layers
        self.rel_cap = float(rel_cap)
        self.hidden = int(hidden)

        self.register_buffer("c", torch.as_tensor(float(c), dtype=torch.float32))
        self.register_buffer("centers", torch.linspace(-3.0, 3.0, 16, dtype=torch.float32))
        self.register_buffer("tau_init", torch.as_tensor(float(tau_init), dtype=torch.float32))
        self.register_buffer("cos_init", torch.as_tensor(float(cos_init), dtype=torch.float32))
        self.register_buffer("release_lambda", torch.as_tensor(float(release_lambda), dtype=torch.float32))
        self.register_buffer("exist_gamma", torch.as_tensor(float(exist_gamma), dtype=torch.float32))
        self.register_buffer("exist_cap", torch.as_tensor(float(exist_cap), dtype=torch.float32))

        self.raw_alpha = nn.Parameter(torch.tensor(_inv_softplus(alpha), dtype=torch.float32))
        self.fam_bias = nn.Parameter(torch.tensor(float(fam_bias), dtype=torch.float32))
        self.fam_w_tau = nn.Parameter(torch.tensor(_inv_softplus(fam_w_tau), dtype=torch.float32))
        self.fam_w_cos = nn.Parameter(torch.tensor(_inv_softplus(fam_w_cos), dtype=torch.float32))

        self.down = nn.Linear(18, 256, bias=False)
        self.up_layers = nn.ModuleList(nn.Linear(256, self.hidden, bias=False) for _ in layers)
        for up in self.up_layers:
            nn.init.normal_(up.weight, std=0.02)
        self.layer_gains = nn.Parameter(torch.ones(len(layers), dtype=torch.float32))

        self.exist_dirs = nn.Parameter(torch.empty(len(layers), self.hidden, dtype=torch.float32))
        nn.init.normal_(self.exist_dirs, std=0.02)
        self.raw_exist_eps = nn.Parameter(
            torch.full((len(layers),), _inv_sigmoid(float(exist_init) / float(exist_cap)), dtype=torch.float32)
        )

    def release_tau(self, tau_sel, active, sel_eff_var, run_sigma2, *, use_release_scale=True):
        """Decoupled release familiarity distance flooring collapsed prototype variance at release_lambda * run_sigma2."""
        with torch.autocast(tau_sel.device.type, enabled=False):
            active_2d = active.bool()
            if active_2d.ndim < tau_sel.ndim:
                active_2d = active_2d.unsqueeze(-1).expand_as(tau_sel)
            if not use_release_scale:
                return torch.where(active_2d, tau_sel.float(), torch.zeros_like(tau_sel.float()))
            v_p = sel_eff_var.float()
            floor_v = (self.release_lambda.float() * run_sigma2.float()).clamp_min(1e-6)
            denom = torch.maximum(v_p, floor_v).clamp_min(1e-6)
            tau_rel = tau_sel.float() * (v_p / denom)
            return torch.where(active_2d, tau_rel, torch.zeros_like(tau_rel))

    def familiarity(self, tau_sel, cos_sel, active, sel_eff_var, run_sigma2, *, use_release_scale=True):
        """Unified selected-slot single-position familiarity gate with optional release scale; exact 0 when empty."""
        with torch.autocast(tau_sel.device.type, enabled=False):
            active_2d = active.bool()
            if active_2d.ndim < tau_sel.ndim:
                active_2d = active_2d.unsqueeze(-1).expand_as(tau_sel)
            tau_use = self.release_tau(
                tau_sel, active_2d, sel_eff_var, run_sigma2, use_release_scale=use_release_scale
            )
            logit = (
                self.fam_bias
                - F.softplus(self.fam_w_tau) * (tau_use - self.tau_init)
                - F.softplus(self.fam_w_cos) * (cos_sel.float() - self.cos_init)
            )
            return torch.where(active_2d, torch.sigmoid(logit), torch.zeros_like(logit)), tau_use

    def presence(self, readout_seq):
        """Zero-state presence gate; exact 0 whenever readout_seq == 0."""
        with torch.autocast(readout_seq.device.type, enabled=False):
            return torch.tanh(F.softplus(self.raw_alpha) * smooth_norm(readout_seq))

    def effective_gate(
        self, readout_seq, g_read, tau_sel, cos_sel, active, sel_eff_var, run_sigma2, *, use_release_scale=True
    ):
        """Per-position effective release mass a_t = g_read * F_t * p_t."""
        f_gate, tau_rel = self.familiarity(
            tau_sel, cos_sel, active, sel_eff_var, run_sigma2, use_release_scale=use_release_scale
        )
        p_gate = self.presence(readout_seq)
        eff = g_read.float() * f_gate * p_gate
        return eff, f_gate, p_gate, tau_rel

    def existence_trace(self, eff_gate, mask=None):
        """Strictly causal unsigned in-prefill existence trace z_t = max(gamma * z_{t-1}, a_t); exact 0 at S=0."""
        with torch.autocast(eff_gate.device.type, enabled=False):
            a = eff_gate.float()
            if mask is not None:
                a = a * mask.float()
            gamma = self.exist_gamma.float()
            bsz, seq_len = a.shape
            cur = torch.zeros(bsz, device=a.device, dtype=torch.float32)
            steps = []
            for t in range(seq_len):
                cur = torch.maximum(gamma * cur, a[:, t])
                steps.append(cur)
            z = torch.stack(steps, dim=1)
            if mask is not None:
                z = z * mask.float()
            return z

    def trunk_features(self, score_seq):
        """Strictly single-position bounded-RBF trunk (18 -> 256 -> SiLU)."""
        with torch.autocast(score_seq.device.type, enabled=False):
            s = score_seq.float() / self.c
            s_eff = 3.0 * (s / 2.0).tanh()
            b = (-0.5 * ((s_eff.unsqueeze(-1) - self.centers) / 0.35).square()).exp()
            b = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
            feat = torch.cat((b, s.tanh().unsqueeze(-1), (s_eff / 3.0).unsqueeze(-1)), dim=-1)
            return F.silu(self.down(feat))

    def clip_rel(self, d_l, h_l):
        """Hard per-token per-layer relative-norm clip bounded by rel_cap * ||h_l||."""
        with torch.autocast(d_l.device.type, enabled=False):
            h_norm = h_l.detach().float().norm(dim=-1, keepdim=True)
            d_norm = d_l.float().norm(dim=-1, keepdim=True)
            scale = torch.clamp(self.rel_cap * h_norm / (d_norm + 1e-6), max=1.0)
            return d_l.float() * scale

    def layer_delta(self, slot_idx, h_l, trunk_z, eff_gate, exist_z, mask=None, *, use_existence=True):
        """Compute preference + unsigned causal existence injection delta with unified ClipRel <= rel_cap."""
        with torch.autocast(h_l.device.type, enabled=False):
            a = eff_gate.float()
            z = exist_z.float()
            if mask is not None:
                mf = mask.float()
                a = a * mf
                z = z * mf
            raw_pref = self.layer_gains[slot_idx] * self.up_layers[slot_idx](trunk_z)
            pref_delta = a.unsqueeze(-1) * self.clip_rel(raw_pref, h_l)
            if not use_existence:
                return pref_delta
            u_dir = F.normalize(self.exist_dirs[slot_idx].float(), dim=-1)
            eps_l = self.exist_cap.float() * torch.sigmoid(self.raw_exist_eps[slot_idx].float())
            h_norm = h_l.detach().float().norm(dim=-1, keepdim=True)
            exist_delta = (eps_l * z.unsqueeze(-1) * h_norm) * u_dir
            delta = self.clip_rel(pref_delta + exist_delta, h_l)
            if mask is not None:
                delta = delta * mask.float().unsqueeze(-1)
            return delta

    def apply_layer(self, slot_idx, h_l, trunk_z, eff_gate, exist_z, mask=None, *, use_existence=True):
        """Apply delta onto layer hidden states while preserving bit-exact identity when inactive (S=0)."""
        delta = self.layer_delta(
            slot_idx, h_l, trunk_z, eff_gate, exist_z, mask=mask, use_existence=use_existence
        )
        if use_existence:
            active_pos = (eff_gate > 0.0) | (exist_z > 0.0)
        else:
            active_pos = eff_gate > 0.0
        if mask is not None:
            active_pos = active_pos & mask.bool()
        updated = (h_l.float() + delta).to(h_l.dtype)
        out = torch.where(active_pos.unsqueeze(-1), updated, h_l)
        return out, delta

    def prepare_read(self, scan_read_outputs, *, mask=None, use_release_scale=True):
        """Precompute single-position trunk, effective gate, causal existence trace, and decoupled tau_release."""
        trunk_z = self.trunk_features(scan_read_outputs["score_seq"])
        eff_gate, f_gate, p_gate, tau_rel = self.effective_gate(
            scan_read_outputs["readout_seq"],
            scan_read_outputs["g_read"],
            scan_read_outputs["tau_sel"],
            scan_read_outputs["cos_sel"],
            scan_read_outputs["active"],
            scan_read_outputs["sel_eff_var"],
            scan_read_outputs["run_sigma2"],
            use_release_scale=use_release_scale,
        )
        exist_z = self.existence_trace(eff_gate, mask=mask)
        return trunk_z, eff_gate, exist_z, f_gate, p_gate, tau_rel

    def _record_layer_telemetry(self, telemetry, layer_id, h_l, delta, cum_holder):
        h_n = h_l.detach().float().norm(dim=-1).clamp_min(1e-6)
        d_f = delta.detach().float()
        d_n = d_f.norm(dim=-1)
        rel = d_n / h_n
        telemetry["layer_rel"][layer_id] = rel
        telemetry["layer_delta_norm"][layer_id] = d_n
        telemetry["layer_h_norm"][layer_id] = h_n
        cum_holder[0] = d_f if cum_holder[0] is None else (cum_holder[0] + d_f)
        cum_holder[1] = rel if cum_holder[1] is None else (cum_holder[1] + rel)
        telemetry["cum_delta_norm"] = cum_holder[0].norm(dim=-1)
        telemetry["cum_rel_sum"] = cum_holder[1]

    @contextmanager
    def inject_prefill(
        self, model_layers, scan_read_outputs, *, mask=None, telemetry=None, use_existence=True, use_release_scale=True
    ):
        """Prefill-only (seq_len > 1) multi-layer injection hook manager with full Reader-v2 telemetry."""
        mask_b = None if mask is None else mask.bool()
        trunk_z, eff_gate, exist_z, f_gate, p_gate, tau_rel = self.prepare_read(
            scan_read_outputs, mask=mask_b, use_release_scale=use_release_scale
        )
        if telemetry is not None:
            eff_masked = eff_gate.detach().float() * (1.0 if mask_b is None else mask_b.float())
            ex_masked = exist_z.detach().float() * (1.0 if mask_b is None else mask_b.float())
            telemetry["eff_gate"] = eff_masked
            telemetry["exist_z"] = ex_masked
            telemetry["f_gate"] = f_gate.detach().float()
            telemetry["p_gate"] = p_gate.detach().float()
            telemetry["tau_release"] = tau_rel.detach().float()
            telemetry["g_read"] = scan_read_outputs["g_read"].detach().float()
            telemetry["max_eff_mass"] = eff_masked.amax(dim=-1)
            telemetry["max_exist_z"] = ex_masked.amax(dim=-1)
            telemetry["layer_rel"] = {}
            telemetry["layer_delta_norm"] = {}
            telemetry["layer_h_norm"] = {}
        cum_holder = [None, None]
        handles = []

        for slot_idx, layer_id in enumerate(self.inject_layers):
            def make_hook(s_idx, l_id):
                def hook(_module, _args, output):
                    is_tuple = isinstance(output, tuple)
                    h_l = output[0] if is_tuple else output
                    if h_l.shape[1] <= 1:
                        return output
                    new_h, delta = self.apply_layer(
                        s_idx, h_l, trunk_z, eff_gate, exist_z, mask=mask_b, use_existence=use_existence
                    )
                    if telemetry is not None:
                        self._record_layer_telemetry(telemetry, l_id, h_l, delta, cum_holder)
                    return (new_h, *output[1:]) if is_tuple else new_h
                return hook
            handles.append(model_layers[layer_id].register_forward_hook(make_hook(slot_idx, layer_id)))

        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def online_spanfree_prefill(
        self,
        operator,
        embed_layer,
        model_layers,
        experience_state,
        attention_mask,
        *,
        telemetry=None,
        use_existence=True,
        use_release_scale=True,
    ):
        """True single-pass span-free prefill hook manager taking ONLY (experience_state, attention_mask)."""
        mask_b = attention_mask.bool()
        captured = {}
        prepared = {}
        cum_holder = [None, None]
        handles = []

        def emb_hook(_module, _args, output):
            h_e = output[0] if isinstance(output, tuple) else output
            if h_e.shape[1] <= 1:
                return output
            captured[0] = h_e.detach()
            return output

        handles.append(embed_layer.register_forward_hook(emb_hook))

        for cap_slot, l_id in ((1, 0), (2, 2), (3, 4), (4, 5)):
            def make_cap(c_slot):
                def hook(_module, _args, output):
                    h_c = output[0] if isinstance(output, tuple) else output
                    if h_c.shape[1] <= 1:
                        return output
                    captured[c_slot] = h_c.detach()
                    return output
                return hook
            handles.append(model_layers[l_id].register_forward_hook(make_cap(cap_slot)))

        def l14_hook(_module, _args, output):
            h_14 = output[0] if isinstance(output, tuple) else output
            if h_14.shape[1] <= 1:
                return output
            read_h6 = (captured[0], captured[1], captured[2], captured[3], captured[4], h_14.detach())
            captured.clear()
            sr = scan_read_single_pass_v2(operator, read_h6, mask_b, experience_state)
            trunk_z, eff_gate, exist_z, f_gate, p_gate, tau_rel = self.prepare_read(
                sr, mask=mask_b, use_release_scale=use_release_scale
            )
            prepared["trunk_z"] = trunk_z
            prepared["eff_gate"] = eff_gate
            prepared["exist_z"] = exist_z
            if telemetry is not None:
                eff_masked = eff_gate.detach().float() * mask_b.float()
                ex_masked = exist_z.detach().float() * mask_b.float()
                telemetry["eff_gate"] = eff_masked
                telemetry["exist_z"] = ex_masked
                telemetry["f_gate"] = f_gate.detach().float()
                telemetry["p_gate"] = p_gate.detach().float()
                telemetry["g_read"] = sr["g_read"].detach().float()
                telemetry["score_seq"] = sr["score_seq"].detach().float()
                telemetry["tau_sel"] = sr["tau_sel"].detach().float()
                telemetry["tau_release"] = tau_rel.detach().float()
                telemetry["cos_sel"] = sr["cos_sel"].detach().float()
                telemetry["sel_eff_var"] = sr["sel_eff_var"].detach().float()
                telemetry["active"] = sr["active"].detach()
                telemetry["r_seq"] = sr["r_seq"].detach().float()
                telemetry["max_eff_mass"] = eff_masked.amax(dim=-1)
                telemetry["max_exist_z"] = ex_masked.amax(dim=-1)
                telemetry["layer_rel"] = {}
                telemetry["layer_delta_norm"] = {}
                telemetry["layer_h_norm"] = {}
            return output

        handles.append(model_layers[14].register_forward_hook(l14_hook))

        for slot_idx, layer_id in enumerate(self.inject_layers):
            def make_inj(s_idx, l_id):
                def hook(_module, _args, output):
                    is_tuple = isinstance(output, tuple)
                    h_l = output[0] if is_tuple else output
                    if h_l.shape[1] <= 1:
                        return output
                    new_h, delta = self.apply_layer(
                        s_idx,
                        h_l,
                        prepared["trunk_z"],
                        prepared["eff_gate"],
                        prepared["exist_z"],
                        mask=mask_b,
                        use_existence=use_existence,
                    )
                    if telemetry is not None:
                        self._record_layer_telemetry(telemetry, l_id, h_l, delta, cum_holder)
                    return (new_h, *output[1:]) if is_tuple else new_h
                return hook
            handles.append(model_layers[layer_id].register_forward_hook(make_inj(slot_idx, layer_id)))

        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
