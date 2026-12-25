"""Tensor-only 66a span-free reader module: bounded-RBF multi-layer projector with familiarity gate, ClipRel, and single-pass prefill hooks."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from exp_operator_65c import FEATURES, STATE_BYTES, STATE_SHAPE, smooth_norm
from exp_operator_66 import ExperienceOperator66

LAYER_SPEC_66A = ("embed", 0, 2, 4, 5, 12, 14, 16, 18)
READ_CAPTURE_LAYERS = (0, 2, 4, 5, 14)
CONTENT_IDS_66A = (0, 1, 2, 3)
SYNTAX_IDS_66A = (4, 6)
VALUE_IDS_66A = (5, 6, 7, 8)
DEFAULT_INJECT_LAYERS = (16, 18, 20)
DEFAULT_REL_CAP = 0.35


def _inv_softplus(val):
    x = float(val)
    if x <= 0.0:
        raise ValueError("positive parameter required")
    return x if x >= 20.0 else (x + math.log(-math.expm1(-x)))


def scan_read_single_pass(operator, read_hidden_6, attention_mask, experience_state):
    """Run causal scan and single-state read from strictly pre-L16 layers (embed, 0, 2, 4, 5, 14)."""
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
    )


class SpanFreeProjector66a(nn.Module):
    """Strictly single-position span-free bounded-RBF projector with familiarity gate, S=0 exact zero, and per-layer ClipRel."""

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
    ):
        super().__init__()
        layers = tuple(int(li) for li in inject_layers)
        if not layers or len(set(layers)) != len(layers) or any(li <= 14 for li in layers):
            raise ValueError("inject_layers")
        if not (0.0 < float(rel_cap) <= 0.5):
            raise ValueError("rel_cap")
        if float(c) <= 0.0 or float(alpha) <= 0.0 or float(fam_w_tau) <= 0.0 or float(fam_w_cos) <= 0.0:
            raise ValueError("positive parameter required")

        self.inject_layers = layers
        self.rel_cap = float(rel_cap)
        self.hidden = int(hidden)

        self.register_buffer("c", torch.as_tensor(float(c), dtype=torch.float32))
        self.register_buffer("centers", torch.linspace(-3.0, 3.0, 16, dtype=torch.float32))
        self.register_buffer("tau_init", torch.as_tensor(float(tau_init), dtype=torch.float32))
        self.register_buffer("cos_init", torch.as_tensor(float(cos_init), dtype=torch.float32))

        self.raw_alpha = nn.Parameter(torch.tensor(_inv_softplus(alpha), dtype=torch.float32))
        self.fam_bias = nn.Parameter(torch.tensor(float(fam_bias), dtype=torch.float32))
        self.fam_w_tau = nn.Parameter(torch.tensor(_inv_softplus(fam_w_tau), dtype=torch.float32))
        self.fam_w_cos = nn.Parameter(torch.tensor(_inv_softplus(fam_w_cos), dtype=torch.float32))

        self.down = nn.Linear(18, 256, bias=False)
        self.up_layers = nn.ModuleList(nn.Linear(256, self.hidden, bias=False) for _ in layers)
        for up in self.up_layers:
            nn.init.normal_(up.weight, std=0.02)
        self.layer_gains = nn.Parameter(torch.ones(len(layers), dtype=torch.float32))

    def familiarity(self, tau_sel, cos_sel, active):
        """Unified selected-slot single-position familiarity gate; exact 0 when state is empty."""
        with torch.autocast(tau_sel.device.type, enabled=False):
            active_2d = active.bool()
            if active_2d.ndim < tau_sel.ndim:
                active_2d = active_2d.unsqueeze(-1).expand_as(tau_sel)
            logit = (
                self.fam_bias
                - F.softplus(self.fam_w_tau) * (tau_sel.float() - self.tau_init)
                - F.softplus(self.fam_w_cos) * (cos_sel.float() - self.cos_init)
            )
            return torch.where(active_2d, torch.sigmoid(logit), torch.zeros_like(logit))

    def presence(self, readout_seq):
        """Zero-state presence gate; exact 0 whenever readout_seq == 0."""
        with torch.autocast(readout_seq.device.type, enabled=False):
            return torch.tanh(F.softplus(self.raw_alpha) * smooth_norm(readout_seq))

    def effective_gate(self, readout_seq, g_read, tau_sel, cos_sel, active):
        """Per-position effective release mass g_read * F_t * p_t."""
        f_gate = self.familiarity(tau_sel, cos_sel, active)
        p_gate = self.presence(readout_seq)
        eff = g_read.float() * f_gate * p_gate
        return eff, f_gate, p_gate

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

    def layer_delta(self, slot_idx, h_l, trunk_z, eff_gate, mask=None):
        """Compute clipped per-token per-layer injection delta; exact 0 at S=0."""
        with torch.autocast(h_l.device.type, enabled=False):
            raw_d = self.layer_gains[slot_idx] * self.up_layers[slot_idx](trunk_z)
            clipped = self.clip_rel(raw_d, h_l)
            gate = eff_gate.float()
            if mask is not None:
                gate = gate * mask.float()
            return gate.unsqueeze(-1) * clipped

    def apply_layer(self, slot_idx, h_l, trunk_z, eff_gate, mask=None):
        """Apply delta onto layer hidden states while preserving bit-exact identity when eff_gate == 0."""
        delta = self.layer_delta(slot_idx, h_l, trunk_z, eff_gate, mask=mask)
        active_pos = (eff_gate > 0.0) if mask is None else ((eff_gate > 0.0) & mask.bool())
        updated = (h_l.float() + delta).to(h_l.dtype)
        out = torch.where(active_pos.unsqueeze(-1), updated, h_l)
        return out, delta

    def prepare_read(self, scan_read_outputs):
        """Precompute single-position trunk and effective gate tensors from scan_read_outputs."""
        trunk_z = self.trunk_features(scan_read_outputs["score_seq"])
        eff_gate, f_gate, p_gate = self.effective_gate(
            scan_read_outputs["readout_seq"],
            scan_read_outputs["g_read"],
            scan_read_outputs["tau_sel"],
            scan_read_outputs["cos_sel"],
            scan_read_outputs["active"],
        )
        return trunk_z, eff_gate, f_gate, p_gate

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
    def inject_prefill(self, model_layers, scan_read_outputs, *, mask=None, telemetry=None):
        """Prefill-only (seq_len > 1) multi-layer injection hook manager with relative-norm and release-mass logging."""
        trunk_z, eff_gate, f_gate, p_gate = self.prepare_read(scan_read_outputs)
        mask_b = None if mask is None else mask.bool()
        if telemetry is not None:
            eff_masked = eff_gate.detach().float() * (1.0 if mask_b is None else mask_b.float())
            telemetry["eff_gate"] = eff_masked
            telemetry["f_gate"] = f_gate.detach().float()
            telemetry["p_gate"] = p_gate.detach().float()
            telemetry["g_read"] = scan_read_outputs["g_read"].detach().float()
            telemetry["max_eff_mass"] = eff_masked.amax(dim=-1)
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
                    new_h, delta = self.apply_layer(s_idx, h_l, trunk_z, eff_gate, mask=mask_b)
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
            sr = scan_read_single_pass(operator, read_h6, mask_b, experience_state)
            trunk_z, eff_gate, f_gate, p_gate = self.prepare_read(sr)
            prepared["trunk_z"] = trunk_z
            prepared["eff_gate"] = eff_gate
            if telemetry is not None:
                eff_masked = eff_gate.detach().float() * mask_b.float()
                telemetry["eff_gate"] = eff_masked
                telemetry["f_gate"] = f_gate.detach().float()
                telemetry["p_gate"] = p_gate.detach().float()
                telemetry["g_read"] = sr["g_read"].detach().float()
                telemetry["score_seq"] = sr["score_seq"].detach().float()
                telemetry["tau_sel"] = sr["tau_sel"].detach().float()
                telemetry["cos_sel"] = sr["cos_sel"].detach().float()
                telemetry["active"] = sr["active"].detach()
                telemetry["r_seq"] = sr["r_seq"].detach().float()
                telemetry["max_eff_mass"] = eff_masked.amax(dim=-1)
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
                        s_idx, h_l, prepared["trunk_z"], prepared["eff_gate"], mask=mask_b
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
