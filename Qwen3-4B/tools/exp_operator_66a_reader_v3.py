import torch
from torch import nn
import torch.nn.functional as F
import exp_operator_66a_reader_v2 as prev
from contextlib import contextmanager


def scan_read_single_pass_v3(operator, read_hidden_6, attention_mask, experience_state):
    sr = prev.scan_read_single_pass_v2(operator,read_hidden_6,attention_mask,experience_state)
    r = sr["readout_seq"]
    sr["head_scores"] = operator.axis_heads(r.float().flatten(0,1)).reshape(*r.shape[:2],32)
    return sr


class SpanFreeCondLoRAReader66a(prev.SpanFreeProjector66aV2):
    def __init__(self,*args,c_head=1.,c_norm=1.,use_cond_mod=True,use_cond_exist=True,use_fam_rescue=True,**kw):
        kw.update(exist_cap=.08,exist_init=.04,exist_gamma=.99,rel_cap=.35,inject_layers=(16,18,20))
        super().__init__(*args,**kw)
        del self.down,self.up_layers,self.layer_gains
        self.use_cond_mod = use_cond_mod
        self.use_cond_exist = use_cond_exist
        self.use_fam_rescue = use_fam_rescue
        self.register_buffer("c_head",torch.tensor(float(c_head)))
        self.register_buffer("c_norm",torch.tensor(float(c_norm)))
        self.raw_fam_rescue = nn.Parameter(torch.zeros(()))
        self.readout_proj = nn.Linear(2048,16,bias=False)
        self.content_in = nn.Linear(66,128,bias=False)
        def stack(i,o):
            return nn.ModuleList(nn.Linear(i,o,bias=False) for _ in self.inject_layers)
        self.content_out = stack(128,32)
        self.A,self.B,self.W_add = stack(self.hidden,32),stack(32,self.hidden),stack(32,self.hidden)
        self.exist_A,self.exist_B = stack(self.hidden,16),stack(16,self.hidden)
        for a in (*self.A,*self.exist_A):
            nn.init.normal_(a.weight,std=self.hidden**-.5)
        for w in (*self.B,*self.W_add):
            nn.init.normal_(w.weight,std=.02)
        for w in self.exist_B:
            nn.init.zeros_(w.weight)
        self.g_mod = nn.Parameter(torch.ones(3))
        self.g_add = nn.Parameter(torch.ones(3))
        self.existence_enabled = True
        self.calibrating = False
        self.silence = []

    def effective_gate(self,readout_seq,g_read,*args,**kwargs):
        _,f,p,tau = super().effective_gate(readout_seq,g_read,*args,**kwargs)
        g = g_read.float()
        if self.use_fam_rescue:
            g = (g + self.raw_fam_rescue.sigmoid()*f.square()*(1-g)).clamp(0,1)
        return g*f*p,f,p,tau

    def prepare_read(self,sr,mask=None,*,use_release_scale=True):
        with torch.autocast(sr["readout_seq"].device.type, enabled=False):
            r = sr["readout_seq"].float()
            s = sr["score_seq"].float()/self.c
            t = 3*(s/2).tanh()
            b = (-.5*((t.unsqueeze(-1)-self.centers)/.35).square()).exp()
            b = b/(b.norm(dim=-1,keepdim=True)+1e-6)
            val = self.readout_proj(r*torch.rsqrt(r.square().sum(-1,keepdim=True)+self.c_norm.square()))
            inputs = torch.cat(((sr["head_scores"].float()/self.c_head).tanh(),val.tanh(),b,
                                s.tanh().unsqueeze(-1),(t/3).unsqueeze(-1)),dim=-1)
            trunk = F.silu(self.content_in(inputs*sr["active"].view(-1,1,1).float()))
            a,f,p,tau = self.effective_gate(r,sr["g_read"],sr["tau_sel"],sr["cos_sel"],
                sr["active"],sr["sel_eff_var"],sr["run_sigma2"],use_release_scale=use_release_scale)
            if mask is not None:
                a = a*mask.float()
            return trunk,a,self.existence_trace(a,mask),f,p,tau

    def ranking(self,i,x,trunk):
        c = self.content_out[i](trunk).tanh()
        d = self.g_add[i]*self.W_add[i](c)
        if self.use_cond_mod:
            d = d+self.g_mod[i]*self.B[i](c*self.A[i](x))
        return d

    def layer_delta(self,slot_idx,h_l,trunk_z,eff_gate,exist_z,mask=None,*,use_existence=True):
        with torch.autocast(h_l.device.type, enabled=False):
            i = slot_idx
            h = h_l.float()
            x = h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)
            a = eff_gate.float() if mask is None else eff_gate.float()*mask.float()
            pref = a.unsqueeze(-1)*self.clip_rel(self.ranking(i,x,trunk_z),h)
            if use_existence and self.existence_enabled:
                u = self.exist_dirs[i].float()
                eps = self.exist_cap.float()*self.raw_exist_eps[i].float().sigmoid()
                hn = h.detach().norm(dim=-1,keepdim=True)
                if self.use_cond_exist:
                    d = self.exist_B[i](F.silu(self.exist_A[i](x)))+u
                    d = d*(eps*hn/d.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
                else:
                    d = eps*hn*F.normalize(u,dim=-1)
                ez = exist_z.float() if mask is None else exist_z.float()*mask.float()
                ex = ez.unsqueeze(-1)*d
                if self.training and self.calibrating:
                    rel_sq = (ex.norm(dim=-1)/hn.squeeze(-1).clamp_min(1e-6)).square()
                    w_m = (ez > 0.05).float()
                    self.silence.append((rel_sq*w_m).sum()/w_m.sum().clamp_min(1.0))
                pref = self.clip_rel(pref+ex,h)
            return pref if mask is None else pref*mask.float().unsqueeze(-1)

    def apply_layer(self, slot_idx, h_l, trunk_z, eff_gate, exist_z, mask=None, *, use_existence=True):
        """Apply delta onto layer hidden states while preserving bit-exact identity when inactive (S=0)."""
        if h_l.shape[1] == 1:
            return h_l, torch.zeros_like(h_l)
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
            sr = scan_read_single_pass_v3(operator, read_h6, mask_b, experience_state)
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
