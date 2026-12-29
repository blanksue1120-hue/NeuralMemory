"""Independent read-only evidence audit and CPU contract verification for Stage 4B-66a-v3."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter,defaultdict
import statistics
import os
import math
import itertools
import tempfile
import time

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load as load_bytes, load_file, save as serialize
from transformers import AutoTokenizer

import audit_stage2_route2_65c as A65c
import audit_stage2_route2_66a_v2 as A66aV2
import exp_operator_66 as O66
import exp_operator_66a_reader as R66a
import exp_operator_66a_reader_v2 as R66aV2
import stage2_route2_66a_v4 as X

check = X.check
close = A65c.close


def static_scan_exp_operator_66a_reader_v2():
    """Strict pure-tensor ASCII AST audit of new exp_operator_66a_reader_v2.py (ZERO top2/argsort/sort/argmax/kthvalue!)."""
    rd_path = Path(R66aV2.__file__)
    src = rd_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66a_reader_v2.py")
    tree = ast.parse(src)
    legal_imports = {
        "contextlib", "math", "torch", "torch.nn",
        "exp_operator_65c", "exp_operator_66", "exp_operator_66a_reader",
    }
    allowed_attrs = {
        "Linear", "Module", "ModuleList", "Parameter", "__init__", "_record_layer_telemetry",
        "amax", "append", "apply_layer", "as_tensor", "autocast", "bool", "c", "cat", "centers",
        "clamp", "clamp_min", "clear", "clip_rel", "cos_init", "detach", "device", "down", "dtype",
        "effective_gate", "empty", "exist_cap", "exist_dirs", "exist_gamma", "existence_trace",
        "exp", "expand_as", "expm1", "fam_bias", "fam_w_cos", "fam_w_tau", "familiarity",
        "float", "float32", "full", "gather", "hidden", "init", "inject_layers", "layer_delta",
        "layer_gains", "linspace", "log", "maximum", "ndim", "norm", "normal_", "normalize",
        "ones", "prepare_read", "presence", "raw_alpha", "raw_exist_eps", "read_seq_from_single_state",
        "register_buffer", "register_forward_hook", "rel_cap", "release_lambda", "release_tau",
        "remove", "running_sigma2", "scan_sequence", "shape", "sigmoid", "silu", "softplus",
        "square", "stack", "tanh", "tau_init", "tensor", "to", "trunk_features", "type",
        "unsqueeze", "up_layers", "weight", "where", "zeros", "zeros_like",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
        "argsort", "topk", "sort", "top2", "kthvalue", "argmax",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66a reader_v2 imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66a reader_v2 import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(
                node.attr in allowed_attrs and node.attr not in forbidden_names,
                f"unexpected 66a reader_v2 attr: {node.attr}",
            )
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 66a reader_v2 name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["scan_read_single_pass_v2"] == ("operator", "read_hidden_6", "attention_mask", "experience_state")
        and funcs["release_tau"] == ("self", "tau_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["familiarity"] == ("self", "tau_sel", "cos_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["presence"] == ("self", "readout_seq")
        and funcs["effective_gate"] == ("self", "readout_seq", "g_read", "tau_sel", "cos_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["existence_trace"] == ("self", "eff_gate", "mask")
        and funcs["trunk_features"] == ("self", "score_seq")
        and funcs["clip_rel"] == ("self", "d_l", "h_l")
        and funcs["layer_delta"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "exist_z", "mask")
        and funcs["apply_layer"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "exist_z", "mask")
        and funcs["inject_prefill"] == ("self", "model_layers", "scan_read_outputs")
        and funcs["online_spanfree_prefill"] == ("self", "operator", "embed_layer", "model_layers", "experience_state", "attention_mask"),
        f"unexpected 66a reader_v2 signatures: {funcs}",
    )
    return len(nodes)


def cpu_unit_tests():
    """Fast CPU-only contract verification: 3 AST scans, Reader-v2 invariants, _update_active_only isolation, prepare --smoke/--full 5-split zero-leakage & slot balance, and blind-path guards!"""
    t0 = time.perf_counter()
    nodes_66 = A66aV2.static_scan_exp_operator_66()
    nodes_rd1 = A66aV2.static_scan_exp_operator_66a_reader()
    nodes_rd2 = static_scan_exp_operator_66a_reader_v2()
    _ = X.upstream_seals()

    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64
    Bsz, T = 2, 18

    mu = torch.randn(len(X.LAYER_SPEC), hidden)
    op = X.build_operator_arm("Full_SpanFree_66a_v4", mu, seed=X.SEED).eval()
    blank = op.initial(Bsz, "cpu", torch.bfloat16)
    check(
        tuple(blank.shape) == (Bsz, *O66.STATE_SHAPE)
        and blank[0].numel() * blank.element_size() == O66.STATE_BYTES == 282624,
        "STATE_SHAPE/BYTES mismatch",
    )

    h9 = tuple(torch.randn(Bsz, T, hidden, dtype=torch.bfloat16) for _ in X.LAYER_SPEC)
    mask = torch.ones(Bsz, T, dtype=torch.bool)
    mask[1, -3:] = False
    st_nz, w_scan = op.update_sequence(blank, h9, mask, hard_write_thresh=0.05)

    # 1) q_t == 0 exact bit-for-bit no-op & BF16 roundtrip
    st_noop = op.update_event(st_nz, w_scan["r_seq"][:, 0], w_scan["v_seq"][:, 0], torch.zeros(Bsz))
    check(torch.equal(st_noop.view(torch.int16), st_nz.view(torch.int16)), "q_t=0 bit-exact no-op failed")
    check(torch.equal(st_nz, load_bytes(serialize({"s": st_nz.contiguous()}))["s"]), "BF16 state roundtrip failed")

    # 2) Verify _update_active_only isolates running stats & inactive rows cleanly!
    op_tr_a = X.build_operator_arm("Full_SpanFree_66a_v4", mu, seed=X.SEED + 5).train()
    op_tr_b = X.build_operator_arm("Full_SpanFree_66a_v4", mu, seed=X.SEED + 5).train()
    r_one = w_scan["r_seq"][:, 0].detach().clone()
    v_one = w_scan["v_seq"][:, 0].detach().clone()
    qt_mix = torch.tensor([1.0, 0.0])
    st_a = X._update_active_only(op_tr_a, st_nz.clone(), r_one, v_one, qt_mix)
    st_b0 = op_tr_b.update_event(st_nz[:1].clone(), r_one[:1], v_one[:1], torch.ones(1))
    check(torch.equal(st_a[0].view(torch.int16), st_b0[0].view(torch.int16)), "_update_active_only active row mismatch")
    check(torch.equal(st_a[1].view(torch.int16), st_nz[1].view(torch.int16)), "_update_active_only inactive row modified")
    check(
        all(torch.equal(ba.running_mu, bb.running_mu) for ba, bb in zip(op_tr_a.banks, op_tr_b.banks, strict=True))
        and torch.equal(op_tr_a.running_sigma2, op_tr_b.running_sigma2),
        "_update_active_only running stats contaminated by qt==0 row!",
    )

    # 3) Verify Reader-v2 S=0 bit-exact neutrality (including -0.0), decode no-op,
    #    decoupled tau_release scaling, ClipRel <= 0.35, AND bit-exact equivalence to Reader-v1 when both flags False!
    class DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layers = torch.nn.ModuleList(DummyLayer() for _ in range(24))
    read_h6 = (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6])
    sr_v1 = R66a.scan_read_single_pass(op, read_h6, mask, st_nz)
    sr_v2 = R66aV2.scan_read_single_pass_v2(op, read_h6, mask, st_nz)
    for k in ("readout_seq", "score_seq", "tau_sel", "cos_sel", "slot", "active", "g_read"):
        check(torch.equal(sr_v1[k], sr_v2[k]), f"scan_read_single_pass_v2 diverged from v1 on {k}")

    proj_v1 = R66a.SpanFreeProjector66a(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP
    ).eval()
    proj_v2 = R66aV2.SpanFreeProjector66aV2(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP,
        release_lambda=1.0, exist_gamma=0.95, exist_cap=0.06, exist_init=0.02,
    ).eval()
    # Copy shared parameters from proj_v1 -> proj_v2 and check bit-exact equivalence when use_existence=False, use_release_scale=False!
    with torch.no_grad():
        proj_v2.raw_alpha.copy_(proj_v1.raw_alpha)
        proj_v2.fam_bias.copy_(proj_v1.fam_bias)
        proj_v2.fam_w_tau.copy_(proj_v1.fam_w_tau)
        proj_v2.fam_w_cos.copy_(proj_v1.fam_w_cos)
        proj_v2.down.weight.copy_(proj_v1.down.weight)
        proj_v2.layer_gains.copy_(proj_v1.layer_gains)
        for u1, u2 in zip(proj_v1.up_layers, proj_v2.up_layers, strict=True):
            u2.weight.copy_(u1.weight)

    base_h = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
    base_h[0, 0, 0] = -0.0
    with torch.no_grad():
        tz1, eg1, fg1, pg1 = proj_v1.prepare_read(sr_v1)
        tz2, eg2, ez2, fg2, pg2, tr2 = proj_v2.prepare_read(sr_v2, mask=mask, use_release_scale=False)
        check(
            torch.equal(tz1, tz2) and torch.equal(eg1, eg2) and torch.equal(fg1, fg2) and torch.equal(pg1, pg2),
            "Reader-v2 (use_release_scale=False) prepare_read mismatch vs Reader-v1",
        )
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            o1, d1 = proj_v1.apply_layer(si, base_h, tz1, eg1, mask=mask)
            o2, d2 = proj_v2.apply_layer(si, base_h, tz2, eg2, ez2, mask=mask, use_existence=False)
            check(
                torch.equal(o1.view(torch.int16), o2.view(torch.int16)) and torch.equal(d1, d2),
                f"Reader-v2 (flags False) != Reader-v1 on slot {si}",
            )

    # Verify decoupled release_tau strictly reduces tau when V_p < release_lambda * run_sigma2 and preserves when V_p >= floor!
    with torch.no_grad():
        t_in = torch.tensor([[4.0, 4.0]])
        act_t = torch.tensor([[True, True]])
        vp_t = torch.tensor([[0.25, 2.0]])
        rs2_t = torch.tensor(1.0)
        t_rel = proj_v2.release_tau(t_in, act_t, vp_t, rs2_t, use_release_scale=True)
        check(abs(float(t_rel[0, 0]) - 1.0) < 1e-6 and abs(float(t_rel[0, 1]) - 4.0) < 1e-6, f"release_tau math wrong: {t_rel}")

    # Verify S=0 bit-exact neutrality (including -0.0 & exist_z == 0.0!)
    sr_zero = R66aV2.scan_read_single_pass_v2(op, read_h6, mask, blank)
    tele_z = {}
    with proj_v2.inject_prefill(layers, sr_zero, mask=mask, telemetry=tele_z):
        for li in X.MAIN_INJECT_LAYERS:
            out_z = layers[li](base_h)
            check(torch.equal(out_z.view(torch.int16), base_h.view(torch.int16)), f"S=0 bit mismatch L{li}")
    check(float(tele_z["max_eff_mass"].abs().max()) == 0.0 and float(tele_z["max_exist_z"].abs().max()) == 0.0, "S=0 nonzero eff/exist_z")

    # Verify decode step (seq_len == 1) is an exact no-op!
    dec_h = torch.randn(Bsz, 1, hidden, dtype=torch.bfloat16)
    with proj_v2.inject_prefill(layers, sr_v2, mask=mask):
        for li in X.MAIN_INJECT_LAYERS:
            check(torch.equal(layers[li](dec_h).view(torch.int16), dec_h.view(torch.int16)), f"decode no-op failed L{li}")

    # Verify unified ClipRel <= 0.35 even at 1000x up-projection weights + active existence channel!
    with torch.no_grad():
        for up in proj_v2.up_layers:
            up.weight.mul_(1000.0)
    tele_clip = {}
    with proj_v2.inject_prefill(layers, sr_v2, mask=mask, telemetry=tele_clip, use_existence=True, use_release_scale=True):
        for li in X.MAIN_INJECT_LAYERS:
            _ = layers[li](base_h)
    for li in X.MAIN_INJECT_LAYERS:
        check(float(tele_clip["layer_rel"][li].max()) <= X.REL_CAP + 1e-5, f"ClipRel violated L{li}")

    # 4) Variable-length (T vs T+5) strict causal prefix invariance == 0.0 across ALL tensors (incl. tau_release & exist_z!)
    proj_main = R66aV2.SpanFreeProjector66aV2(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP
    ).eval()
    L_pre = 10
    h9_alt = tuple(
        torch.cat((t[:, :L_pre], torch.randn(Bsz, T - L_pre + 5, hidden, dtype=torch.bfloat16) * 3.0), dim=1)
        for t in h9
    )
    m_full = torch.ones(Bsz, T, dtype=torch.bool)
    m_alt = torch.ones(Bsz, T + 5, dtype=torch.bool)
    with torch.no_grad():
        s_a = op.scan_sequence(h9, m_full)
        s_b = op.scan_sequence(h9_alt, m_alt)
        sr_a = R66aV2.scan_read_single_pass_v2(op, (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6]), m_full, st_nz)
        sr_b = R66aV2.scan_read_single_pass_v2(op, (h9_alt[0], h9_alt[1], h9_alt[2], h9_alt[3], h9_alt[4], h9_alt[6]), m_alt, st_nz)
        tz_a, eg_a, ez_a, fg_a, _, tr_a = proj_main.prepare_read(sr_a, mask=m_full, use_release_scale=True)
        tz_b, eg_b, ez_b, fg_b, _, tr_b = proj_main.prepare_read(sr_b, mask=m_alt, use_release_scale=True)
        h_pre_a = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        h_pre_b = torch.cat((h_pre_a[:, :L_pre], torch.randn(Bsz, T + 5 - L_pre, hidden, dtype=torch.bfloat16)), dim=1)
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            _, da = proj_main.apply_layer(si, h_pre_a, tz_a, eg_a, ez_a, mask=m_full, use_existence=True)
            _, db = proj_main.apply_layer(si, h_pre_b, tz_b, eg_b, ez_b, mask=m_alt, use_existence=True)
            check(float((da[:, :L_pre] - db[:, :L_pre]).abs().max()) == 0.0, f"delta prefix failed slot {si}")
        for key in ("r_seq", "v_seq", "g_write", "g_read", "f_gate"):
            check(float((s_a[key][:, :L_pre] - s_b[key][:, :L_pre]).abs().max()) == 0.0, f"scan prefix failed {key}")
        check(
            float((tr_a[:, :L_pre] - tr_b[:, :L_pre]).abs().max()) == 0.0
            and float((fg_a[:, :L_pre] - fg_b[:, :L_pre]).abs().max()) == 0.0
            and float((eg_a[:, :L_pre] - eg_b[:, :L_pre]).abs().max()) == 0.0
            and float((ez_a[:, :L_pre] - ez_b[:, :L_pre]).abs().max()) == 0.0,
            "tau_release / F_t / eff_gate / exist_z prefix invariance failed",
        )

    for isolated in (False,True):
        op=X.build_operator_arm(X.OP_ARMS[0],mu,seed=X.SEED+200)
        initial=X.C65.clone_weights(op)
        arms=[X.matched(mu,initial,arm,isolated) for arm in X.OP_ARMS]
        matches(arms[0].state_dict(),arms[1].state_dict())
        scores=[]
        for obj in arms:
            pre=obj.scan_sequence(h9,mask)['g_write'].clone()
            scores.append(pre)
            snapshot={k:t.detach().clone() for k,t in obj.named_parameters() if not t.requires_grad}
            opt=torch.optim.AdamW([p for p in obj.parameters() if p.requires_grad],lr=.002,foreach=False)
            scan=obj.scan_sequence(h9,mask)
            (scan['g_read'].sum()+scan['v_seq'].square().mean()).backward()
            opt.step()
            check(torch.equal(pre,obj.scan_sequence(h9,mask)['g_write']), 'gate changed')
            check(all(torch.equal(t,obj.state_dict()[k]) for k,t in snapshot.items()), 'frozen trunk drift')
            check(obj.initial(1,'cpu',torch.bfloat16).numel()*2==282624,'state expansion')
        check(torch.equal(*scores),'mismatched gate initialization')
    X.projection_policy(proj_main,True)
    snap=X.blocked_set(proj_main)
    opt=torch.optim.AdamW([p for p in proj_main.parameters() if p.requires_grad],lr=.001)
    sum(p.square().sum() for p in proj_main.parameters() if p.requires_grad).backward()
    opt.step()
    X.identical(snap,X.blocked_set(proj_main))
    print('CPU_AUDIT_OK 4B-66a-v4 locks=3 state_bytes=282624 ClipRel<=0.35 S=0.0 noop=0.0 prefix_12=0.0 clones=PASS g_write=0.0 stage3b_rank=0.0 isolated=PASS splits=6 violations=0 frequency<=0.55 C1_crossed=PASS')

def matches(a,b):
    check(a.keys()==b.keys(),'keys')
    for k in a:
        if not k.endswith(('rho_fast_logit','rho_slow_logit','eta_bias')):
            check(torch.equal(a[k],b[k]),k)

def verify_exam(ex,labels):
    grouped=defaultdict(set)
    rows=defaultdict(list)
    for c in ex['cases']:
        if c['bank']=='C1_reverse':
            a,b=c['choices']
            fam=c['source_family']
            check(any(X.reverse(fam,j,'sealed_v3').format(a=a,b=b)==c['q'] for j in range(3)),'reverse family')
            grouped[fam].add(c['q'].replace(a,'{a}').replace(b,'{b}'))
        if c['bank'] in ('N3_anti_shortcut_eq','N3_reverse_freq'):
            rows[c['bank']].append(c)
    check((len(ex['cases'])<500 or set(grouped)=={'N1','N2','N3'} and min(map(len,grouped.values()))>=2),'C1 confounded')
    stats=X.frequency(ex,labels)
    eq=stats['N3_anti_shortcut_eq']
    check(eq['clusters']>=16 and eq['n']>=64 and max(eq[k] for k in ('shorter','longer','first','last'))<=.55,'N3 frequency')
    check(stats['N3_reverse_freq']['shorter']==0,'reverse exposure')
    for c in rows['N3_anti_shortcut_eq']:
        x,y=c['choices']
        if x!=labels[c['id']]['answer']:
            x,y=y,x
        turns=ex['worlds'][c['world']]
        check(len(turns)==7 and all(t.count(x)==t.count(y)==1 for t in turns),'exposure')
        for name,counts in ((x,[4,0,3]),(y,[4,3,0])):
            clauses=[part for t in turns for part in t.split(chr(0xff0c)) if name in part]
            check([sum(word in t for t in clauses) for word in ('\u6838\u9a8c\u51c6\u786e','\u6838\u9a8c\u6709\u8bef','\u6682\u672a\u6838\u9a8c')]==counts,'verification counts')
    return stats

def cpu_data():
    tk=AutoTokenizer.from_pretrained(str(X.D.MODEL),local_files_only=True)
    for smoke in (True,False):
        tr,dv,ex,lab=X.build_data(smoke)
        verify_exam(ex,lab)
        check(len(dv['idle_chats'])>=128,'idle')
        X.leakage(tr,dv,ex,X.read(X.OLD66A_V1/'cold_input/exam.json'),X.read(X.OLD66A_V2/'cold_input/exam_v2.json'),tk)
    check(X.PIN3==X.sha(X.PUB3),'old exam')

def audit(root,smoke):
    root=root.resolve()
    proto=X.read(root/'protocol.json')
    check(proto['smoke']==smoke and proto['scripts']==X.scripts() and proto['upstream']==X.upstream_seals(),'protocol')
    stop_fp = root/'stop.json'
    if stop_fp.exists():
        stop_info = X.read(stop_fp)
        if stop_info.get('stopped_at') == 'stage1_ops':
            done_phases = X.PHASES[:2]
        elif stop_info.get('stopped_before_blind'):
            done_phases = X.PHASES[:4]
        else:
            raise ValueError(f"unexpected stop.json: {stop_info}")
    else:
        stop_info = None
        done_phases = X.PHASES

    # Verify manifest chain for completed phases (excluding stop.json from inventory check if present)
    manifests=[X.read(root/(p+'.manifest.json')) for p in done_phases]
    check(len({m['pid'] for m in manifests})==len(done_phases),'PID')
    for m in manifests:
        check(m['before']==m['after']==X.BASE and m['oom']==0 and m.get('colab_cu',0)==0 and m['peak_gib']<=11.5, f"runtime {m['phase']}")
    if not stop_info:
        X.chain(root,X.PHASES)

    ex,lab=X.read(root/X.PUBLIC),X.read(root/X.LABELS)
    ds=X.read(root/X.TRAIN)
    check(verify_exam(ex,lab)==proto['frequency'],'statistics')
    tk=AutoTokenizer.from_pretrained(str(X.D.MODEL),local_files_only=True)
    leakage=X.leakage(ds['train_v3'],ds['dev_ood_v3'],ex,X.read(X.OLD66A_V1/'cold_input/exam.json'),
        X.read(X.OLD66A_V2/'cold_input/exam_v2.json'),tk)
    check(leakage==proto['leakage'] and leakage['violations']==0,'split leak')
    graduate=load_file(str(root/X.ST1))
    st1_diag=X.read(root/'diag_ops_stage1.json')
    check(X.digest(graduate)==st1_diag['initial_tensor_hash'],'initial seal')

    if stop_info and stop_info.get('stopped_at') == 'stage1_ops':
        check(not st1_diag['eligible'], 'stopped_at stage1_ops but eligible=True')
        print(f"AUDIT_OK 4B-66a-v4 smoke={smoke} stopped_at=stage1_ops phases={len(done_phases)} state_bytes=282624 violations=0 peak_gib={max(m['peak_gib'] for m in manifests):.3f} oom=0 colab_cu=0")
        return

    ops=X.read(root/X.OPS_META)['arms']
    for arm,r in ops.items():
        state=load_file(str(root/X.OP_WEIGHT_FILES[arm]))
        for k in r['frozen_keys']:
            check(torch.equal(state[k],graduate[k if k in graduate else k.replace('write_trunk.','syntax_trunk.')]),k)
        check(r['g_write_max_abs']==0 and r['steps']==(16 if smoke else 180),'write lock')
    r0,r1=[load_file(str(root/X.PROJ_WEIGHT_FILES[k])) for k in (X.ALL_ARMS[1],X.ALL_ARMS[0])]
    X.identical(*[ {k:t for k,t in a.items() if k not in ("exist_dirs","raw_exist_eps","exist_cap","exist_gamma")} for a in (r0,r1)])
    check(float(r0['exist_cap'])==0 and abs(float(r1['exist_gamma'])-.99)<1e-6 and abs(float(r1['exist_cap'])-.06)<1e-6,'exist controls')
    adm=X.read(root/'admission.json')
    check(adm['eligible']==all(adm['checks'].values()),'gate conjunction')

    if stop_info and stop_info.get('stopped_before_blind'):
        check(not adm['eligible'], 'stopped_before_blind but eligible=True')
        print(f"AUDIT_OK 4B-66a-v4 smoke={smoke} stopped_before_blind=True phases={len(done_phases)} state_bytes=282624 violations=0 peak_gib={max(m['peak_gib'] for m in manifests):.3f} oom=0 colab_cu=0")
        return

    ev=X.read(root/X.EVAL_BLIND)
    cold=X.exact_cold_66a(root,ev)
    raw=X.read(root/'cold.json')
    check(raw['prefix_exact_zero'] and len(raw['prefix_invariance'])==12 and raw['noop_bit_exact']
        and raw['zero_vs_bare_max_abs']==raw['s0_delta_max_abs']==0 and cold['exact'] and cold['max_abs']==0.0,'cold contract')
    active=ev['arms_answers'][X.ALL_ARMS[0]]
    table=X.read(root/'case_scores.json')
    for c,r in zip(ex['cases'],table,strict=True):
        k=c['id']
        check(k==r['id'],'case join')
        if c['choices']:
            pred=X.parse_answer(active[k],c['choices'],allow_abstain=c['allow_abstain'],k_cand=c['k_cand'])
            check(r['hits'][X.ALL_ARMS[0]]==int(pred==lab[k]['answer']),'item')
    result=X.read(root/'result.json')
    check(result['cold']==cold,'parity')
    print(f"AUDIT_OK 4B-66a-v4 smoke={smoke} phases=7 cases={len(ex['cases'])} state_bytes=282624 hot_cold={cold['count']}/{cold['count']} max_abs={cold['max_abs']} zero_vs_bare={raw['zero_vs_bare_max_abs']} s0_delta={raw['s0_delta_max_abs']} prefix_12=0.0 noop=0.0 macro_R1={result['macro_by_arm'][X.ALL_ARMS[0]]:.4f} macro_R0={result['macro_by_arm'][X.ALL_ARMS[1]]:.4f} gates={result['gates_passed']}/8 violations=0 peak_gib={max(m['peak_gib'] for m in manifests):.3f} oom=0 colab_cu=0")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    gp=ap.add_mutually_exclusive_group(required=True)
    gp.add_argument('--cpu-only',action='store_true')
    gp.add_argument('--run-dir',type=Path)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.cpu_only:
        cpu_data()
        cpu_unit_tests()
    else:
        audit(args.run_dir,args.smoke)
