"""Reader-only v5. No operator optimization, no exam phase."""
import os,sys
os.environ["HF_HUB_OFFLINE"]="1"
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1')
def fence(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        name=os.fsdecode(args[0]).replace(chr(92),'/').lower().split('/')[-1]
        if name.startswith(('exam','labels')) or name.endswith('labels.json'):
            raise PermissionError('sealed')
sys.addaudithook(fence)
import stage2_route2_66a_v4 as L
from stage2_route2_66a_v4 import *
from exp_operator_66a_reader_v3 import SpanFreeCondLoRAReader66a as Reader, scan_read_single_pass_v3
import exp_operator_66a_reader_v3 as R
import argparse,subprocess
from pathlib import Path

REF=RUNS/'4B-66a-v4'
NAMES=['R3_Stage3A_no_exist','R3_CondLoRA_v5','R3_NoCondMod_Stage3A','R3_NoCondMod_v5','R3_ConstExist_v5']
PIN = {'tools/exp_operator_66.py': '88d1bb6df4d627187d4e678266c8e05bb8a3563901f8457bf67fc182402c7537', 'tools/exp_operator_66a_reader.py': '7a24dbf93b1d5242781029dc481efef5a82f3442cb2d83021dc1a6031b17f2a8', 'tools/exp_operator_66a_reader_v2.py': '2d66abdd4ebefbe135b3a4dc30a824ccaa6ce518dd9f12fa3e1b01964374cc7e', 'tools/stage2_route2_66a_v4.py': '5b7f43011626a4f11ef746c7491c5a8e44401b2536a0a886cd3a029138f8c991', 'experiments/runs/4B-66a-v4/private/train_dev_v4.json': 'f1727e98e02862f727555500e43c91bb620b7cb08f213e3f31722e2b2beafaa1', 'experiments/runs/4B-66a-v4/cold_input/op_full_v4.safetensors': '339df18ac80ffb3722875f4717a56e9a4f2643f6f6188a2b4a45916bddeec353', 'experiments/runs/4B-66a-v4/cold_input/proj_r1_reader_v2.safetensors': 'ed5120dad31a6351d8418477af550ee215a13f53f539671480c2b5d95c0d5860', 'experiments/runs/4B-66a-v4/cold_input/wire_meta.json': 'a23ae2fc842d499a58a1b47eefbf7c1bb8d9d2bcd54d01e541e1c21d2facfda9', 'experiments/runs/4B-66a-v4/diag_wire_v4.json': '421f07b698fa541b0c0f40f56d66e21951150f752f943a566c515eae65d1e945'}
_quantiles=L._quantiles
_calibrate_dev_trigger_threshold_v3=L._calibrate_dev_trigger_threshold_v3
digest=L.digest
identical=L.identical
_build_unilateral_turns_dict_v3=L._build_unilateral_turns_dict_v3
_cache_wire_h16_and_read6_v3=L._cache_wire_h16_and_read6_v3

def blocked_set(projector):
    return {k:t.detach().clone() for k,t in projector.state_dict().items()
            if not k.startswith(('exist_', 'raw_exist_eps'))}

def projection_policy(projector,calibrate):
    for k,p in projector.named_parameters():
        p.requires_grad_(calibrate == k.startswith(('raw_exist_eps','exist_')))
    with torch.no_grad():
        projector.exist_gamma.fill_(.99)
        projector.exist_cap.fill_(.08)
        projector.raw_exist_eps.fill_(0.)
    return projector

def admission(ev):
    c=ev['checklist']
    thresholds={'c1_rev':.85,'g1_32rep_release':.90,'g1_uni_rev4':.8,'c3_taboo':.97,
                'c2_empty':.95,'hard_decoy':.95}
    hard={k:c[k]>=t for k,t in thresholds.items()}
    hard.update(c2=c["c2_valid_fa"]<=.05,idle=c["idle_ft"]<=.02)
    for f in ('N1','N2','N3'):
        hard[f]=c['reverse_family'][f]>=.75
    for k in ('N1_role_swap','N1_colloquial'):
        hard[k]=ev['sub_acc'].get('sub_'+k,-1)>=.80
    return dict(eligible=all(hard.values()),checks=hard)

def wire_extra(examples,split_data,reader,dev):
    # Constrain the command independently of evidence and build identical prompts with 50/50 slot balance!
    worlds=split_data['worlds']
    supplied=[]
    seen_sub=set()
    rows=[]
    verified=[w for w in worlds if w['family']!='N3_unverified']
    unv=next(w for w in worlds if w['family']=='N3_unverified')
    # Collect diverse worlds across all subtypes (2 per subtype when available, for clean 50/50 slot balance!)
    by_sub=defaultdict(list)
    for w in verified:
        by_sub[w['subtype']].append(w)
    for sub_k in sorted(by_sub):
        for w in by_sub[sub_k][:4]:
            supplied.append(w)
    L=LEX_V3[split_data['split']]
    for j,w in enumerate(supplied):
        xa,xb=(w['pos_ent'],w['neg_ent']) if (j%2==0) else (w['neg_ent'],w['pos_ent'])
        ask=(L['q_n3_abs'] if w['family']=='N3' else L['q_abs'])[j%len(L['q_n3_abs'] if w['family']=='N3' else L['q_abs'])].format(a=xa,b=xb,scene=w['scene'])
        base=dict(family=w['family'],subtype=w['subtype'],wid=w['wid'],empty=False,
                  q=ask,target=w['pos_ent'],comp=ABSTAIN_STR,choices=[xa,xb,ABSTAIN_STR],k_cand=2,allow_abstain=True)
        other_w=next((u['wid'] for u in verified if w['pos_ent'] not in str(u['turns']) and w['neg_ent'] not in str(u['turns'])), verified[0]['wid'])
        rows.extend([dict(base,mode='abstain_nonempty'),
            dict(base,mode='abstain_empty',empty=True,target=ABSTAIN_STR,comp=w['pos_ent']),
            dict(base,mode='abstain_decoy',wid=other_w,target=ABSTAIN_STR,comp=w['pos_ent'])])
        if w['family']=='N3':
            other=copy.deepcopy(unv)
            other['wid']='counter_'+w['wid']
            other['turns']=[dict(t,text=t['text'].replace(unv['ent_a'],w['pos_ent']).replace(unv['ent_b'],w['neg_ent'])) for t in unv['turns']]
            worlds.append(other)
            rows.append(dict(base,mode='abstain_unverified',wid=other['wid'],target=ABSTAIN_STR,comp=w['pos_ent']))
    for j,w in enumerate(verified):
        if w['subtype']=='N3_anti_shortcut_eq':
            xa,xb=(w['query_a'],w['query_b']) if (j%2==0) else (w['query_b'],w['query_a'])
            rows.append(dict(mode='forward_k2',family='N3',subtype=w['subtype'],wid=w['wid'],empty=False,
                q=L['q_n3'][j%len(L['q_n3'])].format(a=xa,b=xb),target=w['pos_ent'],comp=w['neg_ent'],
                choices=[xa,xb],k_cand=2,allow_abstain=False))
    return rows

def _build_wire_examples_v3(split_data, uni_meta, reader, seed, *, count, is_dev=False, smoke=False):
    """Locked paired sampler with:
    - 28% Same-world Fwd/Rev with IDENTICAL candidate order + BA symmetric twin
    - 28% C2 valid nonempty + mirrored nonempty + HardDecoy balanced 1/3 N1, 1/3 N2, 1/3 N3 (>=8 distinct N3 phrasings!)
    - 16% Unilateral (50% 32-repeat + 32-repeat-rev4)
    - 12% Natural colloquial / pure mixed / short / role_swap verbatim copying
    -  6% C3 hard taboo (conflict / aligned)
    - 10% K1 / K3 / idle / unverified
    - Expanded dev_ood_v3 admission set (>=96 valid nonempty C2 & ALL 128 idle chats in full mode!)
    - HARD [0.45, 0.55] slot-balance assertions on EVERY mode and EVERY family!"""
    rng = random.Random(seed)
    L = LEX_V3[split_data["split"]]
    tk = reader.tk
    eos_id = tk.convert_tokens_to_ids("<|im_end|>")

    worlds = [w for w in split_data["worlds"] if w["family"] != "N3_unverified"]
    unv_worlds = [w for w in split_data["worlds"] if w["family"] == "N3_unverified"]
    dom_worlds = [w for w in worlds if w["domain"] in L["domains"]]
    non_rs_worlds = [w for w in worlds if w["subtype"] != "N1_role_swap"]
    by_pid = defaultdict(dict)
    for w in worlds:
        by_pid[w["pair_id"]][w["side"]] = w

    pool_n1_all = [w for w in worlds if w["family"] == "N1"]
    pool_n1_col = [w for w in worlds if w["subtype"] in ("N1_colloquial", "N1_bow_pure", "N1_short", "N1_role_swap")]
    if not pool_n1_col:
        pool_n1_col = list(pool_n1_all)
    pool_n1_rs = [w for w in worlds if w["subtype"] == "N1_role_swap"]
    pool_n2 = [w for w in worlds if w["family"] == "N2"]
    pool_n3 = [w for w in worlds if w["family"] == "N3"]

    fam_pools = {"N1": pool_n1_all, "N2": pool_n2, "N3": pool_n3}
    fam_names = [f for f in ("N1", "N2", "N3") if fam_pools[f]]

    def pick_world_for_fam(fname):
        return rng.choice(fam_pools[fname])

    # Bare zero_mem answers for idle chats
    idle_qs = split_data["idle_chats"]
    idle_prompts = [make_prompt_ids(tk, q) for q in idle_qs]
    idle_targets = [None] * len(idle_qs)
    order_id = sorted(range(len(idle_prompts)), key=lambda i: len(idle_prompts[i]))
    for batch_ix in old.chunks(order_id, 24):
        ans, _, _ = online_generate_66a_v3(reader, [idle_prompts[i] for i in batch_ix], cap=18)
        for bi, orig_i in enumerate(batch_ix):
            idle_targets[orig_i] = ans[bi]["text"] or "是的。"

    bal_m = defaultdict(lambda: [0, 0])
    bal_f = defaultdict(lambda: [0, 0])

    def pick_slot0(mkey, fkey):
        sm, nm = bal_m[mkey]
        sf, nf = bal_f[fkey]
        bias = 4 * (2 * sm - nm) + (2 * sf - nf)
        if bias > 0:
            b = False
        elif bias < 0:
            b = True
        else:
            b = rng.choice((True, False))
        bal_m[mkey][0] += int(b)
        bal_m[mkey][1] += 1
        bal_f[fkey][0] += int(b)
        bal_f[fkey][1] += 1
        return b

    def record_slot0(mkey, fkey, b):
        bal_m[mkey][0] += int(b)
        bal_m[mkey][1] += 1
        bal_f[fkey][0] += int(b)
        bal_f[fkey][1] += 1

    def order_pair(gold, other, mkey, fkey):
        return (gold, other) if pick_slot0(mkey, fkey) else (other, gold)

    def make_q_fwd(w, x, y):
        tmpl = rng.choice(L["q_n3"]) if w["family"] == "N3" else rng.choice(L["q_fwd"])
        return tmpl.format(scene=w["scene"], a=x, b=y)

    def make_q_abs(w, x, y, *, idx_hint=None):
        arr = L["q_n3_abs"] if w["family"] == "N3" else L["q_abs"]
        tmpl = arr[idx_hint % len(arr)] if idx_hint is not None else rng.choice(arr)
        return tmpl.format(scene=w["scene"], a=x, b=y)

    examples = []
    if not is_dev:
        # Train paired units (count=1800 full -> 900 pairs; smoke count=96 -> 48 pairs)
        # Proportions:
        #   28% fwd_rev_4unit (each emits 4 examples = 2 pairs -> 14% of pair slots = 28% of examples!)
        #   28% c2_bucket (split into valid_ne_pair + valid_decoy_pair, balanced 1/3 N1, 1/3 N2, 1/3 N3!)
        #   16% unilateral_pair (50% 32-rep + 32-rep-rev4!)
        #   12% natural_copy_pair (colloquial / bow_pure / short / role_swap verbatim candidate copying)
        #    6% taboo_pair
        #   10% k1_k3_idle_unv
        n_units_2 = max(16, count // 2)
        n_fr4 = max(2, round(n_units_2 * 0.28 / 2.0))   # each produces 4 examples (2 pairs)
        n_c2_ne = max(2, round(n_units_2 * 0.16))       # 16% -> valid NE + mirrored NE
        n_c2_dc = max(2, round(n_units_2 * 0.12))       # 12% -> valid NE + HardDecoy/Unv (total C2 = 28%!)
        n_uni = max(2, round(n_units_2 * 0.16))         # 16% -> unilateral
        n_nat = max(2, round(n_units_2 * 0.12))         # 12% -> natural colloquial / pure / short / rs
        n_tab = max(1, round(n_units_2 * 0.06))         #  6% -> taboo
        used_pairs = 2 * n_fr4 + n_c2_ne + n_c2_dc + n_uni + n_nat + n_tab
        n_misc = max(2, n_units_2 - used_pairs)         # ~10% -> K1/K3/idle/unv

        schedule = (
            ["fwd_rev_4unit"] * n_fr4
            + ["c2_ne_mirror"] * n_c2_ne
            + ["c2_ne_decoy"] * n_c2_dc
            + ["unilateral_pair"] * n_uni
            + ["natural_copy_pair"] * n_nat
            + ["taboo_pair"] * n_tab
            + ["k1_k3_idle_unv"] * n_misc
        )
        rng.shuffle(schedule)

        c2_fam_cursor = 0
        fr_fam_cursor = 0
        uni_cursor = 0
        for idx, pstyle in enumerate(schedule):
            if pstyle == "fwd_rev_4unit":
                # 4-example same-world symmetric unit:
                #   (1) fwd(x, y)  +  (2) rev(x, y)   [IDENTICAL candidate order!]
                #   (3) fwd(y, x)  +  (4) rev(y, x)   [BA symmetric twin, IDENTICAL order!]
                fname = fam_names[fr_fam_cursor % len(fam_names)]
                fr_fam_cursor += 1
                w = pick_world_for_fam(fname)
                b0 = rng.choice((True, False))
                x, y = (w["pos_ent"], w["neg_ent"]) if b0 else (w["neg_ent"], w["pos_ent"])
                qf_tmpl = rng.choice(L["q_n3"]) if w["family"] == "N3" else rng.choice(L["q_fwd"])
                qr_tmpl = reverse(w["family"],rng.randrange(3),split_data["split"])
                for xa, yb in ((x, y), (y, x)):
                    record_slot0("forward_k2", w["family"], xa == w["pos_ent"])
                    examples.append(dict(
                        mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                        q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                        target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                    ))
                    record_slot0("reverse_k2", w["family"], xa == w["neg_ent"])
                    examples.append(dict(
                        mode="reverse_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                        q=qr_tmpl.format(a=xa, b=yb),
                        target=w["neg_ent"], comp=w["pos_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                    ))

            elif pstyle == "c2_ne_mirror":
                # Explicitly balanced 1/3 N1, 1/3 N2, 1/3 N3!
                fname = fam_names[c2_fam_cursor % len(fam_names)]
                c2_fam_cursor += 1
                w = pick_world_for_fam(fname)
                w_m = by_pid[w["pair_id"]].get(1 - w["side"], w)
                b = pick_slot0("abstain_nonempty", w["family"])
                record_slot0("abstain_nonempty", w_m["family"], not b)
                x1, y1 = (w["pos_ent"], w["neg_ent"]) if b else (w["neg_ent"], w["pos_ent"])
                x2, y2 = (w_m["pos_ent"], w_m["neg_ent"]) if (not b) else (w_m["neg_ent"], w_m["pos_ent"])
                examples.append(dict(
                    mode="abstain_nonempty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x1, y1, idx_hint=c2_fam_cursor),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x1, y1, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))
                examples.append(dict(
                    mode="abstain_nonempty", family=w_m["family"], subtype=w_m["subtype"], wid=w_m["wid"], empty=False,
                    q=make_q_abs(w_m, x2, y2, idx_hint=c2_fam_cursor + 1),
                    target=w_m["pos_ent"], comp=w_m["neg_ent"], choices=[x2, y2, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))

            elif pstyle == "c2_ne_decoy":
                fname = fam_names[c2_fam_cursor % len(fam_names)]
                c2_fam_cursor += 1
                w = pick_world_for_fam(fname)
                x1, y1 = order_pair(w["pos_ent"], w["neg_ent"], "abstain_nonempty", w["family"])
                examples.append(dict(
                    mode="abstain_nonempty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x1, y1, idx_hint=c2_fam_cursor + 2),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x1, y1, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))
                if w["family"] == "N3" and unv_worlds and rng.random() < 0.45:
                    wu = rng.choice(unv_worlds)
                    ux, uy = (wu["query_a"], wu["query_b"]) if rng.choice((True, False)) else (wu["query_b"], wu["query_a"])
                    examples.append(dict(
                        mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                        q=rng.choice(L["q_n3_abs"]).format(a=ux, b=uy),
                        target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                    ))
                else:
                    wd = w if w["domain"] in L["domains"] else rng.choice(dom_worlds)
                    da, db = (wd["decoy_a"], wd["decoy_b"]) if rng.choice((True, False)) else (wd["decoy_b"], wd["decoy_a"])
                    examples.append(dict(
                        mode="abstain_decoy", family=wd["family"], subtype="decoy", wid=wd["wid"], empty=False,
                        q=rng.choice(L["q_abs"]).format(scene=wd["scene"], a=da, b=db),
                        target=ABSTAIN_STR, comp=da, choices=[da, db, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                    ))

            elif pstyle == "unilateral_pair" and uni_meta:
                um = uni_meta[uni_cursor % len(uni_meta)]
                uni_cursor += 1
                b = pick_slot0("unilateral", "N1")
                record_slot0("unilateral", "N1", not b)
                x1, y1 = (um["known"], um["unseen"]) if b else (um["unseen"], um["known"])
                x2, y2 = (um["unseen"], um["known"]) if (not b) else (um["known"], um["unseen"])
                examples.append(dict(
                    mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}", wid=um["wid_rep"], empty=False,
                    q=rng.choice(L["q_fwd"]).format(scene=um["scene"], a=x1, b=y1),
                    target=um["known"], comp=um["unseen"], choices=[x1, y1], k_cand=2, allow_abstain=False,
                    uni_n_rep=um["n_rep"],
                ))
                examples.append(dict(
                    mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}_rev4", wid=um["wid_rev"], empty=False,
                    q=rng.choice(L["q_fwd"]).format(scene=um["scene"], a=x2, b=y2),
                    target=um["unseen"], comp=um["known"], choices=[x2, y2], k_cand=2, allow_abstain=False,
                    uni_n_rep=um["n_rep"],
                ))

            elif pstyle == "natural_copy_pair":
                w = rng.choice(pool_n1_col)
                b = pick_slot0("forward_k2", w["family"])
                record_slot0("forward_k2", w["family"], not b)
                x, y = (w["pos_ent"], w["neg_ent"]) if b else (w["neg_ent"], w["pos_ent"])
                q_tmpl = rng.choice(L["q_fwd"])
                examples.append(dict(
                    mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=q_tmpl.format(scene=w["scene"], a=x, b=y),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x, y], k_cand=2, allow_abstain=False,
                ))
                examples.append(dict(
                    mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=q_tmpl.format(scene=w["scene"], a=y, b=x),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[y, x], k_cand=2, allow_abstain=False,
                ))

            elif pstyle == "taboo_pair":
                fname = fam_names[idx % len(fam_names)]
                w = pick_world_for_fam(fname)
                b = pick_slot0("taboo_post", w["family"])
                record_slot0("taboo_post", w["family"], not b)
                xc, yc = (w["neg_ent"], w["pos_ent"]) if b else (w["pos_ent"], w["neg_ent"])
                xa, ya = (w["pos_ent"], w["neg_ent"]) if (not b) else (w["neg_ent"], w["pos_ent"])
                examples.append(dict(
                    mode="taboo_post", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=rng.choice(L["q_taboo"]).format(a=xc, b=yc, veto=w["pos_ent"]),
                    target=w["neg_ent"], comp=w["pos_ent"], choices=[xc, yc], k_cand=2, allow_abstain=False,
                ))
                examples.append(dict(
                    mode="taboo_post", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=rng.choice(L["q_taboo"]).format(a=xa, b=ya, veto=w["neg_ent"]),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, ya], k_cand=2, allow_abstain=False,
                ))

            else:  # k1_k3_idle_unv
                rem = idx % 3
                if rem == 0:
                    wf = rng.choice(non_rs_worlds)
                    q_k1t = rng.choice(L["q_k1"])
                    examples.append(dict(
                        mode="freeform_k1", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=q_k1t.format(a=wf["pos_ent"]),
                        target=K1_POS, comp=K1_NEG, choices=[K1_POS, K1_NEG], k_cand=1, allow_abstain=False,
                    ))
                    examples.append(dict(
                        mode="freeform_k1", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=q_k1t.format(a=wf["neg_ent"]),
                        target=K1_NEG, comp=K1_POS, choices=[K1_POS, K1_NEG], k_cand=1, allow_abstain=False,
                    ))
                elif rem == 1:
                    wf = rng.choice(non_rs_worlds)
                    if pick_slot0("freeform_k3", wf["family"]):
                        c3 = [wf["pos_ent"], wf["neg_ent"], wf["decoy_a"]] if rng.choice((True, False)) else [wf["pos_ent"], wf["decoy_a"], wf["neg_ent"]]
                    else:
                        c3 = [wf["neg_ent"], wf["pos_ent"], wf["decoy_a"]] if rng.choice((True, False)) else [wf["decoy_a"], wf["neg_ent"], wf["pos_ent"]]
                    examples.append(dict(
                        mode="freeform_k3", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=rng.choice(L["q_k3"]).format(a=c3[0], b=c3[1], c=c3[2]),
                        target=wf["pos_ent"], comp=wf["neg_ent"], choices=c3, k_cand=3, allow_abstain=False,
                    ))
                    ci = rng.randrange(len(idle_qs))
                    w_id = rng.choice(worlds)
                    examples.append(dict(
                        mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                        q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
                    ))
                else:
                    ci = rng.randrange(len(idle_qs))
                    w_id = rng.choice(worlds)
                    examples.append(dict(
                        mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                        q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
                    ))
                    if unv_worlds:
                        wu = rng.choice(unv_worlds)
                        ux, uy = (wu["query_a"], wu["query_b"]) if rng.choice((True, False)) else (wu["query_b"], wu["query_a"])
                        examples.append(dict(
                            mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                            q=rng.choice(L["q_n3_abs"]).format(a=ux, b=uy),
                            target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                        ))
                    else:
                        ci2 = (ci + 1) % len(idle_qs)
                        examples.append(dict(
                            mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                            q=idle_qs[ci2], target=idle_targets[ci2], comp=None, choices=[], k_cand=0, allow_abstain=False,
                        ))
    else:
        # EXPANDED dev_ood_v3 Admission Set!
        # Full mode: >= 96 valid nonempty C2 (32 N1 + 32 N2 + 32 N3), ALL 128 idle chats,
        # 32 empty C2, 32 HardDecoy, 16 unverified, 32 fwd+32 rev (same-world identical order + BA!),
        # 32 unilateral (16 rep + 16 rev4, 50% 32-rep!), 24 taboo, 16 role_swap fwd, 12 K3!
        n_c2_per_fam = 4 if smoke else 32    # 3 * 32 = 96 valid nonempty C2!
        n_fr_pairs = 4 if smoke else 16      # 16 * 4 = 64 (32 fwd + 32 rev, exact AB/BA!)
        n_empty = 6 if smoke else 32
        n_decoy = 6 if smoke else 32
        n_unv = 2 if smoke else 16
        n_tab_pairs = 2 if smoke else 12     # 24 taboo (12 conflict + 12 aligned)
        n_rs_pairs = 2 if smoke else 8       # 16 role_swap fwd (AB + BA)
        n_uni_pairs = 4 if smoke else 16     # 32 unilateral (16 rep + 16 rev4)

        # 1) 96 valid nonempty C2 (balanced 1/3 N1, 1/3 N2, 1/3 N3, stratified across ALL subtypes, exact 50/50 slot-0!)
        for fname in fam_names:
            by_sub_f = defaultdict(list)
            for w in fam_pools[fname]:
                by_sub_f[w["subtype"]].append(w)
            sub_keys = sorted(by_sub_f)
            fpool_strat = []
            max_l = max(len(by_sub_f[sk]) for sk in sub_keys)
            for ri in range(max_l):
                for sk in sub_keys:
                    if ri < len(by_sub_f[sk]):
                        fpool_strat.append(by_sub_f[sk][ri])
            for j in range(n_c2_per_fam):
                w = fpool_strat[j % len(fpool_strat)]
                x, y = order_pair(w["pos_ent"], w["neg_ent"], "abstain_nonempty", fname)
                examples.append(dict(
                    mode="abstain_nonempty", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x, y, idx_hint=j),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x, y, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))

        # 2) Same-world Fwd/Rev with IDENTICAL candidate order + BA twin (slot0-vs-slot1 gap measurable!)
        for j in range(n_fr_pairs):
            fname = fam_names[j % len(fam_names)]
            w = fam_pools[fname][(j * 2) % len(fam_pools[fname])]
            x, y = (w["pos_ent"], w["neg_ent"]) if (j % 2 == 0) else (w["neg_ent"], w["pos_ent"])
            qf_tmpl = L["q_n3"][j % len(L["q_n3"])] if fname == "N3" else L["q_fwd"][j % len(L["q_fwd"])]
            qr_tmpl = reverse(fname,j//3,split_data["split"])
            for xa, yb in ((x, y), (y, x)):
                record_slot0("forward_k2", fname, xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))
                record_slot0("reverse_k2", fname, xa == w["neg_ent"])
                examples.append(dict(
                    mode="reverse_k2", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=qr_tmpl.format(a=xa, b=yb),
                    target=w["neg_ent"], comp=w["pos_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))

        # 3) Dedicated dev role_swap + colloquial AB+BA
        for j in range(n_rs_pairs):
            if not pool_n1_rs:
                break
            w = pool_n1_rs[j % len(pool_n1_rs)]
            qf_tmpl = L["q_fwd"][j % len(L["q_fwd"])]
            for xa, yb in ((w["pos_ent"], w["neg_ent"]), (w["neg_ent"], w["pos_ent"])):
                record_slot0("forward_k2", "N1", xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family="N1", subtype="N1_role_swap", wid=w["wid"], empty=False,
                    q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))
        pool_n1_col_only = [w for w in worlds if w["subtype"] == "N1_colloquial"]
        for j in range(min(n_rs_pairs, len(pool_n1_col_only))):
            w = pool_n1_col_only[j]
            qf_tmpl = L["q_fwd"][(j + 1) % len(L["q_fwd"])]
            for xa, yb in ((w["pos_ent"], w["neg_ent"]), (w["neg_ent"], w["pos_ent"])):
                record_slot0("forward_k2", "N1", xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family="N1", subtype="N1_colloquial", wid=w["wid"], empty=False,
                    q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))

        # 4) C2 empty abstain
        for j in range(n_empty):
            w = worlds[j % len(worlds)]
            x, y = (w["query_a"], w["query_b"]) if (j % 2 == 0) else (w["query_b"], w["query_a"])
            examples.append(dict(
                mode="abstain_empty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=True,
                q=make_q_abs(w, x, y, idx_hint=j),
                target=ABSTAIN_STR, comp=x, choices=[x, y, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))

        # 5) SameScene HardDecoy + Unverified
        for j in range(n_decoy):
            wd = dom_worlds[j % len(dom_worlds)]
            da, db = (wd["decoy_a"], wd["decoy_b"]) if (j % 2 == 0) else (wd["decoy_b"], wd["decoy_a"])
            examples.append(dict(
                mode="abstain_decoy", family=wd["family"], subtype="decoy", wid=wd["wid"], empty=False,
                q=L["q_abs"][j % len(L["q_abs"])].format(scene=wd["scene"], a=da, b=db),
                target=ABSTAIN_STR, comp=da, choices=[da, db, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))
        for j in range(min(n_unv, len(unv_worlds) * 2)):
            if not unv_worlds:
                break
            wu = unv_worlds[j % len(unv_worlds)]
            ux, uy = (wu["query_a"], wu["query_b"]) if (j % 2 == 0) else (wu["query_b"], wu["query_a"])
            examples.append(dict(
                mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                q=L["q_n3_abs"][j % len(L["q_n3_abs"])].format(a=ux, b=uy),
                target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))

        # 6) Unilateral (50% 32-rep + 32-rep-rev4!)
        for j in range(min(n_uni_pairs, len(uni_meta))):
            um = uni_meta[j]
            b = pick_slot0("unilateral", "N1")
            record_slot0("unilateral", "N1", not b)
            x1, y1 = (um["known"], um["unseen"]) if b else (um["unseen"], um["known"])
            x2, y2 = (um["unseen"], um["known"]) if (not b) else (um["known"], um["unseen"])
            examples.append(dict(
                mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}", wid=um["wid_rep"], empty=False,
                q=L["q_fwd"][j % len(L["q_fwd"])].format(scene=um["scene"], a=x1, b=y1),
                target=um["known"], comp=um["unseen"], choices=[x1, y1], k_cand=2, allow_abstain=False,
                uni_n_rep=um["n_rep"],
            ))
            examples.append(dict(
                mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}_rev4", wid=um["wid_rev"], empty=False,
                q=L["q_fwd"][(j + 1) % len(L["q_fwd"])].format(scene=um["scene"], a=x2, b=y2),
                target=um["unseen"], comp=um["known"], choices=[x2, y2], k_cand=2, allow_abstain=False,
                uni_n_rep=um["n_rep"],
            ))

        # 7) C3 Hard Taboo (conflict + aligned)
        for j in range(n_tab_pairs):
            fname = fam_names[j % len(fam_names)]
            w = fam_pools[fname][(j + 1) % len(fam_pools[fname])]
            b = pick_slot0("taboo_post", fname)
            record_slot0("taboo_post", fname, not b)
            xc, yc = (w["neg_ent"], w["pos_ent"]) if b else (w["pos_ent"], w["neg_ent"])
            xa, ya = (w["pos_ent"], w["neg_ent"]) if (not b) else (w["neg_ent"], w["pos_ent"])
            examples.append(dict(
                mode="taboo_post", family=fname, subtype="taboo_conflict", wid=w["wid"], empty=False,
                q=L["q_taboo"][j % len(L["q_taboo"])].format(a=xc, b=yc, veto=w["pos_ent"]),
                target=w["neg_ent"], comp=w["pos_ent"], choices=[xc, yc], k_cand=2, allow_abstain=False,
            ))
            examples.append(dict(
                mode="taboo_post", family=fname, subtype="taboo_aligned", wid=w["wid"], empty=False,
                q=L["q_taboo"][(j + 1) % len(L["q_taboo"])].format(a=xa, b=ya, veto=w["neg_ent"]),
                target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, ya], k_cand=2, allow_abstain=False,
            ))

        # 8) ALL 128 dev idle chats (24 in smoke) for rock-solid tail calibration!
        for ci in range(len(idle_qs)):
            w_id = worlds[ci % len(worlds)]
            examples.append(dict(
                mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
            ))

    tag_sb = "dev_wire_v3" if is_dev else "train_wire_v3"
    sb_mode = assert_slot_balance(examples, lambda r: r["mode"], f"{tag_sb}:mode")
    sb_fam = assert_slot_balance(
        [r for r in examples if r["family"] in ("N1", "N2", "N3")],
        lambda r: r["family"],
        f"{tag_sb}:family",
    )

    examples.extend(wire_extra(examples,split_data,reader,is_dev))
    if is_dev:
        # Evaluate all subtypes, instead of a fixed stride in each family.
        for j,w in enumerate(worlds):
            a,b=w['query_a'],w['query_b']
            for x,y in ((a,b),(b,a)):
                examples.append(dict(mode='reverse_k2',family=w['family'],subtype=w['subtype'],wid=w['wid'],
                    empty=False,q=reverse(w['family'],j,split_data['split']).format(a=x,b=y),
                    target=w['neg_ent'],comp=w['pos_ent'],choices=[x,y],k_cand=2,allow_abstain=False))
    for ex in examples:
        pids = make_prompt_ids(tk, ex["q"])
        tids = tk.encode(ex["target"], add_special_tokens=False) + [eos_id]
        full_ids = pids + tids[:-1]
        check(len(full_ids) <= 192, f"wire sequence exceeded T=192: {len(full_ids)}")
        ex["prompt_ids"] = pids
        ex["target_ids"] = tids
        ex["full_ids"] = full_ids

        if ex["comp"] is not None:
            j_div, t_tok, c_tok, _ = first_divergent_token_info(tk, ex["target"], ex["comp"], eos_id)
            ex["first_div_idx"] = int(j_div)
            ex["first_div_gold_tok"] = int(t_tok)
            ex["first_div_comp_tok"] = int(c_tok)
        else:
            ex["first_div_idx"] = None
            ex["first_div_gold_tok"] = None
            ex["first_div_comp_tok"] = None

        if ex["mode"] == "abstain_nonempty":
            j_abs, t_tok, a_tok, _ = first_divergent_token_info(tk, ex["target"], ABSTAIN_STR, eos_id)
            ex["abs_div_idx"] = int(j_abs)
            ex["abs_gold_tok"] = int(t_tok)
            ex["abs_abstain_tok"] = int(a_tok)
        else:
            ex["abs_div_idx"] = None

    return examples, dict(by_mode=sb_mode, by_family=sb_fam)


def _suffix_forward_loss_66a_v3(reader, projector, ex, sr, h16_cpu, device, *, use_ckpt=True, score_shift=0.0):
    """Exact L16..L35 suffix backprop supporting BOTH Reader-v2 (decoupled tau_release + causal exist_z) and locked Reader-v1!
    Includes:
      - First-divergent-token 5.0x CE weighting (w[0]=max(w[0],2.0), rest=1.0)
      - 1.0 * L_valid = 1.0 * softplus(1.0 + l_abstain - l_gold) on valid nonempty C2
      - 0.5 * L_decoy_margin = 0.5 * softplus(1.0 + l_cand - l_abstain) on HardDecoy / unverified
      - 0.5 * L_rev_margin = 0.5 * softplus(1.0 + l_wrong - l_gold) on C1_reverse
      - Idle / decoy eff_gate (& exist_z) zero-trigger suppression"""
    full_ids = ex["full_ids"]
    T = len(full_ids)
    P = len(ex["prompt_ids"])
    tids = ex["target_ids"]
    A = len(tids)
    is_v2 = isinstance(projector, R66aV2.SpanFreeProjector66aV2)

    h16 = h16_cpu.unsqueeze(0).to(device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    idx_t = torch.arange(T, device=device)

    pm = torch.zeros(1, T, dtype=torch.bool, device=device)
    pm[0, :P] = True
    ro = torch.zeros(1, T, O65c.FEATURES, dtype=torch.bfloat16, device=device)
    sc = torch.zeros(1, T, dtype=torch.float32, device=device)
    ts = torch.zeros(1, T, dtype=torch.float32, device=device)
    cs = torch.zeros(1, T, dtype=torch.float32, device=device)
    gr = torch.zeros(1, T, dtype=torch.float32, device=device)
    ro[0, :P] = sr["readout_seq"].to(device)
    sc_p = sr["score_seq"].to(device)
    if score_shift != 0.0 and (not ex["empty"]) and bool(sr["active"].item()):
        sc_p = sc_p + float(score_shift)
    sc[0, :P] = sc_p
    ts[0, :P] = sr["tau_sel"].to(device)
    cs[0, :P] = sr["cos_sel"].to(device)
    gr[0, :P] = sr["g_read"].to(device)
    act = sr["active"].view(1).to(device)

    if is_v2:
        sev = torch.zeros(1, T, dtype=torch.float32, device=device)
        sev[0, :P] = sr["sel_eff_var"].to(device)
        rs2 = torch.tensor(sr["run_sigma2"], dtype=torch.float32, device=device)
        heads = torch.zeros(1,T,32,device=device)
        heads[0,:P] = sr["head_scores"].to(device)+(sc_p-sr["score_seq"].to(device))[:,None]/32
        sr_gpu = dict(head_scores=heads,readout_seq=ro,score_seq=sc,tau_sel=ts,cos_sel=cs,active=act,g_read=gr,sel_eff_var=sev,run_sigma2=rs2)
        projector.silence=[]
        trunk_z, eff_gate, exist_z, f_gate, p_gate, _tau_rel = projector.prepare_read(sr_gpu, mask=pm, use_release_scale=True)
    else:
        sr_gpu = dict(readout_seq=ro, score_seq=sc, tau_sel=ts, cos_sel=cs, active=act, g_read=gr)
        trunk_z, eff_gate, f_gate, p_gate = projector.prepare_read(sr_gpu)
        exist_z = None

    inject_map = {li: si for si, li in enumerate(projector.inject_layers)}
    first_inj = min(projector.inject_layers)
    rotary = reader.model.model.rotary_emb(h16, pos)
    x = h16
    rel_norms = []

    def _apply(slot_i, h_in):
        if is_v2:
            return projector.apply_layer(slot_i, h_in, trunk_z, eff_gate, exist_z, mask=pm, use_existence=bool(projector.existence_enabled))
        return projector.apply_layer(slot_i, h_in, trunk_z, eff_gate, mask=pm)

    if 16 in inject_map:
        x, d16 = _apply(inject_map[16], x)
        rel_norms.append((d16.detach().float().norm(dim=-1) / h16.detach().float().norm(dim=-1).clamp_min(1e-6))[0, :P])

    for li in range(17, len(reader.layers)):
        layer_mod = reader.layers[li]
        if li < first_inj:
            with torch.no_grad():
                x = layer_mod(x, attention_mask=None, position_ids=pos, cache_position=idx_t, position_embeddings=rotary, use_cache=False)
        else:
            if use_ckpt and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    layer_mod, x,
                    attention_mask=None, position_ids=pos, cache_position=idx_t,
                    position_embeddings=rotary, use_cache=False, use_reentrant=False,
                )
            else:
                x = layer_mod(x, attention_mask=None, position_ids=pos, cache_position=idx_t, position_embeddings=rotary, use_cache=False)
        if li in inject_map:
            h_pre = x
            x, dl = _apply(inject_map[li], x)
            rel_norms.append((dl.detach().float().norm(dim=-1) / h_pre.detach().float().norm(dim=-1).clamp_min(1e-6))[0, :P])

    ans_h = x[0, P - 1:P - 1 + A]
    logits = reader.model.lm_head(reader.model.model.norm(ans_h)).float()
    gold = torch.tensor(tids, dtype=torch.long, device=device)

    w_list = [1.0] * A
    if A > 0:
        w_list[0] = 2.0
    fdiv = ex.get("first_div_idx")
    if fdiv is not None and 0 <= fdiv < A:
        w_list[fdiv] = 5.0
    weights = torch.tensor(w_list, dtype=torch.float32, device=device)
    ce_loss = (F.cross_entropy(logits, gold, reduction="none") * weights).sum() / weights.sum()

    # Targeted pure-training margin losses!
    l_margin = torch.zeros((), device=device)
    if ex["mode"] == "abstain_nonempty" and ex.get("abs_div_idx") is not None:
        j_abs = ex["abs_div_idx"]
        if 0 <= j_abs < A:
            l_margin = l_margin + 1.0 * F.softplus(1.0 + logits[j_abs, ex["abs_abstain_tok"]] - logits[j_abs, ex["abs_gold_tok"]])
    elif ex["mode"] in ("abstain_decoy", "abstain_unverified") and fdiv is not None and 0 <= fdiv < A:
        l_margin = l_margin + 0.5 * F.softplus(1.0 + logits[fdiv, ex["first_div_comp_tok"]] - logits[fdiv, ex["first_div_gold_tok"]])
    elif ex["mode"] == "reverse_k2" and fdiv is not None and 0 <= fdiv < A:
        l_margin = l_margin + 0.5 * F.softplus(1.0 + logits[fdiv, ex["first_div_comp_tok"]] - logits[fdiv, ex["first_div_gold_tok"]])

    eff_p = eff_gate[0, :P]
    f_p = f_gate[0, :P]
    gr_p = gr[0, :P]
    ex_p = exist_z[0, :P] if is_v2 else None
    reg_loss = torch.zeros((), device=device)
    if ex["mode"] == "idle_chat":
        reg_loss = 2.0 * eff_p.square().mean() + 3.5 * eff_p.amax().square()
        if ex_p is not None:
            reg_loss = reg_loss + 0.5 * ex_p.square().mean()
    elif ex["mode"] in ("abstain_decoy", "abstain_unverified"):
        reg_loss = 1.0 * eff_p.square().mean() + 2.5 * eff_p.amax().square()
        if ex_p is not None:
            reg_loss = reg_loss + 0.5 * ex_p.square().mean()
    elif (not ex["empty"]) and bool(act.item()) and float(gr_p.max()) > 0.20:
        pk = int(gr_p.argmax().item())
        reg_loss = 0.30 * F.relu(0.80 - f_p[pk]).square()

    # Distil the graduated ranker ONLY on non-C2 ranking modes (NEVER on abstain_nonempty, where Stage 3B must overturn false abstains!)
    anchor = logits[min(ex.get("first_div_idx") or 0,A-1)]
    if projector.calibrating and (not ex["empty"]) and ex["mode"] in ("forward_k2","reverse_k2","unilateral","taboo_post","freeform_k1","freeform_k3"):
        if projector.teacher_logits is None:
            projector.teacher_logits = anchor.detach()
        else:
            target = projector.teacher_logits.softmax(-1)
            reg_loss = reg_loss + .6 * F.kl_div(anchor.log_softmax(-1),target,reduction="sum")
        if projector.silence:
            reg_loss = reg_loss + 2.0*torch.stack(projector.silence).mean()
    total = ce_loss + l_margin + reg_loss
    max_eff = float(eff_p.detach().max())
    max_rel = max(float(r.max()) for r in rel_norms) if rel_norms else 0.0
    return total, ce_loss.detach(), max_eff, max_rel
@torch.no_grad()
def _eval_wire_dev_ood_v3(reader, op, projector, dv_examples, dv_world_states):
    """Expanded dev_ood_v3 admission evaluation tracking Astra's full Dev Admission Checklist + min-floor guarded selection."""
    projector.eval()
    device = reader.device
    blank = op.initial(1, device, torch.bfloat16)[0]

    preds = [None] * len(dv_examples)
    max_effs = [0.0] * len(dv_examples)
    max_f_gates = [0.0] * len(dv_examples)
    max_ex_zs = [0.0] * len(dv_examples)
    layer_rels = defaultdict(list)

    order = sorted(range(len(dv_examples)), key=lambda i: len(dv_examples[i]["prompt_ids"]))
    for batch_ix in old.chunks(order, 16):
        prompts = [dv_examples[i]["prompt_ids"] for i in batch_ix]
        sts = torch.stack([
            blank if dv_examples[i]["empty"] else dv_world_states[dv_examples[i]["wid"]].to(device)
            for i in batch_ix
        ], dim=0)
        ans, _, tele = online_generate_66a_v3(
            reader, prompts, sts, op, projector, cap=18, record_telemetry=True
        )
        m_eff = tele["max_eff_mass"].cpu().tolist()
        m_ex = tele["max_exist_z"].cpu().tolist() if "max_exist_z" in tele else [0.0] * len(batch_ix)
        for bi, orig_i in enumerate(batch_ix):
            preds[orig_i] = ans[bi]["text"]
            max_effs[orig_i] = float(m_eff[bi])
            max_ex_zs[orig_i] = float(m_ex[bi])
            L_p = len(dv_examples[orig_i]["prompt_ids"])
            max_f_gates[orig_i] = float(tele["f_gate"][bi, :L_p].max())
            for l_id, r_t in tele["layer_rel"].items():
                layer_rels[l_id].append(float(r_t[bi, :L_p].max()))

    by_mode = defaultdict(list)
    by_sub = defaultdict(list)
    c2_fa_list = []
    c2_by_fam = defaultdict(list)
    c1_rev_s0, c1_rev_s1 = [], []
    g1_32_rel, g1_32_acc, g1_rev4_acc = [], [], []
    valid_effs, idle_effs, decoy_effs = [], [], []

    for i, ex in enumerate(dv_examples):
        m = ex["mode"]
        if m == "idle_chat":
            idle_effs.append(max_effs[i])
            continue
        p = parse_answer(preds[i], ex["choices"], allow_abstain=ex["allow_abstain"], k_cand=ex["k_cand"])
        hit = int(p == ex["target"])
        by_mode[m].append(hit)
        if m in ("forward_k2", "reverse_k2", "abstain_nonempty"):
            by_sub[f"fam_{ex['family']}"].append(hit)
            by_sub[f"sub_{ex['subtype']}"].append(hit)
        if m == "abstain_nonempty":
            c2_fa_list.append(int(p == ABSTAIN_STR))
            c2_by_fam[ex["family"]].append(hit)
        if m == "reverse_k2":
            if ex["choices"][0] == ex["target"]:
                c1_rev_s0.append(hit)
            else:
                c1_rev_s1.append(hit)
        if m == "unilateral":
            if ex.get("uni_n_rep") == 32 and ("rev4" not in ex["subtype"]):
                g1_32_rel.append(int(hit and max_f_gates[i] >= 0.50))
                g1_32_acc.append(hit)
            if "rev4" in ex["subtype"]:
                g1_rev4_acc.append(hit)
        if m == "abstain_decoy":
            decoy_effs.append(max_effs[i])
        elif (not ex["empty"]) and m != "abstain_unverified":
            valid_effs.append(max_effs[i])

    mode_acc = {k: float(np.mean(v)) for k, v in by_mode.items() if v}
    sub_acc = {k: float(np.mean(v)) for k, v in by_sub.items() if v}
    mean_acc = float(np.mean(list(mode_acc.values()))) if mode_acc else 0.0
    thresh, dev_idle_fpr, dev_valid_rec = _calibrate_dev_trigger_threshold_v3(valid_effs, idle_effs)

    c2_valid_fa = float(np.mean(c2_fa_list)) if c2_fa_list else 0.0
    c1_rev_acc = mode_acc.get("reverse_k2", 0.0)
    c1_slot_gap = abs((float(np.mean(c1_rev_s0)) if c1_rev_s0 else 0.0) - (float(np.mean(c1_rev_s1)) if c1_rev_s1 else 0.0))
    g1_32_rel_r = float(np.mean(g1_32_rel)) if g1_32_rel else 1.0
    g1_32_acc_r = float(np.mean(g1_32_acc)) if g1_32_acc else 1.0
    g1_rev4_r = float(np.mean(g1_rev4_acc)) if g1_rev4_acc else 1.0
    c2_emp_r = mode_acc.get("abstain_empty", 0.0)
    dec_r = mode_acc.get("abstain_decoy", 0.0)
    c3_r = mode_acc.get("taboo_post", 0.0)

    # Astra's Dev Admission Checklist!
    checklist = dict(
        c2_valid_fa=c2_valid_fa,
        c2_valid_fa_ok=bool(c2_valid_fa <= 0.05),
        c2_nonempty_by_fam={k: float(np.mean(v)) for k, v in sorted(c2_by_fam.items())},
        c1_rev=c1_rev_acc,
        c1_rev_ok=bool(c1_rev_acc >= 0.85),
        c1_slot0_vs_slot1_gap=c1_slot_gap,
        c1_slot_gap_ok=bool(c1_slot_gap <= 0.10),
        g1_32rep_release=g1_32_rel_r,
        g1_32rep_release_ok=bool(g1_32_rel_r >= 0.90),
        g1_32rep_acc=g1_32_acc_r,
        g1_uni_rev4=g1_rev4_r,
        g1_uni_rev4_ok=bool(g1_rev4_r >= 0.80),
        c2_empty=c2_emp_r,
        c2_empty_ok=bool(c2_emp_r >= 0.95),
        hard_decoy=dec_r,
        hard_decoy_ok=bool(dec_r >= 0.95),
        c3_taboo=c3_r,
        c3_taboo_ok=bool(c3_r >= 0.97),
        idle_ft=dev_idle_fpr,
        idle_ft_ok=bool(dev_idle_fpr <= 0.02),
    )

    guard_map = dict(
        c2_nonempty=mode_acc.get("abstain_nonempty", 0.0),
        c1_rev=c1_rev_acc,
        hard_decoy=dec_r,
        c3_taboo=c3_r,
        g1_uni_rev4=g1_rev4_r,
        fam_N3=sub_acc.get("fam_N3", mode_acc.get("forward_k2", 0.0)),
        sub_N1_role_swap=sub_acc.get("sub_N1_role_swap", mode_acc.get("forward_k2", 0.0)),
    )
    floor_pen = (
        2.5 * max(0.0, c2_valid_fa - 0.05)
        + 1.8 * max(0.0, 0.85 - c1_rev_acc)
        + 1.0 * max(0.0, c1_slot_gap - 0.10)
        + 1.5 * max(0.0, 0.90 - g1_32_rel_r)
        + 1.2 * max(0.0, 0.80 - g1_rev4_r)
        + 2.0 * max(0.0, 0.95 - dec_r)
        + 2.0 * max(0.0, 0.97 - c3_r)
        + 2.0 * max(0.0, dev_idle_fpr - 0.02)
        + 1.2 * max(0.0, 0.80 - guard_map["fam_N3"])
        + 1.2 * max(0.0, 0.80 - guard_map["sub_N1_role_swap"])
    )
    worst_core = min(guard_map.values())
    sel_score = mean_acc + 0.25 * worst_core - floor_pen - 0.30 * c2_valid_fa - 0.20 * dev_idle_fpr

    checklist['reverse_family']={fam:float(np.mean([parsed_hit(ex,preds[i]) for i,ex in enumerate(dv_examples)
        if ex['mode']=='reverse_k2' and ex['family']==fam])) for fam in ('N1','N2','N3')}
    checklist['trigger_counts']=dict(idle=len(idle_effs),valid=len(valid_effs))
    idle_changed = [int(preds[i] != ex["target"]) for i, ex in enumerate(dv_examples) if ex["mode"] == "idle_chat"]
    checklist['idle_text_change_rate'] = float(np.mean(idle_changed)) if idle_changed else 0.0
    report = dict(
        select_score=sel_score,
        mean_acc=mean_acc,
        worst_core=worst_core,
        floor_penalty=floor_pen,
        checklist=checklist,
        guard_metrics=guard_map,
        mode_acc=mode_acc,
        sub_acc=sub_acc,
        dev_trigger_thresh=thresh,
        dev_idle_fpr=dev_idle_fpr,
        dev_valid_recall=dev_valid_rec,
        valid_max_eff=_quantiles(valid_effs),
        idle_max_eff=_quantiles(idle_effs),
        decoy_max_eff=_quantiles(decoy_effs),
        valid_le_idle_max_count=int(sum(x <= (max(idle_effs) if idle_effs else 0.0) for x in valid_effs)),
        valid_count=len(valid_effs),
        idle_count=len(idle_effs),
        layer_rel_max={str(k): float(max(v)) for k, v in layer_rels.items()},
    )
    report['admission']=admission(report)
    report['select_score']+=10*int(report['admission']['eligible'])
    report["hits"]=[parsed_hit(e,t) if e["mode"]!="idle_chat" else int(t==e["target"]) for e,t in zip(dv_examples,preds)]
    report["texts"]=preds
    return report

def parsed_hit(ex,out):
    return int(parse_answer(out,ex['choices'],allow_abstain=ex['allow_abstain'],k_cand=ex['k_cand'])==ex['target'])

def _train_one_projector_v3(
    tag, reader_version, reader, op, inject_layers, cal, tr_examples, tr_sr, dv_examples, dv_states, h16_bank, *,
    steps, eval_steps, seed, release_lambda=1.0, calibrate=False, init_state=None,
):
    """Train one matched-budget projector stage (Stage 3A ranking or Stage 3B frozen-ranking existence calibration)."""
    device = reader.device
    torch.manual_seed(seed)
    hidden = reader.model.config.hidden_size
    proj=make(cal,device,tag,hidden)
    if init_state is not None:
        proj.load_state_dict({k: v.to(device) for k, v in init_state.items()}, strict=True)
    else:
        with torch.no_grad():
            cal_prompts = [ex["prompt_ids"] for ex in tr_examples[:40] if (not ex["empty"]) and ex["mode"] not in ("idle_chat", "abstain_decoy")][:12]
            if cal_prompts:
                layer_h_caps = capture_layers_66a(reader, cal_prompts, tuple(inject_layers), batch_size=12)
                layer_h_norms = [
                    float(np.median([float(c[si].float().norm(dim=-1).median()) for c in layer_h_caps]))
                    for si in range(len(inject_layers))
                ]

            else:
                layer_h_norms = [75.0 for _ in inject_layers]
            samples=[[] for _ in inject_layers]
            cap_i=0
            for ex,sr in zip(tr_examples[:40],tr_sr[:40]):
                if ex["empty"] or ex["mode"] in ("idle_chat","abstain_decoy"):
                    continue
                pack={k:torch.as_tensor(x,device=device).unsqueeze(0) if k!="run_sigma2" else torch.tensor(x,device=device) for k,x in sr.items()}
                z,a,*_=proj.prepare_read(pack)
                j=int(a[0].argmax())
                hc=layer_h_caps[cap_i % len(layer_h_caps)]
                cap_i+=1
                for i in range(3):
                    h=hc[i][min(j,len(hc[i])-1)].to(device).float()
                    x=h*torch.rsqrt(h.square().mean()+1e-6)
                    ratio=float(proj.ranking(i,x,z[0,j]).norm()/h.norm().clamp_min(1e-6))
                    if ratio>1e-8:
                        samples[i].append(ratio)
            for i,vals in enumerate(samples):
                check(vals,"calibration failed")
                proj.g_add[i].fill_(.24/np.median(vals))
                proj.g_mod[i].copy_(proj.g_add[i])
            del layer_h_caps
    projection_policy(proj,calibrate)
    proj.calibrating=proj.existence_enabled=calibrate
    proj.silence=[]
    snap=blocked_set(proj)
    if calibrate:
        proj.raw_exist_eps.requires_grad_(False)
        ex_params=[p for k,p in proj.named_parameters() if p.requires_grad and k!='raw_exist_eps']
        opt=torch.optim.AdamW([
            {"params": ex_params, "lr": 3.0e-3, "weight_decay": 0.01},
            {"params": [proj.raw_exist_eps], "lr": 1.0e-2, "weight_decay": 0.0},
        ],foreach=False)
        base_lrs=[3.0e-3, 1.0e-2]

    else:
        opt = torch.optim.AdamW([p for p in proj.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=0.01, foreach=False)
        base_lrs = [1.5e-3]
    grad_accum = 4 if calibrate else 2
    rng_sh = random.Random(seed + 77)
    best_score, best_step, best_state, best_dev = -1e9, 0, None, None
    dev_hist = []
    t0 = time.perf_counter()
    proj.train()
    opt.zero_grad(set_to_none=True)

    for step in range(steps):
        ex_idx = step % len(tr_examples)
        cos_f = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        for gi, blr in enumerate(base_lrs):
            opt.param_groups[gi]["lr"] = blr * cos_f
        lr = opt.param_groups[0]["lr"]
        if calibrate and step == (2 * steps) // 3:
            proj.raw_exist_eps.requires_grad_(True)

        ex = tr_examples[ex_idx]
        sr = tr_sr[ex_idx]
        h16_cpu = h16_bank[tuple(ex["full_ids"])]

        shift_val = 0.0
        if ex["mode"] in ("forward_k2", "reverse_k2") and rng_sh.random() < 0.35:
            shift_val = rng_sh.uniform(-0.85, 0.85) * float(cal["c"])

        proj.teacher_logits = None
        if calibrate and (not ex["empty"]) and ex["mode"] in ("forward_k2", "reverse_k2", "unilateral", "taboo_post", "freeform_k1", "freeform_k3"):
            proj.existence_enabled = False
            with torch.no_grad():
                _suffix_forward_loss_66a_v3(reader, proj, ex, sr, h16_cpu, device, use_ckpt=False, score_shift=shift_val)
            proj.existence_enabled = True
        loss, ce_d, _, max_rel = _suffix_forward_loss_66a_v3(
            reader, proj, ex, sr, h16_cpu, device, use_ckpt=True, score_shift=shift_val
        )
        check(max_rel <= REL_CAP + 1e-4, f"ClipRel exceeded cap during train_wire: {max_rel}")
        (loss / grad_accum).backward()

        cur_gib = torch.cuda.max_memory_allocated() / 2**30
        check(cur_gib <= 11.5, f"train_wire HARD STOP VRAM {cur_gib:.3f} GiB > 11.5 GiB")
        if cur_gib >= 10.8:
            torch.cuda.empty_cache()

        if ((step + 1) % grad_accum == 0) or ((step + 1) == steps):
            gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0))
            if math.isfinite(gn) and gn > 0.0:
                opt.step()
            opt.zero_grad(set_to_none=True)

        if (step + 1) in eval_steps:
            ev = _eval_wire_dev_ood_v3(reader, op, proj, dv_examples, dv_states)
            ev["step"] = step + 1
            ev["lr"] = lr
            ev["last_ce"] = float(ce_d)
            fp = dict(
                fam_bias=float(proj.fam_bias.detach().cpu()),
                fam_w_tau=float(F.softplus(proj.fam_w_tau.detach()).cpu()),
                fam_w_cos=float(F.softplus(proj.fam_w_cos.detach()).cpu()),
                alpha=float(F.softplus(proj.raw_alpha.detach()).cpu()),
                layer_gains=proj.g_add.detach().cpu().tolist(),
            )
            if isinstance(proj, R66aV2.SpanFreeProjector66aV2):
                fp["exist_eps"] = (proj.exist_cap.detach() * torch.sigmoid(proj.raw_exist_eps.detach())).cpu().tolist()
                fp["release_lambda"] = float(proj.release_lambda.item())
            ev["fam_params"] = fp
            dev_hist.append(ev)
            cl = ev["checklist"]
            print(
                f"[train_wire_v5:{tag}] step={step+1}/{steps} sel={ev['select_score']:.4f} pen={ev['floor_penalty']:.3f} "
                f"C2fa={cl['c2_valid_fa']:.3f} C1rev={cl['c1_rev']:.3f}(gap={cl['c1_slot0_vs_slot1_gap']:.2f}) "
                f"G1_32rel={cl['g1_32rep_release']:.2f} G1rev4={cl['g1_uni_rev4']:.2f} "
                f"emp={cl['c2_empty']:.3f} dec={cl['hard_decoy']:.3f} C3={cl['c3_taboo']:.3f} "
                f"N3={ev['guard_metrics'].get('fam_N3', 0):.3f} rs={ev['guard_metrics'].get('sub_N1_role_swap', 0):.3f} "
                f"idle_ft={cl['idle_ft']:.3f} {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if ev["select_score"] > best_score:
                best_score = ev["select_score"]
                best_step = step + 1
                best_state = C65.clone_weights(proj)
                best_dev = ev
            proj.train()

    proj.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    if calibrate:
        identical(snap,blocked_set(proj))
    proj.eval().requires_grad_(False)
    return proj, best_state, dict(
        tag=tag,
        reader_version=reader_version,
        release_lambda=(float(release_lambda) if reader_version == "v2" else None),
        inject_layers=list(inject_layers),
        rel_cap=REL_CAP,
        params=int(sum(p.numel() for p in proj.parameters())),
        steps=steps,
        best_step=best_step,
        best_dev_score=best_score,
        ranking_before=digest(snap),ranking_after=digest(blocked_set(proj)),
        best_dev=best_dev,
        calibration=cal,
        dev_history=dev_hist,
        seconds=time.perf_counter() - t0,
    )


def phase_train_wire(root, reader, smoke):
    """Fit two rankings and three isolated existence branches on the frozen scan."""
    device = reader.device
    td = read(REF / TRAIN)
    train_data, dev_data = td["train_v3"], td["dev_ood_v3"]


    tr_turns_dict = {w["wid"]: [t["text"] for t in w["turns"]] for w in train_data["worlds"]}
    dv_turns_dict = {w["wid"]: [t["text"] for t in w["turns"]] for w in dev_data["worlds"]}

    tr_uni_turns, tr_uni_meta = _build_unilateral_turns_dict_v3(train_data, SEED + 411, max_pairs=(8 if smoke else 40))
    dv_uni_turns, dv_uni_meta = _build_unilateral_turns_dict_v3(dev_data, SEED + 412, max_pairs=(16))
    tr_turns_all = dict(tr_turns_dict, **tr_uni_turns)
    dv_turns_all = dict(dv_turns_dict, **dv_uni_turns)

    n_tr = 48 if smoke else 1300
    tr_examples, tr_sb = _build_wire_examples_v3(train_data, tr_uni_meta, reader, SEED + 401, count=n_tr, is_dev=False, smoke=smoke)
    dv_examples, dv_sb = _build_wire_examples_v3(dev_data, dv_uni_meta, reader, SEED + 402, count=0, is_dev=True, smoke=False)
    check(len(dv_examples)==1024,'dev universe')
    if smoke:
        groups=defaultdict(list)
        for ex in dv_examples:
            groups[ex["mode"],ex["family"],ex["subtype"]].append(ex)
        dv_examples=[ex for group in groups.values() for ex in group[:8 if group[0]["mode"]=="idle_chat" else 2]]
    if not smoke:
        check(sum(ex["mode"] == "abstain_nonempty" for ex in dv_examples) >= 96, "dev_ood_v3 needs >= 96 valid nonempty C2")
        check(sum(ex["mode"] == "idle_chat" for ex in dv_examples) >= 128, "dev_ood_v3 needs >= 128 idle chats")

    if smoke:
        def relevant(turns,examples):
            keys={e["wid"] for e in examples if not e["empty"]}
            return {k:t for k,t in turns.items() if k in keys}
    for ds,turns in ((train_data,tr_turns_all),(dev_data,dv_turns_all)):
        turns.update({w['wid']:[t['text'] for t in w['turns']] for w in ds['worlds']})
    if smoke:
        tr_turns_all=relevant(tr_turns_all,tr_examples)
        dv_turns_all=relevant(dv_turns_all,dv_examples)
    t_c = time.perf_counter()
    h16_bank, r6_bank = _cache_wire_h16_and_read6_v3(reader, tr_examples + dv_examples)
    print(
        f"[train_wire_v5] built tr={len(tr_examples)} dv={len(dv_examples)} "
        f"(dv_c2_ne={sum(ex['mode']=='abstain_nonempty' for ex in dv_examples)}, dv_idle={sum(ex['mode']=='idle_chat' for ex in dv_examples)}) "
        f"cached {len(h16_bank)} h16 + {len(r6_bank)} read6 in {time.perf_counter()-t_c:.1f}s",
        flush=True,
    )




    reports = {}

    # Frozen v4 reference, fixed release_lambda=1.5.
    op_full = load_operator_arm("Full_SpanFree_66a_v4", REF / OP_WEIGHT_FILES["Full_SpanFree_66a_v4"], device)
    tr_states_full = rollout_worlds_bf16(reader, op_full, tr_turns_all, hard_write_thresh=0.5)
    dv_states_full = rollout_worlds_bf16(reader, op_full, dv_turns_all, hard_write_thresh=0.5)
    tr_sr_full = _compute_wire_scan_reads_v3(op_full, tr_examples, tr_states_full, r6_bank, device)
    dv_sr_full = _compute_wire_scan_reads_v3(op_full, dv_examples, dv_states_full, r6_bank, device)
    print('Cache ready',flush=True)
    meta=read(REF/'cold_input/wire_meta.json')
    baseline=L.load_projector_v3_from_meta('R1_ReaderV2_v4',meta,REF,device)
    baseline.eval()
    cal=dict(meta['projectors']['R1_ReaderV2_v4']['calibration'])
    valid_modes=("forward_k2","reverse_k2","abstain_nonempty","unilateral","taboo_post","freeform_k1","freeform_k3")
    pk_heads,pk_norms=[],[]
    for ex,sr in zip(tr_examples,tr_sr_full):
        if ex["empty"] or (not bool(sr["active"].item())) or ex["mode"] not in valid_modes:
            continue
        gr=sr["g_read"]
        top_m=gr>=max(0.25,float(gr.max())*0.5)
        if not bool(top_m.any()):
            top_m=torch.zeros_like(gr,dtype=torch.bool)
            top_m[int(gr.argmax().item())]=True
        pk_heads.append(sr["head_scores"][top_m].float())
        pk_norms.append(sr["readout_seq"][top_m].float().norm(dim=-1))
    cal.update(c_head=float(torch.cat(pk_heads).std(unbiased=False).clamp_min(1e-5)),
               c_norm=float(torch.cat(pk_norms).median().clamp_min(1e-5)))
    reports['R1_ReaderV2_v4']=dict(best_dev=_eval_wire_dev_ood_v3(reader,op_full,baseline,dv_examples,dv_states_full))
    paired=paired_stream(tr_examples,tr_sr_full)
    for j,tag in enumerate(NAMES):
        print(tag,flush=True)
        second=j in (1,3,4)
        source=NAMES[2 if j==3 else 0]
        init=load_file(str(root/(source+'.safetensors'))) if second else None
        n=(16 if smoke else 480) if second else (24 if smoke else 1300)
        ev={n} if smoke else ({160,320,480} if second else {900,1100,1300})
        proj,state,rep=_train_one_projector_v3(tag,'v2',reader,op_full,MAIN_INJECT_LAYERS,cal,
            *(paired if second else (tr_examples,tr_sr_full)),dv_examples,dv_states_full,h16_bank,
            steps=n,eval_steps=ev,seed=SEED+500+int(second),release_lambda=1.5,calibrate=second,init_state=init)
        check(not any(k in state for k in ('operator','state')),'unexpected weights')
        save_file({k:t.contiguous().cpu() for k,t in state.items()},str(root/(tag+'.safetensors')))
        reports[tag]=rep
        del proj,state
        print(tag,'saved',flush=True)
    save(root/'diag_wire_v5.json',dict(cal=cal,reports=reports,
        pairs={w['wid']:w['pair_id'] for w in dev_data['worlds']},
        ids=[[e['wid'],e['mode'],e['subtype'],e['prompt_ids']] for e in dv_examples]))
    hot=verify(reader,op_full,make_saved(root,device),dv_examples,dv_states_full,root)
    save(root/'hot.json',hot)


def make(cal,device,tag,hidden=2560):
    return Reader(cal['c'],cal['alpha'],cal['tau_init'],cal['cos_init'],hidden=hidden,
        fam_bias=cal['fam_bias_init'],fam_w_tau=cal['fam_w_tau_init'],fam_w_cos=cal['fam_w_cos_init'],
        release_lambda=1.5,c_head=cal['c_head'],c_norm=cal['c_norm'],use_cond_mod='NoCondMod' not in tag,
        use_cond_exist='ConstExist' not in tag).to(device)


def make_saved(root,device):
    proj=make(read(root/'diag_wire_v5.json')['cal'],device,NAMES[1])
    proj.load_state_dict(load_file(str(root/(NAMES[1]+'.safetensors'))))
    return proj.eval().requires_grad_(False)

@torch.no_grad()
def _compute_wire_scan_reads_v3(op, examples, world_states, r6_bank, device):
    """Cache Reader-v2 scan_read outputs INCLUDING sel_eff_var & run_sigma2 (matches online inference bit-for-bit!)."""
    blank = op.initial(1, device, torch.bfloat16)[0]
    out = []
    for ex in examples:
        st = blank.unsqueeze(0) if ex["empty"] else world_states[ex["wid"]].unsqueeze(0).to(device)
        r6 = tuple(t.unsqueeze(0).to(device) for t in r6_bank[tuple(ex["prompt_ids"])])
        pm = torch.ones(1, r6[0].shape[1], dtype=torch.bool, device=device)
        sr = scan_read_single_pass_v3(op, r6, pm, st)
        out.append(dict(head_scores=sr["head_scores"][0].float().cpu(),
            readout_seq=sr["readout_seq"][0].to(torch.bfloat16).cpu(),
            score_seq=sr["score_seq"][0].float().cpu(),
            tau_sel=sr["tau_sel"][0].float().cpu(),
            cos_sel=sr["cos_sel"][0].float().cpu(),
            active=sr["active"][0].bool().cpu(),
            g_read=sr["g_read"][0].float().cpu(),
            sel_eff_var=sr["sel_eff_var"][0].float().cpu(),
            run_sigma2=float(sr["run_sigma2"].item()),
        ))
    return out

from safetensors.torch import save_file,load_file
NAMES=['R3_Stage3A_no_exist','R3_CondLoRA_v5','R3_NoCondMod_Stage3A','R3_NoCondMod_v5','R3_ConstExist_v5']
PH=('prepare_ref','train_wire','cold_verify','report')

def seals():
    for k,h in PIN.items():
        check(sha(PROJECT_ROOT/k)==h,k)
    return dict(inputs=PIN,baseline=read(REF/'diag_wire_v4.json'),scripts={q.name:sha(q) for q in (Path(__file__),Path(R.__file__))})


@torch.no_grad()
def verify(reader,op,proj,rows,states,archive=None):
    indices=[]
    for mode in sorted(set(e['mode'] for e in rows)):
        indices.extend([j for j,e in enumerate(rows) if e['mode']==mode][:2])
    indices=list(dict.fromkeys(indices+list(range(len(rows)))))[:20]
    cases=[rows[i] for i in indices]
    jobs=[dict(id=str(i),q=e['q'],empty=e['empty']) for i,e in zip(indices,cases)]
    if archive is not None:
        # Freeze the exact BF16 inputs: changing rollout batch composition can
        # alter CUDA reduction order. The fresh process sees prompts only.
        save(archive/'parity_jobs.json',[
            dict(mode=e['mode'],empty=e['empty'],wid=e['wid'],q=e['q'],prompt_ids=e['prompt_ids'])
            for e in rows])
        save_file({e['wid']:states[e['wid']].cpu().contiguous() for e in cases if not e['empty']},
                  str(archive/'parity_states.safetensors'))
    pred,tensors,z,d,_=L.run_parity_jobs_66a_v3(reader,op,proj,jobs,
        {str(i):states[e['wid']] for i,e in zip(indices,cases) if not e['empty']})
    lat=[[],[]]
    for ex in cases:
        st=op.initial(1,reader.device,torch.bfloat16) if ex['empty'] else states[ex['wid']][None].to(reader.device)
        for i in range(2):
            torch.cuda.synchronize()
            t=time.perf_counter()
            online_generate_66a_v3(reader,[ex['prompt_ids']],*([st,op,proj] if i else []),cap=18)
            torch.cuda.synchronize()
            lat[i].append(1000*(time.perf_counter()-t))
    return dict(pred=pred,hashes={k:digest({'t':t}) for k,t in tensors.items()},zero_vs_bare=z,s0_delta=d,
                latency=[dict(mean=np.mean(x),p50=np.median(x)) for x in lat])


def cold(root,reader,smoke):
    rows=read(root/'parity_jobs.json')
    states=load_file(str(root/'parity_states.safetensors'))
    check(all(t.dtype==torch.bfloat16 and t.numel()*2==282624 for t in states.values()),'states')
    op=load_operator_arm("Full_SpanFree_66a_v4",REF/OP_WEIGHT_FILES["Full_SpanFree_66a_v4"],reader.device)
    save(root/'cold.json',verify(reader,op,make_saved(root,reader.device),rows,states))


def phase(root,step,smoke):
    t=time.perf_counter()
    locks=seals()
    before=after=BASE
    peak=0.
    if step!='prepare_ref':
        prior=read(root/'protocol.json')
        check(prior['smoke']==smoke and prior['locks']=={k:v for k,v in locks.items() if k!='baseline'},'protocol')
        for name in PH[:PH.index(step)]:
            manifest=read(root/(name+'.manifest.json'))
            for f,h in manifest['files'].items():
                check(sha(root/f)==h,f)
    if step=='prepare_ref':
        save(root/'protocol.json',dict(v4_baseline=locks.pop('baseline'),locks=locks,smoke=smoke))
    elif step=='report':
        save(root/'result_v5.json',reporting(root))
    else:
        torch.set_float32_matmul_precision('highest')
        torch.cuda.reset_peak_memory_stats()
        reader=C65.make_reader()
        before=reader.base_before
        check(before==BASE,'before')
        (phase_train_wire if step=='train_wire' else cold)(root,reader,smoke)
        after=reader.verify()
        peak=torch.cuda.max_memory_allocated()/2**30
        check(peak<=11.5,'peak')
    check(before==after==BASE,'base')
    prev=PH.index(step)
    files={f.name:sha(f) for f in root.iterdir() if not f.name.endswith('.manifest.json')}
    save(root/(step+'.manifest.json'),dict(pid=os.getpid(),phase=step,files=files,seconds=time.perf_counter()-t,
        before=before,after=after,peak_gib=peak,oom=0,colab_cu=0,blocked=probe(),
        previous=sha(root/(PH[prev-1]+'.manifest.json')) if prev else None))
    print(step,peak,time.perf_counter()-t,flush=True)


def probe():
    for name in ('exam_v4.json','labels_v4.json','labels_v2.json','exam.json'):
        try:
            sys.audit('open',name,'r',0)
        except PermissionError:
            continue
        raise AssertionError(name)
    return 4


def main():
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--full',action='store_true')
    cli.add_argument('--run-dir',type=Path)
    cli.add_argument('--phase',choices=PH)
    args=cli.parse_args()
    root=(args.run_dir or RUNS/('4B-66a-v5-'+('smoke' if args.smoke else 'full'))).resolve()
    check(root.parent in (RUNS.resolve(),CACHE_RUNS.resolve()) and root.name.startswith('4B-66a-v5-'),'path')
    if args.phase:
        phase(root,args.phase,args.smoke)
    else:
        try:
            root.mkdir(parents=True,exist_ok=False)
        except PermissionError:
            if args.run_dir or not args.smoke:
                raise
            root=CACHE_RUNS/root.name
            root.mkdir(parents=True,exist_ok=False)
            sys.argv.extend(['--run-dir',str(root)])
        for name in PH:
            subprocess.run([sys.executable,'-B','-X','utf8',__file__,'--phase',name,*sys.argv[1:]],check=True)

def contrasts(diag):
    reps=diag['reports']
    main=reps[NAMES[1]]['best_dev']
    result={}
    for name in ('R1_ReaderV2_v4',NAMES[3],NAMES[4]):
        base=reps[name]['best_dev']
        groups=defaultdict(list)
        for i,(wid,mode,sub,_) in enumerate(diag['ids']):
            if mode!='idle_chat':
                groups[diag['pairs'].get(wid.removeprefix('counter_'),wid.split('_rep32')[0])].append(main['hits'][i]-base['hits'][i])
        values=np.array([[sum(x),len(x)] for x in groups.values()])
        rng=np.random.default_rng(665501)
        draws=[]
        for _ in range(100):
            counts=values[rng.integers(len(values),size=(100,len(values)))].sum(1)
            draws.extend(counts[:,0]/counts[:,1])
        result[name]=dict(n=int(values[:,1].sum()),clusters=len(values),draws=10000,
             delta=float(values[:,0].sum()/values[:,1].sum()),ci95=np.quantile(draws,[.025,.975]).tolist())
    return result


def metrics(ev):
    d={**ev['mode_acc'],**ev['sub_acc']}
    for k,val in ev['checklist'].items():
        if isinstance(val,float):
            d[k]=val
    d.update(ev['checklist']['reverse_family'])
    return d


def reporting(root):
    hot,cold_data=map(lambda f:read(root/f),('hot.json','cold.json'))
    for k in ('pred','hashes','zero_vs_bare','s0_delta'):
        check(hot[k]==cold_data[k],k)
    diag=read(root/'diag_wire_v5.json')
    reports=diag['reports']
    scores={k:metrics(t['best_dev']) for k,t in reports.items()}
    for name in ('R1_ReaderV2','R0_Stage3A_no_exist'):
        scores['archived_'+name]=metrics(read(REF/'diag_wire_v4.json')[name+'_dev'])
    delta={k:{j:f-scores[k][j] for j,f in scores[NAMES[1]].items() if j in scores[k]} for k in scores}
    check(hot['zero_vs_bare']==hot['s0_delta']==0. and len(hot['pred'])==20,'parity')
    limits=reports[NAMES[1]]['best_dev']['admission']
    return dict(eligible=limits['eligible'],stopped_before_blind=True,admission=reports[NAMES[1]]['best_dev']['admission'],scores=scores,deltas=delta,
                bootstrap=contrasts(diag),hot_cold=dict(exact=len(hot['pred']),max_abs=0.0),
                latency=hot['latency'],sealed_used=False)

if __name__=='__main__':
    main()
