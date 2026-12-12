"""1.7B-09. Causal directory and per-key note / delta-state / dual readers."""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, itertools, json, os, random, re, subprocess, time
from collections import Counter, defaultdict
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import learned_80b_note_08 as W
from learned_80b_note_08 import R, S, B, U, V, D, T, L, require

EIGHT = T.RUNS / "1.7B-08-full"
P08 = {"protocol.json":"fa19600e865c88d2a18ee222eac352be5eb4f375b779a6a2498259d70d68f2fb",
       "train_summary.json":"dee36b414e4180523565cd30b2997fa3eb6f10c08f73997eca9c374bc93f8d3a",
       "write_summary.json":"0924e74323ebb350e47ec44c0de98f915fb31a59f9ca1ee03c6781c897b2734c",
       W.ADAPTER:"fdac56d8bd368233a47b4a6ff84929464d7abb547d3ce54114203b0683026ff0"}
PHASES = ("prepare","train-router","train-writer","write","cold-eval","score")
H, TRUST, ABS, OPEN = NEW = ("A1_crowded_habit","A1_crowded_trust","A1_absent_slot","A1_open_multi")
MISS, AMB, DEFAULT = "MISSING","AMBIGUOUS","默认"
A1_NAMES = ("骆珊 俞珂 何蔚 卓恬 程枫 殷骏 乔筱 秦霁 叶琛 蒋芷 郑珩 许畅 游昕 章蕊 董霄 冯瑛 "
            "罗珏 袁歆 邢瑶 顾衡 邓玥 宋骅 靳辰 田芊 赖青 钟颖 万澄 武琳 姜祺 温妍 "
            "傅煜 邵恺 纪珊 焦霖 牛珺 阮菁 江珩 任霄").split()
SITES = ("航校时期 茶园时期 书局时期 牧区时期","外派初期 轮岗阶段 返聘阶段 调任后期",
         "北站值班 南厂巡检 东港驻点 西站夜勤","船厂学员 山庄管家 农场领班 旅店管事",
         "寒假集训 暑期驻训 春日拉练 秋日演习","矿区驻守 林区驻守 海岛驻守 高原驻守")
EXOTIC = ("缆绳编法 平编 斜编 圆编","展架形制 拱架 桁架 悬架","印泥色号 胭脂红 枣红 珊瑚红",
          "窗帘褶型 蝶褶 波浪褶 铅笔褶","门牌字体 行楷 魏碑 宋体","包装衬料 木丝 软木 绒布",
          "凉亭屋面 青瓦 草顶 玻璃顶","信封纸种 牛皮纸 宣纸 铜版纸")
F_H = "【{s}】{n}的{a}一栏固定登记为{v}。"
F_T = "【{s}】{n}的第{j}份简报经逐项核查，结论为{v}。"
F_O = "在{s}这段经历里，{n}指定的{a}是{v}。"
F_A = "单列{s}这一档，{n}的{a}长期安排为{v}。"


def query(text, gold, key, shape, **kw):
    return dict(question=text, gold=gold, key=key, shape=shape, **kw)


def arena():
    rows, rng, names = [], random.Random(170903), iter(A1_NAMES)
    for bank, pairs in zip(NEW,(6,12,12,8)):
        for pair in range(pairs):
            n = next(names)
            scopes = rng.sample(SITES[pair%6].split(),4)
            keys = scopes[:2 if bank==TRUST else 3]
            topics = rng.sample(list(S.TOPICS),6)
            values = {a:rng.sample(S.TOPICS[a].split(),6) for a in topics}
            exotic,*opts = EXOTIC[pair%8].split()
            for side in range(2):
                turns, writes, qs, meta = [],[],[],[]
                def add(form, k, a, v, j=0):
                    turns.append(form.format(s=k,n=n,a=a,v=v,j=j))
                    writes.append(k)
                    meta.append(dict(name=n,scope=k,attr=a,value=v,form=form,text=turns[-1]))
                for i,k in enumerate(keys):
                    if bank == TRUST:
                        good = i==side
                        for j in range(4):
                            add(F_T,k,"反馈","完全准确，真实可靠" if good else "严重失实，纯属虚报",j+1)
                        qs.append(query(f"只统计【{k}】的核查，忽略其他分组。\n"+S.query_for("trust",f"【{k}】{n}",None),"采信" if good else "核实",k,"opposite"))
                    elif bank == OPEN:
                        v = opts[(pair+i+side)%3]
                        add(F_O,k,exotic,v)
                        qs.append(query(f"限定在{k}，{n}所指定的{exotic}是哪种？仅答名称。",v,k,"open"))
                    else:
                        for j,a in enumerate(topics[:6 if bank==H else 2]):
                            v = values[a][i+side*3]
                            add(F_H if bank==H else F_A,k,a,v)
                            if bank==H and j in (0,5) or bank==ABS and j==1 and i==pair%3:
                                qs.append(query(S.query_for("habit",f"【{k}】{n}",a),v,k,
                                                ("early" if j==0 else "latest") if bank==H else "present"))
                if bank==ABS:
                    qs.append(query(S.query_for("habit",f"【{scopes[3]}】{n}",topics[1]),None,MISS,"absent"))
                rows.append(dict(bank=bank,pair=pair,side=side,turns=turns,writes=writes,questions=qs,meta=meta))
    return rows


def full_items(rows):
    return [(ep["bank"],q["gold"],S.evidence_prompt(q["question"],T.numbered(ep.get("prefix",[])+ep["turns"])))
            for ep in rows for q in ep["questions"] if q["gold"] is not None]


@torch.no_grad()
def full_run(model,tok,c,rows):
    items = full_items(rows)
    pred = []
    with R.timing(tok.device,runtime:={}):
        for _,batch in R.batches(items,16):
            pred.extend(D.generate(model,tok,[x[2] for x in batch],c)[0])
    for bank in dict.fromkeys(x[0] for x in items):
        subset = [(g,a["text"]) for (k,g,_),a in zip(items,pred,strict=True) if k==bank]
        ok = sum(T.em(dict(text=y),g) for g,y in subset)
        print("FullComp",bank,ok,len(subset),round(ok/len(subset),5),
              [(g,y) for g,y in subset if not T.em(dict(text=y),g)][:5],flush=True)
    print("FullComp seconds",runtime["seconds"],flush=True)
    return pred,runtime


def precheck():
    require(R.digest(R.MODEL/"SHA256SUMS.txt")==T.MODEL_MANIFEST,"model index")
    R.model_manifest(R.MODEL)
    c = W.config(False)
    model,tok,_ = R.load_model(dict(model_dir=str(R.MODEL),config=c),False)
    require(R.frozen_digest(model)==T.OFFICIAL,"base")
    rows = arena()
    pred,_ = full_run(model,tok,c,rows)
    check_full(rows,pred)


def check_full(rows,pred):
    for key in NEW:
        scores = [T.em(y,g) for (k,g,_),y in zip(full_items(rows),pred,strict=True) if k==key]
        require(sum(scores)>=.85*len(scores),"FullComp failed: "+key)


ROUTER_SYS = ("按场景、身份或时期分槽。写入只输出短槽名，已有同义槽必须复用，"
              "无限定写默认，闲聊或暂缓写=。查询只输出已有槽名，缺席写MISSING，未消歧写AMBIGUOUS。")
# Each split owns its names, context vocabulary, facts and utterance surfaces.
RT = ("魏楠 祝岚 臧恺 申荟 史琛 尹萱 蔡颂 钟烁 邱斌 吴宸 宋娅 秦莹",
      "剧院学员 舞校教员 美院助教 体校领队 护林队员 足球裁判 泳池教练 登山向导 "
      "国外求学 回乡创业 县城实习 外地读研 商场早班 酒店晚班 民宿前台 饭馆后厨 "
      "东区仓管 西区保安 南区门卫 北区商户 童年时期 学龄阶段 新婚阶段 退休期间",
      "篷布花样 横纹 圆点|船帆色泽 湖蓝 橘红|点心外形 月牙 梅瓣|徽标动物 雪豹 海豚|校服领型 立领 翻领|邮戳图形 飞燕 海星")
RD = ("莫怡 戴潇 虞蓉 桂欣","镇上学徒 省城师傅 渔村亲戚 码头工友 迁居之前 迁居以后 冬季寄宿 夏季走读",
      "印章边框 双线 虚线|皮带扣型 针扣 板扣|绸缎底纹 山水 花鸟")
WT = ("艾萱 洪勤 于霁 华彦 吕珂 齐骁 陆斐 冷昕",
      "油坊掌柜 货栈伙计 出师之前 接班以后 岛上驻训 山中执勤 城中门店 乡下作坊",
      "打样纸规格 全开 对开|表带面料 帆布 硅胶|画板涂层 白蜡 蛋彩|裱画用胶 鱼胶 骨胶|拼花主木料 椴木 榆木|熏香原料 沉香 琥珀|钓具浮标 立漂 卧漂|社徽配饰 珠穗 缎带")
WD = ("冀蓓 姚笙 韦祺 费凯","春耕期间 冬捕期间 农校讲师 海港客商",
      "捆扎带质地 纸绳 草绳|墙面填料 细砂 硅藻土|帐册装订法 骑马订 锁线订|灯罩图案 松鹤 竹影")


def lex(spec):
    names,sites,items=spec
    return names.split(),sites.split(),[x.split() for x in items.split("|")]


def router_prompt(keys, text, read):
    return "已有槽位："+json.dumps(keys,ensure_ascii=False,separators=(",",":"))+("\n查询：" if read else "\n写入：")+text


def router_samples(dev):
    names,sites,items=lex(RD if dev else RT)
    rng=random.Random(1902 if dev else 1901)
    writes=(("论{s}那一段，{n}把{a}选作{v}。","{n}在{s}的惯例是{a}用{v}。") if dev else
            ("【{s}】{n}的{a}通常选{v}。","到了{s}，{n}就认准{v}做{a}。",
             "给{s}单开一页：{n}偏爱{v}当{a}。","{n}在{s}时，{a}请用{v}。",
             "{s}这位{n}，{a}已经定为{v}。","{n}说，{a}在{s}那会儿就用{v}。"))
    for j in range(12 if dev else 800):
        n, (a,v,_) = rng.choice(names),rng.choice(items)
        x,y,z,w=rng.sample(sites,4)
        # A read sample is a public directory + question, never an answer or a future turn.
        def emit(kind, keys, f, key, s=x, read=False):
            text=f.format(n=n,a=a,s=s,y=y,v=v)
            return dict(kind=kind,keys=keys,text=text,form=f,read=read,gold=key)
        known=[x,y,z][:rng.randint(1,3)]
        yield emit("create",known[:-1],rng.choice(writes),known[-1],known[-1])
        yield emit("reuse",known,rng.choice(writes),x)
        alias = x[:2] if sum(k.startswith(x[:2]) for k in known)==1 else x
        yield emit("alias",known,rng.choice(writes),x,alias)
        yield emit("default",[] if j%2 else known,"给{n}留个{a}用{v}。" if dev else
                   rng.choice(("{n}的{a}常备{v}。","{n}已经把{a}改成{v}。","平素提及{a}，{n}总爱{v}。")),DEFAULT)
        yield emit("skip",known if j%2 else [],"下回再聊{s}和{y}的{n}吧。" if dev else rng.choice((
            "{s}和{y}分别有个{n}，只是同名，稍后再说。","先不要记，回头我再告诉你。","哎，隔壁又在搬家。",
            "接下来按{s}和{y}分栏，别把{n}弄混了。","两份信息不互通，各管各的。")),"=")
        ask="求{s}那段{n}的{a}。" if dev else rng.choice((
            "只看【{s}】{n}，{a}选哪个？","{n}在{s}的{a}该用什么？","说的就是{s}的{n}，{a}呢？",
            "按最新的长期规定作答。\n问题：【{s}】{n}偏爱哪种{a}？只答名称。","请定下{n}当{s}时的{a}。"))
        yield emit("retrieve",known,ask,x,alias if j%2 else x,True)
        yield emit("missing",known if j%5 else [],ask,MISS,w,True)
        plain="问下{n}定的{a}。" if dev else rng.choice(("{n}的{a}怎么配？","给{n}选什么{a}？只报品名。"))
        yield emit("ambiguous",[x,y,z][:2+j%2],plain,AMB,x,True)
        yield emit("ordinary",[DEFAULT] if j%2 else [z],plain,DEFAULT if j%2 else z,x,True)


def short(a):
    return a[:2] if len(a)>=5 else a


def patches(dev):
    ns,ss,items=lex(WD if dev else WT)
    forms=(("替{n}把{a}列成{v}，从前那笔划掉。","也就临时试过{w}，{n}惯用的{a}其实是{v}。",
            "核对之后，{n}这批{a}只避开{v}，其余照收。","{s}那儿，{n}的{a}确定用{v}。") if dev else
           ("纠正一下，{n}今后正式把{a}换到{v}，旧记录取消。",
            "{n}只是借用过一回{w}，平常{a}仍然固定用{v}，临时的别算。",
            "{n}的{a}只禁用{v}这一种，别的都能用。","{s}名下的{n}一直拿{v}做{a}。"))
    for i,n in enumerate(ns):
        for j,(a,x,y) in enumerate(items):
            if dev and i!=j:
                continue
            for side in (0,1):
                s=ss[(i+side)%len(ss)]
                v,w=(x,y) if side else (y,x)
                other=ns[(i+1)%len(ns)]
                b,bv,_=items[(j+1)%len(items)]
                for k,kind in enumerate(("replace","temporary","avoid","scoped")):
                    old=(f"{n} 习惯:{w}" if dev or side else f"{n} 日常记录:{w}") if not k else f"{other} {short(b)}:{bv}"
                    f=forms[k]
                    if side and not dev:
                        f=("原来写的作废，{n}的{a}一概改为{v}。","曾临时用了{w}，可{n}平时的{a}照旧是{v}。",
                           "{v}是{n}唯一不能碰的{a}，其他均可。","【{s}】{n}办妥了{a}，长期选{v}。")[k]
                    val=f"{n} {'避用' if k==2 else short(a)}:{v}"
                    yield dict(old=old,text=f.format(n=n,s=s,a=a,v=v,w=w),target=val if not k else old+";"+val,
                               form=f,kind=kind,question=f"{n}的{a}要{'避开' if k==2 else '采用'}哪种？只给名称。",gold=v)
                yield dict(old=f"{n} {short(b)}:{bv}",text=(f"新登记{n}的{a}是{v}。" if dev else f"另外，{n}还敲定了{a}用{v}。"),
                           target=f"{n} {short(b)}:{bv};{short(a)}:{v}",kind="merge",form="新登记{n}的{a}是{v}。" if dev else "另外，{n}还敲定了{a}用{v}。",
                           question=f"给{n}预留的{a}是什么？只答名称。",gold=v)


def writer_pool(c,keep=False):
    data=W.datasets(c)
    # A directory already isolates the context. Omit old bracket supervision entirely.
    del data["open_scoped"]
    for episodes in data.values():
        for ep in episodes:
            for e in ep:
                if e.get("bucket")=="ban":
                    e.update(attr="避用",value=e["entity"])
                e["attr"]=short(e["attr"])
    stats,pool=W.budget(data,keep)
    patch=list(patches(False))
    for x in patch:
        require(W.fits_v5(x["old"]) and W.fits_v5(x["target"]),"patch overflow")
        if keep:
            pool.setdefault("patch",defaultdict(list))[x["kind"]].append((x["old"],(x["text"],),x["target"]))
    stats["patch"]=dict(n=len(patch),max_bytes=max(len(x["target"].encode()) for x in patch),
                        buckets=dict(Counter(x["kind"] for x in patch)),overflow=0)
    return stats,pool


def config(tiny):
    return W.config(tiny) | dict(seed=17091,steps=2 if tiny else 1000,router_steps=2 if tiny else 600,
                                 lr=6e-5,router_lr=1.5e-4,eval_every=1 if tiny else 200)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def pins(cold=False):
    seals=W.sources(not cold)
    R.verify(EIGHT,P08)
    protocol=R.read(EIGHT/"protocol.json")
    require(protocol["assets"]==seals and protocol["diagnostic_sha"]==
            hashlib.sha256(json.dumps(W.diagnostic(),ensure_ascii=False).encode()).hexdigest(),"08 ancestry/D")
    require(R.read(EIGHT/"train_summary.json")["sha256"][W.ADAPTER]==P08[W.ADAPTER],"V5 mismatch")
    index=R.read(W.FOUR/"inputs.json")
    R.verify(W.FOUR,{k:v for k,v in index.items() if not cold or not k.startswith("private/")})
    return seals | {EIGHT.name:P08}


def scripts():
    here=Path(__file__).resolve()
    return T.script_hashes() | {f.name:R.digest(f) for f in (Path(W.__file__),here,here.with_name("audit_"+here.name))}


def test_rows(c):
    rows=[x for x in arena() if not c["tiny"] or not x["pair"]]
    streams,qs,cases=W.banks(c)
    meta=B.case_metadata(W.FOUR)
    for k in V.SUITES:
        by=defaultdict(list)
        for q in qs[k]:
            rec=meta[k][q["qid"]]
            by[q["row"]].append(query(q["question"],rec["gold"],DEFAULT,rec["shape"],qid=q["qid"]))
        for i,seq in enumerate(streams[k]):
            pair=(by[i][0]["qid"]%24 if k==B.B3 else i//2)
            rows.append(dict(bank=k,pair=pair,side=i%2,turns=seq,writes=[DEFAULT]*len(seq),questions=by[i]))
    tickets={x["iid"]:x for x in R.read(W.SEVEN/"private/simulator.json")}
    for r in cases:
        k=r["bank"][:2]
        if k=="S4":
            continue
        events=r["events"]
        turns=[e["text"] for e in events]
        writes=[DEFAULT]*len(turns)
        target=DEFAULT
        if k=="S2":
            writes=[e["fields"].get("context","=") for e in events]
            target=AMB if r["shape"].startswith("S2b") else next(v for v in writes if v!="=" and v in r["question"])
        if k=="S5":
            turns=tickets[r["iid"]]["own"]
            writes=[DEFAULT]*len(turns)
        q=query(r["question"],None if target==AMB else r["gold"],target,r["shape"],iid=r["iid"])
        rows.append(dict(bank=k,pair=r["pair"],side=r["side"],turns=turns,writes=writes,
                         questions=[q],seed=r["seed"] if k=="S5" else None,
                         prefix=[e["text"] for e in events] if k=="S5" else []))
    for i,x in enumerate(W.diagnostic()):
        if c["tiny"] and i%24>=2:
            continue
        rows.append(dict(bank=W.DIAG,pair=x["pair"],side=i%2,
                         turns=[e["text"] for e in x["events"]],writes=[DEFAULT]*2,
                         questions=[query(x["question"],x["gold"],DEFAULT,x["shape"])]))
    return rows


def inventory_checks(c):
    # Reconstruct the complete 08 split (including the 04/07 inventories), then add 09's pools.
    data=W.datasets(c)
    report,_,dev=W.split_report(c,data)
    checks=dict(report["comparisons"])
    old={k:W.inventory(eps) for k,eps in data.items()}
    old.update({k:W.inventory([ep["events"] if "events" in ep and k!="suite_a_dev" else W.heldout_turns(ep)
                              for ep in eps]) for k,eps in dev.items()})
    for k,eps in dev.items():
        old[k]["question"]={q for ep in eps for q in ep["questions"]}
    extra=R.read(W.FOUR/"private/eval_extra.json")
    qmap=R.read(W.FOUR/"cold_input/queries_extra.json")
    for k,eps in extra.items():
        old[k]=W.inventory([ep["events"] for ep in eps] if k==U.B4 else U.legacy_extra(k,eps))
        old[k]["question"]={q["question"] for q in qmap[k]}
    old[B.A]=W.inventory([list(U.legacy_events(x)) for x in S.material(dict(seed=1702,eval_pairs=24))])
    old[B.A]["question"]={q["question"] for q in R.read(W.FOUR/"cold_input/queries.json")}
    old.update(W.stress_data())
    for r in R.read(W.SEVEN/"private/cases.json"):
        old[r["bank"]].setdefault("question",set()).update(r[k] for k in ("question","component","bystander") if r[k])
    old[W.DIAG]=W.inventory([x["events"] for x in W.diagnostic()])
    old[W.DIAG]["question"]={x["question"] for x in W.diagnostic()}
    fresh={}
    for label,spec,records in (("router_train",RT,router_samples(False)),("router_dev",RD,router_samples(True)),
                                ("writer_train",WT,patches(False)),("writer_dev",WD,patches(True))):
        names,ss,items=lex(spec)
        rs=list(records)
        fresh[label]=dict(name=set(names),scope=set(ss),attr={a for a,*_ in items},
                          value={v for _,*vs in items for v in vs},template={T.template(r["form"]) for r in rs},
                          surface={r["text"] for r in rs},question={r["text"] if r.get("read") else r.get("question","") for r in rs}-{""})
    for k in NEW:
        eps=[e for e in arena() if e["bank"]==k]
        g=fresh[k]=W.inventory([e["meta"] for e in eps])
        g["question"]={q["question"] for e in eps for q in e["questions"]}
        g["scope"].update(q["key"] for e in eps for q in e["questions"] if q["key"]!=MISS)
        if k==ABS:
            g["scope"].update(s for group in SITES for s in group.split())
    used=set(S.POOLS["train"]+S.POOLS["eval"]+U.OPEN_NAMES+U.DEV_NAMES+U.DEV_A_NAMES+V.DEV_COMPACT_NAMES+B.B_NAMES+U.B4_NAMES)
    old["reserved"]=dict(name=used)
    violations={}
    closed={"attr":set(S.TOPICS)|{"反馈"},"value":set(" ".join(S.TOPICS.values()).split())}
    for l,g in fresh.items():
        for r,h in old.items():
            result={}
            for field in ("name","scope","attr","value","template","question","surface"):
                common=set(map(T.canon,g.get(field,()))) & set(map(T.canon,h.get(field,())))
                if l in NEW and r in NEW and field=="scope":
                    continue  # same scene lexicon within the new evaluation only
                if l in (H,ABS,TRUST):
                    common-=set(map(T.canon,closed.get(field,())))
                if common:
                    violations[l+"/"+r+"/"+field]=sorted(common)[:4]
                result[field]=len(common)
            checks[l+"/"+r]=result
        old[l]=g
    require(not violations,str(violations))
    return dict(checks=checks,violations=0)


def overview(rows):
    return dict(Counter(e["bank"] for e in rows for q in e["questions"]))


def prepare(root,c):
    assets=pins()
    official=T.official_pins()
    rows=test_rows(c)
    split=inventory_checks(c)
    train,_=writer_pool(c)
    require(all(x["max_bytes"]<=80 and not x["overflow"] for x in train.values()),"overflow")
    samples=list(router_samples(False))
    require(max(V.official_size(x["gold"])[1] for x in samples+list(router_samples(True)))<=6,"router token budget")
    root.mkdir()
    for name in ("private","cold_input"):
        (root/name).mkdir()
    fixture=[rows,samples[:180],list(router_samples(True)),list(patches(False)),list(patches(True)),ROUTER_SYS]
    model=T.tiny_fixture(root,c,fixture) if c["tiny"] else R.MODEL
    p=dict(experiment="1.7B-09",config=c,assets=assets,scripts=scripts(),official=T.OFFICIAL,
           model_dir=str(model),model_files=R.model_manifest(model) if c["tiny"] else official,
           splits=split,training=train,counts=overview(rows),router_train=digest(samples),router_dev=digest(list(router_samples(True))),
           writer_patch=digest(list(patches(False))),writer_dev=digest(list(patches(True))),rows=digest(rows),
           seals=R.read(EIGHT/"protocol.json")["seal"]+["SEALED_08_MATCH"],
           bootstrap=dict(draws=10000,seed=170909,cluster="mirror trajectory pair",strata="bank"),
           budget=dict(bytes=80,cap=48),full_min=.85,selection="highest dev accuracy, earliest tie")
    p["memkv"]=U.memory_protocol(root,c,p,None)
    R.emit(root/"private/episodes.json",rows)
    R.emit(root/"protocol.json",p)
    print(*p["seals"],p["counts"],"comparisons",len(split["checks"]),"violations=0 overflow=0",
          "targets",sum(x["n"] for x in train.values()),flush=True)


class SlotRouter:
    """No access to values, states or labels. Key matching is exact after decoding."""
    def __init__(self,model,tok,c):
        self.model,self.tok,self.c=model,tok,c

    @torch.no_grad()
    def run(self,records):
        out=[]
        for _,batch in R.batches(records,self.c["eval_batch_size"]):
            prompts=[router_prompt(x["keys"],x["text"],x["read"]) for x in batch]
            out.extend(S.generate(self.model,self.tok,prompts,self.c,
                                  cap=10 if self.c["tiny"] else 6,system=ROUTER_SYS))
        return out

    @staticmethod
    def normalized(text,keys,read):
        t=text.strip()
        if read:
            return t if t==AMB or t in keys else MISS
        return "=" if t in ("",MISS,AMB,"=") else t


def attach_router(model,c):
    adapters={}
    for i,layer in enumerate(model.model.layers):
        for group,keys in B.PROJECTIONS.items():
            parent=getattr(layer,group)
            for key in keys:
                module=U.LoRALinear(getattr(parent,key),c|dict(lora_r=8,lora_alpha=16))
                setattr(parent,key,module)
                adapters[f"model.layers.{i}.{group}.{key}"]=parent,key,module
    return adapters


@contextmanager
def mounted(reader,path,router=False):
    with D.attach_read(reader.model,reader.mm,None):
        ad=attach_router(reader.model,reader.c) if router else U.attach(reader.model,reader.c)
        try:
            B.load_lora(ad,path)
            reader.model.eval().requires_grad_(False)
            yield
        finally:
            for parent,name,layer in ad.values():
                setattr(parent,name,layer.base)


def teacher(tok,batch,c,router):
    if not router:
        return V.answer_batch(tok,batch,c)
    examples=[S.render_ids(tok,router_prompt(x["keys"],x["text"],x["read"]),c,x["gold"],system=ROUTER_SYS) for x in batch]
    ids,mask,labels=S.teacher_batch(tok,examples)
    return dict(input_ids=ids,attention_mask=mask,position_ids=S.right_positions(ids),use_cache=False),labels,min(len(x) for x,_ in examples)-1


def lora(root,tag):
    return root/"cold_input"/(tag+".safetensors")


def v5(root,c):
    return (root if c["tiny"] else EIGHT)/W.ADAPTER


@torch.no_grad()
def validate(model,tok,c,router):
    model.eval()
    if router:
        dev=list(router_samples(True))
        out=SlotRouter(model,tok,c).run(dev)
        return dict(outputs=out,accuracy=sum(y["text"]==x["gold"] for x,y in zip(dev,out,strict=True))/len(dev))
    dev=list(patches(True))
    tr=W.rollout(model,tok,[[x["text"]] for x in dev],c,[x["old"] for x in dev])
    return tr


def fit(root,p,tag):
    router=tag=="router"
    c=p["config"].copy()
    if router:
        c.update(steps=c["router_steps"],lr=c["router_lr"])
    seed=c["seed"]+int(router)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    model,tok,_=R.load_model(p,False)
    before=R.frozen_digest(model)
    ad=attach_router(model,c) if router else U.attach(model,c)
    weights=B.lora_tensors(ad)
    require({id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in weights.values()},"trainable leak")
    optimizer=torch.optim.AdamW(list(weights.values()),lr=c["lr"],weight_decay=c["weight_decay"])
    counts=Counter()
    probe={}
    if router:
        records=list(router_samples(False))
        require(digest(records)==p["router_train"],"router seal")
        check=records[:3]
    else:
        report,pools=writer_pool(c,True)
        require(report==p["training"],"writer seal")
        check=[pools["habit"]["first-mention"][0],pools["open_robust"]["chat"][0],pools["patch"]["avoid"][0]]
        probe["initial"]=W.probe(model,tok,ad,c,check)
        B.load_lora(ad,v5(root,c))  # private copy, never mutate the checkpoint
    with torch.no_grad():
        batch=teacher(tok,check,c,router)
        ce=(U.teacher_loss(model,batch)-U.teacher_loss(model,batch,full=True)).abs().max().item()
        require(ce<=.01,"right padding")
    def checkpoint(enabled):
        if tok.device.type=="cuda":
            if enabled:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
                model.enable_input_require_grads()
            else:
                model.gradient_checkpointing_disable()
                model.disable_input_require_grads()
    checkpoint(True)
    best=None
    curve=[]
    with (root/f"{tag}.jsonl").open("x",encoding="utf-8") as file:
        for step in range(1,c["steps"]+1):
            if router:
                batch=rng.choices(records,k=c["batch_size"])
            else:
                batch=[]
                for name,n in dict(habit=2,trust=2,open_compact=3,open_single=1,open_multi=2,open_robust=2,patch=4).items():
                    bins=pools[name]
                    for _ in range(n):
                        key=sorted(bins)[counts[name]%len(bins)]
                        counts[name]+=1
                        batch.append(rng.choice(bins[key]))
                rng.shuffle(batch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr=B.learning_rate(step,c)
            optimizer.param_groups[0]["lr"]=lr
            loss=0.
            with R.timing(tok.device,rt:={}):
                for _,micro in R.batches(batch,c["train_micro_batch_size"]):
                    part=U.teacher_loss(model,teacher(tok,micro,c,router)).sum()/len(batch)
                    part.backward()
                    loss+=part.item()
                torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
                optimizer.step()
            item=dict(step=step,lr=lr,loss=loss,runtime=rt)
            if step%c["eval_every"]==0 or step==c["steps"]:
                checkpoint(False)
                val=validate(model,tok,c,router)
                if not router:
                    dev=list(patches(True))
                    texts=W.final(val)
                    with B.naked_base(ad),torch.no_grad():
                        out=B.answers(model,tok,[dict(qid=i,row=i,question=x["question"]) for i,x in enumerate(dev)],c,evidence=texts)
                    em=sum(T.em(y,x["gold"]) for y,x in zip(out,dev,strict=True))/len(dev)
                    exact=sum(t==x["target"] for t,x in zip(texts,dev,strict=True))/len(dev)
                    val=dict(outputs=out,trace=val,reader=em,exact=exact,accuracy=(em+exact)/2)
                snapshot={k:t.detach().to("cpu",copy=True).contiguous() for k,t in weights.items()}
                curve.append(dict(step=step,**val,weight_digest=U.adapter_digest(snapshot)))
                item["dev"]=val["accuracy"]
                if best is None or val["accuracy"]>best["accuracy"]:
                    best,selected=curve[-1],snapshot
                if step<c["steps"]:
                    checkpoint(True)
                print(tag,step,"dev",val["accuracy"],"best",best["step"],flush=True)
            file.write(json.dumps(item,allow_nan=False)+"\n")
            if step%10==0:
                file.flush()
    R.save_file(selected,lora(root,tag))
    B.load_lora(ad,lora(root,tag))
    if not router:
        probe["selected"]=W.probe(model,tok,ad,c,check)
    with B.naked_base(ad):
        after=R.frozen_digest(model)
    require(after==before and (c["tiny"] or before==T.OFFICIAL),"base drift")
    R.emit(root/f"{tag}_summary.json",dict(curve=curve,selected_step=best["step"],ce=ce,probe=probe,
          base_before=before,base_after=after,params=sum(x.numel() for x in weights.values())))


FLAT, LEARN, ORACLE = MODES = ("flat","learned_router","oracle_router")
HOT_BANK=B.A


def grouped(rows):
    result=defaultdict(list)
    for e in rows:
        result[e["bank"]].append(e)
    return result


@torch.no_grad()
def route_turns(router,episodes):
    keys=[[DEFAULT] if e.get("seed") else [] for e in episodes]
    out=[[] for _ in episodes]
    for t in range(max(len(e["turns"]) for e in episodes)):
        active=[i for i,e in enumerate(episodes) if len(e["turns"])>t]
        preds=router.run([dict(keys=keys[i],text=episodes[i]["turns"][t],read=False) for i in active])
        for i,y in zip(active,preds,strict=True):
            key=router.normalized(y["text"],keys[i],False)
            if key!="=" and key not in keys[i]:
                keys[i].append(key)
            out[i].append(dict(key=key,raw=y))
    return out


def plans(episodes,writes):
    # Route online first; replay grouped per slot because different slots have no shared recurrent state.
    # Deduplicate only *identical* immutable streams between branches of the same episode.
    dirs,units=[],[]
    for e,logged in zip(episodes,writes,strict=True):
        ds,cache={},{}
        for mode,targets in ((FLAT,[DEFAULT]*len(e["turns"])),(LEARN,[y["key"] for y in logged]),(ORACLE,e["writes"])):
            groups=defaultdict(list)
            if e.get("seed"):
                groups[DEFAULT]=[]
            for t,key in enumerate(targets):
                if key!="=":
                    groups[key].append(t)
            ds[mode]={}
            for key,positions in groups.items():
                seed=e.get("seed") if key==DEFAULT else None
                signature=(seed,tuple(positions))
                if signature not in cache:
                    cache[signature]=len(units)
                    units.append(dict(turns=[e["turns"][j] for j in positions],seed=seed,
                                      prefix=e.get("prefix",[]) if seed else []))
                ds[mode][key]=dict(index=cache[signature],write_count=len(positions)+bool(seed))
        dirs.append(ds)
    return dirs,units


def writer_traces(reader,units):
    ids=[i for i,u in enumerate(units) if u["turns"]]
    traces=[[] for _ in units]
    if ids:
        seqs=[units[i]["turns"] for i in ids]
        initial=[units[i]["seed"] or "无" for i in ids]
        for j,trace in zip(ids,W.rollout(reader.model,reader.tok,seqs,reader.c,initial),strict=True):
            traces[j]=trace
    return traces


def encode(root,reader,p,k,units):
    histories=[u["prefix"]+u["turns"] for u in units]
    require(all(histories),"zero-write slot allocated")
    bank={}
    for start,batch in R.batches(histories,p["config"]["batch_size"]):
        for layer,state in S.streaming(reader.mm,reader.tok,batch,p["memkv"]["config"]).items():
            if layer not in bank:
                bank[layer]=torch.empty((len(units),*state.shape[1:]),dtype=torch.bfloat16)
            bank[layer][start:start+len(batch)].copy_(state.detach().to("cpu",torch.bfloat16))
    require(len(bank)==6,"six state layers")
    R.save_file({str(i):x for i,x in bank.items()},W.state_path(root,k))
    return sum(x[0].numel()*2 for x in bank.values())


def public(episodes,dirs):
    return [dict(row=i,question=q["question"],oracle=q["key"]) for i,e in enumerate(episodes) for q in e["questions"]]


def storage(dirs,notes,size):
    result={}
    for mode in MODES:
        keys=[(key,s["index"]) for d in dirs for key,s in d[mode].items()]
        n=sum(len(notes["writer"][i].encode()) for _,i in keys)
        old=sum(len(notes["v5"][i].encode()) for _,i in keys)
        result[mode]=dict(slots=len(keys),key_utf8=sum(len(k.encode()) for k,i in keys),
                          count_uint32=4*len(keys),note=n,note_v5=old,memkv=size*len(keys),dual=n+size*len(keys))
    return result


@torch.no_grad()
def write(root,p):
    rows=R.read(root/"private/episodes.json")
    c=p["config"]
    reader=T.Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    if not c["tiny"]:
        require(before==R.read(EIGHT/"write_summary.json")["frozen"],"frozen reader")
    # The first 192 answerable prompts exactly match --phase precheck, including batch boundaries.
    with D.attach_read(reader.model,reader.mm,None):
        full,ftime=full_run(reader.model,reader.tok,c,rows)
    if not c["tiny"]:
        check_full(rows,full)
    R.emit(root/"private/full.json",full)
    summaries={}
    for k,eps in grouped(rows).items():
        timing={}
        with mounted(reader,lora(root,"router"),True),R.timing(reader.tok.device,dtime:={}):
            logged=route_turns(SlotRouter(reader.model,reader.tok,c),eps)
        timing["directory"]=dtime
        dirs,units=plans(eps,logged)
        notes,traces={},{}
        for tag,path in (("writer",lora(root,"writer")),("v5",v5(root,c))):
            with mounted(reader,path),R.timing(reader.tok.device,tm:={}):
                traces[tag]=writer_traces(reader,units)
            timing[tag]=tm
            notes[tag]=[t[-1]["text"] if t else u["seed"] for t,u in zip(traces[tag],units,strict=True)]
        with R.timing(reader.tok.device,tm:={}):
            size=encode(root,reader,p,k,units)
        timing["memkv"]=tm
        qs=public(eps,dirs)
        R.emit(root/f"cold_input/{k}.json",dict(queries=qs,dirs=dirs,notes=notes))
        R.emit(root/f"private/{k}_trace.json",dict(log=logged,traces=traces))
        summaries[k]=dict(runtime=timing,storage=storage(dirs,notes,size),state_bytes=size,
                          disk=W.state_path(root,k).stat().st_size,unique_streams=len(units),
                          directory_turns=sum(len(e["turns"]) for e in eps),encoded_turns=sum(len(u["turns"]) for u in units))
        if k==HOT_BANK:
            n=((63//c["eval_batch_size"])+1)*c["eval_batch_size"]
            hot=[(q["question"],dirs[q["row"]][FLAT][DEFAULT]["index"]) for q in qs[:n]]
            sig,_=signals(reader,hot,notes["writer"],W.bank(root,k))
            require(len(sig)>=64,"hot sample")
            R.emit(root/"hot_ref.json",sig[:64])
        print("WRITE",k,len(qs),len(units),flush=True)
    require(before==reader.fingerprint(),"write mutation")
    R.emit(root/"write_summary.json",dict(banks=summaries,full=ftime,frozen=before))


def signals(reader,requests,texts,states,lazy=None):
    # The full factorial run needs both outputs. Lazy mode measures actual selective execution separately.
    result=[]
    times=Counter()
    for _,batch in R.batches(requests,reader.c["eval_batch_size"]):
        qs=[s for s,i in batch]
        with R.timing(reader.tok.device,t:={}):
            preds,x=reader.note(qs,[texts[i] for s,i in batch])
            old=reader.old(x).sigmoid().flatten().tolist()
            prob=reader.heads["note"](x).sigmoid().flatten().tolist()
            rows=[dict(note_answer=y,p_old=a,p_note=b,h_note=h,empty=bool(e))
                  for y,a,b,h,e in zip(preds,old,prob,x[:,-4].tolist(),x[:,-1].tolist(),strict=True)]
        times["note_seconds"]+=t["seconds"]
        ids=[i for i,r in enumerate(rows) if not lazy or not L.accepts_note(lazy,r,reader.tau,reader.old_tau)]
        if ids:
            with R.timing(reader.tok.device,t:={}):
                mem,z=reader.mem([qs[i] for i in ids],D.state_batch(states,[batch[i][1] for i in ids],reader.tok.device))
                p=reader.heads["mem"](z).sigmoid().flatten().tolist()
                for i,y,b,h in zip(ids,mem,p,z[:,-4].tolist(),strict=True):
                    rows[i].update(mem_answer=y,p_mem=b,h_mem=h)
            times["mem_seconds"]+=t["seconds"]
        times["mem_queries"]+=len(ids)
        times["requests"]+=len(batch)
        for r in rows:
            if lazy:
                r["action"]=L.decision(lazy,r,reader.tau,reader.old_tau,no_ask=True)
            else:
                r["actions"]=W.route(r)
                r["interactive"]=L.decision(T.POLICIES[-1],r,reader.tau,reader.old_tau)
        result.extend(rows)
    return result,dict(times)


def resolve(q,d,raw):
    key=SlotRouter.normalized(raw["text"],d[LEARN],True)
    out={}
    for mode,k in ((FLAT,DEFAULT),(LEARN,key),(ORACLE,q["oracle"])):
        slot=d[mode].get(k)
        out[mode]=dict(key=k,index=slot["index"] if slot and slot["write_count"] else None)
    return out


@torch.no_grad()
def cold(root,p):
    reader=T.Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    stats={}
    for k in p["counts"]:
        state=W.bank(root,k)
        source=R.read(root/f"cold_input/{k}.json")
        qs,dirs,notes=map(source.get,("queries","dirs","notes"))
        with mounted(reader,lora(root,"router"),True),R.timing(reader.tok.device,rt:={}):
            raw=SlotRouter(reader.model,reader.tok,p["config"]).run([
                dict(keys=list(dirs[q["row"]][LEARN]),text=q["question"],read=True) for q in qs])
        selected=[resolve(q,dirs[q["row"]],r) for q,r in zip(qs,raw,strict=True)]
        # Only exact (same question, same immutable slot) requests can share an answer.
        req={}
        for mode in MODES:
            for q,choices in zip(qs,selected,strict=True):
                r=choices[mode]
                if r["index"] is not None:
                    r["rid"]=req.setdefault((q["question"],r["index"]),len(req))
        jobs=list(req)
        out,times=signals(reader,jobs,notes["writer"],state)
        with R.timing(reader.tok.device,vtime:={}):
            v5pred=W.normal_read(reader,[dict(question=q) for q,i in jobs],[notes["v5"][i] for q,i in jobs])
        lazy={}
        if k in (*NEW,"S2"):
            single=[(q["question"],r[LEARN]["index"]) for q,r in zip(qs,selected) if r[LEARN]["index"] is not None]
            for pol in T.POLICIES[1:]:
                with R.timing(reader.tok.device,total:={}):
                    _,effective=signals(reader,single,notes["writer"],state,pol)
                lazy[pol]=dict(**total,**effective)
        stats[k]=dict(router=rt,paired=times,v5=vtime,lazy=lazy)
        R.emit(root/f"{k}_pred.json",dict(router=raw,selected=selected,signals=out,v5=v5pred))
        del state
        print("COLD",k,len(jobs),flush=True)
    require(before==reader.fingerprint(),"cold mutation")
    R.emit(root/"cold_summary.json",dict(banks=stats,frozen=before,private_open_blocked=True))


DUAL=("05b_router","safety_only_05b","safety_only_sym")
METHODS=("note","note_v5_frozen","memkv",*DUAL)


def records(root):
    full=iter(R.read(root/"private/full.json"))
    rows=[]
    for bank,eps in grouped(R.read(root/"private/episodes.json")).items():
        pred=R.read(root/f"{bank}_pred.json")
        src=R.read(root/f"cold_input/{bank}.json")
        answers=[q for ep in eps for q in ep["questions"]]
        for i,(q,ref,s) in enumerate(zip(answers,src["queries"],pred["selected"],strict=True)):
            e=eps[ref["row"]]
            g=q["gold"]
            routes={mode:z["key"] for mode,z in s.items()}
            metrics=dict(router_exact=int(routes[LEARN]==q["key"]),raw_exact=int(pred["router"][i]["text"]==q["key"]))
            if g is not None:
                metrics["FullComp"]=T.em(next(full),g)
            for mode,route in s.items():
                if "rid" not in route:
                    for m in METHODS:
                        metrics[mode+"/"+m]=int(g is None and route["key"]==q["key"])
                    continue
                j=route["rid"]
                r=pred["signals"][j]
                if mode==FLAT:
                    routes["flat_sym"]="ASK" if r["interactive"]=="ASK_CLARIFY" else "ANSWER"
                for m,y in {"note":r["note_answer"],"memkv":r["mem_answer"],"note_v5_frozen":pred["v5"][j],
                            **{a:L.outcome(r,b) for a,b in r["actions"].items()}}.items():
                    metrics[mode+"/"+m]=T.em(y,g) if g is not None else 0
                if g:
                    for tag in ("v5","writer"):
                        metrics[mode+"/"+tag+"_gold_present"]=int(g in src["notes"][tag][route["index"]])
            rows.append(dict(bank=bank,pair=e["pair"],side=e["side"],shape=q["shape"],target=q["key"],
                             answerable=g is not None,routes=routes,metrics=metrics))
    require(next(full,None) is None,"surplus reference")
    return rows


def groups(rows):
    out=defaultdict(list)
    for row in rows:
        k=row["bank"]
        out[k].append(row)
        out[k+"/"+row["shape"]].append(row)
    return out


def contrasts():
    out=[]
    for m in (LEARN,ORACLE):
        for a,b in (("note","note_v5_frozen"),("memkv","note"),("safety_only_05b","note"),
                    ("safety_only_sym","note"),("safety_only_sym","memkv"),("safety_only_05b","memkv")):
            out.append((m+"/"+a,m+"/"+b))
        for a in ("note","memkv",*DUAL):
            out.append((m+"/"+a,FLAT+"/"+a))
    out.extend((LEARN+"/"+m,ORACLE+"/"+m) for m in METHODS)
    out.append(("flat/note","flat/note_v5_frozen"))
    return out


def summary(rows):
    report={}
    for k,items in groups(rows).items():
        keys=sorted(set.intersection(*(set(r["metrics"]) for r in items)))
        means={m:sum(r["metrics"][m] for r in items)/len(items) for m in keys}
        # All questions belonging to a mirrored trajectory remain together.
        units=defaultdict(list)
        for r in items:
            units[r["pair"]].append(r)
        rng=np.random.default_rng(170909)
        draws=rng.integers(len(units),size=(10000,len(units)))
        counts=np.array([len(x) for x in units.values()])[draws].sum(1)
        ci={}
        for a,b in contrasts():
            d=np.array([sum(x["metrics"][a]-x["metrics"][b] for x in unit) for unit in units.values()])
            ci[a+" - "+b]=np.quantile(d[draws].sum(1)/counts,[.025,.975]).tolist()
        report[k]=dict(n=len(items),pairs=len(units),means=means,ci=ci)
    return report


def detection(rows):
    stats={}
    for bank,kind in ((ABS,MISS),("S2",AMB)):
        for gate in (LEARN,"flat_sym"):
            samples=[(r["target"]==kind,r["routes"][gate]==("ASK" if gate=="flat_sym" else kind))
                     for r in rows if r["bank"]==bank]
            pos=[p for y,p in samples if y]
            neg=[p for y,p in samples if not y]
            stats[bank+"/"+gate]=dict(tar=sum(pos)/len(pos),far=sum(neg)/len(neg),positive=len(pos),negative=len(neg))
    return stats


def write_accuracy(root):
    stats={}
    for k,eps in grouped(R.read(root/"private/episodes.json")).items():
        log=R.read(root/f"private/{k}_trace.json")["log"]
        matches=[x["text"]==key for e,seq in zip(eps,log,strict=True)
                 for key,x in zip(e["writes"],[a["raw"] for a in seq],strict=True)]
        stats[k]=dict(n=len(matches),correct=sum(matches),accuracy=sum(matches)/len(matches))
    return stats


def score(root,p):
    rows=records(root)
    hot=R.read(root/"hot_ref.json")
    cold_rows=R.read(root/f"{HOT_BANK}_pred.json")["signals"][:64]
    require(len(hot)==64 and hot==cold_rows,"hot/cold")
    R.emit(root/"case_scores.json",rows)
    R.emit(root/"result.json",dict(summary=summary(rows),detection=detection(rows),write_accuracy=write_accuracy(root),
                                  hot_cold=dict(exact=64,max_abs=0.),bootstrap=p["bootstrap"]))
    print("SCORE_OK",len(rows),"hot/cold=64/64 max_abs=0.0",flush=True)


def stage(root,phase,tiny):
    blind=phase=="cold-eval"
    if blind:
        W.blind(root)
    if phase=="prepare":
        require(not root.exists(),"new run required")
        prior={}
    else:
        prior={name:W.verify_stage(root,name,blind) for name in PHASES[:PHASES.index(phase)]}
        require(not (root/f"{phase}.manifest.json").exists(),"already completed")
        p=R.read(root/"protocol.json")
        require(p["scripts"]==scripts() and p["assets"]==pins(blind) and p["config"]==config(p["config"]["tiny"]),"seal")
        require(p["model_files"]==R.model_manifest(Path(p["model_dir"])),"model files")
        tiny=p["config"]["tiny"]
    if tiny:
        torch.set_num_threads(1)
    start=time.perf_counter()
    if phase=="prepare":
        prepare(root,config(tiny))
        p=R.read(root/"protocol.json")
    elif phase.startswith("train-"):
        fit(root,p,phase[6:])
    else:
        {"write":write,"cold-eval":cold,"score":score}[phase](root,p)
    require(pins(blind)==p["assets"] and R.model_manifest(Path(p["model_dir"]))==p["model_files"],"frozen mutation")
    known={f for v in prior.values() for f in v["files"]}
    files=[f for f in sorted(root.rglob("*")) if f.is_file() and not f.name.endswith(".manifest.json")
           and f.relative_to(root).as_posix() not in known]
    require(files,"empty stage")
    R.emit(root/f"{phase}.manifest.json",dict(phase=phase,pid=os.getpid(),seconds=time.perf_counter()-start,
           previous={k:R.digest(root/f"{k}.manifest.json") for k in prior},files=R.hashes(root,files)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=(*PHASES,"precheck","all"),required=True)
    parser.add_argument("--tiny",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--run-dir",type=Path)
    args=parser.parse_args()
    if args.phase=="precheck":
        require(not args.tiny and args.device!="cpu","GPU precheck only")
        R.libraries()
        return precheck()
    require(args.run_dir is not None,"--run-dir required")
    root=args.run_dir.resolve()
    require(root.parent==T.RUNS and "1.7B-09" in root.name and not root.name.startswith("_stage"),"new 09 run only")
    if args.phase=="all":
        for phase in PHASES:
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--phase",phase,"--run-dir",str(root)]
                           +(["--tiny"] if args.tiny else [])+(["--device",args.device] if args.device else []),check=True)
        return
    if args.phase=="prepare":
        require(args.device in (None,"cpu" if args.tiny else "cuda"),"device mismatch")
    R.libraries()
    stage(root,args.phase,args.tiny)


if __name__=="__main__":
    main()

