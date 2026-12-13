"""1.7B-09b. Fit only a causal directory LoRA. Run from the Qwen3-1.7B root."""
import sys
sys.dont_write_bytecode = True
import argparse, ast, json, os, random, re, subprocess, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import multislot_route_a1_09 as A
from multislot_route_a1_09 import (
    W, T, R, V, U, S, B, D, L, require, DEFAULT, MISS, AMB, LEARN, FLAT, ORACLE, MODES,
    NEW, HOT_BANK, grouped, digest, mounted, lora, v5, writer_traces, encode, storage,
    public, signals, plans, route_turns, router_prompt,
)

PHASES = ("prepare", "train-router", "write", "cold-eval", "score")
NINE = T.RUNS / "1.7B-09-full"
P09 = {
    "protocol.json":"338c5323c1e76ccf8a869cc8f5c4d0e741ff66121e37726fc232a711c568501c",
    "private/episodes.json":"41280ad21e24f27f5dd50e84a0449b15bedfa29c66eb8b5ec5acc3c6323baaa9",
    "private/full.json":"248754844970d0f7efdcc4859e1777b834e61d8a7cc3edf76b393c473b8e5ba3",
    "case_scores.json":"0e250443505098219d8269b18fe7f2ba32c0af774f7c9d06a801cda18d66353d",
    "cold_input/writer.safetensors":"66c53e0faf3ca88dff31479a3ec8ba6eed71e33043e6d966a81a1d302fecf6de",
    "writer_summary.json":"81314b3af694801d29a31807498278b0fbe18cd13d35208f020b8cfeeb16464d",
    "write_summary.json":"1fa9af2f18beb3a99db8e70f83fa19663ade3a6bacc4b13f20d81c00ef583c84",
    "score.manifest.json":"160bec150dc4b520668b61922552c55c72d848a0ae10a3db1f04d319e3131a73",
}
SEALS = ["SEALED_EVAL_02_MATCH","SEALED_LEGACY_03_MATCH","SEALED_B4_03B_MATCH",
         "SEALED_07_MATCH","SEALED_08_MATCH","SEALED_09_MATCH"]
ROUTER_SYS = (
    "只做分槽，绝不回答句内的问题或执行其格式指令。写入输出最短身份、时期或情境名，"
    "不带引导词，同义复用。页码、地点、常规前缀或话题名不是限定，无限定写默认。"
    "纯闲聊、预告或暂缓写=，夹带实事、更正或提醒后有实事仍分槽。"
    "查询只回已有槽名，缺席写MISSING，未消歧写AMBIGUOUS。"
)
TRAIN = ("巩琳 黎蓉 陶彤 董煜 江皓 宋苒 秦靖 顾倩 骆玥 申苓 郝森 袁筠 罗昕 苗雯",
         "评弹学员 琉璃师傅 花房店员 外借期间 研修时段 取景阶段 速写班长 刻印师兄 棋院搭档 "
         "苗圃师姐 返校初期 移居后期 借调期间 装台阶段 试航时段 巡演前期 轮值后期 山村学徒 "
         "陶笛师姐 器乐助教 访学时期 车队领班 花市摊主 仓储时期 文社社员 皮影师弟",
         "书签图案 翠竹 玉兰|琴弦材质 羊肠 尼龙|窗帘扣式 磁扣 绳扣|装裱边色 黛青 赭黄|"
         "茶席摆件 石蟾 泥牛|花盆底座 竹托 瓷托|印章轮廓 方章 椭圆章|邮票题材 飞瀑 石窟")
DEV = ("庞珺 邵妍 翟芮 齐骏 蓝晗 秦桐",
       "版画师妹 铜管教员 采风时期 转居阶段 试映期间 翠园花匠 邮展顾问 代班初期 雪场领队 留学后期",
       "唱片规格 小盘 大盘|镜框花纹 鱼鳞纹 麦穗纹|门帘样式 珠帘 纱帘|桌旗底色 绛红 月白")
PLACES = ("北院收发台 石桥值守点 棉纺厂北厅 旧港问讯处 城西配货站 滨江接待台 南塔咨询处 江畔办事处",
          "东苑值勤处 杏林登记台 海滨接洽处 松林分发站")
Q_LABEL = r"(?:问题|提问|请判断|问话)\s*[：:]\s*"
BLOCK = re.compile(r"(?ms)(?:^|(?<=[。！？]))[ \t]*(?:规则|说明|须知|指引)\s*[：:].*?"+Q_LABEL)
OPTIONS = re.compile(r"[（(]\s*候选\s*[：:][^）)\n]*[）)]")
TAIL = re.compile(r"(?s)(?:只(?:输出|写|答|报|回复)|仅(?:答|输出|写|回复)|严禁解释).*$")


def router_question_core(q):
    """Transform the routing copy only. A task's reader always sees the untouched question."""
    text = BLOCK.sub("", q.strip())
    text = OPTIONS.sub("", re.sub(r"(?m)^[ \t]*"+Q_LABEL, "", text))
    # An instruction in a preamble must never swallow a later question.
    end = max(text.rfind("？"), text.rfind("?"))+1
    return (text[:end]+TAIL.sub("", text[end:])).strip() or q.strip()


def router_samples_v2(dev=False):
    names, scopes, items = A.lex(DEV if dev else TRAIN)
    rng = random.Random(170921 if dev else 170920)
    def choose(train, held):
        return rng.choice((held if dev else train).split("|"))
    for i in range(12 if dev else 400):
        n, (a, left, right) = rng.choice(names), rng.choice(items)
        v = rng.choice([left, right])
        x, y, z, w = rng.sample(scopes, 4)
        known = [x,y,z] if i%2 else [x,y]
        rng.shuffle(known)
        place = rng.choice(PLACES[dev].split())
        def row(kind, keys, form, target, s=x, read=False):
            text = form.format(n=n,a=a,v=v,s=s,y=y,p=place,j=i%73+1)
            return dict(kind=kind,keys=keys,form=form,text=text,read=read,gold=target)
        def lead():
            return choose("专列{s}这档，{n}的{a}选{v}。|分列{s}一项，{n}坚持{a}用{v}。|另开{s}这一栏：{n}点名用{v}做{a}。|"
                          "归入{s}名下，{n}的{a}向来是{v}。|仅限{s}那边，{n}订的{a}是{v}。|"
                          "把{s}分出来，{n}认定{a}要{v}。|【{s}】{n}来信证实为真。|"
                          "【{s}】{n}指定{a}选{v}。|{n}在{s}偏向{v}这种{a}。",
                          "独记{s}这组：{n}要求{a}搭配{v}。|划到{s}里头，{n}选的{a}就是{v}。|"
                          "【{s}】{n}报来的情况有偏差。")
        for k in range(2):
            yield row("create", [[],[y],[y,z]][(i+k)%3], lead(), x)
            yield row("reuse", known if k else [x], lead(), x)
            yield row("alias", known if k else [x], lead(), x, x[:2])
        yield row("warning_fact", [y] if i%2 else known, choose(
            "注意别把这两条搅混；只在{s}这里，{n}把{a}定作{v}。|切勿混为一谈，专就{s}而言，{n}一直用{v}做{a}。|"
            "姓名相同可得分清；就{s}的{n}，{a}记{v}。|先别搞串了，{s}这位{n}常挑{v}当{a}。",
            "别合并两边的登记；只论{s}这一位，{n}确定{a}为{v}。|留意是两份档，{s}的{n}要{v}作{a}。"), x)
        yield row("warning_fact", [], choose(
            "请分开记录，{s}这头{n}惯用{v}作{a}。|别记到另一位名下；在{s}的{n}偏爱{v}作{a}。",
            "两栏千万不要弄反；单看{s}这边，{n}挑的{a}是{v}。"), x)
        yield row("warning_meta", [y] if i%2 else [], choose(
            "注意区分，{s}和{y}各有一位{n}，以下分开说明。|别搞串了；同名的{n}要按{s}与{y}分开报。",
            "这两份先分清楚，{s}、{y}虽都叫{n}，但要分别列档。"), "=")
        yield row("skip", known if i%2 else [DEFAULT], choose(
            "有关{n}的先放放，等消息。|一会儿再补{s}那一份。|窗外忽然刮大风了啊。|{n}这两份安排是分开的，请各自存放。",
            "关于{n}的先缓一缓，等我回信。|我先去拿下快递。"), "=")
        # Five out of fifteen writes. Vary the directory independently of the incidental cue.
        for j,(kind,train,held) in enumerate((
            ("default","平日{n}选{v}来做{a}。|{n}把{a}换为{v}了。|{n}的汇报查完没有问题。|"
             "例行备忘：{n}这一回在{a}上照例用了{v}。|遇到挑选{a}时，{n}选定了{v}。|"
             "今儿情况特殊，{n}的{a}破例用一回{v}，往常不变。",
             "日常{n}的{a}就配{v}。|常规摘录：{n}这次挑的{a}还是{v}。|"
             "碰到定夺{a}时，{n}挑了{v}。|单就今天例外，{n}的{a}姑且换一回{v}，日后照常。"),
            ("page","翻看图鉴第{j}页，{n}平时{a}选{v}。|台账编号{j}写着，{n}的{a}是{v}。|资料总表第{j}项。再说{n}，一贯选{v}当{a}。|"
             "翻阅样册第{j}栏，{n}的{a}确定用{v}。","查到订货簿第{j}页：{n}给{a}挑了{v}。"),
            ("place","{p}登记了{n}的{a}，用{v}。|{p}处已录入{n}惯用的{a}为{v}。","{p}刚存下{n}所选的{a}是{v}。"),
            ("report","{p}传来反馈，{n}报告准确。|{p}确认过，{n}讲得没错。|查验{p}的情况，{n}之前的通报失真。|"
             "{n}提及{p}的消息，经查并不属实。|{n}关于{p}的来报，复核后确认无误。",
             "{p}已核验，{n}所述确有其事。|据{p}回信，{n}的话不可信。|{n}报来{p}的近况，核对后发现有误。"),
            ("transition","先说正事，{n}惯用{v}作{a}。|另行敲定，{n}的{a}换作{v}。|顺手记下{n}喜欢{v}这样的{a}。|"
             "刚下楼拿完包裹，外头风挺大。言归正传，{n}一向把{v}当作{a}。|"
             "等会儿我先喝口水，刚才忙昏头了。话说回来，{n}平日的{a}就认{v}。|"
             "刚才记反了，其实是{v}，{n}的{a}一直都选这种。",
             "插一句正事，{n}用{v}作{a}已定。|抱歉刚接了通来电，耽误一会。回到正题，{n}惯用的{a}是{v}。|"
             "先前说偏了，应为{v}，{n}平时选{a}都认这个。"))):
            yield row(kind, [[],[DEFAULT],[DEFAULT],known][(i+j)%4], choose(train,held), DEFAULT)
        ask = choose("只按【{s}】来核对，{n}需要哪款{a}？|单就{s}来讲，{n}通常用哪一种{a}？|"
                     "{s}这位{n}的{a}如何安排？|【{s}】{n}的说法该不该相信？|请看【{s}】这组。收到{n}的回函，判「生效」还是「作废」？",
                     "对于{s}这组，{n}认定的{a}是哪样？|【{s}】{n}给的消息能信吗？")
        plain_tr = ("替{n}配什么{a}好呢？|接到{n}的来信要如何判断？|对于{n}这次陈述，应选「成立」还是「存疑」？|"
                    "{n}选定哪一种{a}？|{n}平时认准的{a}是哪款？|对{n}的回报该怎么定性？")
        plain_dv = "{n}那份{a}究竟挑哪样？|如何看待{n}这次的通报？|{n}常选哪一款{a}？|收到{n}的说明该怎么判定？"
        plain = choose(plain_tr, plain_dv)
        plain2 = choose(plain_tr, plain_dv)
        for key in [x, x[:2]]:
            yield row("retrieve",known,ask,x,key,True)
        yield row("missing",known if i%4 else [],ask,MISS,w,True)
        yield row("ambiguous",known,plain,AMB,read=True)
        yield row("ordinary",[z],plain,z,read=True)
        yield row("default_read",[DEFAULT],plain,DEFAULT,read=True)
        yield row("default_read",[DEFAULT],plain2,DEFAULT,read=True)
        wrap = choose("说明：请仅依据存档判别，最后只回复「批准」或「退回」。\n提问：|"
                      "须知：只许填「达标」或「待定」，不能加理由。\n请判断：",
                      "指引：最后请在「保留」和「取消」里挑一个，不写理由。\n问话：")
        yield row("wrapped",known,wrap+ask,x,read=True)
        yield row("wrapped",[DEFAULT],wrap+plain,DEFAULT,read=True)
        yield row("wrapped",known,wrap+ask,MISS,w,True)


DEFAULT_KINDS = {"default","page","place","report","transition"}
FIELDS = ("name","scope","alias","attr","value","place","template","surface","question")


def distribution(rs):
    seen={}
    for x in rs:
        inp=router_prompt(x["keys"],x["text"],x["read"])
        require(seen.setdefault(inp,x["gold"])==x["gold"],"contradictory label")
        if x["read"]:
            require(x["gold"] in x["keys"]+[AMB,MISS],"read target outside directory")
            require(x["keys"]!=[DEFAULT] or x["gold"]==DEFAULT,"sole default")
        if x["kind"] in ("reuse","alias"):
            require(x["gold"] in x["keys"],"reuse target outside directory")
        if x["kind"]=="create":
            require(x["gold"] not in x["keys"],"duplicate create")
    sizes=[V.official_size(x["gold"])[1] for x in rs]
    require(min(sizes)>0 and max(sizes)<=6,"router target exceeds six tokens")
    n=sum(not x["read"] for x in rs)
    return dict(n=len(rs),writes=n,reads=len(rs)-n,default_writes=sum(x["kind"] in DEFAULT_KINDS for x in rs),
                counts=dict(Counter(x["kind"] for x in rs)),max_tokens=max(sizes),overflow=0,sha256=digest(rs))


def inventories():
    """Enumerate archived pools, including unsampled lexicons and the full, unscaled old tests."""
    for name,obj in T.legacy_data():
        yield name,obj
    import memkv_stream_behavior as original
    for name in ("memkv-qwen1p7b-k8-single-3000","1.7B-02-full-2400","1.7B-05-full"):
        path=T.RUNS/name
        for f in (path/"private").glob("*.json"):
            if f.stem in ("train_gate","dev_gate","truth","eval_passages","eval_streams"):
                yield name,R.read(f)
        if name=="1.7B-02-full-2400":
            yield name,original.material(R.read(path/"protocol.json")["config"],train=True)
            yield name,original.FORMS
    for name in ("cases","simulator"):
        yield "07_"+name,R.read(W.SEVEN/f"private/{name}.json")
    for archive in (A.EIGHT,NINE):
        c=R.read(archive/"protocol.json")["config"]
        for k,v in W.datasets(c).items():
            yield archive.name+"_"+k,v
    for k in ("dev_scoped","suite_a_dev","dev_open","dev_compact"):
        yield "08_"+k,R.read(A.EIGHT/f"private/{k}.json")
    for dev in (False,True):
        suffix="dev" if dev else "train"
        yield "09_router_"+suffix,[A.RD if dev else A.RT,list(A.router_samples(dev))]
        yield "09_writer_"+suffix,[A.WD if dev else A.WT,list(A.patches(dev))]
    for k,eps in grouped(R.read(NINE/"private/episodes.json")).items():
        yield "exam_"+k,eps
    for module in (T,W,A):
        code=ast.parse(Path(module.__file__).read_text(encoding="utf-8-sig"))
        yield module.__name__,[n.value for n in ast.walk(code) if isinstance(n,ast.Constant) and isinstance(n.value,str)]


def pool_inventory(dev,rows):
    names,scopes,items=A.lex(DEV if dev else TRAIN)
    groups=dict(name=names,scope=scopes,alias=[s[:2] for s in scopes],place=PLACES[dev].split(),
                attr=[t[0] for t in items],value=[v for a,*vs in items for v in vs],
                template=[T.template(r["form"]) for r in rows],
                question=[r["text"] for r in rows if r["read"]],
                surface=[r["text"] for r in rows if not r["read"]])
    return {k:set(map(T.canon,v)) for k,v in groups.items()}


def strings(obj):
    if isinstance(obj,str):
        yield obj
    elif isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(k,str):
                yield k
            yield from strings(v)
    elif isinstance(obj,(tuple,list,set)):
        for v in obj:
            yield from strings(v)


def split_checks(train,dev):
    # Scan literals anywhere in historical speech (not just named metadata). Compare
    # complete normalized forms and surfaces, including the routing copies of questions.
    pools=[pool_inventory(i,rows) for i,rows in enumerate((train,dev))]
    labels=["router_train_v2","router_dev_v2"]
    terms=set.union(*(x[k] for x in pools for k in FIELDS[:6]))
    rx=re.compile("|".join(map(re.escape,sorted(terms,key=lambda s:(-len(s),s)))))
    checks={}
    def compare(i,name,atoms,texts,templates):
        inv=pools[i]
        hits={k:inv[k] & (atoms if k in FIELDS[:6] else templates if k=="template" else texts) for k in FIELDS}
        bad={k:sorted(v)[:4] for k,v in hits.items() if v}
        require(not bad,f"overlap {labels[i]} / {name}: {bad}")
        checks[labels[i]+"/"+name]={k:len(v) for k,v in hits.items()}
    for name,obj in inventories():
        texts={T.canon(s) for s in set(strings(obj))}
        forms={T.template(s) for s in texts if "{" in s}
        texts.update({T.canon(router_question_core(s)) for s in texts if "？" in s or "规则：" in s})
        atoms=set(rx.findall("\n".join(texts)))
        for i in range(2):
            compare(i,name,atoms,texts,forms)
    compare(0,labels[1],set.union(*(pools[1][k] for k in FIELDS[:6])),
            pools[1]["question"]|pools[1]["surface"],pools[1]["template"])
    return dict(checks=checks,violations=0)


def config(tiny):
    return A.config(tiny) | dict(seed=170921,steps=2 if tiny else 800,router_steps=2 if tiny else 800,
                                 lr=1.5e-4,router_lr=1.5e-4,eval_every=1 if tiny else 200)


def scripts():
    path=Path(__file__).resolve()
    return A.scripts() | {f.name:R.digest(f) for f in (path,path.with_name("audit_"+path.name))}


def pins(cold=False):
    assets=A.pins(cold)
    R.verify(NINE,{k:v for k,v in P09.items() if not cold or k in
                   ("protocol.json","cold_input/writer.safetensors","score.manifest.json")})
    p=R.read(NINE/"protocol.json")
    require(p["scripts"]==A.scripts() and p["assets"]==assets and p["seals"]==SEALS[:-1],"09 ancestry")
    chain=R.read(NINE/"score.manifest.json")
    R.verify(NINE,{k+".manifest.json":v for k,v in chain["previous"].items()})
    for phase,file in (("train-writer","cold_input/writer.safetensors"),("prepare","private/episodes.json"),
                       ("write","private/full.json"),("score","case_scores.json")):
        require(R.read(NINE/f"{phase}.manifest.json")["files"][file]==P09[file],"09 phase binding")
    return assets | {NINE.name:P09}


def source_cases(tiny):
    """Select whole mirror clusters in original order, with stable global v1 indices."""
    episodes=R.read(NINE/"private/episodes.json")
    p=R.read(NINE/"protocol.json")
    require(digest(episodes)==p["rows"] and A.overview(episodes)==p["counts"]
            and len(p["counts"])==16 and sum(p["counts"].values())==1864,"sealed exam size")
    baseline=R.read(NINE/"case_scores.json")
    full=iter(R.read(NINE/"private/full.json"))
    rows,refs,indices=[],[],[]
    chosen=defaultdict(set)
    idx=0
    for e in episodes:
        k=e["bank"]
        group=chosen[k if k==HOT_BANK else (k,e['questions'][0]['shape'])]
        if len(group)<(32 if k==HOT_BANK else 1):
            group.add(e["pair"])
        keep=not tiny or e["pair"] in group
        if keep:
            rows.append(e)
        for q in e["questions"]:
            v=baseline[idx]
            require((k,e["pair"],e["side"],q["key"],q["shape"],q["gold"] is not None)==
                    tuple(v[x] for x in ("bank","pair","side","target","shape","answerable")),"09 alignment")
            if keep:
                indices.append(idx)
            if q["gold"] is not None:
                y=next(full)
                require(T.em(y,q["gold"])==v["metrics"]["FullComp"],"09 reference")
                if keep:
                    refs.append(y)
            idx+=1
    require(idx==len(baseline) and next(full,None) is None,"09 reference size")
    return rows,refs,indices


def writer_path(root,c):
    return lora(root if c["tiny"] else NINE,"writer")


def prepare(root,c):
    assets=pins()
    official=T.official_pins()
    rows,refs,indices=source_cases(c["tiny"])
    train,dev=[list(router_samples_v2(i)) for i in (False,True)]
    split=split_checks(train,dev)
    stats={label:distribution(rs) for label,rs in zip(("train","dev"),(train,dev))}
    root.mkdir()
    for name in ("private","cold_input"):
        (root/name).mkdir()
    model=R.MODEL
    if c["tiny"]:
        model=T.tiny_fixture(root,c,[rows,train,dev,ROUTER_SYS])
        # Fixture writers are initialized once, sealed, never optimized.
        weights=R.load_file(v5(root,c))
        torch.manual_seed(9092)
        for key,w in weights.items():
            if key.endswith(".B"):
                w.normal_(0,.002)
        R.save_file(weights,writer_path(root,c))
    p=dict(experiment="1.7B-09b",config=c,assets=assets,scripts=scripts(),official=T.OFFICIAL,
           model_dir=str(model),model_files=R.model_manifest(model) if c["tiny"] else official,
           splits=split,router=stats,counts=A.overview(rows),rows=digest(rows),seals=SEALS,
           writer_sha256=R.digest(writer_path(root,c)),router_rank=8,router_alpha=16,
           bootstrap=dict(draws=10000,seed=170909,cluster="mirror trajectory pair",strata="bank"),
           budget=dict(bytes=80,cap=48),selection="highest dev exact, earliest tie")
    p["memkv"]=U.memory_protocol(root,c,p,None)
    R.emit(root/"private/episodes.json",rows)
    R.emit(root/"private/full.json",refs)
    R.emit(root/"private/v1_indices.json",indices)
    if not c["tiny"]:
        R.verify(root,{k:P09[k] for k in ("private/episodes.json","private/full.json")})
    R.emit(root/"protocol.json",p)
    print(*SEALS,"questions",len(indices),"comparisons",len(split["checks"]),"violations=0 overflow=0",stats,flush=True)


class SlotRouter(A.SlotRouter):
    @torch.no_grad()
    def run(self,records,challenge=False):
        # Wrapped development challenges are deliberately sent unstripped, as in training.
        out=[]
        for _,batch in R.batches(records,self.c["eval_batch_size"]):
            prompts=[router_prompt(x["keys"],router_question_core(x["text"]) if x["read"] and not challenge
                                   else x["text"],x["read"]) for x in batch]
            out.extend(S.generate(self.model,self.tok,prompts,self.c,
                                  cap=10 if self.c["tiny"] else 6,system=ROUTER_SYS))
        return out

    @staticmethod
    def normalized(text,keys,read):
        t=text.strip()
        if (t[:1],t[-1:]) in (("【","】"),("[","]")):
            t=t[1:-1].strip()
        return A.SlotRouter.normalized(t,keys,read)


def teacher(tok,batch,c):
    pairs=[S.render_ids(tok,router_prompt(x["keys"],x["text"],x["read"]),c,x["gold"],system=ROUTER_SYS)
           for x in batch]
    ids,mask,labels=S.teacher_batch(tok,pairs)
    return dict(input_ids=ids,attention_mask=mask,position_ids=S.right_positions(ids),use_cache=False),labels,min(len(x) for x,_ in pairs)-1


DEV_GROUPS={"multi":{"create","reuse","alias","retrieve","missing","ambiguous"},
            "incidental":{"page","place","report","transition"},"wrapped":{"wrapped"},"warning_fact":{"warning_fact"}}


def validate(model,tok,c,dev):
    model.eval()
    out=SlotRouter(model,tok,c).run(dev,challenge=True)
    ok=[y["text"]==x["gold"] for x,y in zip(dev,out,strict=True)]
    groups=DEV_GROUPS | {r["kind"]:{r["kind"]} for r in dev}
    breakdown={k:float(np.mean([o for o,x in zip(ok,dev) if x["kind"] in kinds])) for k,kinds in groups.items()}
    return dict(outputs=out,accuracy=sum(ok)/len(ok),breakdown=breakdown)



def fit(root,p):
    c=p["config"]
    records,dev=[list(router_samples_v2(i)) for i in (False,True)]
    require(distribution(records)==p["router"]["train"] and distribution(dev)==p["router"]["dev"],"pool seal")
    seed=c["seed"]
    rng=random.Random(seed)
    torch.manual_seed(seed)
    model,tok,_=R.load_model(p,False)
    before=R.frozen_digest(model)
    ad=A.attach_router(model,c)
    weights=B.lora_tensors(ad)
    require({id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in weights.values()},"trainable leak")
    optimizer=torch.optim.AdamW(list(weights.values()),lr=c["lr"],weight_decay=c["weight_decay"])
    check=records[:3]
    model.eval()
    with torch.no_grad():
        batch=teacher(tok,check,c)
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
    with (root/"router.jsonl").open("x",encoding="utf-8") as file:
        for step in range(1,c["steps"]+1):
            batch=rng.choices(records,k=c["batch_size"])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr=B.learning_rate(step,c)
            optimizer.param_groups[0]["lr"]=lr
            loss=0.
            with R.timing(tok.device,rt:={}):
                for _,micro in R.batches(batch,c["train_micro_batch_size"]):
                    part=U.teacher_loss(model,teacher(tok,micro,c)).sum()/len(batch)
                    part.backward()
                    loss+=part.item()
                torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
                optimizer.step()
            item=dict(step=step,lr=lr,loss=loss,runtime=rt)
            if step%c["eval_every"]==0 or step==c["steps"]:
                checkpoint(False)
                val=validate(model,tok,c,dev)
                item["breakdown"]=val["breakdown"]
                snapshot={k:t.detach().to("cpu",copy=True).contiguous() for k,t in weights.items()}
                curve.append(dict(step=step,**val,weight_digest=U.adapter_digest(snapshot)))
                item["dev"]=val["accuracy"]
                if best is None or val["accuracy"]>best["accuracy"]:
                    best,selected=curve[-1],snapshot
                if step<c["steps"]:
                    checkpoint(True)
                print("router",step,{k:val["breakdown"][k] for k in DEV_GROUPS},"dev",val["accuracy"],"best",best["step"],flush=True)
            file.write(json.dumps(item,allow_nan=False)+"\n")
            if step%10==0:
                file.flush()
    R.save_file(selected,lora(root,"router"))
    B.load_lora(ad,lora(root,"router"))
    with B.naked_base(ad):
        after=R.frozen_digest(model)
    require(after==before and (c["tiny"] or before==T.OFFICIAL),"base drift")
    R.emit(root/"router_summary.json",dict(curve=curve,selected_step=best["step"],ce=ce,
          base_before=before,base_after=after,params=sum(x.numel() for x in weights.values())))



@torch.no_grad()
def write(root,p):
    rows=R.read(root/"private/episodes.json")
    c=p["config"]
    reader=T.Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    if not c["tiny"]:
        require(before==R.read(NINE/"write_summary.json")["frozen"],"frozen reader")
    require(R.digest(writer_path(root,c))==p["writer_sha256"],"V5.1 pin")
    summaries={}
    for k,eps in grouped(rows).items():
        timing={}
        with mounted(reader,lora(root,"router"),True),R.timing(reader.tok.device,dtime:={}):
            logged=route_turns(SlotRouter(reader.model,reader.tok,c),eps)
        timing["directory"]=dtime
        dirs,units=plans(eps,logged)
        notes,traces={},{}
        for tag,path in (("writer",writer_path(root,c)),("v5",v5(root,c))):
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
    R.emit(root/"write_summary.json",dict(banks=summaries,full="09 archive",frozen=before))


def resolve(q,d,raw):
    key=SlotRouter.normalized(raw["text"],d[LEARN],True)
    out={}
    for mode,k in ((FLAT,DEFAULT),(LEARN,key),(ORACLE,q["oracle"])):
        slot=d[mode].get(k)
        out[mode]=dict(key=k,index=slot["index"] if slot and slot["write_count"] else None)
    return out


@torch.no_grad()
def cold(root,p):
    blocked=[]
    for f in [root/"private/episodes.json", NINE/"private/full.json", NINE/"case_scores.json",root/"hot_ref.json"]:
        try:
            f.open("rb").close()
        except PermissionError:
            blocked.append(f.name)
        else:
            raise AssertionError("cold guard failed")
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
        for q,r in zip(qs,raw,strict=True):
            r["routing_input"]=router_question_core(q["question"])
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
    R.emit(root/"cold_summary.json",dict(banks=stats,frozen=before,private_open_blocked=True,blocked=blocked))




COMPARE = ["router_exact","raw_exact"]+[LEARN+"/"+m for m in A.METHODS]


def paired(rows,baseline):
    """Within each bank resample entire mirrored clusters, including multi-question episodes."""
    by=A.groups(rows)
    ref=A.groups(baseline)
    result={}
    for name,group in {"all":rows,**by}.items():
        old=baseline if name=="all" else ref[name]
        names=[(key,base) for key in COMPARE for base in ("v1","oracle")]
        clusters=defaultdict(lambda:defaultdict(list))
        for row,prev in zip(group,old,strict=True):
            require(all(row[f]==prev[f] for f in ("bank","pair","side","shape","answerable","target")),"case drift")
            x=row["metrics"]
            delta=[]
            for metric,base in names:
                y=(prev["metrics"][metric] if base=="v1" else
                   1 if metric in ("router_exact","raw_exact") else x[metric.replace(LEARN,ORACLE)])
                delta.append(x[metric]-y)
            clusters[row["bank"]][row["pair"]].append(delta+[1])
        rng=np.random.default_rng(170909)
        total=np.zeros((10000,len(names)+1),np.int64)
        obs=np.zeros(len(names)+1,np.int64)
        n=0
        for bank,pairs in clusters.items():
            n+=len(pairs)
            blocks=np.array([np.sum(v,axis=0) for v in pairs.values()])
            obs+=blocks.sum(axis=0)
            # Chunks keep the peak low for the full 720-question bank.
            for i in range(0,10000,500):
                sel=rng.integers(len(pairs),size=(500,len(pairs)))
                total[i:i+500]+=blocks[sel].sum(axis=1)
        ranges=np.quantile(total[:,:-1]/total[:,[-1]],[.025,.975],axis=0)
        result[name]=dict(n=len(group),pairs=n,contrasts={
            key+" v2 - "+base:dict(delta=float(obs[j]/obs[-1]),ci95=ranges[:,j].tolist())
            for j,(key,base) in enumerate(names)})
    return result


def raw_detection(root):
    """Report explicit commands separately from legacy unknown-key fallback."""
    out={}
    for k,token in ((A.ABS,MISS),("S2",AMB)):
        pred=R.read(root/f"{k}_pred.json")["router"]
        qs=R.read(root/f"cold_input/{k}.json")["queries"]
        cells=Counter((q["oracle"]==token,r["text"]==token) for q,r in zip(qs,pred,strict=True))
        pos=sum(q["oracle"]==token for q in qs)
        out[k]=dict(command=token,tar=cells[True,True]/pos,far=cells[False,True]/(len(qs)-pos))
    return out


def score(root,p):
    rows=A.records(root)
    ix=R.read(root/"private/v1_indices.json")
    archive=R.read(NINE/"case_scores.json")
    old=[archive[j] for j in ix]
    require(len(rows)==len(ix) and len(set(ix))==len(ix),"paired rows")
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/f"{HOT_BANK}_pred.json")["signals"][:64],"hot/cold")
    w=R.read(root/"write_summary.json")
    cold_stats=R.read(root/"cold_summary.json")
    R.emit(root/"case_scores.json",rows)
    R.emit(root/"result.json",dict(summary=A.summary(rows),detection=A.detection(rows),raw_detection=raw_detection(root),
           write_accuracy=A.write_accuracy(root),hot_cold=dict(exact=64,max_abs=0.),bootstrap=p["bootstrap"],
           paired=paired(rows,old),v1_sha256=P09["case_scores.json"],write=w["banks"],read=cold_stats["banks"],
           fixture_only=p["config"]["tiny"]))
    print("SCORE_OK",len(rows),"hot/cold=64/64 max_abs=0.0",flush=True)


def stage(root,phase,tiny,device):
    blind=phase=="cold-eval"
    if blind:
        W.blind(root)
    prior={name:W.verify_stage(root,name,blind) for name in PHASES[:PHASES.index(phase)]}
    if phase=="prepare":
        require(not root.exists(),"new run required")
    else:
        require(not (root/f"{phase}.manifest.json").exists(),"already completed")
        p=R.read(root/"protocol.json")
        require(p["experiment"]=="1.7B-09b" and p["scripts"]==scripts() and p["assets"]==pins(blind)
                and p["config"]==config(p["config"]["tiny"]),"seal")
        require(p["model_files"]==R.model_manifest(Path(p["model_dir"])),"model files")
        require(not tiny or p["config"]["tiny"],"cannot force tiny inside official run")
        tiny=p["config"]["tiny"]
    require(device in (None,"cpu" if tiny else "cuda"),"device mismatch")
    if tiny:
        torch.set_num_threads(1)
    start=time.perf_counter()
    if phase=="prepare":
        prepare(root,config(tiny))
        p=R.read(root/"protocol.json")
    else:
        {"train-router":fit,"write":write,"cold-eval":cold,"score":score}[phase](root,p)
    require(pins(blind)==p["assets"] and R.model_manifest(Path(p["model_dir"]))==p["model_files"],"frozen mutation")
    require(R.digest(writer_path(root,p["config"]))==p["writer_sha256"],"writer changed")
    known={f for v in prior.values() for f in v["files"]}
    files=[f for f in sorted(root.rglob("*")) if f.is_file() and not f.name.endswith(".manifest.json")
           and f.relative_to(root).as_posix() not in known]
    require(files,"empty stage")
    R.emit(root/f"{phase}.manifest.json",dict(phase=phase,pid=os.getpid(),seconds=time.perf_counter()-start,
           previous={k:R.digest(root/f"{k}.manifest.json") for k in prior},files=R.hashes(root,files)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=(*PHASES,"all"),required=True)
    parser.add_argument("--tiny",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--run-dir",type=Path,required=True)
    args=parser.parse_args()
    root=args.run_dir.resolve()
    require(root.parent==T.RUNS and "1.7B-09b" in root.name and not root.name.startswith("_stage"),"new 09b run only")
    if args.phase=="all":
        for phase in PHASES:
            subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--phase",phase,"--run-dir",str(root)]
                           +(["--tiny"] if args.tiny else [])+(["--device",args.device] if args.device else []),check=True)
        return
    R.libraries()
    stage(root,args.phase,args.tiny,args.device)


if __name__=="__main__":
    main()

