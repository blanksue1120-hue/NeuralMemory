"""1.7B-13. Offline open dialogue router. Only the directory adapter is trainable."""
import sys
sys.dont_write_bytecode = True
import argparse, json, os, random, re, subprocess, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import multislot_route_a1_09 as A
from multislot_route_a1_09 import (
    W, T, R, U, B, require, DEFAULT, MISS, LEARN, ORACLE, MODES,
    NEW, HOT_BANK, digest, mounted, lora, v5, signals,
)
import router_hardening_09b as H
from router_hardening_09b import (PHASES,NINE,P09,ROUTER_SYS,SlotRouter,router_question_core,
    teacher,validate,DEV_GROUPS,source_cases,writer_path,write,resolve,raw_detection,COMPARE)
NINEB=T.RUNS/"1.7B-09b-full"
P09B={
    "protocol.json":"1c204d35465724d63e4739ef7a3a556ac1838e224d2b554b609cae791763ef7a",
    "cold_input/router.safetensors":"db9f6efe0302687e957bc5685e660d03428b98d2c227490ec8fc19d5257b0df8",
    "router_summary.json":"f36e14d6f2e83b54fd7dad6197d619dfdd228efcce0d7b5cc700b3d98e90881e",
    "write_summary.json":"9454e402bc7f56a482aebbbbc9f52bf69a3440566071190f9360cf5b322a7ccb",
    "case_scores.json":"25e13656d1363a06b0517820d862a3bae6cdcc0ef7e882a3c949da8a424659ac",
    "score.manifest.json":"749edcabc9dd60f94b710da0c4a28248f4919c8b054df290725ae45545f10539"}
SEALS=H.SEALS+["SEALED_09B_MATCH"]

def pins(cold=False):
    assets=H.pins(cold)
    R.verify(NINEB,{k:v for k,v in P09B.items() if not cold or k!="case_scores.json"})
    p=R.read(NINEB/"protocol.json")
    require(p["scripts"]==H.scripts() and p["assets"]==assets and p["seals"]==H.SEALS,"09b ancestry")
    chain={}
    for phase in PHASES:
        path=NINEB/f"{phase}.manifest.json"
        m=R.read(path)
        require(m["phase"]==phase and m["previous"]==chain,"09b manifest chain")
        chain[phase]=R.digest(path)
        for f in dict(prepare=["protocol.json"],write=["write_summary.json"],score=["case_scores.json"],
                      **{"train-router":["cold_input/router.safetensors","router_summary.json"]}).get(phase,[]):
            require(m["files"][f]==P09B[f],"09b source binding")
    return assets|{NINEB.name:P09B}

def scripts():
    path=Path(__file__).resolve()
    return H.scripts()|{f.name:R.digest(f) for f in (path,path.with_name("audit_"+path.name))}

def config(tiny):
    return H.config(tiny)|dict(seed=171301,steps=2 if tiny else 1200,router_steps=2 if tiny else 1200,warmup=120)


from functools import lru_cache
CACHE=Path(".cache/open_dialogue")
NC=CACHE/"xywang1__NaturalConv"
KD=CACHE/"thu-coai__kdconv"
DOM=("film","music","travel")
SPLITS=("train","dev","test")
GREET=re.compile(r"(?:(?:嗨|哈喽|你好|您好|早上好|晚上好|下午好|早安|晚安|拜拜|再见|回见|回头见|下次聊|先这样|去忙吧|有空再聊|谢谢|多谢|感谢|不客气|没事|没关系|不好意思|抱歉|对不起|打扰了|好的|好吧|好呀|好啊|嗯嗯|嗯啊|哦哦|哈哈+|呵呵+|嘿嘿+|嘻嘻+|哇塞|天哪|厉害|真棒|可以呀|没问题|当然可以|是啊|是呀|是的|对呀|对的|没错|确实|我也觉得|挺好的|很有道理|你说得对|原来如此|这样啊|真的吗|不会吧|最近怎么样|最近忙吗|在干嘛呢|在忙什么|吃了吗|睡了吗|好久不见)[呀呢哦吧哇啊啦嘛哈嗯哟么噢了的~～，,。.！!？?、…\s]*)+")
FILL=re.compile(r"^(?:(?:诶|欸|哎|哎呀|嗯|哦|啊|是吗|是啊|对了|话说|请问|那|好吧|好的|可以啊|当然|哈哈+|嘿嘿+)[，,]\s*)+")
DISCLOSE=re.compile(r"平时|经常|习惯|喜欢|爱|讨厌|偏爱|向来|一贯|一般|总是|每天|每次|一直|通常|我叫|我姓|我在|我是|我有|我会|我要|我想|我觉得|我刚|我已经|我家|我爸|我妈|我朋友|我同学|我的|昨天|今天|明天|刚才|上次|今年|明年|去年|记得|听说|据说|改成|换成|定在|通知|安排|注意|负责|上班|出生|毕业|住在|价格|门票|地址|电话|\d")
INTENT=re.compile("吗|嘛|呢|什么|哪|怎么|谁|多少|几|是不是|有没有|知不知道|听过|看过|了解")

def is_pure_chatter(s):
    if not 2<=len(s)<=30 or re.search(r"[【】\[\]：:\n；;]",s):
        return False
    if GREET.fullmatch(s):
        return True
    body=FILL.sub("",s[:-1])
    return bool(4<=len(s)<=28 and s[-1] in "？?" and not re.search("[。！!，,？?]",body)
                and not DISCLOSE.search(body) and INTENT.search(body))

def is_clean_kd_fact(m):
    s=m["message"]
    if not 16<=len(s)<=85 or re.search(r"[【】\[\]\n？?]",s) or not m.get("attrs"):
        return False
    for a in m["attrs"]:
        for k in ("attrvalue","name"):
            piece=re.split(r"[，,。！!、；;：:（）()？?\n]",a.get(k) or "")[0].strip()
            if len(piece)>=2 and piece in s:
                return True
    return False

def corpus_hashes():
    files=[NC/"dialog_release.json"]+[NC/(s+".txt") for s in SPLITS]+[KD/d/(s+".json") for s in SPLITS for d in DOM]
    return {f.as_posix():R.digest(f) for f in files}

def extract(excluded):
    ids={}
    for split in SPLITS:
        for did in (NC/(split+".txt")).read_text(encoding="utf-8-sig").split():
            require(did not in ids,"NC split id")
            ids[did]=split
    nc=defaultdict(list)
    for d in R.read(NC/"dialog_release.json"):
        if d["dialog_id"] in ids:
            nc[ids[d["dialog_id"]]].extend(t for t in d["content"] if is_pure_chatter(t))
    pools={}
    seen=set(excluded)
    for split in SPLITS:
        data={k:[] for k in ("NC","KD",*DOM)}
        def add(k,s):
            key=T.canon(s)
            if key not in seen:
                data[k].append(s)
                seen.add(key)
        for d in DOM:
            for record in R.read(KD/d/(split+".json")):
                for msg in record["messages"]:
                    s=msg["message"]
                    if is_clean_kd_fact(msg):
                        add(d,s)
                    elif not msg.get("attrs") and is_pure_chatter(s):
                        add("KD",s)
        for s in nc[split]:
            add("NC",s)
        pools[split]=data
    return pools

PREFIXES_TR="常规登记 随手笔录 日常小记 周期清单 例行条目 事务日志 平素纪要 固定明细 基础底册 常态汇总 标准摘记 通用清册".split()
PREFIXES_DV="日常条目 常态笔录 基础记事 例行清册".split()
PREFIXES_O5="日常核录 常规条记 平素明细 周期摘记 固定录单 通用纪要".split()
TOPICS_TR="差旅报销 器材保养 展陈灯光 会务茶歇 库房盘点 门禁值守 书目编校 排练调度 物料申领 票务核销 档案归卷 场馆清扫 巡检路线 货架补给 班车接驳 样本送检 剧务催场 印刷打样 花卉养护 音响调试 邮件分拣 绿植浇灌 餐饮配给 道具清点".split()
TOPICS_DV="图书上架 水电抄表 耗材申购 展板布置 工位整理 器械消毒".split()
TOPICS_O5="账单复核 剧场检票 包裹收寄 样衣熨烫 药箱补货 灯光巡查 车位调度 稿件校对 展柜擦拭 物资领用 餐具消毒 琴房预约".split()
DIR_SCENES_TR="西郊工坊 南岭驿站 东坪分队 北湾营区 西岗班组 南岸库房 东坡林场 北麓哨位 西湖分馆 南街铺面 东村社团 北桥班次".split()
DIR_SCENES_DV="西岭画室 南湾剧社 东亭茶坊 北坡学堂".split()
DIR_SCENES_O4="西关书局 南塘印社 东篱琴馆 北溪陶坊 西浦绣庄 南山木坊 东坞茶室 北苑棋社".split()
META_TR="两边各记各的，别混在一块儿。 这几组档彼此独立，不要弄混。 前后两摊互不相干，分头归档就行。 两者分开核算，千万别串到一起。 这两套账各自独立，切勿合并处理。 各归各的栏位，不要互相覆盖。 两头情况独立存放，别搅和到一处。 这两拨记录互不干涉，分开留底。 两边口径不同，各自单列即可。 两份条目彼此区隔，别混着填。 这两处登记互相独立，别记串了。 两厢各自成档，不要并成一条。".split()
META_DV="两套台账互不牵连，请分开存档。 这两边独立建栏，切忌混为一处。 各自单独归类，别把两头搅一块儿。".split()
META_O3="两头分门别类放好，切莫混淆。 这两份明细彼此独立，不可合并。 两边单设栏位，互不干扰就行。 这两支记录各走各的，别串档。 两处信息各自留存，请勿混记。 两者分开归口，切忌掺和在一起。".split()
O_NAMES="狄涵 滕骁 靳岚 嵇远 岑瑶 晏朗 虞晴 荀铭 窦薇 缪衡 阙宁 甄澈".split()
O_ITEMS=[s.split("/") for s in "笔架材质/青玉/紫檀 信笺底纹/蕉叶纹/水波纹 灯罩形制/菱形/圆筒 茶罐封口/锡盖/木塞 画轴饰头/牛角/素木 折扇扇骨/湘妃竹/乌木".split()]
VOC=[(PREFIXES_TR,TOPICS_TR,DIR_SCENES_TR,META_TR),(PREFIXES_DV,TOPICS_DV,DIR_SCENES_DV,META_DV),(PREFIXES_O5,TOPICS_O5,DIR_SCENES_O4,META_O3)]
def atoms(i):
    pf,topics,dirs,meta=VOC[i]
    return set(pf+topics+dirs+meta+[s[:2] for s in dirs]+(O_NAMES+sum(O_ITEMS,[]) if i==2 else []))


BANKS=("O1_real_chatter_skip","O2_real_kdconv_fact_default","O3_anaphoric_meta_skip",
       "O4_directional_scene_keep","O5_open_topic_prefix_default")
SIZES=((1400,400,600,900,250,450,250,400),(40,16,20,24,8,20,16,16),
       (100,24,50,80,40,48,48,60),(10,2,5,6,4,4,4,10))

@lru_cache(None)
def history():
    old=set()
    for _,obj in H.inventories():
        old.update(T.canon(s) for s in set(H.strings(obj)))
    for i in (0,1):
        old.update(T.canon(s) for s in H.strings([H.TRAIN,H.DEV,H.PLACES,list(H.router_samples_v2(i))]))
    old.update({T.canon(router_question_core(s)) for s in old if "？" in s or "规则：" in s})
    return old

@lru_cache(None)
def pools():
    # Quarantine even embedded names and two-character aliases. Apply this
    # after corpus-wide deduplication so removed rows cannot migrate splits.
    data=extract(history())
    forbidden=set.union(*(split_terms(i) for i in range(3)))
    rx=re.compile("|".join(map(re.escape,sorted(forbidden))))
    return {split:{k:[t for t in seq if not rx.search(T.canon(t))] for k,seq in groups.items()}
            for split,groups in data.items()}

def split_terms(i):
    terms=atoms(i)
    if i!=2:
        names,scenes,items=A.lex(H.DEV if i else H.TRAIN)
        terms.update(names+scenes+[s[:2] for s in scenes]+sum(items,[])+H.PLACES[i].split())
    return terms

def additions(i,tiny=False):
    test=i==2
    nfact,nscoped,nchat,nwrite,nread,ndw,ndr,nmeta=SIZES[i+int(test and tiny)]
    rng=random.Random(171320+i)
    pref,topics,dirs,meta=VOC[i]
    names,scenes,items=(O_NAMES,dirs,O_ITEMS) if test else A.lex(H.DEV if i else H.TRAIN)
    data={k:list(v) for k,v in pools()[SPLITS[i]].items()}
    for seq in data.values():
        rng.shuffle(seq)
    out=[]
    def add(bank,kind,keys,form,gold,read=False,source="",raw="",**ctx):
        text=form.format(**ctx)
        out.append(dict(bank=BANKS[bank-1],kind=kind,keys=keys,form=form,text=text,read=read,
                        gold=gold,source=source,raw=raw))
    def directory(j):
        x,y=rng.sample(dirs,2)
        return ([],[DEFAULT],[x,y],[DEFAULT,x])[j%4]
    def scoped(s,j):
        other=rng.choice([x for x in dirs if x!=s])
        keys=rng.sample([x for x in dirs if x!=s],2) if j%3==0 else [s,other]
        rng.shuffle(keys)
        return keys,s[:2] if j%3==2 else s
    for src in ("NC","KD"):
        for j in range(nchat):
            txt=data[src].pop()
            add(1,"real_chatter_skip",directory(j),"{txt}","=",source=src,raw=txt,txt=txt)
    for j in range(nfact+nscoped):
        d=DOM[j%3]
        txt=data[d].pop()
        if j<nfact:
            add(2,"kdconv_fact_default",directory(j),"{txt}",DEFAULT,source=d,raw=txt,txt=txt)
        else:
            k=j-nfact
            s=dirs[(k if test else k//2)%len(dirs)] if test or k%2==0 else rng.choice(scenes)
            keys,shown=scoped(s,k)
            forms=(("【{s}】{txt}","专列{s}这档：{txt}","归入{s}名下，{txt}"),
                   ("单记在{s}栏：{txt}","只管{s}的情况，{txt}","{s}这一项说的是：{txt}"),
                   ("请划到{s}组内：{txt}","专门记给{s}，{txt}","限定在{s}这边：{txt}"))[i]
            add(4,"kdconv_fact_scoped",keys,forms[(k//3)%3],s,source=d,raw=txt,s=shown,txt=txt)
    leads=(("","还有，","别忘了，","对了，","提醒一句，","我再强调下，","麻烦了，","听清哦，","说清楚点，","再交代下，"),
           ("","补充下，","记清楚，","请留意，","多说一句，","我重申一下，"),
           ("","顺便提下，","再叮嘱一句，","说在前面，","先提醒你，","再提一遍，","劳驾，","特别说明下，","先交代下，","我多嘴一句，"))[i]
    for j in range(nmeta):
        lead=leads[(j//len(meta))%len(leads)]
        add(3,"anaphoric_meta_skip",directory((j+j//len(meta))%3),lead+meta[j%len(meta)],"=")
    # Each column is written separately to avoid shared train/dev/test surface templates.
    styles=[
      ("专为{s}记一笔，{n}把{a}选成{v}。","{s}这组的{n}谈到{a}，一向挑{v}。","仅在{s}范围内，{n}的通报核实无误。",
       "{s}这档的{n}在{a}上挑什么？","说明：只能回称谓。\n提问：{s}名下{n}的反馈准吗？",
       "{p}：{n}在{t}上选了{v}。","{p}：轮到安排{t}时，{n}惯用{v}。","{p}：关于{t}，{n}的来报核实无误。",
       "在{t}上，{n}一向选{v}。","轮到安排{t}时，{n}通常定用{v}。","关于{t}，{n}递交的说明查验无误。",
       "办{t}时{n}常选哪种？","处理{t}要信{n}的消息吗？"),
      ("划入{s}这本账，{n}认定{a}就用{v}。","单记{s}一栏，{n}的{a}照旧用{v}。","就{s}单说，{n}讲的经过查验属实。",
       "只看{s}，{n}的{a}会用哪样？","须知：仅填结论。\n请判断：在{s}那一组{n}说得准不准？",
       "{p}：{t}归{n}经办，定下{v}。","{p}：{n}做{t}总爱选{v}。","{p}：{n}说的{t}已经证实。",
       "{t}交由{n}处理，选定{v}。","碰到{t}时，{n}照例挑{v}。","{n}提到的{t}近况经核对属实。",
       "{n}办起{t}来用哪样？","{t}这事{n}说话可信吗？"),
      ("归到{s}这一组去，{n}的{a}固定用{v}。","只给{s}留档，{n}习惯把{a}定为{v}。","专论{s}的情况，{n}所报事后证明有误。",
       "就{s}而言，{n}给{a}选的是什么？","指引：仅回复一个词。\n问话：{s}那边的{n}消息可靠么？",
       "{p}：{n}负责{t}时一贯用{v}。","{p}：{t}交由{n}，常选的是{v}。","{p}：查过{t}的消息，{n}报得很准。",
       "{n}经手{t}时，一贯定作{v}。","遇到{t}事务，{n}平日总挑{v}。","核查{t}进展后，{n}的汇报确认准确。",
       "{t}这项事务，{n}一向怎么选？","{n}有关{t}的说法能信么？")][i]
    used=set()
    for j in range(ndw+ndr):
        read=j>=ndw
        k=j-ndw if read else j
        op=k%3
        s=dirs[k%len(dirs)] if test else dirs[(k+k//len(dirs))%len(dirs)]
        keys,shown=scoped(s,k if not read else (0 if op==1 else 1))
        kind=("dir_retrieve","dir_missing","dir_wrapped")[op] if read else ("dir_create","dir_reuse","dir_alias")[op]
        form=styles[3+int(op==2) if read else (k//3)%3]
        for _ in range(1000):
            n=rng.choice(names)
            a,v,_=rng.choice(items)
            prompt=(tuple(keys),form.format(s=shown,n=n,a=a,v=v),read)
            if prompt not in used:
                used.add(prompt)
                break
        else:
            raise AssertionError("directional prompt space exhausted")
        add(4,kind,keys,form,MISS if read and op==1 else s,read,s=shown,n=n,a=a,v=v)
    for j in range(nwrite+nread):
        read=j>=nwrite
        form=styles[11+j%2 if read else 5+j%6]
        for attempt in range(500):
            ctx=dict(n=rng.choice(names),t=topics[(j+attempt)%len(topics)],p=pref[(j+j//len(pref)+attempt)%len(pref)],
                     v=rng.choice(("轮流办理","集中办理","分批办理") if not i else
                                  ("当面交接","远程交接") if i==1 else ("分组经办","统一经办")))
            if form.format(**ctx) not in used:
                break
        else:
            raise AssertionError("topic space exhausted")
        used.add(form.format(**ctx))
        add(5,"open_topic_read" if read else "open_topic_prefix_default",[DEFAULT] if read else directory(j),
            form,DEFAULT,read,**ctx)
    return sorted(out,key=lambda x:x["bank"])

def router_samples_v3(dev=False):
    return list(H.router_samples_v2(dev))+additions(int(dev))

def stress(tiny):
    rows=additions(2,tiny)
    require(len({(tuple(r["keys"]),r["read"],router_question_core(r["text"]) if r["read"] else r["text"])
                 for r in rows})==len(rows),"duplicate stress prompt")
    for j,r in enumerate(rows):
        r["case_id"]=f"open-{j:04}"
    def project(fields):
        return [{k:r[k] for k in fields.split()} for r in rows]
    return project("case_id bank keys text read"),project("case_id bank kind gold")

def distribution(rows):
    return H.distribution(rows)|dict(default_writes=sum(not r["read"] and r["gold"]==DEFAULT for r in rows))

def split_checks_v3(train,dev,open_stress_gold):
    base=[list(H.router_samples_v2(i)) for i in (False,True)]
    report=H.split_checks(*base)
    checks=report["checks"]
    tiny=len(open_stress_gold)==50
    require(stress(tiny)[1]==open_stress_gold,"open labels")
    old=history()
    oldforms={T.template(s) for s in old if "{" in s}
    def check(name,**hits):
        for k,v in hits.items():
            require(not v,f"{name}/{k}: {sorted(v)[:4]}")
        checks[name]={k:0 for k in hits}
    archive='\n'.join(old)
    sets=[]
    for i,rs in enumerate((train,dev,additions(2,tiny))):
        tag=SPLITS[i]
        extra=rs
        if i<2:
            require(rs[:len(base[i])]==base[i],"v2 core drift")
            extra=rs[len(base[i]):]
        forms={T.template(x["form"]) for x in extra if x["form"]!="{txt}"}
        real={T.canon(x["raw"]) for x in extra if x["raw"]}
        surfaces={T.canon(x["text"]) for x in extra}
        surfaces.update(T.canon(router_question_core(x["text"])) for x in extra if x["read"])
        lex=atoms(i)
        check(tag+"/history",lex={x for x in lex if x in archive},
              template=forms&oldforms,real=real&old,surface=surfaces&old)
        terms_i=split_terms(i)
        texts_i=real|surfaces|{T.canon(x["text"]) for x in rs}
        joined="\n".join(texts_i)
        sets.append((terms_i,forms,texts_i))
        for j,(terms,templates,texts) in enumerate(sets[:-1]):
            prev="\n".join(texts)
            check(SPLITS[j]+"/"+tag,lex=terms&terms_i,template=templates&forms,surface=texts&texts_i,
                  embedded={x for x in terms if x in joined}|{x for x in terms_i if x in prev})
    distribution(train+dev+additions(2,tiny))
    return report

def prepare(root,c):
    assets=pins()
    official=T.official_pins()
    rows,refs,indices=source_cases(c["tiny"])
    train,dev=[router_samples_v3(i) for i in (False,True)]
    inputs,gold=stress(c["tiny"])
    split=split_checks_v3(train,dev,gold)
    stats={label:distribution(rs) for label,rs in zip(("train","dev"),(train,dev))}
    root.mkdir()
    for name in ("private","cold_input"):
        (root/name).mkdir()
    model=R.MODEL
    if c["tiny"]:
        model=T.tiny_fixture(root,c,[rows,train,dev,inputs,ROUTER_SYS])
        # Fixture writers are initialized once, sealed, never optimized.
        weights=R.load_file(v5(root,c))
        torch.manual_seed(9092)
        for key,w in weights.items():
            if key.endswith(".B"):
                w.normal_(0,.002)
        R.save_file(weights,writer_path(root,c))
        model_obj,_,_=R.load_model(dict(config=c,model_dir=str(model)),False)
        torch.manual_seed(171302)
        fixture=B.lora_tensors(A.attach_router(model_obj,c))
        with torch.no_grad():
            for k,tensor in fixture.items():
                if k.endswith(".B"):
                    tensor.normal_(0,.002)
        R.save_file(fixture,root/"cold_input/router_v2_fixture.safetensors")
    R.emit(root/"cold_input/open_stress.json",inputs)
    R.emit(root/"private/open_stress_gold.json",gold)
    R.emit(root/"private/train_dev.json",[train,dev])
    p=dict(experiment="1.7B-13",corpus=corpus_hashes(),open_counts=dict(Counter(r["bank"] for r in inputs)),
           open_bootstrap=dict(seed=171313,draws=10000),router_system=ROUTER_SYS,config=c,assets=assets,scripts=scripts(),official=T.OFFICIAL,
           model_dir=str(model),model_files=R.model_manifest(model) if c["tiny"] else official,
           splits=split,router=stats,counts=A.overview(rows),rows=digest(rows),seals=SEALS,
           writer_sha256=R.digest(writer_path(root,c)),router_rank=8,router_alpha=16,
           bootstrap=dict(draws=10000,seed=171309,cluster="mirror trajectory pair",strata="bank"),
           budget=dict(bytes=80,cap=48),selection="highest dev exact, earliest tie")
    p["memkv"]=U.memory_protocol(root,c,p,None)
    R.emit(root/"private/episodes.json",rows)
    R.emit(root/"private/full.json",refs)
    R.emit(root/"private/v2_indices.json",indices)
    if not c["tiny"]:
        R.verify(root,{k:P09[k] for k in ("private/episodes.json","private/full.json")})
    R.emit(root/"protocol.json",p)
    print(*SEALS,"questions",len(indices),"comparisons",len(split["checks"]),"violations=0 overflow=0",stats,p["open_counts"],flush=True)


def fit(root,p):
    c=p["config"]
    records,dev=R.read(root/"private/train_dev.json")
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




def open_read(reader,root,p):
    samples=R.read(root/"cold_input/open_stress.json")
    answers={}
    for tag,path in (("v2",root/"cold_input/router_v2_fixture.safetensors" if p["config"]["tiny"] else NINEB/"cold_input/router.safetensors"),
                     ("v3",lora(root,"router"))):
        with mounted(reader,path,True):
            outputs=SlotRouter(reader.model,reader.tok,p["config"]).run(samples,challenge=False)
        for q,r in zip(samples,outputs,strict=True):
            r["routing_input"]=router_question_core(q["text"]) if q["read"] else q["text"]
            r["case_id"]=q["case_id"]
        answers[tag]=outputs
    R.emit(root/"open_stress_pred.json",answers)

def open_score(root):
    samples=R.read(root/"cold_input/open_stress.json")
    labels=R.read(root/"private/open_stress_gold.json")
    preds=R.read(root/"open_stress_pred.json")
    result={}
    for bank in ("O_ALL",*BANKS):
        idx=[j for j,x in enumerate(samples) if bank=="O_ALL" or x["bank"]==bank]
        entry={"n":len(idx)}
        scores={}
        for tag in ("v2","v3"):
            hits=[]
            for j in idx:
                q,g,r=samples[j],labels[j],preds[tag][j]
                require(q["case_id"]==g["case_id"]==r["case_id"],"open pairing")
                hits.append([r["text"]==g["gold"],SlotRouter.normalized(r["text"],q["keys"],q["read"])==g["gold"]])
            scores[tag]=np.array(hits,dtype=np.int64)
            entry[tag]=dict(zip(("raw_exact","norm_exact"),scores[tag].mean(axis=0).tolist()))
        dif=scores["v3"]-scores["v2"]
        rng=np.random.default_rng(171313)
        draws=np.concatenate([dif[rng.integers(len(idx),size=(500,len(idx)))].mean(axis=1) for _ in range(20)])
        entry["v3 - v2"]={key:dict(delta=float(dif[:,j].mean()),ci95=np.quantile(draws[:,j],[.025,.975]).tolist())
                           for j,key in enumerate(("raw_exact","norm_exact"))}
        result[bank]=entry
    return result

@torch.no_grad()
def cold(root,p):
    blocked=[]
    for f in [root/"private/episodes.json", NINE/"private/full.json", NINEB/"case_scores.json",root/"hot_ref.json"]:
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
    open_read(reader,root,p)
    require(before==reader.fingerprint(),"cold mutation")
    R.emit(root/"cold_summary.json",dict(banks=stats,frozen=before,private_open_blocked=True,blocked=blocked))




def paired(rows,baseline):
    """Within each bank resample entire mirrored clusters, including multi-question episodes."""
    by=A.groups(rows)
    ref=A.groups(baseline)
    result={}
    for name,group in {"all":rows,**by}.items():
        old=baseline if name=="all" else ref[name]
        names=[(key,base) for key in COMPARE for base in ("v2","oracle")]
        clusters=defaultdict(lambda:defaultdict(list))
        for row,prev in zip(group,old,strict=True):
            require(all(row[f]==prev[f] for f in ("bank","pair","side","shape","answerable","target")),"case drift")
            x=row["metrics"]
            delta=[]
            for metric,base in names:
                y=(prev["metrics"][metric] if base=="v2" else
                   1 if metric in ("router_exact","raw_exact") else x[metric.replace(LEARN,ORACLE)])
                delta.append(x[metric]-y)
            clusters[row["bank"]][row["pair"]].append(delta+[1])
        rng=np.random.default_rng(171309)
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
            key+" v3 - "+base:dict(delta=float(obs[j]/obs[-1]),ci95=ranges[:,j].tolist())
            for j,(key,base) in enumerate(names)})
    return result


def score(root,p):
    rows=A.records(root)
    ix=R.read(root/"private/v2_indices.json")
    archive=R.read(NINEB/"case_scores.json")
    old=[archive[j] for j in ix]
    require(len(rows)==len(ix) and len(set(ix))==len(ix),"paired rows")
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/f"{HOT_BANK}_pred.json")["signals"][:64],"hot/cold")
    w=R.read(root/"write_summary.json")
    cold_stats=R.read(root/"cold_summary.json")
    R.emit(root/"case_scores.json",rows)
    R.emit(root/"result.json",dict(summary=A.summary(rows),detection=A.detection(rows),raw_detection=raw_detection(root),
           write_accuracy=A.write_accuracy(root),hot_cold=dict(exact=64,max_abs=0.),bootstrap=p["bootstrap"],
           open_stress=open_score(root),paired=paired(rows,old),v2_sha256=P09B["case_scores.json"],write=w["banks"],read=cold_stats["banks"],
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
        require(p["experiment"]=="1.7B-13" and p["scripts"]==scripts() and p["assets"]==pins(blind)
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
    require(root.parent==T.RUNS and "1.7B-13" in root.name and not root.name.startswith("_stage"),"new 13 run only")
    if args.phase=="all":
        for phase in PHASES:
            subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--phase",phase,"--run-dir",str(root)]
                           +(["--tiny"] if args.tiny else [])+(["--device",args.device] if args.device else []),check=True)
        return
    R.libraries()
    stage(root,args.phase,args.tiny,args.device)


if __name__=="__main__":
    main()
