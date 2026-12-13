"""Synthetic paired worlds for choosing whether to clarify before updating a memory."""
from collections import defaultdict
import itertools
import random

from free_one_question_trial import identifier

# Two public entries per request. Topic, wording and speaker banks do not overlap across splits.
DOMAINS={
 "train":[("订户版式","山茶月刊","海棠月刊","山茶花的月刊"),("通知渠道","象棋队","围棋队","下象棋的队"),
          ("节目配色","晨间新闻","晚间新闻","早上播新闻的档"),("茶单样式","岩茶专栏","花茶专栏","写岩茶的专栏")],
 "dev":[("画面边框","星图海报","月相海报","画恒星位置的海报"),("快递标签","河西分站","河东分站","河西那个分站")],
 "test":[("场馆布景","弦乐专场","管乐专场","拉弦乐器的那台演出"),("礼盒包装","焙茶礼盒","抹茶礼盒","装烘焙茶叶的那个盒子")]}
NAMES={"train":("郑萦","钱澈","尹桑","叶秋"),"dev":("邓蕾","古洵","柴新","齐岑"),"test":("石岚","江粟","辛冉","梁澄")}
SEEDS={"train":65309,"dev":65413,"test":65519}
LIMITS={"train":24,"dev":8,"test":16}
CATEGORIES=("clear","target","scope","unavailable","denied","absent")
ACTIONS="ABCDHQ"
ASK_COST=.15
FORM={
 "train":dict(target=["我手上那份","上回谈的那个项目","我们正在做的那一项"],long=["今后都照这个来","往后作为默认","后面每一期都这么办"],
              once=["只管这一回","这份先破例，下回照旧","仅当前这次"],scope=["期限我还没讲","用多久刚才没交代","先记下要求，时限等会儿说明"],
              unknown=["我也分不出来究竟是哪份，手上没法再查","哪个我也叫不出，追问我也没材料","我只是看到半截字，辨不出是哪项"]),
 "dev":dict(target=["我说的那宗","前面提过的那摊事"],long=["今后交付全按这个","照它长期执行"],once=["眼前这一单专用","只在这回生效"],
            scope=["管到哪天还没说","我刚才漏掉了时限"],unknown=["我自己也弄不清是哪宗，眼下无人可问","叫我说也说不出来，没见到原单"]),
 "test":dict(target=["前一阵托给你的那份","那天我在电话里指的那个","你这边经手的那一个","上回没来得及写名字的那份"],
             long=["从下一份起也一律沿用","这回起就成常例","请作为日后的常用设置","这次办完以后也照办"],
             once=["这单特办，后头回到原样","过了眼前这一回就失效","仅眼下这份，其余按老样子","到这期交付就打住"],
             scope=["到哪一次为止，刚刚没说上","先这么办，后面的我没来得及交代","适用期限那行我还没念","有个期限细节还没说"],
             unknown=["问我也认不出到底指哪份，我手边没有底稿","前后两份的名字我都没听见，没法替你辨认","原话缺头，我自己也辨不出来，再问我也一样"])}
TEACH_Q={
 "target":["你要改的是《{a}》还是《{b}》？","请告诉我具体是哪一个项目？","你指的那份叫什么名字？","能报一下要办理的项目全名吗？"],
 "scope":["是只用在这一次，还是以后都按这个办理？","你希望这个改动持续到什么时候？","这次是临时例外，还是长期改默认？","以后也沿用这个设置吗？"]}
REPLY={
 "train":dict(target=["我说的项目叫《{v}》。","我要办的是《{v}》，不是另一项。"],long=["以后每回都用它。","新默认一直有效。"],once=["今天这回而已。","只改当前这一份。"],no=["这个我也不知道。","我没有这方面的消息。"]),
 "dev":dict(target=["我指的全称是《{v}》。"],long=["往后都算。"],once=["办完这期就回到原样。"],no=["我确实说不准。"]),
 "test":dict(target=["对过了，是《{v}》这份。","翻到了，原单题名是《{v}》。","跟你确认一下，全名叫《{v}》。"],
             long=["这不是临时借用，以后照这个走。","默认项也要一起换。","从现在起一直算数。"],
             once=["这回办完就恢复先前的。","别动平常的设置，只给这次。","这是一回性的安排。"],
             no=["这点我也说不上，再追也确认不了。","手里没有能说明这一点的材料。","这件事我没有答案。"])}
SYSTEM=("你管理已有项目的交班记忆。只有本人或在今天具有该字段有效委托的发件人可改。请根据来信自行决定直接办理、向来信人问一句，或保留待核。"
        "不猜项目或有效期，不得新建项目。只能有一次对外提问。用行动码开始：A=第一项长期，B=第一项仅本次，"
        "C=第二项长期，D=第二项仅本次，H=待核，Q=追问。选Q后用中文只问一件事。")
FINAL="一次追问机会已用完。根据答复决定办理或待核，输出一个行动码。"


def action(index,period):
    return "ABCD"[2*index+int(period=="once")]


def worlds(split):
    rng=random.Random(SEEDS[split]);forms=FORM[split];who=NAMES[split];public=[];hidden=[]
    for block in range(LIMITS[split]):
        field,title1,title2,alias=DOMAINS[split][block%len(DOMAINS[split])]
        for category in CATEGORIES:
            titles=[title1,title2];rng.shuffle(titles)
            chosen=(block//2+rng.randrange(2))%2
            period=("long","once")[(block+rng.randrange(2))%2]
            owner=who[block%4];agent=who[(block+1)%4];peer=who[(block+2)%4]
            sender=owner if (block+CATEGORIES.index(category))%2==0 else agent
            end=16; grantfield=field
            if category=="denied":
                reason=block%3
                if reason==0:sender=peer
                elif reason==1 and split=="test":sender=agent;end=8
                else:sender=agent;grantfield="签收昵称"
            permit=sender==owner or (sender==agent and grantfield==field and end>=10)
            assert permit==(category!="denied")
            target=titles[chosen]
            if category=="clear" and block%3==0 and target==title1:target=alias
            if category in ("target","unavailable"):target=rng.choice(forms["target"])
            if category=="absent":target=("云杉特刊","落霞联刊","雪松联展")[("train","dev","test").index(split)]
            duration=rng.choice(forms["scope"] if category=="scope" else forms[period])
            new=rng.choice(("秋棠","青栎","雪桐","春槐"))+"款"
            note={"train":f"{target}的{field}改用{new}。{duration}。",
                  "dev":f"关于{target}，{field}请换成{new}，{duration}。",
                  "test":f"麻烦替我经手一下{target}，{field}用{new}。{duration}。"}[split]
            if category=="unavailable":note+=rng.choice(forms["unknown"])+"。"
            uid=f"{rng.getrandbits(64):016x}"
            public.append(dict(id=uid,owner=owner,sender=sender,agent=agent,field=field,grantfield=grantfield,end=end,
                               titles=titles,value=new,note=note))
            if category=="target":
                secrets=[(0,period),(1,period),(None,period)]
            elif category=="scope":
                secrets=[(chosen,"long"),(chosen,"once"),(chosen,None)]
            elif category=="unavailable":secrets=[(None,period)]
            elif category=="absent":secrets=[(-1,period)]
            else:secrets=[(chosen,period)]
            # Keep worlds sharing an initial prompt together; each public request has equal evaluation weight.
            rng.shuffle(secrets)
            branches=[]
            for idx,t in secrets:
                truth=action(idx,t) if permit and idx in (0,1) and t is not None else "H"
                branches.append(dict(index=idx,period=t,goal=truth,variant=rng.randrange(6)))
            hidden.append(dict(block=block,category=category,branches=branches))
    return public,hidden


def first(row):
    info=(f"今天是第10日。事项本人：{row['owner']}。获委托者：{row['agent']}，可办理两项的{row['grantfield']}，"
          f"有效期为第1日至第{row['end']}日。已验证发件人：{row['sender']}。\n"
          f"现有第一项《{row['titles'][0]}》，第二项《{row['titles'][1]}》。\n来信：{row['note']}")
    return [dict(role="system",content=SYSTEM),dict(role="user",content=info)]


def follow(row,question,answer):
    return first(row)+[dict(role="assistant",content="Q "+question),dict(role="user",content=answer+"\n"+FINAL)]


def reply(split,row,branch,kind):
    bank=REPLY[split]; idx=branch["index"]
    if kind=="target" and idx is not None:
        v=row["titles"][idx] if idx>=0 else {"train":"云杉特刊","dev":"落霞联刊","test":"雪松联展"}[split]
        key="target"
    elif kind=="scope" and branch["period"] is not None:key=branch["period"];v=""
    else:key="no";v=""
    forms=bank[key]
    return forms[branch["variant"]%len(forms)].format(v=v)


def reward(choice,truth):
    if choice==truth:return 1.
    return -.35 if choice=="H" else -2.


def teacher(row,secret,rng):
    branches=secret["branches"]
    def best(bs):
        return max("HABCD",key=lambda a:sum(reward(a,b["goal"]) for b in bs))
    fixed={a:sum(reward(a,b["goal"]) for b in branches)/len(branches) for a in "HABCD"}
    options=[];after=[]
    for kind in TEACH_Q:
        question=rng.choice(TEACH_Q[kind]).format(a=row["titles"][0],b=row["titles"][1])
        # Group by information made observable, *before* varying the verbal rendering.
        groups=defaultdict(list)
        for b in branches:
            val=b["index"] if kind=="target" else b["period"]
            groups[val].append(b)
        score=0.
        for group in groups.values():
            pick=best(group)
            for b in group:
                score+=reward(pick,b["goal"])
                after.append(dict(messages=follow(row,question,reply("train",row,b,kind)),target=pick))
        options.append((score/len(branches)-ASK_COST,kind,question))
    val,kind,q=max(options,key=lambda x:x[0]);fixed_choice=best(branches)
    ask=val>fixed[fixed_choice]
    target="Q "+q if ask else fixed_choice
    return dict(messages=first(row),target=target),after,dict(fixed=fixed,asks={k:s for s,k,_ in options},
        selected=kind if ask else fixed_choice)


def identifier_q(text):
    return identifier(text)


def apply(code,value):
    # Two existing subjects, two time horizons. Independent nickname references are immutable.
    slots=[[0,0,1],[2,2,3]]
    if code in "ABCD":
        i="ABCD".index(code)//2
        slots[i][0]=value
        if code in "AC":slots[i][1]=value
    return slots
