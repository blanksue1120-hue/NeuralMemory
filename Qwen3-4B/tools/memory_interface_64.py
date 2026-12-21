"""Bounded dual-track state and model-neutral Level-0 controller."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from time import perf_counter
from typing import Protocol

DEFAULT, STABLE, RECENT = "默认", "默认::稳定", "默认::近期"
MISSING, AMBIGUOUS, SKIP = "MISSING", "AMBIGUOUS", "="
MODES = ("W0", "W1_neural", "W1_selective")
NOTE_BYTES, KEY_BYTES, SUBJECT_BYTES = 80, 48, 48
NEURAL_BYTES = 6 * 1024 * 1024
REVISION_MAX = 65535
MAX_TEXT_BYTES = 8192
RESERVED = {DEFAULT, STABLE, RECENT, MISSING, AMBIGUOUS, SKIP}
CORE_FIELDS = ("notes", "neural", "subjects", "ranks", "active", "revision")


def size(text):
    return len(text.encode("utf-8"))


def limited(text, budget):
    return text.encode("utf-8")[:budget].decode("utf-8", errors="ignore")


@dataclass(frozen=True)
class Slot:
    notes: tuple[str, ...]
    neural: object = None
    subjects: tuple[str, ...] = ()
    ranks: tuple[int, ...] = ()
    active: str = ""
    revision: int = 0


def blank(width):
    return Slot(("",)*width, subjects=("",)*width, ranks=tuple(range(width)))


@dataclass(frozen=True)
class State:
    max_named_slots: int = 16
    named: tuple[tuple[str, Slot], ...] = ()
    stable: Slot = blank(2)
    recent: Slot = blank(2)
    active_scope: str = ""

    def __post_init__(self):
        if not 1 <= self.max_named_slots <= 16:
            raise ValueError("named capacity must be within 1..16")

    def directory(self):
        names = [key for key, _ in self.named]
        if occupied(self.stable) or occupied(self.recent):
            names.append(DEFAULT)
        return tuple(names)

    def slot(self, key):
        if key == STABLE:
            return self.stable
        if key == RECENT:
            return self.recent
        return dict(self.named).get(key)


def occupied(slot):
    return slot.neural is not None or any(slot.notes)


def place(state, key, slot, touch=True):
    if key in (STABLE, RECENT):
        return replace(state, **{"stable" if key == STABLE else "recent": slot},
                       active_scope="" if touch else state.active_scope)
    pairs = dict(state.named)
    if key in pairs and touch:
        del pairs[key]
    pairs[key] = slot
    while len(pairs) > state.max_named_slots:
        del pairs[next(iter(pairs))]
    return replace(state, named=tuple(pairs.items()),
                   active_scope=key if touch else state.active_scope)


def controls(state, target):
    if target is None:
        return (STABLE, RECENT, *(key for key, _ in state.named))
    if target == DEFAULT:
        return STABLE, RECENT
    return (target,)


def reset(state, *, track="both", target=None):
    if track not in ("both", "explicit", "neural"):
        raise ValueError(track)
    if track == "both" and target is None:
        return State(state.max_named_slots)
    for key in controls(state, target):
        old = state.slot(key)
        if old is None:
            continue
        changed = old
        if track in ("both", "explicit"):
            changed = replace(changed, notes=("",)*len(old.notes))
        if track in ("both", "neural"):
            changed = replace(changed, neural=None)
        if track == "both":
            changed = blank(len(old.notes))
        if track == "both" and key not in (STABLE, RECENT):
            state = replace(state, named=tuple(row for row in state.named if row[0] != key),
                            active_scope="" if state.active_scope == key else state.active_scope)
        else:
            state = place(state, key, changed, touch=False)
    return state


def swap(state_a, state_b, *, track="both", target=None):
    """Return two new states. A missing slot transfers an empty track."""
    if track not in ("both", "explicit", "neural"):
        raise ValueError(track)
    if track == "both" and target is None and state_a.max_named_slots == state_b.max_named_slots:
        return state_b, state_a
    keys = tuple(k for k in dict.fromkeys((*controls(state_a, target), *controls(state_b, target)))
                 if state_a.slot(k) is not None or state_b.slot(k) is not None)
    for a in (state_a, state_b):
        combined = {k for k in keys if k not in (STABLE, RECENT)} | {k for k,_ in a.named}
        if len(combined) > a.max_named_slots:
            raise ValueError("swap would evict an uninvolved slot")
    copies = state_a, state_b
    for key in keys:
        left, right = (s.slot(key) or blank(2 if key in (STABLE, RECENT) else 1)
                       for s in (state_a, state_b))
        for i, (old, donor) in enumerate(((left, right), (right, left))):
            x = dict(notes=donor.notes) if track in ("explicit", "both") else {}
            if track in ("neural", "both"):
                x["neural"] = donor.neural
            if track == "both":
                x.update(subjects=donor.subjects, ranks=donor.ranks, active=donor.active,
                         revision=donor.revision)
            copies = tuple(place(s, key, replace(old, **x), touch=False) if j == i else s
                           for j,s in enumerate(copies))
    return copies


def metadata(state):
    def row(key, slot):
        return [key, list(slot.notes), list(slot.subjects), list(slot.ranks), slot.active,
                slot.revision, int(slot.neural is not None)]
    return [1, state.max_named_slots, state.active_scope,
            [row(STABLE, state.stable), row(RECENT, state.recent),
             *(row(key, slot) for key,slot in state.named)]]


def encode_metadata(state):
    return json.dumps(metadata(state), ensure_ascii=False, separators=(",", ":")).encode()


def neural_size(value):
    if value is None:
        return 0
    if isinstance(value, bytes):
        return len(value)
    return value.numel() * value.element_size()


def persistent_bytes(state):
    return len(encode_metadata(state)) + sum(neural_size(state.slot(k).neural)
                                             for k in controls(state, None))


def byte_ceiling(capacity, neural_bytes=NEURAL_BYTES):
    # UTF-8 JSON control-byte escaping costs at most six bytes per input byte.
    return (capacity+2)*neural_bytes + 6*((capacity+4)*(NOTE_BYTES+2*SUBJECT_BYTES)
                                           + (capacity+1)*KEY_BYTES) + 128*(capacity+3)


def restore(payload, tensors):
    schema, capacity, active_scope, slots = payload
    if schema != 1 or [r[0] for r in slots[:2]] != [STABLE, RECENT]:
        raise ValueError("state schema")
    state = State(capacity)
    seen = set()
    for key, notes, subjects, ranks, active, rev, has in slots:
        width = 2 if key in (STABLE, RECENT) else 1
        if (key in seen or not 1 <= size(key) <= KEY_BYTES or len(notes) != width
            or len(subjects) != width or sorted(ranks) != list(range(width))
            or any(size(n) > NOTE_BYTES for n in notes)
            or any(size(s) > SUBJECT_BYTES for s in [*subjects, active])
            or not 0 <= rev <= REVISION_MAX or has not in (0, 1)):
            raise ValueError("invalid slot metadata")
        seen.add(key)
        state = place(state, key, Slot(tuple(notes), tensors[key] if has else None,
                                      tuple(subjects), tuple(ranks), active, rev), touch=False)
    if len(seen) != len(state.named)+2 or set(tensors) != {r[0] for r in slots if r[-1]}:
        raise ValueError("directory or tensor mismatch")
    if active_scope and active_scope not in dict(state.named):
        raise ValueError("stale active scope")
    return replace(state, active_scope=active_scope)


@dataclass(frozen=True)
class Experience:
    text: str
    scope: str = ""   # Scope confirmed by the caller's actual conversation.


@dataclass(frozen=True)
class Query:
    text: str
    interactive: bool = False


@dataclass(frozen=True)
class Assessment:
    worth: bool
    durable: bool
    concrete: bool
    revision: bool
    reported: bool
    pronominal: bool
    chatter: bool = False


PURE = re.compile(r"(?:[啊哦嗯哈呀好喔欸诶嘻嘿]+|谢谢|你好|再见|没事|没关系|确实|没错|是的|当然)[啊哦嗯哈呀好呢吧~！!。… ]*$")
CHATTER = re.compile(
    r"^(?:对呀|对啊|是呀|是啊|嗯嗯|哦哦|哈哈|呵呵|嘿嘿|哇塞|哇[，！!]|我去[，！!]|哎呀|诶[，！!]|好巧|"
    r"挺.{1,6}的|确实是这样的|我也|我也是|我跟你说|不过吧|这也正常|哦，这样啊|是的，不过)|"
    r"(?:啊！|呢！|呀！|咯[。！!]|嘛[！!]|哈哈|呵呵|嘿嘿|哇塞|我去[，！!]|上头|躺平|跑调|心痒|劲爆|"
    r"不得不佩服|毋庸置疑|我觉得|我一般都是|我平时关注|一直没时间|一直都在|一直在说|一直觉得|暂时还没有|没有固定|真累)"
)
REVISION = re.compile(r"更正|改成|换成|改用|不再|认错|搞错|弄错|之前.*(?:作废|不算)|作废|记错|改为|停用|此后|现在.*(?:固定|默认)")
REAFFIRM = re.compile(r"还是|仍然|依旧|没变|不变|不动|不算|不能算|照旧|照这个办|原定|仍用|仍带|不改变")
DURABLE = re.compile(
    r"平常|平时|平日|向来|一向|一贯|一直|长久以来|长期|常用|常带|照常|照例|常规|日常记录|默认|惯例|习惯|固定|偏好|专用|定作|"
    r"敲定|选定|指定|登记了|顺手记住|每回|每次|每周|每月|每天|天天|一律|基本都|总往|总去|总是|一有.{1,6}就|也都|家养|"
    r"选择了|拿的都是|用的是|以后|今后|往后|此后|仍用|仍带|务必|只在|限定|"
    r"禁用|忌口|忌|过敏|起疹|出疹|起了红点|不能碰|不能用|不要碰|不要再碰|不要放|不碰|绝不|不许|避开|别放|别拿|别用|别给|不吃|不喝|早不用|停用|"
    r"核查|核对|核实|复核|印证|准确|不实|虚假|根本不对|确实没错|靠谱|属实|有误|出错|报错|采信|可信|误报|假消息"
)
TEMPORARY = re.compile(r"临时|破例|仅此一次|偶尔|凑合|这一次")
REPORT = re.compile(r"听(?:说|人|同事|别人)|据说|好像|有个.+说|似乎|可能|不知道是不是|有人说")
FACTUAL = re.compile(
    r"[:：]|《[^》]+》|\d{4}年|\d+月\d+日|第\d+届|\d+岁|\d+(?:亿|万|元|米|公里|分钟|小时)|"
    r"主演|导演|编剧|作曲|作词|编曲|演唱|发行|上映|播出|出生|位于|地处|属于|荣获|获得|提名|奖|"
    r"演员|歌手|组合|音乐人|乐队|电影|歌曲|景区|公园|博物馆|作家|作品|风格|星座|"
    r"作者|原著|代表作|专辑|票房|主题曲|片尾曲|地址|门票|景点|品牌|产地|材质|样式|样品|演示|配料|成分|售价|特色|简称|全称|说明是"
)
ATTR = re.compile(r"[:：]|(?:选|用|是|为|在|住|有|放|选了|定|达到|买|换|决定|负责|到|去|发过)")
PRONOUN = re.compile(r"(?:^|[。；，、\s])(?:他|她|他们|她们|那位)(?=[也还已这那平常都把向改的用选只今又刚现在说做要，。；])")
COMBINE = re.compile(r"冲突|抵触|相容|兼容|能否.*(?:沿用|放到)|(?:禁忌|禁用).*(?:能|可)")
COMPARE = re.compile(r"相同|不同|一致|比较|相比|两(?:边|处|个场合|种场景)|一样|同样|各自|异同")
SUBJECT = re.compile(r"(?:^|[】」：:，；。]\s*|(?:说的是|叫作))([\u3400-\u9fff]{2,4}?)(?=的|把|才|一贯|平常|平时|一直|固定|已经|改用)")


class DurabilityHook(Protocol):
    def __call__(self, experience: Experience) -> Assessment: ...


class GuardHook(Protocol):
    def supports(self, exp, assessment, destination, slot, active_scope, directory) -> bool: ...
    def commit(self, exp, assessment, destination, slot, old, candidate) -> bool: ...


class ReadControlHook(Protocol):
    def __call__(self, directory, query: Query) -> tuple[tuple[str, ...], bool]: ...


def level0_durability(exp):
    text = exp.text.strip()
    chatter = bool(CHATTER.search(text))
    revision = bool(REVISION.search(text)) and not chatter
    durable_hit = bool(DURABLE.search(text)) and not chatter
    temporary = bool(TEMPORARY.search(text))
    reaffirm = bool(REAFFIRM.search(text))
    reported = bool(REPORT.search(text))
    question = text.endswith(("?", "？"))
    first = re.split(r"[。！？!?]", text, maxsplit=1)[0]
    compound_assertion = first != text[:-1] and bool(ATTR.search(first)) and len(first)>=8
    durable = ((durable_hit and (not temporary or reaffirm)) or revision) and not reported
    concrete = bool(FACTUAL.search(text)) and not chatter and not reported
    worth = bool(text and not PURE.fullmatch(text) and
                 (not question or compound_assertion or (durable and "。" in text)))
    return Assessment(worth, durable, concrete, revision, reported, bool(PRONOUN.search(text)), chatter)


def clean_subject(text):
    if len(text) <= 16 and re.fullmatch(r"[\w·\-]+", text) and text not in {
        "今天", "明天", "刚才", "主角", "一般", "平时", "目前", "同事", "朋友", "他", "她", "用户"
    }:
        return limited(text, SUBJECT_BYTES)
    return ""


def note_subject(note):
    head, gap, tail = note.partition(" ")
    if gap and (":" in tail or "：" in tail):
        return clean_subject(head.split("[")[0])
    return ""


def all_note_subjects(note):
    out = set()
    for part in note.split(";"):
        who = note_subject(part.strip())
        if who:
            out.add(who)
    return out


def note_overlap(note, text):
    if not note:
        return (0, 0)
    sub_hits = sum(1 for s in all_note_subjects(note) if s in text)
    clean_n = re.sub(r"[\s:：;；，。！？、\[\]()（）]+", "", note)
    clean_q = re.sub(r"[\s:：;；，。！？、\[\]()（）]+", "", text)
    grams = {clean_n[i:i+2] for i in range(len(clean_n)-1)}
    gram_hits = sum(1 for g in grams if g in clean_q)
    return (sub_hits, gram_hits)


def subjects(slot):
    found = {x for x in (*slot.subjects, slot.active) if x}
    for n in slot.notes:
        found.update(all_note_subjects(n))
    return found


class Level0Guard:
    def supports(self, exp, assessment, destination, slot, active_scope, directory):
        anchors = subjects(slot)
        scope_text = destination in exp.text or exp.scope == destination
        entity_text = any(x in exp.text for x in anchors)
        competing = {name for name in SUBJECT.findall(exp.text) if clean_subject(name) and
                     not re.match(r"(?:\u4ed6|\u5979|\u73b0\u5728|\u521a\u624d)",name)} - anchors
        if assessment.pronominal and ("和" in exp.text or "与" in exp.text) and not scope_text and not entity_text:
            return False
        other_scope = any(key not in (destination,DEFAULT) and key in exp.text for key in directory)
        if other_scope and not scope_text:
            return False
        if assessment.reported and not (scope_text and entity_text):
            return False
        if scope_text or entity_text:
            return True
        if (assessment.pronominal or assessment.revision) and active_scope == destination:
            return (assessment.durable or assessment.revision) and not assessment.chatter and len(anchors) == 1 and not competing
        return False

    def commit(self, exp, assessment, destination, slot, old, candidate):
        if old == candidate or destination == RECENT:
            return True
        old_subs = all_note_subjects(old)
        new_subs = all_note_subjects(candidate)
        added = new_subs - old_subs
        if any(w not in exp.text for w in added):
            return False
        if old and old_subs and new_subs and old_subs.isdisjoint(new_subs):
            if destination == STABLE and all(slot.notes) and all(w in exp.text for w in new_subs) and not assessment.reported:
                return True
            return assessment.revision and all(w in exp.text for w in new_subs)
        old_fields = {s.split(":")[0].split(" ")[-1] for s in old.split(";") if ":" in s}
        new_fields = {s.split(":")[0].split(" ")[-1] for s in candidate.split(";") if ":" in s}
        return (assessment.revision or size(old) >= 56 or len(old_fields) < 2 or
                len(old_fields - new_fields) <= max(1, len(old_fields)//2))


def level0_read_control(directory, query):
    names = tuple(k for k in directory if k != DEFAULT and k in query.text)
    complex_task = bool(COMBINE.search(query.text))
    multi = complex_task or bool(COMPARE.search(query.text))
    if len(names) == 2 and multi:
        return names, complex_task
    return (), complex_task


@dataclass(frozen=True)
class Read:
    action: str
    route: str
    prediction: dict | None
    signals: dict
    selected: tuple[str, ...] = ()


@dataclass(frozen=True)
class NoteProposal:
    text: str
    raw: str


class Backend(Protocol):
    def route(self, rows: list[tuple[tuple[str, ...], str, bool]]) -> list[str]: ...
    def notes(self, rows: list[tuple[str, str]]) -> list[NoteProposal]: ...
    def advance(self, rows: list[tuple[object, str]]) -> list[object]: ...
    def single(self, query: Query, note: str, neural, key: str) -> Read: ...
    def combined(self, query: Query, evidence: str, thinking: bool) -> dict: ...


@dataclass(frozen=True)
class Update:
    state: State
    proposed: str
    destination: str
    guarded: bool
    note_called: bool
    neural_called: bool
    raw_biyong: int
    actor: str
    raw_notes: tuple[str, ...] = ()
    written_note: str | None = None


def choose_note(slot, text, actor, *, read=False):
    if read:
        scored = [((*note_overlap(slot.notes[i], text), bool(slot.notes[i]), slot.ranks[i]), i)
                  for i in range(len(slot.notes))]
        return max(scored)[1]
    if actor:
        for i, item in enumerate(slot.subjects):
            if item == actor:
                return i
        for i, note in enumerate(slot.notes):
            if actor in all_note_subjects(note):
                return i
    for i, item in enumerate(slot.subjects):
        if item and item in text:
            return i
    for i, note in enumerate(slot.notes):
        if any(s in text for s in all_note_subjects(note)):
            return i
    if slot.active and (PRONOUN.search(text) or REVISION.search(text)):
        if slot.active in slot.subjects:
            return slot.subjects.index(slot.active)
    return min(range(len(slot.notes)), key=lambda i: (bool(slot.notes[i]), slot.ranks[i]))


class Memory:
    def __init__(self, backend: Backend, *, durability: DurabilityHook = level0_durability,
                 guard: GuardHook | None = None, read_control: ReadControlHook = level0_read_control):
        self.backend = backend
        self.durability = durability
        self.guard = Level0Guard() if guard is None else guard
        self.read_control = read_control

    def update(self, state, experience, *, enable_explicit=True, enable_neural=True, write_mode="W1_selective"):
        return self.update_many([(state, experience)], enable_explicit=enable_explicit,
                                enable_neural=enable_neural, write_mode=write_mode)[0].state

    def update_many(self, rows, *, enable_explicit=True, enable_neural=True,
                    write_mode="W1_selective", timing=None):
        if write_mode not in MODES:
            raise ValueError(write_mode)
        tick = perf_counter()
        bounded = [(s, Experience(limited(e.text, MAX_TEXT_BYTES), e.scope)) for s,e in rows]
        facts = [self.durability(e) for _,e in bounded]
        chosen = [i for i,f in enumerate(facts) if f.worth and (enable_explicit or enable_neural)]
        def elapsed(key):
            nonlocal tick
            now = perf_counter()
            if timing is not None:
                timing[key] = timing.get(key,0.0) + (now-tick)*1000
            tick = now
        elapsed("guard")
        proposals = dict(zip(chosen,self.backend.route([(bounded[i][0].directory(), bounded[i][1].text,
                          False) for i in chosen]) if chosen else [],strict=True))
        elapsed("router")
        plans, rejects = {}, set()
        notes_called, raw, raw_texts = set(), {}, {}
        for i,(s,e) in enumerate(bounded):
            if i not in proposals:
                continue
            p, f = proposals[i], facts[i]
            scoped = e.scope if e.scope in dict(s.named) else s.active_scope
            if (p in (DEFAULT,SKIP) and scoped and
                (e.scope==scoped or ((f.pronominal or f.revision) and (f.durable or f.revision) and not f.chatter and not f.reported)) and
                self.guard.supports(e,f,scoped,s.slot(scoped),scoped,s.directory())):
                p = scoped
            if p == SKIP:
                continue
            destination = STABLE if f.durable and not f.reported else RECENT
            if p not in RESERVED and 0 < size(p) <= KEY_BYTES:
                slot = s.slot(p) or blank(1)
                if self.guard.supports(e,f,p,slot,s.active_scope,s.directory()):
                    destination = p
                else:
                    destination = RECENT
                    rejects.add(i)
            plans[i] = destination

        def write_notes(indices):
            work, pending = {}, {}
            for i in indices:
                s,e = bounded[i]
                destination = plans[i]
                slot = s.slot(destination) or blank(1)
                actor = next((x for x in slot.subjects if x and x in e.text), "")
                if not actor:
                    actor = clean_subject(next(iter(SUBJECT.findall(e.text)), ""))
                j = choose_note(slot,e.text,actor)
                work[i] = slot,j,actor
                if enable_explicit and (destination != RECENT or write_mode == "W0" or
                                        write_mode == "W1_selective" and facts[i].concrete):
                    pending[i] = slot.notes[j],e.text
            elapsed("guard")
            finished = self.backend.notes(list(pending.values())) if pending else []
            elapsed("note")
            calls = dict(zip(pending, finished, strict=True))
            notes_called.update(pending)
            for i,value in calls.items():
                raw_texts.setdefault(i,[]).append(value.raw)
                raw[i] = raw.get(i,0) + int("避用:" in value.raw or "避用：" in value.raw)
                if size(value.text) > NOTE_BYTES:
                    raise ValueError("writer exceeded byte budget")
            return work,calls

        work,calls = write_notes(plans)
        retry = []
        for i,value in calls.items():
            slot,j,_ = work[i]
            if not self.guard.commit(bounded[i][1],facts[i],plans[i],slot,slot.notes[j],value.text):
                if plans[i] != RECENT:
                    plans[i] = RECENT
                    rejects.add(i)
                    retry.append(i)
        # The rejected candidate never reaches either track. A fresh proposal
        # for the fallback region uses that region's own prior note.
        for i in retry:
            del calls[i]
        if retry:
            fallback, fallback_calls = write_notes(retry)
            work.update(fallback)
            calls.update(fallback_calls)
        elapsed("guard")
        encoded = self.backend.advance([(work[i][0].neural,bounded[i][1].text) for i in plans]
                                       ) if enable_neural and plans else []
        neural = dict(zip(plans, encoded, strict=True)) if enable_neural else {}
        elapsed("memkv")
        result = []
        for i,(s,e) in enumerate(bounded):
            destination = plans.get(i)
            actor = ""
            if destination is not None:
                slot,j,actor = work[i]
                ns,ss,ranks = list(slot.notes),list(slot.subjects),list(slot.ranks)
                if i in calls:
                    ns[j] = calls[i].text
                    actor = note_subject(ns[j]) or actor
                if ns[j] or i in neural:
                    ss[j] = actor or ss[j]
                    old_rank = ranks[j]
                    ranks = [r-int(r > old_rank) for r in ranks]
                    ranks[j] = len(ranks)-1
                n = neural.get(i,slot.neural)
                if neural_size(n) not in (0, NEURAL_BYTES) and not isinstance(n,bytes):
                    raise ValueError("unexpected neural geometry")
                changed = replace(slot, notes=tuple(ns), subjects=tuple(ss), ranks=tuple(ranks), neural=n,
                                  active=actor or slot.active, revision=min(REVISION_MAX,slot.revision+1))
                s = place(s,destination,changed)
            result.append(Update(s,proposals.get(i,SKIP),destination or SKIP,i in rejects,
                                 i in notes_called,i in neural,raw.get(i,0),actor,tuple(raw_texts.get(i,())),
                                 calls[i].text if i in calls else None))
        elapsed("guard")
        return result

    def select(self, state, query):
        keys = state.directory()
        matched, thinking = self.read_control(keys,query)
        if len(matched) == 2:
            return matched,thinking
        if not keys:
            return (MISSING,),False
        names = tuple(k for k in keys if k != DEFAULT)
        masked = len(names)>1 and bool(COMPARE.search(query.text) or COMBINE.search(query.text))
        first_question = ("只识别比较中的第一处作用域。\n"+query.text) if masked else query.text
        first = self.backend.route([(names if masked else keys,first_question,True)])[0]
        if masked:
            if first in keys and first != DEFAULT:
                remaining = tuple(k for k in keys if k not in (first,DEFAULT))
                if remaining:
                    second = self.backend.route([(remaining,"只识别比较中的另一处作用域。\n"+query.text,True)])[0]
                    if second in remaining:
                        return (first, second),thinking
            # Implicit two-scope comparison: query asks across two scopes without naming them.
            scored = [(note_overlap(state.slot(k).notes[0], query.text), i, k)
                      for i, k in enumerate(names)]
            matched_names = [k for ov, _, k in sorted(scored, reverse=True) if ov > (0, 0)]
            if len(matched_names) >= 2:
                pair = tuple(k for k in names if k in set(matched_names[:2]))
                return pair, thinking
            if len(names) == 2:
                return names, thinking
        return (first,),False

    def read(self, state, query, *, enable_explicit=True, enable_neural=True):
        query = replace(query,text=limited(query.text,MAX_TEXT_BYTES))
        selected, thinking = self.select(state,query)
        if len(selected) == 2:
            evidence = "\n".join(f"【{key}】{state.slot(key).notes[0] or '无'}" for key in selected
                                 ) if enable_explicit else ""
            y = self.backend.combined(query,evidence,thinking)
            return Read("ANSWER_CROSS", "+".join(selected), y,
                        {"thinking":thinking,"selection":"explicit" if all(k in query.text for k in selected)
                         else "masked"},selected)
        key = selected[0]
        if key not in state.directory():
            return Read("ASK_CLARIFY",key if key == AMBIGUOUS else MISSING,None,{})
        zones = (STABLE,RECENT) if key == DEFAULT else (key,)
        if key == DEFAULT and occupied(state.stable) and occupied(state.recent):
            s_ov = max((note_overlap(n, query.text) for n in state.stable.notes), default=(0, 0))
            r_ov = max((note_overlap(n, query.text) for n in state.recent.notes), default=(0, 0))
            if r_ov > s_ov:
                zones = (RECENT, STABLE)
        fallback = None
        fallback_score = (-1, -1.0, 1e9)
        for zone in zones:
            slot = state.slot(zone)
            if not occupied(slot) or not ((enable_explicit and any(slot.notes)) or
                                            (enable_neural and slot.neural is not None)):
                continue
            first_idx = choose_note(slot,query.text,"",read=True)
            candidates = [first_idx]
            if enable_explicit and len(slot.notes) > 1:
                candidates.extend(i for i in range(len(slot.notes)) if i != first_idx and slot.notes[i])
            for idx in candidates:
                text = slot.notes[idx] if enable_explicit else ""
                neural = slot.neural if enable_neural else None
                outcome = self.backend.single(query,text,neural,zone)
                if outcome.action not in ("ASK_CLARIFY","REVERT_NOTE") or (key != DEFAULT and len(candidates) == 1):
                    return outcome
                probe = (outcome.signals or {}).get("probe") or {}
                score = (int(outcome.prediction is not None), float(probe.get("prob", -1.0)), -float(probe.get("h", 1e9)))
                if fallback is None or score > fallback_score:
                    fallback, fallback_score = outcome, score
        return fallback or Read("ASK_CLARIFY",MISSING,None,{})

    reset = staticmethod(reset)
    swap = staticmethod(swap)
