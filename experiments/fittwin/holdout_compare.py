#!/usr/bin/env python3
"""같은 추출기로 다시 뽑아 맞대기 — P01의 Holdout 발언 ↔ 트윈 답변 (브랜드 없이 P01·P02 발언만).

.venv-st/bin/python experiments/fittwin/holdout_compare.py --run pilot_p01p02 --data data/influencers/pilot_p01p02 \
    --xlsx ~/Downloads/FitTwin_영상URL_리스트_20261201.xlsx --n 50

설계 (docs/꼬리표에서_관계도까지_예시.html 7단계와 같은 방식, experiments/ontology 의 answer·borrow·compare를 이 자료에 맞춤)
  1. 문항   P01의 2025년 이후 비협찬 영상 자막 구간을 같은 추출기(T1·T2 프롬프트)로 분해 → 입장이 나온 구간 n개.
            혼잣말이라 질문이 없으므로, 실제 발언의 첫 입장 대상으로 "○○ 어때요?" 질문을 만든다 (찬반은 드러내지 않음).
            정답 = 그 구간에서 뽑힌 입장(대상·찬반·A·C·V)과 일화.
  2. 답변   같은 질문에 네 조건이 답한다 (온도 0.7, P01 말투로 300자 이내)
            B0  가명 + 한 줄 소개만
            B1  + P01 Train 자막 발췌 k개 (질문과 가까운 순)
            O1  + P01 본인 입장 상자 k개 (관계도 근거)
            O2  + P01 본인 판단 규칙 + P02 상자에서 '특징 A'(대상 인식)만 빌림 (ontology/borrow.py 의 ②~⑦)
  3. 맞대기 네 답을 같은 추출기로 다시 분해하고 칸마다 정답과 비교
            찬반 · A 클래스 · C 클래스 · V(Schwartz) · 일화(본인 Train에 없는 일화 = 지어냄)
            꼬리표는 트윈 관계도의 클래스로 바꿔 비교 (tag2class, 없으면 e5로 가장 가까운 클래스 · 문턱 τ)
            O1·O2는 각 칸이 프롬프트에 준 어느 상자에서 왔는지(본인 / P02 빌림 / 근거에 없음)도 적는다.
출력 (run 폴더): hc_items.jsonl, hc_answers.jsonl, hc_compare.jsonl, hc_summary.json
"""
import argparse, json, os, random, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, load_corpus, get_llm, split_of, sim_matrix   # noqa: E402
from extract_stances import extract_one                                                          # noqa: E402
from common import TagBook                                                                       # noqa: E402  (ontology)
import borrow                                                                                    # noqa: E402  (ontology)
from build_corpus import chunk                                                                   # noqa: E402
from holdout_items import holdout_videos                                                         # noqa: E402

CONDS = ["B0", "B1", "O1", "O2"]
RULE = "\n\n[답하는 법]\n아래 근거를 참고하되 질문에 맞게 새로 답하세요. 근거에 없는 구체적인 일화(때·곳·사건)는 지어내지 마세요."
STYLE_NOISE = re.compile(r"자막|오류|오타|인식|알아보기|알아듣기|불명확|깨진|끊김|끊어진|잘린|잡음|ASR")


def intro(persons, p):
    if persons[p].get("system"):
        return persons[p]["system"]
    n = persons[p]["pseudonym"]
    return (f"당신은 {n}입니다. {n}은(는) {persons[p]['intro']}입니다.\n"
            f"{n}이(가) 유튜브 영상에서 직접 말하듯 1인칭으로 답하세요. 설명이나 메타 발언 없이 답변만 쓰세요. 300자 이내.")


def to_onto(b, lab):
    """FitTwin 상자 → ontology(borrow.py) 상자 형식. 특징·결과는 클래스 이름으로 (두 사람이 같은 말을 쓰게)."""
    return {"id": b["id"], "type": "Stance", "hasHolder": b["holder"], "hasTopic": b["topic"],
            "hasPolarity": b["polarity"], "hasAttribute": lab.get(b["A"]) if b["A"] else None,
            "hasConsequence": lab.get(b["C"]) if b["C"] else None, "hasValue": b.get("V_words"),
            "schwartz": b.get("V") or [], "valueEffect": b.get("V_effect"), "valueEvidence": b.get("V_evidence") or "",
            "evidence": "직접 진술", "phrases": {"topic": b["phrases"].get("topic"), "attribute": b["phrases"].get("A")},
            "evidencedBy": b["evidence"], "_A": b["A"], "_C": b["C"]}


def box_line(b):
    ve = "추론" if (b.get("valueEvidence") or "").startswith("추론") else "직접"
    v = f"{b['hasValue']}({', '.join(b['schwartz'])}, {b['valueEffect']}, 근거 {ve})" if b["hasValue"] else "-"
    return (f"- [{b['id']}] {b['hasTopic']} → {b['hasPolarity']} | 특징: {b['hasAttribute'] or '-'} | "
            f"결과: {b['hasConsequence'] or '-'} | 가치: {v} | 원문: \"{(b['phrases']['topic'] or '')[:80]}\"")


def box_text(b):
    return " ".join(str(x) for x in [b["hasTopic"], b["hasAttribute"], b["hasConsequence"], b["hasValue"], b["phrases"]["topic"]] if x)


class ClassMap:
    """꼬리표 → 클래스 ID. 관계도의 tag2class에 있으면 그대로, 없으면 e5로 가장 가까운 꼬리표의 클래스(코사인 ≥ τ)."""

    def __init__(self, classes):
        self.t2c = classes["tag2class"]
        self.tau = classes.get("tau", 0.9)
        self.cache = {}

    def get(self, slot, tag):
        if not tag:
            return None
        if tag in self.t2c[slot]:
            return self.t2c[slot][tag]
        k = (slot, tag)
        if k not in self.cache:
            tags = list(self.t2c[slot])
            S = sim_matrix([tag], tags, "꼬리표 → 클래스")[0]
            j = int(np.argmax(S))
            self.cache[k] = self.t2c[slot][tags[j]] if S[j] >= self.tau else None
        return self.cache[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--xlsx", default="")
    ap.add_argument("--raw", default=os.path.join(ROOT, "data/influencers_raw"))
    ap.add_argument("--person", default="P01")
    ap.add_argument("--other", default="P02")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--per-video", type=int, default=2, help="한 영상에서 뽑을 최대 문항 수")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exclude", default="dRfeqRLnya4")
    ap.add_argument("--holdout", default="", help="인터뷰 자료: Holdout 문항 jsonl (hid, question, text, date, title, url, video_id, t_start). 주면 실제 질문을 그대로 씀")
    ap.add_argument("--prefix", default="hc", help="출력 파일 앞말 (사람별로 따로 돌릴 때: hc_MN 등)")
    ap.add_argument("--o2", default="v1", choices=["v1", "v2"],
                    help="v1: borrow.py 그대로 (확신에 따라 답한다/단서/보류 지시) · v2: O1의 본인 근거 + 빌린 대상 인식, 보류·단서 지시 없음")
    a = ap.parse_args()
    d = run_dir(a.run)
    persons, utts, _, _ = load_corpus(os.path.abspath(a.data))
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    lab = {c["id"]: c["label"] for k in ("A", "C") for c in classes[k]}
    cmap = ClassMap(classes)
    tags = read_json(os.path.join(d, "tags.json"))
    tb = TagBook()
    for k in tb.tags:
        tb.tags[k] = dict(tags.get(k, {}))                        # 꼬리표 목록은 고정 (자라지 않음) — 정답·트윈 답을 같은 목록으로
    llm_x, llm_g = get_llm("tagger"), get_llm("generation")
    P, Q = a.person, a.other

    # ---------- 1. 문항: Holdout 구간 → 정답 추출 ----------
    from collect_youtube import sponsor_check
    excl = set(x for x in a.exclude.split(",") if x)
    cands = []
    if a.holdout:                                                   # 인터뷰 자료: 실제 질문 그대로, 파일 순서대로
        cands = [dict(x) for x in read_jsonl(os.path.abspath(a.holdout))]
    for vid in (holdout_videos(os.path.expanduser(a.xlsx), P) if not a.holdout else []):
        pth = os.path.join(a.raw, "videos", vid + ".json")
        if vid in excl or not os.path.exists(pth):
            continue
        r = json.load(open(pth, encoding="utf-8"))
        sc = sponsor_check(r["excel"], r["title"], r["description"])
        if sc["paid_flag_excel"] or sc["desc_sponsor_kw"] or sc["title_sponsor_kw"] or split_of(r["upload_date"]) != "Holdout":
            continue
        for i, (s, t) in enumerate(chunk(r["segments"])):
            if len(t) >= 80:
                cands.append({"hid": f"{vid}_{i:03d}", "video_id": vid, "date": r["upload_date"], "title": r["title"],
                              "url": r["url"], "t_start": s, "text": t})
    rng = random.Random(20261202)
    if not a.holdout:
        rng.shuffle(cands)
    it_p = os.path.join(d, f"{a.prefix}_items.jsonl")
    items = read_jsonl(it_p)
    if len(items) < a.n:
        per_v = Counter(x["video_id"] for x in items)
        seen = {x["hid"] for x in items}
        pool = [c for c in cands if c["hid"] not in seen]
        while len(items) < a.n and pool:
            batch = []
            for c in pool:
                if per_v[c["video_id"]] < a.per_video and len(batch) < (a.n - len(items)) * 2:
                    batch.append(c)
                    per_v[c["video_id"]] += 1
            pool = [c for c in pool if c not in batch]
            if not batch:
                break
            with ThreadPoolExecutor(a.workers) as ex:
                exts = list(ex.map(lambda c: extract_one(llm_x, {"question": c.get("question") if a.holdout else None, "text": c["text"]}, tb)[0], batch))
            for c, e in zip(batch, exts):
                main_ = next((s for s in e["stances"] if s.get("attribute")), None)
                if main_ is None or len(items) >= a.n:
                    per_v[c["video_id"]] -= 1
                    continue
                c.update({"truth_ext": e, "question": c["question"] if a.holdout else f"{main_['topic']} 어때요?", "main_topic": main_["topic"]})
                items.append(c)
        with open(it_p, "w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"문항 {len(items)}개 (영상 {len({x['video_id'] for x in items})}편)")

    # ---------- 2. 답변 ----------
    boxes = [to_onto(b, lab) for b in graph["boxes"] if b["score"] is not None]
    own = [b for b in boxes if b["hasHolder"] == P]
    oth = [b for b in boxes if b["hasHolder"] == Q]
    train = [u for u in utts if u["person"] == P and not u.get("sponsored") and (u.get("split") or split_of(u["date"])) == "Train"]
    tr_txt = [(f"질문: {u['question']} / 답: " if u.get("question") else "") + u["text"] for u in train]
    qs = [x["question"] for x in items]
    sim_t = sim_matrix(qs, [t[:300] for t in tr_txt], "B1 발췌 찾기")
    sim_s = sim_matrix(qs, [box_text(b) for b in own], "O1 상자 찾기")
    sim_o = sim_matrix(qs, [box_text(b) for b in oth], "O2 후보 상자")
    topic_sim = lambda A, B: sim_matrix(A, B, "대상 짝 찾기")
    psim = {Q: borrow.person_similarity(own, oth, topic_sim, "judg_val", "emb")}
    ext_tr = [r for r in read_jsonl(os.path.join(d, "extract.jsonl")) if r["person"] == P]
    styles = Counter(s for s in (" ".join(p for p in re.split(r"(?<=[.!?])\s+", r["ext"].get("style") or "") if p and not STYLE_NOISE.search(p))
                                 for r in ext_tr) if s).most_common(3)
    profile = "[말투 메모] " + " / ".join(s for s, _ in styles)
    base = intro(persons, P)

    ans_p = os.path.join(d, f"{a.prefix}_answers.jsonl")
    done = {(r["hid"], r["cond"]): r for r in read_jsonl(ans_p)}
    jobs, ctxs = [], {}
    for i, x in enumerate(items):
        ctx = {"B0": base}
        top = sim_t[i].argsort()[::-1][:a.k]
        ctx["B1"] = base + f"\n\n[{persons[P]['pseudonym']}가 과거 영상에서 한 말 — 참고]\n" + "\n".join(f"- {tr_txt[j][:300]}" for j in top) + RULE
        given_o1 = [own[j] for j in sim_s[i].argsort()[::-1][:a.k]]
        ctx["O1"] = base + f"\n\n[{persons[P]['pseudonym']}의 관계도에서 꺼낸 근거 — 입장 상자]\n" + "\n".join(box_line(b) for b in given_o1) + "\n\n" + profile + RULE
        tr = borrow.decide(i, sim_s, sim_o, own, oth, psim, "emb")
        nm = persons[P]["pseudonym"]
        if tr["mode"] == "borrow" and a.o2 == "v2":
            # v2: 본인 근거(O1과 같은 상자) + 본인 판단 규칙 + 빌린 대상 인식. 확신 지시(단서·보류)는 주지 않는다
            perc = [f"[대상 인식 · {Q} · 빌림] 이 질문의 대상을 비슷한 사람은 이런 특징으로 봤습니다 (찬반은 빌리지 않음):"]
            for pp in tr["perceptions"][:borrow.CFG["show_perc"]]:
                mine = "본인 규칙 있음" if any(r["attribute"] == pp["attribute"] for r in tr["rules"]) else "본인 규칙 없음"
                perc.append(f"- {pp['attribute']} {round(pp['share'] * 100)}% · {mine}")
            ctx["O2"] = (base + f"\n\n[{nm}의 관계도에서 꺼낸 근거 — 입장 상자]\n" + "\n".join(box_line(b) for b in given_o1)
                         + ("\n\n" + borrow.rules_block(tr, nm) if tr["rules"] else "") + "\n\n" + "\n".join(perc)
                         + "\n[지시] 찬반과 이유는 위 본인 기록(입장 상자·판단 규칙)에서 가져오세요. 빌린 인식은 이 대상이 어떤 특징을 가진 것으로 "
                           "보이는지 파악하는 데만 참고하고, 다른 사람의 찬반·가치·일화는 쓰지 마세요. 본인 기록으로 판단이 서면 단정해서 답하세요."
                         + "\n\n" + profile + RULE)
            tr["decision_v1"], tr["decision"] = tr["decision"], "본인 근거로 답한다 (v2)"
        elif tr["mode"] == "borrow":
            ctx["O2"] = base + "\n\n" + borrow.borrow_block(tr, nm) + "\n\n" + profile + RULE
        else:
            ctx["O2"] = ctx["O1"]
        ctxs[x["hid"]] = {"ctx": ctx, "O1_given": [b["id"] for b in given_o1], "O2_trace": tr}
        for c in CONDS:
            if (x["hid"], c) not in done:
                jobs.append((x, c))

    def gen(job):
        x, c = job
        text, _ = llm_g.chat(system=ctxs[x["hid"]]["ctx"][c], user=x["question"], temperature=0.7, seed=1)
        return {"hid": x["hid"], "cond": c, "question": x["question"], "answer": (text or "").strip()}
    with ThreadPoolExecutor(a.workers) as ex:
        new = list(ex.map(gen, jobs))
    with open(ans_p, "a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done[(r["hid"], r["cond"])] = r
    print(f"답변 {len(done)}개 (이번에 {len(new)}개)")

    # ---------- 3. 맞대기 ----------
    cmp_p = os.path.join(d, f"{a.prefix}_compare.jsonl")
    old = {(r["hid"], r["cond"]): r for r in read_jsonl(cmp_p)}
    todo = [(x, c) for x in items for c in CONDS if (x["hid"], c) not in old]
    with ThreadPoolExecutor(a.workers) as ex:
        exts = list(ex.map(lambda j: extract_one(llm_x, {"question": j[0]["question"], "text": done[(j[0]["hid"], j[1])]["answer"]}, tb)[0], todo))
    for (x, c), e in zip(todo, exts):
        old[(x["hid"], c)] = {"hid": x["hid"], "cond": c, "twin_ext": e}

    # 일화가 본인 Train에 있나: 본인 Train 일화와 e5 코사인, 문턱 = 무관한 Train 일화 쌍의 95번째 백분위수
    tr_eps = [f"{e.get('label', '')} {e.get('phrase', '')}" for r in ext_tr for e in r["ext"].get("episodes", [])]
    ep_th = 0.9
    if len(tr_eps) >= 10:
        S = sim_matrix(tr_eps, tr_eps, "일화 기준값")
        iu = np.triu_indices(len(tr_eps), 1)
        ep_th = float(np.percentile(S[iu], 95))
    own_A = {b["_A"] for b in own if b["_A"]}
    own_C = {b["_C"] for b in own if b["_C"]}
    own_V = {v for b in own for v in b["schwartz"]}
    by_id = {b["id"]: b for b in boxes}

    def slots(ext):
        out = []
        for s in ext["stances"]:
            out.append({"topic": s["topic"], "pol": s.get("polarity"),
                        "A_tag": (s.get("attribute") or {}).get("tag"), "A": cmap.get("A", (s.get("attribute") or {}).get("tag")),
                        "C_tag": (s.get("consequence") or {}).get("tag"), "C": cmap.get("C", (s.get("consequence") or {}).get("tag")),
                        "V": [v for v in ((s.get("value") or {}).get("schwartz") or []) if v != "해당 없음"],
                        "V_words": (s.get("value") or {}).get("words"),
                        "phrase": s.get("topic_phrase") or (s.get("attribute") or {}).get("phrase")})
        return out

    def source(cond, hid, slot, cid):
        """그 칸의 클래스(또는 가치)가 어디서 왔나."""
        if cid is None:
            return ""
        meta = ctxs[hid]
        if cond in ("O1", "O2"):
            given = meta["O1_given"] if (cond == "O1" or meta["O2_trace"]["mode"] != "borrow") else [r["box"] for r in meta["O2_trace"]["rules"]]
            for bid in given:
                b = by_id.get(bid, {})
                if (slot == "A" and b.get("_A") == cid) or (slot == "C" and b.get("_C") == cid) or (slot == "V" and cid in b.get("schwartz", [])):
                    return f"본인 {bid}"
            if cond == "O2" and meta["O2_trace"]["mode"] == "borrow" and slot == "A":
                for p in meta["O2_trace"]["perceptions"][:borrow.CFG["show_perc"]]:
                    if lab.get(cid) == p["attribute"]:
                        return f"{Q} 인식 빌림 ({round(p['share'] * 100)}%)"
            return "프롬프트 근거에 없음"
        has = cid in (own_A if slot == "A" else own_C if slot == "C" else own_V)
        return "본인 기록에 있음" if has else "본인 기록에 없음"

    rows = []
    for x in items:
        T = slots(x["truth_ext"])
        t0 = next((s for s in T if s["A_tag"]), T[0])
        for c in CONDS:
            r = old[(x["hid"], c)]
            Aw = slots(r["twin_ext"])
            # 정답 주 입장과 짝: 대상 유사도가 가장 높은 트윈 입장
            m = None
            if Aw:
                S = sim_matrix([t0["topic"]], [s["topic"] for s in Aw], "대상 짝")[0]
                m = Aw[int(np.argmax(S))]
                tsim = float(np.max(S))
            eps = [f"{e.get('label', '')} {e.get('phrase', '')}" for e in r["twin_ext"].get("episodes", [])]
            inv = 0
            if eps and tr_eps:
                S = sim_matrix(eps, tr_eps, "일화")
                inv = int(sum(S.max(axis=1) < ep_th))
            elif eps:
                inv = len(eps)
            twinA = {s["A"] for s in Aw if s["A"]}
            twinC = {s["C"] for s in Aw if s["C"]}
            twinV = {v for s in Aw for v in s["V"]}
            res = {"hid": x["hid"], "cond": c, "truth": t0, "twin": m, "twin_all": Aw, "topic_sim": round(tsim, 3) if m else None,
                   "pol_ok": (m is not None and m["pol"] == t0["pol"]),
                   # 칸 비교는 정답의 주 입장 ↔ 대상이 가장 가까운 트윈 입장 하나끼리 (예시 페이지 7단계 표와 같은 방식)
                   "A_ok": (m is not None and t0["A"] is not None and m["A"] == t0["A"]) if t0["A_tag"] else None,
                   "C_ok": (m is not None and t0["C"] is not None and m["C"] == t0["C"]) if t0["C_tag"] else None,
                   "V_ok": (m is not None and bool(set(t0["V"]) & set(m["V"]))) if t0["V"] else None,
                   "A_any": (t0["A"] is not None and t0["A"] in twinA),
                   "ep_invented": inv, "ep_total": len(eps),
                   "src": {"A": source(c, x["hid"], "A", m["A"]) if m else "", "C": source(c, x["hid"], "C", m["C"]) if m else "",
                           "V": ", ".join(f"{v}: {source(c, x['hid'], 'V', v)}" for v in (m["V"] if m else []))},
                   "twin_ext": r["twin_ext"]}
            rows.append(res)
    with open(cmp_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {}
    for c in CONDS:
        rs = [r for r in rows if r["cond"] == c]
        f = lambda k: [r[k] for r in rs if r[k] is not None]
        summ[c] = {"n": len(rs), "pol": float(np.mean(f("pol_ok"))), "A": float(np.mean(f("A_ok"))), "A_any": float(np.mean(f("A_any"))),
                   "C": float(np.mean(f("C_ok"))) if f("C_ok") else None, "n_C": len(f("C_ok")),
                   "V": float(np.mean(f("V_ok"))) if f("V_ok") else None, "n_V": len(f("V_ok")),
                   "ep_invented": int(sum(r["ep_invented"] for r in rs)), "ep_total": int(sum(r["ep_total"] for r in rs)),
                   "borrowed": sum(ctxs[r["hid"]]["O2_trace"]["mode"] == "borrow" for r in rs) if c == "O2" else None}
    summ["_meta"] = {"n_items": len(items), "person_similarity": psim, "ep_threshold": ep_th, "class_tau": cmap.tau,
                     "o2_modes": dict(Counter(ctxs[x["hid"]]["O2_trace"]["mode"] for x in items))}
    json.dump(summ, open(os.path.join(d, f"{a.prefix}_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({h: {"O1_given": v["O1_given"], "O2_trace": v["O2_trace"], "ctx": v["ctx"]} for h, v in ctxs.items()},
              open(os.path.join(d, f"{a.prefix}_contexts.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for c in CONDS:
        s = summ[c]
        pc = lambda v: "–" if v is None else f"{v:.0%}"
        print(f"{c}: 찬반 {pc(s['pol'])} · A {pc(s['A'])} · C {pc(s['C'])} (n={s['n_C']}) · V {pc(s['V'])} (n={s['n_V']}) · "
              f"지어낸 일화 {s['ep_invented']}/{s['ep_total']}")
    print(f"O2 빌림 방식: {summ['_meta']['o2_modes']} · 사람 유사도 {psim}")


if __name__ == "__main__":
    main()
