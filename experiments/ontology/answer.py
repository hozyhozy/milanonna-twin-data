#!/usr/bin/env python3
"""⑤ 새 질문에 답하기: Holdout 질문에 세 조건으로 트윈 답을 만든다.

  B0  기본 소개만 (빈 LLM에 가까운 바닥)
  B1  원문 발췌 — Train 질문·답 중 비슷한 k개 (기존 G2 방식, 비교 기준)
  O1  관계도 근거 — 비슷한 입장 상자 k개 + 본인 일화 + 말투 메모 (본인 상자만)
  O2  대상 인식 빌림 — 본인 판단 규칙 + 비슷한 사람이 본 '특징 A'만 + 확신·지시 (borrow.py, 예시 페이지 6단계)
  O3  찬반 통째 빌림 — 본인 판단 규칙 + 같은 후보 상자를 찬반·가치째 (O2의 대조군)
  O2·O3는 다른 사람의 graph.json이 --others 로 들어와야 의미가 있습니다. 없으면 O1과 같은 근거로 돌아갑니다.

.venv-st/bin/python experiments/ontology/answer.py --run pilot4 --n 50 --k 8
출력: answers.jsonl, answer_meta.json, prompts_sample.md, borrow_trace.jsonl(O2·O3를 쓸 때)

v4 (2026-11-25, 예시 페이지 6단계 재설계 반영)
  - O2·O3 추가. 판단 규칙(특징 → 결과 → 찬반)은 본인 상자에서만, 다른 사람에게서는 대상 인식(특징 A)만 빌린다.
  - 비슷한 사람 찾기: 찬반 일치 · 이유(A·C) 겹침 · 가치(V) 겹침. --sim-mode 로 judg / judg_val / val 비교(페이지 ⑩).
  - O1은 본인(PERSON) 상자만 찾도록 고정 (다른 사람 상자가 섞인 관계도에서도 O1이 바뀌지 않게).
  예) .venv-st/bin/python experiments/ontology/answer.py --run pilot5 --n 50 --conds B0,B1,O1,O2,O3 --others p02run,p03run

v3 (2026-11-23, 파일럿3 진단 반영)
  - 찾기: B1 발췌와 O1 상자 모두 e5 임베딩(query:/passage:)으로 찾는다. 두 조건이 같은 찾기 방식을 쓰므로
    차이는 '무엇을 주느냐'(원문 vs 상자)에서만 난다. --retrieval tfidf 로 예전 방식 재현 가능.
  - O1의 '[자주 지키는 가치] 자기주도(287)…' 줄을 뺐다. 매 문항 같은 가치를 밀어 넣어 '최빈 가치 찍기'와
    비슷해졌기 때문. 대신 각 상자의 가치에 근거 등급(직접/추론)을 붙인다.
  - 말투 메모에서 자막 오류를 말하는 문장을 거른다 (STYLE_NOISE).
"""
import argparse, json, os, re
from collections import Counter
from common import ROOT, run_dir, load_split, load_clean, PERSON, PERSON_NAME
import borrow                                   # ⑥ 새 질문에 쓰기 (대상 인식 빌림)

STYLE_NOISE = re.compile(r"자막|오류|오타|인식|알아보기|알아듣기|불명확|깨진|끊김|끊어진|잘린|잡음|ASR|\[\?\]|'예 아'|“예 아”|예 아")


def clean_style(note):
    """말투 메모를 문장 단위로 나눠 자막 오류를 말하는 문장을 뺀다. 남는 게 없으면 ''."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+|\s*/\s*", note or ""):
        parts = [p.strip() for p in sent.split(",") if p.strip()]
        keep = [p for p in parts if not STYLE_NOISE.search(p)]
        if keep:
            out.append(", ".join(keep).rstrip(".") + ".")
    return " ".join(out).strip()


def rank(queries, docs, how):
    """문항×문서 유사도 행렬. emb = e5(query:/passage:), tfidf = 문자 n-gram."""
    from retrieve import embed_st, embed_tfidf
    if how == "emb":
        from embed import require_st
        from common import CFG_MODELS
        if require_st("answer.py 찾기"):
            return embed_st(queries, docs, CFG_MODELS["roles"]["embedding"]["model"])
    return embed_tfidf(queries, docs)

RULE = "\n\n[답하는 법]\n아래 근거를 참고하되 질문에 맞게 새로 답하세요. 근거에 없는 구체적인 일화(때·곳·사건)는 지어내지 마세요."


def box_text(b, g):
    # 다른 사람 상자는 그 사람의 발화 목록에 있으므로, 못 찾으면 질문 없이 쓴다
    q = g["statements"].get(b["evidencedBy"][0], {}).get("question", "")
    if b["type"] == "Episode":
        return f"{q} {b['label']} {b['phrase']}"
    return " ".join(str(x) for x in [q, b["hasTopic"], b["hasAttribute"], b["hasConsequence"], b["hasValue"],
                                     b["phrases"]["topic"]] if x)


def box_line(b):
    if b["type"] == "Episode":
        return f"- [{b['id']} 일화] {b['label'].split(' · ', 1)[1]}: \"{b['phrase']}\""
    ve = "추론" if (b.get("valueEvidence") or "").startswith("추론") else "직접"
    v = f"{b['hasValue']}({', '.join(b['schwartz'])}, {b['valueEffect']}, 근거 {ve})" if b["hasValue"] else "-"
    return (f"- [{b['id']}] {b['hasTopic']} → {b['hasPolarity']} | 특징: {b['hasAttribute'] or '-'} | "
            f"결과: {b['hasConsequence'] or '-'} | 가치: {v} | 원문: \"{(b['phrases']['topic'] or '')[:80]}\"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot1")
    ap.add_argument("--n", type=int, default=30, help="Holdout 문항 수 (holdout50.json 앞에서부터)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--conds", default="B0,B1,O1", help="B0,B1,O1,O2,O3 중에서")
    ap.add_argument("--others", default="", help="다른 사람의 관계도가 든 run 이름들(쉼표). 각 run의 graph.json을 읽음")
    ap.add_argument("--sim-mode", default="judg_val", choices=["judg", "judg_val", "val"],
                    help="O2·O3 비슷한 사람 찾기 기준: 판단만 / 판단+가치(기본) / 가치만")
    ap.add_argument("--clean", action="store_true", help="B1 원문 발췌에 교정본 사용")
    ap.add_argument("--retrieval", default="emb", choices=["emb", "tfidf"], help="B1·O1 근거 찾기 방식")
    a = ap.parse_args()
    d = run_dir(a.run)
    g = json.load(open(os.path.join(d, "graph.json"), encoding="utf-8"))
    items = json.load(open(os.path.join(ROOT, "experiments/items/holdout50.json"), encoding="utf-8"))["items"][:a.n]
    intro = open(os.path.join(ROOT, "experiments/prompts/system_G0.txt"), encoding="utf-8").read().strip()
    qs = [x["question"] for x in items]

    # B1: Train 원문 발췌
    train = load_split("Train")
    if a.clean:
        cl = load_clean()
        for x in train:
            x["answer"] = cl.get(x["id"], x["answer"])
    sim_t = rank(qs, [x["question"] + " " + x["answer"][:200] for x in train], a.retrieval)
    # O1: 관계도 상자 — 본인(PERSON) 것만
    boxes = g["boxes"]
    stance = [b for b in boxes if b["type"] == "Stance" and b["hasHolder"] == PERSON]
    eps = [b for b in boxes if b["type"] == "Episode" and b["hasHolder"] == PERSON]

    # O2·O3: 다른 사람 상자 모으기 (같은 graph.json 안의 다른 사람 + --others run들의 graph.json)
    stmts = dict(g["statements"])                       # 발화 목록을 합쳐 box_text가 다른 사람 질문도 찾게
    others = [b for b in boxes if b["type"] == "Stance" and b["hasHolder"] != PERSON]
    for r in [x for x in a.others.split(",") if x]:
        g2 = json.load(open(os.path.join(run_dir(r), "graph.json"), encoding="utf-8"))
        stmts.update(g2["statements"])
        for b in g2["boxes"]:
            if b["type"] == "Stance" and b["hasHolder"] != PERSON:
                b = dict(b, id=f"{b['hasHolder']}:{b['id']}")   # run마다 ST-0001이 겹치므로 사람 ID를 앞에 붙임
                others.append(b)
    gs = {"statements": stmts}
    use_borrow = bool({"O2", "O3"} & set(a.conds.split(",")))
    psim, sim_o = {}, None
    if use_borrow and others:
        topic_sim = lambda A, B: rank(A, B, a.retrieval)      # 대상 글자끼리 유사도 (짝 찾기용)
        for h in sorted({b["hasHolder"] for b in others}):    # ④ 사람마다 한 번 계산
            psim[h] = borrow.person_similarity(stance, [b for b in others if b["hasHolder"] == h],
                                               topic_sim, a.sim_mode, a.retrieval)
        sim_o = rank(qs, [box_text(b, gs) for b in others], a.retrieval)   # ② 질문 × 다른 사람 상자
    other_by_id = {b["id"]: b for b in others}
    trace_f = open(os.path.join(d, "borrow_trace.jsonl"), "w", encoding="utf-8") if use_borrow else None
    sim_s = rank(qs, [box_text(b, g) for b in stance], a.retrieval) if stance else None
    sim_e = rank(qs, [box_text(b, g) for b in eps], a.retrieval) if eps else None
    styles = Counter(c for c in (clean_style(s["style"]) for s in g["statements"].values()) if c).most_common(3)
    profile = "[말투 메모] " + " / ".join(s for s, _ in styles)
    json.dump({"version": "v4", "retrieval": a.retrieval, "k": a.k, "n": a.n, "style_notes": [s for s, _ in styles],
               "value_profile_line": False, "conds": a.conds, "others": a.others, "sim_mode": a.sim_mode,
               "n_other_boxes": len(others), "person_similarity": psim, "borrow_cfg": borrow.CFG}, open(os.path.join(d, "answer_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    if os.environ.get("MOCK_LLM") == "1":
        llm = None
    else:
        from llm import LLM
        llm = LLM(role="generation")
    out_p = os.path.join(d, "answers.jsonl")
    done = {(r["item_id"], r["cond"]) for r in map(json.loads, open(out_p, encoding="utf-8"))} if os.path.exists(out_p) else set()
    sample = []
    with open(out_p, "a", encoding="utf-8") as f:
        for i, x in enumerate(items):
            ctx = {}
            ctx["B0"] = intro
            top = sim_t[i].argsort()[::-1][:a.k]
            ctx["B1"] = intro + f"\n\n[{PERSON_NAME}가 과거 인터뷰에서 한 말 — 참고]\n" + "\n".join(
                f"- 질문: {train[j]['question']} / 답: {train[j]['answer'][:250]}" for j in top) + RULE
            lines = []
            if sim_s is not None:
                lines += [box_line(stance[j]) for j in sim_s[i].argsort()[::-1][:a.k]]
            if sim_e is not None:
                lines += [box_line(eps[j]) for j in sim_e[i].argsort()[::-1][:3]]
            ctx["O1"] = intro + f"\n\n[{PERSON_NAME}의 관계도에서 꺼낸 근거 — 입장 상자와 본인 일화]\n" + "\n".join(lines) + "\n\n" + profile + RULE
            if use_borrow:
                # ②~⑥: 이 질문에서 빌릴지, 무엇을 빌릴지, 확신을 어떻게 둘지
                tr = borrow.decide(i, sim_s, sim_o, stance, others, psim, a.retrieval) if sim_s is not None else \
                    {"mode": "no_own", "decision": "본인 상자 없음", "perceptions": [], "rules": [], "used": []}
                if tr["mode"] == "borrow":
                    ctx["O2"] = intro + "\n\n" + borrow.borrow_block(tr, PERSON_NAME) + "\n\n" + profile + RULE
                    ctx["O3"] = intro + "\n\n" + borrow.whole_block(tr, other_by_id, psim, box_line, PERSON_NAME) + "\n\n" + profile + RULE
                else:
                    ctx["O2"] = ctx["O3"] = ctx["O1"]   # 빌리지 않는 경우(이미 아는 대상·빌릴 사람 없음)는 본인 근거로
                trace_f.write(json.dumps({"item_id": x["item_id"], "question": x["question"], **tr}, ensure_ascii=False) + "\n")
            for c in a.conds.split(","):
                if (x["item_id"], c) in done:
                    continue
                if llm is None:
                    text = f"(모의 {c}) 나는 그렇게 생각해요. 오래 쓰는 게 좋아요."
                else:
                    text, _ = llm.chat(system=ctx[c], user=x["question"], temperature=0.7, seed=1)
                f.write(json.dumps({"item_id": x["item_id"], "cond": c, "question": x["question"],
                                    "truth": x["answer_truth"], "answer": text.strip()}, ensure_ascii=False) + "\n")
                f.flush()
            if i < 2:
                sample.append(f"## {x['item_id']} — {x['question']}\n\n### O1 시스템 프롬프트\n```\n{ctx['O1']}\n```\n\n### B1 시스템 프롬프트\n```\n{ctx['B1']}\n```\n"
                              + (f"\n### O2 시스템 프롬프트\n```\n{ctx['O2']}\n```\n\n### O3 시스템 프롬프트\n```\n{ctx['O3']}\n```\n" if use_borrow else ""))
            print(f"[{i+1}/{len(items)}] {x['item_id']}")
    if trace_f:
        trace_f.close()
    open(os.path.join(d, "prompts_sample.md"), "w", encoding="utf-8").write("\n".join(sample))
    print(f"완료 → {out_p}")


if __name__ == "__main__":
    main()
