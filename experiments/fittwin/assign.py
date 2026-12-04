#!/usr/bin/env python3
"""T4 속성 범주 배정 — 특징(A) 꼬리표를 고정 코드북의 범주 하나 + 방향(+/−)에 배정 (닫힌 배정, 설계 요구 MR3).

python3 experiments/fittwin/assign.py --run mid

규칙
  - 코드북: codebook.json(사람 검토 후 v1)이 있으면 그것, 없으면 codebook_draft.json (결과에 '검토 전' 표시).
  - 꼬리표마다 그 입장의 도메인 범주 + '공통' 범주 중에서만 고른다 (목록 밖 범주를 만들지 않음).
    꼬리표가 적어 '소분야'로 모인 도메인은 소분야 범주(S-) + 공통 범주. 공통 후보는 사람이 채택한 뒤에만 쓴다.
  - 방향: 대상이 그 범주의 + 쪽 성질이면 +1, − 쪽이면 −1. 반대말을 따로 범주로 두지 않는다 (공리 N11).
  - 맞는 범주가 없거나 평가어·결과라서 특징이 아니면 '없음' → 대기열(queue.csv).
    대기열에서 2명 이상 · 3회 이상 쓴 꼬리표는 '새 개념 후보'로 표시 → 사람이 코드북에 범주를 더할지 정한다.
  - Train과 Holdout 추출의 꼬리표를 모두 배정한다 (Holdout 배정은 평가 때 '속성 일치'를 보는 데만 씀).
  - 같은 꼬리표는 한 번만 묻는다 (25개씩 묶어 LLM 한 번).
모의 모드는 모의 자료의 정답 묶음(_mock_synonyms.json, '!'는 반대쪽)으로 배정한다.

출력: assign.json {"codebook_version", "reviewed", "map": {도메인: {꼬리표: {"cat": 범주 ID|None, "dir": ±1|0}}}}
      assign.csv (사람이 훑어보는 표), queue.csv (새 개념 대기열)

v3 (12/04): T4-C 결과 배정 — python3 experiments/fittwin/assign.py --run mid --slot C
  - 결과(C) 꼬리표를 결과 코드북(codebook_c.json, 없으면 codebook_c_draft.json)의 범주 하나 + 방향에 닫힌 배정.
  - 결과는 분야를 나누지 않으므로 꼬리표마다 한 번만 배정한다.
  - 출력: assign_c.json {"map": {결과 꼬리표: {"cat", "dir"}}}, assign_c.csv, queue_c.csv
"""
import argparse, os
from collections import defaultdict
from ftcommon import (run_dir, read_jsonl, read_json, write_json, write_csv, get_llm, parse_json, data_dir, COMMON, SMALL, C_GROUP)

SYSTEM = "너는 코드북에 따라 꼬리표를 분류하는 코더다. 정해진 범주 목록 밖의 범주를 만들지 않는다. JSON으로만 답한다."
USER = """도메인: {dom}
[속성 범주 목록] (ID · 이름 · 정의 · + 쪽 / − 쪽)
{cats}

[분류할 특징 꼬리표] (번호 · 꼬리표 · 대상: 원문 구절)
{items}

각 꼬리표를 범주 하나와 방향에 배정하라.
- 대상이 그 범주의 + 쪽 성질이면 "+", − 쪽 성질이면 "-".
- 맞는 범주가 없거나, 평가어(좋다·아쉽다)·본인에게 생기는 결과·가치라서 대상의 성질이 아니면 category 를 "없음"으로.
JSON: {{"items": [{{"no": 번호, "category": "범주 ID 또는 없음", "direction": "+ 또는 -"}}]}}"""


def load_book(d, slot="A"):
    """확정 코드북 → 없으면 초안. (코드북 사전, 확정 여부). slot C 는 결과 코드북 (v3)."""
    stem = "codebook_c" if slot == "C" else "codebook"
    p = os.path.join(d, f"{stem}.json")
    if os.path.exists(p):
        return read_json(p), True
    p = os.path.join(d, f"{stem}_draft.json")
    if not os.path.exists(p):
        raise SystemExit(f"{stem}_draft.json 이 없습니다. codebook.py{' --slot C' if slot == 'C' else ''} 를 먼저 실행하세요.")
    return read_json(p), False


def active_cats(book):
    """도메인 → 쓸 수 있는 범주. 채택되지 않은 공통 후보(candidate)는 뺀다."""
    return {dom: [c for c in cats if not c.get("candidate")] for dom, cats in book["domains"].items()}


def allowed(book, dom):
    """이 도메인 입장이 고를 수 있는 범주: 그 도메인 범주(작은 도메인이면 소분야 범주) + 공통 범주."""
    cats = active_cats(book)
    if dom in (COMMON, SMALL):
        own = cats.get(dom, [])
    elif dom in cats:                                                     # 범주를 따로 만든 큰 도메인
        own = cats[dom]
    else:                                                                 # 소분야로 모인 도메인 (또는 Train에 없던 도메인)
        own = cats.get(SMALL, [])
    return own + (cats.get(COMMON, []) if dom != COMMON else [])


def collect(recs):
    """(도메인, 꼬리표) → {n, persons, ex}. Train·Holdout 추출을 함께."""
    out = defaultdict(lambda: {"n": 0, "persons": set(), "ex": ""})
    for r in recs:
        for s in r["ext"]["stances"]:
            ops = s.get("opinions")                                       # 확장 ASQP: 속성 의견 여러 개
            if ops is None:
                ops = [s["attribute"]] if s.get("attribute") else []
            for a in ops:
                if not a or not a.get("tag"):
                    continue
                t = out[(s.get("domain", "기타"), a["tag"])]
                t["n"] += 1
                t["persons"].add(r["person"])
                t["ex"] = t["ex"] or f"{s['topic']}: {(a.get('phrase') or '')[:30]}"
    return out


USER_C = """[결과 범주 목록] (ID · 이름 · 정의 · + 쪽 / − 쪽)
{cats}

[분류할 결과 꼬리표] (번호 · 꼬리표 · 대상 · 특성: 단서 구절)
{items}

각 결과 꼬리표를 결과 범주 하나와 방향에 배정하라.
- 결과 범주는 쓰는 사람에게 생기는 일이다. 꼬리표가 제품의 성질(A)이거나 평가어라면 category 를 "없음"으로.
- 꼬리표가 그 범주의 + 쪽이면 "+", − 쪽이면 "-". 예: "날씬해 보인다" → 체형 인상 +, "뚱뚱해 보인다" → 체형 인상 −
- 맞는 범주가 없으면 "없음". 억지로 고르지 않는다 ("없음"은 대기열로 가서 사람이 검토한다).
JSON: {{"items": [{{"no": 번호, "category": "범주 ID 또는 없음", "direction": "+ 또는 -"}}]}}"""


def collect_c(recs):
    """결과(C) 꼬리표 → {n, persons, ex}. Train·Holdout 추출을 함께, 분야는 나누지 않는다."""
    out = defaultdict(lambda: {"n": 0, "persons": set(), "ex": ""})
    for r in recs:
        for s in r["ext"]["stances"]:
            for o in s.get("opinions") or []:
                c = o.get("consequence")
                if not c or not c.get("tag"):
                    continue
                t = out[c["tag"]]
                t["n"] += 1
                t["persons"].add(r["person"])
                t["ex"] = t["ex"] or f"{s['topic']} · {o['tag']}: {(c.get('phrase') or '')[:30]}"
    return out


def parse_dir(x):
    """방향 글자 → +1 / −1 (모르면 +1)."""
    x = str(x or "").strip()
    return -1 if x in ("-", "−", "–", "－", "minus") else 1


def assign_llm(llm, dom, cats, tags, user=None):
    """한 도메인의 꼬리표 목록을 25개씩 배정. {꼬리표: {"cat", "dir"}}. user: 결과(C) 배정이면 USER_C."""
    ids = {c["id"] for c in cats}
    catlines = "\n".join(f"- {c['id']} · {c['name']} · {c.get('definition', '')} · + {c.get('plus', '')} / − {c.get('minus', '')}" for c in cats)
    out = {}
    for i in range(0, len(tags), 25):
        chunk = tags[i:i + 25]
        items = "\n".join(f"{j + 1}. {t} · {ex}" for j, (t, ex) in enumerate(chunk))
        if user is None:                                                  # 속성(A) 배정: 도메인 이름을 함께 준다
            prompt = USER.format(dom=dom, cats=catlines, items=items)
        else:                                                             # 결과(C) 배정: 분야 공통이라 도메인 없음
            prompt = user.format(cats=catlines, items=items)
        text, _ = llm.chat(system=SYSTEM, user=prompt,
                           temperature=0, max_tokens=1500, seed=0, json_mode=True)
        got = {}
        for it in ((parse_json(text) or {}).get("items") or []):
            try:
                got[int(it.get("no")) - 1] = it
            except (TypeError, ValueError):
                continue
        for j, (t, _) in enumerate(chunk):
            it = got.get(j, {})
            cid = str(it.get("category") or "").strip()
            out[t] = {"cat": cid if cid in ids else None, "dir": parse_dir(it.get("direction")) if cid in ids else 0}
    return out


def assign_mock(book, keys, syn):
    """모의 모드: 꼬리표 → 잠재 특징(이름이 같은 범주), '!'면 −1."""
    by_name = {c["name"]: c["id"] for cats in book["domains"].values() for c in cats}
    out = defaultdict(dict)
    for dom, t in keys:
        f = syn.get(t)
        cid = by_name.get(f.lstrip("!")) if f else None
        out[dom][t] = {"cat": cid, "dir": (-1 if f.startswith("!") else 1) if cid else 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--data", default="")
    ap.add_argument("--slot", default="A", choices=["A", "C"], help="A = 속성 범주 배정 (기본) / C = 결과 범주 배정 (v3)")
    a = ap.parse_args()
    d = run_dir(a.run)
    if a.slot == "C":
        return main_c(a, d)
    book, reviewed = load_book(d)
    recs = read_jsonl(os.path.join(d, "extract.jsonl")) + read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    info = collect(recs)
    llm = get_llm("tagger")
    if llm is None:
        syn = read_json(os.path.join(data_dir(a.run, a.data), "_mock_synonyms.json"))
        amap = assign_mock(book, list(info), syn)
    else:
        by_dom = defaultdict(list)
        for (dom, t), v in sorted(info.items(), key=lambda kv: (kv[0][0], -kv[1]["n"], kv[0][1])):
            by_dom[dom].append((t, v["ex"]))
        amap = {dom: assign_llm(llm, dom, allowed(book, dom), tags) for dom, tags in by_dom.items()}
    name = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    write_json(os.path.join(d, "assign.json"), {"codebook_version": book.get("version"), "reviewed": reviewed,
                                                 "map": {dom: dict(m) for dom, m in amap.items()}})
    rows, queue = [], []
    for (dom, t), v in sorted(info.items(), key=lambda kv: (kv[0][0], -kv[1]["n"])):
        m = amap.get(dom, {}).get(t, {"cat": None, "dir": 0})
        rows.append([dom, t, m["cat"] or "없음", name.get(m["cat"], ""), {1: "+", -1: "−"}.get(m["dir"], ""), v["n"], len(v["persons"]), v["ex"]])
        if not m["cat"]:
            cand = "예" if (len(v["persons"]) >= 2 and v["n"] >= 3) else ""     # 새 개념 후보 규칙
            queue.append([dom, t, v["n"], len(v["persons"]), cand, v["ex"]])
    write_csv(os.path.join(d, "assign.csv"), ["도메인", "꼬리표", "범주 ID", "범주 이름", "방향", "횟수", "사람 수", "예"], rows)
    write_csv(os.path.join(d, "queue.csv"), ["도메인", "꼬리표", "횟수", "사람 수", "새 개념 후보(2명·3회 이상)", "예"], queue)
    n_ok = len(rows) - len(queue)
    print(f"배정: 꼬리표 {len(rows)} 중 {n_ok} 배정, {len(queue)} 대기열 (새 개념 후보 {sum(q[4] == '예' for q in queue)})"
          f" · 코드북 {'v1 확정' if reviewed else '초안(검토 전)'}")


def main_c(a, d):
    """T4-C: 결과(C) 꼬리표 → 결과 범주 + 방향 (닫힌 배정). 분야를 나누지 않는다."""
    book, reviewed = load_book(d, "C")
    cats = [c for c in book["domains"].get(C_GROUP, []) if not c.get("candidate")]
    recs = read_jsonl(os.path.join(d, "extract.jsonl")) + read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    info = collect_c(recs)
    llm = get_llm("tagger")
    if llm is None:                                                       # 모의 모드: 결과 표현 → 잠재 결과 이름
        syn_c = read_json(os.path.join(data_dir(a.run, a.data), "_mock_c_synonyms.json"))
        by_name = {c["name"]: c["id"] for c in cats}
        amap = {}
        for t in info:
            f = syn_c.get(t)
            cid = by_name.get(f.lstrip("!")) if f else None
            amap[t] = {"cat": cid, "dir": (-1 if f.startswith("!") else 1) if cid else 0}
    else:
        tags = [(t, v["ex"]) for t, v in sorted(info.items(), key=lambda kv: (-kv[1]["n"], kv[0]))]
        amap = assign_llm(llm, C_GROUP, cats, tags, user=USER_C)
    name = {c["id"]: c["name"] for c in cats}
    write_json(os.path.join(d, "assign_c.json"), {"codebook_version": book.get("version"), "reviewed": reviewed, "map": amap})
    rows, queue = [], []
    for t, v in sorted(info.items(), key=lambda kv: -kv[1]["n"]):
        m = amap.get(t, {"cat": None, "dir": 0})
        rows.append([t, m["cat"] or "없음", name.get(m["cat"], ""), {1: "+", -1: "−"}.get(m["dir"], ""), v["n"], len(v["persons"]), v["ex"]])
        if not m["cat"]:
            queue.append([t, v["n"], len(v["persons"]), "예" if (len(v["persons"]) >= 2 and v["n"] >= 3) else "", v["ex"]])
    write_csv(os.path.join(d, "assign_c.csv"), ["결과 꼬리표", "결과 범주 ID", "결과 범주 이름", "방향", "횟수", "사람 수", "예"], rows)
    write_csv(os.path.join(d, "queue_c.csv"), ["결과 꼬리표", "횟수", "사람 수", "새 개념 후보(2명·3회 이상)", "예"], queue)
    print(f"결과 배정: 꼬리표 {len(rows)} 중 {len(rows) - len(queue)} 배정, {len(queue)} 대기열"
          f" · 결과 코드북 {'v1 확정' if reviewed else '초안(검토 전)'}")


if __name__ == "__main__":
    main()
