#!/usr/bin/env python3
"""T3 꼬리표 정규화 + T4 2명 규칙 승격 (설계 요구 MR3 사람 간 수렴).

python3 experiments/fittwin/promote.py --run mock
python3 experiments/fittwin/promote.py --run real --tau 0.9      # e5 기준 후보 문턱 (무관 쌍도 0.8대라 높게)

절차 (덱 Figure 2: 이름 규칙·2명 승격 / 임베딩 후보 + LLM 의미 판정)
  1) 특징(A)·결과(C) 꼬리표를 모든 사람에게서 모은다. 가치(V)는 Schwartz 칸이 처음부터 클래스라 하지 않는다.
  2) 후보 묶기: 꼬리표끼리 임베딩 유사도가 τ 이상이면 같은 후보 묶음 (연결된 것끼리 하나로).
  3) 의미 판정: 후보 묶음마다 LLM이 "정말 같은 뜻인가"를 보고 쪼개고, 대표 이름을 짓는다 (억지로 묶지 않음).
     임베딩은 반대말("유행을 탄다"/"유행을 타지 않는다")도 비슷하게 보므로, 반대말은 묶지 않도록 판정 프롬프트에 명시.
  4) 승격: 한 묶음을 2명 이상이 썼으면 공유 클래스(status=클래스), 1명뿐이면 대기(status=대기, 본인 점수에만 씀).
모의 모드(MOCK_LLM=1)는 2)–3)을 모의 자료의 정답 묶음(_mock_synonyms.json)으로 대신한다.

출력: runs/fittwin/<run>/classes.json  {"A": [...], "C": [...], "tag2class": {"A": {꼬리표: 클래스ID}, "C": {...}}}
      runs/fittwin/<run>/classes.csv   사람이 검토하는 표 (묶음이 이상하면 여기서 확인)
"""
import argparse, os
from collections import defaultdict
from ftcommon import run_dir, read_jsonl, write_json, read_json, write_csv, sym_sim, get_llm, parse_json, data_dir

SLOTS = {"A": "attribute", "C": "consequence"}       # 정규화할 칸 → 추출 결과의 필드 이름
MEANING = {"A": "대상이나 선택을 어떤 것이라고 보는가 (성질·규정)", "C": "그 때문에 본인에게 생기는 일"}

JUDGE_SYSTEM = ("너는 질적 연구의 코드북을 정리하는 연구자다. 뜻이 같은 꼬리표만 묶는다. 뜻이 다르면 따로 둔다. "
                "반대말은 절대 묶지 않는다 (예: '유행을 탄다'와 '유행을 타지 않는다'). JSON으로만 답한다.")
JUDGE_USER = """칸: {slot} — {meaning}
아래 꼬리표들은 임베딩 유사도로 모은 후보 묶음이다 (꼬리표 · 사용 횟수 · 예 구절).
{items}

정말 같은 뜻인 것끼리만 다시 나눠라. 모든 꼬리표는 정확히 한 묶음에 들어간다.
반대말(부정 표현)은 단어가 비슷해도 같은 묶음에 넣지 않는다. 예: "유행을 탄다" / "유행을 타지 않는다", "로고가 크다" / "로고가 없다".
대표 이름은 10자 안팎의 일반적인 말로, 여러 사람에게 쓸 수 있게 짓는다.
JSON: {{"groups": [{{"canonical": "대표 이름", "definition": "한 줄 정의", "members": ["원래 꼬리표", ...]}}]}}"""


def collect(recs):
    """칸별로 꼬리표 → {사용 횟수, 쓴 사람들, 예 구절}."""
    out = {k: defaultdict(lambda: {"n": 0, "persons": set(), "ex": []}) for k in SLOTS}
    for r in recs:
        for s in r["ext"]["stances"]:
            for k, f in SLOTS.items():
                v = s.get(f)
                if v and v.get("tag"):
                    t = out[k][v["tag"]]
                    t["n"] += 1                                   # 사용 횟수
                    t["persons"].add(r["person"])                 # 누가 썼는지 (2명 규칙)
                    if len(t["ex"]) < 2:
                        t["ex"].append(f"{s['topic']}: {(v.get('phrase') or '')[:40]}")
    return out


def candidates(tags, tau):
    """임베딩 유사도 ≥ τ 인 쌍을 이어 연결 성분(후보 묶음)을 만든다 (union-find)."""
    names = list(tags)
    S = sym_sim(names)                                            # 꼬리표끼리 유사도 행렬
    parent = list(range(len(names)))                              # 처음엔 각자 자기 묶음

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]                         # 경로 압축
            i = parent[i]
        return i
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if S[i, j] >= tau:                                    # 충분히 비슷하면
                parent[find(i)] = find(j)                         # 두 묶음을 합침
    groups = defaultdict(list)
    for i, n in enumerate(names):
        groups[find(i)].append(n)
    return list(groups.values())


def judge(llm, slot, group, tags):
    """후보 묶음 하나를 LLM이 같은 뜻끼리 다시 나눔. 실패하면 하나씩 따로 둔다(억지로 묶지 않음)."""
    if len(group) == 1:                                           # 하나뿐이면 판정할 것 없음
        return [{"canonical": group[0], "definition": "", "members": group}]
    items = "\n".join(f"- {t} · {tags[t]['n']}회 · {' / '.join(tags[t]['ex'])}" for t in group)
    text, _ = llm.chat(system=JUDGE_SYSTEM, user=JUDGE_USER.format(slot=slot, meaning=MEANING[slot], items=items),
                       temperature=0, max_tokens=1200, seed=0, json_mode=True)
    j = parse_json(text) or {}
    out, seen = [], set()
    for g in j.get("groups") or []:
        mem = [m for m in g.get("members", []) if m in group and m not in seen]   # 후보 밖 이름·중복은 버림
        if mem:
            seen.update(mem)
            out.append({"canonical": g.get("canonical") or mem[0], "definition": g.get("definition", ""), "members": mem})
    for t in group:                                               # 판정에서 빠진 꼬리표는 따로
        if t not in seen:
            out.append({"canonical": t, "definition": "", "members": [t]})
    return out


def mock_groups(tags, syn):
    """모의 모드: 정답 묶음(표현 → 잠재 특징)으로 묶는다. 정답에 없는 꼬리표(C 등)는 이름이 같은 것끼리."""
    g = defaultdict(list)
    for t in tags:
        g[syn.get(t, t)].append(t)
    return [{"canonical": k, "definition": "(모의)", "members": v} for k, v in g.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--tau", type=float, default=0.9, help="후보 묶음 문턱 (e5 코사인). TF-IDF면 0.5 정도")
    ap.add_argument("--min-persons", type=int, default=2, help="승격에 필요한 사람 수 (덱: 2명)")
    a = ap.parse_args()
    d = run_dir(a.run)
    recs = read_jsonl(os.path.join(d, "extract.jsonl"))
    if not recs:
        raise SystemExit("extract.jsonl 이 없습니다. extract_stances.py 를 먼저 실행하세요.")
    llm = get_llm("tagger")
    syn_p = os.path.join(data_dir(a.run, a.data), "_mock_synonyms.json")
    syn = read_json(syn_p) if (llm is None and os.path.exists(syn_p)) else {}

    result = {"A": [], "C": [], "tag2class": {"A": {}, "C": {}}, "tau": a.tau, "min_persons": a.min_persons}
    rows = []
    for slot, tags in collect(recs).items():
        if llm is None:                                           # 모의 모드
            groups = mock_groups(tags, syn)
        else:
            groups = [g for cand in candidates(tags, a.tau) for g in judge(llm, slot, cand, tags)]
        groups.sort(key=lambda g: -sum(tags[m]["n"] for m in g["members"]))     # 많이 쓴 묶음부터 번호
        for i, g in enumerate(groups):
            persons = sorted(set().union(*(tags[m]["persons"] for m in g["members"])))
            status = "클래스" if len(persons) >= a.min_persons else "대기"          # 2명 규칙
            cid = f"{slot}-{i + 1:03d}"
            c = {"id": cid, "label": g["canonical"], "definition": g["definition"], "members": g["members"],
                 "persons": persons, "n": sum(tags[m]["n"] for m in g["members"]), "status": status}
            result[slot].append(c)
            for m in g["members"]:
                result["tag2class"][slot][m] = cid                # 꼬리표 → 클래스 ID
            rows.append([slot, cid, c["label"], c["definition"], " | ".join(c["members"]), c["n"], len(persons), status])
    write_json(os.path.join(d, "classes.json"), result)
    write_csv(os.path.join(d, "classes.csv"), ["칸", "클래스 ID", "대표 이름", "정의", "묶인 꼬리표", "사용 횟수", "사람 수", "상태"], rows)
    for slot in SLOTS:
        cl = result[slot]
        n_tag = len(result["tag2class"][slot])
        n_cls = sum(c["status"] == "클래스" for c in cl)
        print(f"{slot}: 꼬리표 {n_tag} → 묶음 {len(cl)} (2명 이상 클래스 {n_cls}, 대기 {len(cl) - n_cls})")


if __name__ == "__main__":
    main()
