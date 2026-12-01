#!/usr/bin/env python3
"""평가 2 기준선: 최다 범주 · G3 · B0 · B1 (덱 Evaluation 2 표).

python3 experiments/fittwin/baselines.py --run mock                     # 네 기준선 모두 (G3는 실명 파일이 있을 때만)
python3 experiments/fittwin/baselines.py --run real --conds B0,B1 --k 8

  최다 범주  항상 "지지" (바닥선)
  G3         실명만, 자료 없음 — 모델의 사전 지식 크기 (오염 점검). 실명은 로컬 파일 real_names.json 에만 둔다
  B0         가명 + 짧은 소개
  B1         가명 + 본인 Train 원문 발췌 k개 (구조 없는 접지) — 브랜드 문구와 가까운 발화를 e5로 찾음
LLM 기준선은 모두 같은 질문 형식으로 지지/조건부/거절 하나를 고르게 하고, 확신은 항상 '답'으로 둔다(보류 없음).

출력: predictions_<조건>.jsonl (infer.py와 같은 형식)
"""
import argparse, os, hashlib
from ftcommon import (run_dir, write_jsonl, data_dir, load_corpus, split_of, get_llm, parse_json, sim_matrix,
                      read_json, STANCES)

SYSTEM = "너는 주어진 인물이 처음 보는 브랜드 제품에 어떤 입장을 보일지 예측한다. JSON으로만 답한다."
USER = """[인물]
{person}

[브랜드 소개]
{brand}

이 인물이 이 브랜드 제품을 공개적으로 언급한다면 어떤 입장일까?
"지지", "조건부", "거절" 중 하나를 고르고 이유를 한 문장으로.
JSON: {{"stance": "지지|조건부|거절", "reason": "..."}}"""


def mock_stance(key):
    """모의 모드: 키를 해시해 재현 가능한 가짜 입장."""
    return STANCES[int(hashlib.md5(key.encode()).hexdigest(), 16) % 3]


def ask(llm, person_block, brand_text, key):
    if llm is None:
        return mock_stance(key), "(모의)"
    text, _ = llm.chat(system=SYSTEM, user=USER.format(person=person_block, brand=brand_text),
                       temperature=0, max_tokens=200, seed=0, json_mode=True)   # 온도 0: 같은 입력이면 같은 답
    j = parse_json(text) or {}
    s = j.get("stance")
    return (s if s in STANCES else "조건부"), j.get("reason", "")                 # 형식이 틀리면 조건부로


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--conds", default="최다범주,G3,B0,B1")
    ap.add_argument("--k", type=int, default=8, help="B1 발췌 수")
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = data_dir(a.run, a.data)
    persons, utts, brands, mentions = load_corpus(ddir)
    mentions = [m for m in mentions if not m.get("sponsored")]
    conds = a.conds.split(",")
    names_p = os.path.join(ddir, "real_names.json")                  # 로컬 전용 (gitignore)
    real = read_json(names_p) if os.path.exists(names_p) else None
    if "G3" in conds and real is None:
        print("G3 건너뜀: real_names.json 이 없습니다 (실명은 로컬에만 두세요).")
        conds.remove("G3")
    llm = get_llm("generation")

    # B1 발췌 후보: 사람별 Train · 비협찬 발화
    train = {}
    for u in utts:
        if not u.get("sponsored") and split_of(u["date"]) == "Train":
            train.setdefault(u["person"], []).append(u)
    rel = {}
    if "B1" in conds:
        for p, us in train.items():
            ms = [m for m in mentions if m["person"] == p]
            if ms:
                S = sim_matrix([brands[m["brand_id"]]["text"] for m in ms], [u["text"] for u in us], "B1 발췌 찾기")
                for i, m in enumerate(ms):
                    rel[m["mention_id"]] = [us[j]["text"] for j in S[i].argsort()[::-1][:a.k]]   # 가까운 k개

    for c in conds:
        rows = []
        for m in mentions:
            p = m["person"]
            if c == "최다범주":
                s, why = "지지", "항상 지지"
            else:
                if c == "G3":
                    block = f"실명: {real.get(p, p)}"                   # 이름만, 자료 없음
                elif c == "B0":
                    block = f"{persons[p]['pseudonym']} — {persons[p]['intro']}"
                else:                                                   # B1
                    ex = "\n".join(f"- {t[:200]}" for t in rel.get(m["mention_id"], []))
                    block = f"{persons[p]['pseudonym']} — {persons[p]['intro']}\n[과거 영상에서 한 말 — 참고]\n{ex}"
                s, why = ask(llm, block, brands[m["brand_id"]]["text"], f"{c}{m['mention_id']}")
            rows.append({"cond": c, "mention_id": m["mention_id"], "person": p, "brand_id": m["brand_id"],
                         "split": split_of(m["date"]), "pred": s, "confidence": "답", "reason": why})
        write_jsonl(os.path.join(d, f"predictions_{c}.jsonl"), rows)
        print(f"{c}: {len(rows)}건")


if __name__ == "__main__":
    main()
