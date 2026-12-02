#!/usr/bin/env python3
"""T1 입장 추출 + T2 A·C·V 분해 (설계 요구 MR1·MR2·MR4·MR7).

python3 experiments/fittwin/extract_stances.py --run mock            # run 안의 모의 자료 또는 data/influencers
python3 experiments/fittwin/extract_stances.py --run real --data data/influencers --limit 50

규칙 (덱 Figure 2 Rules 칸)
  - 협찬 표시 규칙: sponsored=true 발화는 본인 판단이 아니므로 뽑지 않는다 (MR7 오염 통제).
  - 시점 규칙: Train 기간(~2024-06) 발화만 뽑는다. 그 뒤 발화는 관계도에 들어갈 수 없다 (MR7).
  - 질문–답 경계: 인터뷰면 질문을 함께 주고, 혼잣말 영상이면 '질문 없음'으로 준다.
  - 세 질문 칸 판별: 기존 P01 파일럿의 추출 프롬프트(A "어떤 것이라고 보나" / C "나에게 무엇이 생기나" / V "왜 중요한가")를
    그대로 쓰고, 입장마다 대상 범주(category) 하나를 더 받는다 (브랜드 지도·H2f 프로필의 범주와 맞추는 용도).
  - 원문 구절 보존: phrase가 원문에 그대로 있는지(grounded) 표시한다 (MR4).

출력: runs/fittwin/<run>/extract.jsonl, tags.json
"""
import argparse, os, json
from ftcommon import (data_dir, load_corpus, split_of, run_dir, read_jsonl, write_json, get_llm, is_mock,
                      parse_json, CATEGORIES)
from common import TagBook, EXTRACT_SYSTEM, extract_prompt          # 기존 ontology/common.py (P01 파일럿과 같은 프롬프트)
from extract import clean as clean_ext, grow                        # 기존 ontology/extract.py 의 정리·꼬리표 늘리기

# 기존 프롬프트 뒤에 붙이는 추가 지시: 입장마다 대상 범주를 고르게 한다
CATEGORY_RULE = "\n\n추가 규칙: stances의 각 입장에 \"category\" 필드를 넣는다. 대상의 범주를 다음 중 하나로: " + " | ".join(CATEGORIES)
NO_QUESTION = "(질문 없음 — 영상에서 본인이 스스로 한 말)"            # 혼잣말 영상의 질문 자리


def categories_from_raw(raw):
    """LLM 원응답에서 입장별 category를 꺼낸다. clean_ext가 거르는 조건(dict이고 topic이 있음)과 같은 순서로."""
    cats = []
    for s in (raw or {}).get("stances") or []:
        if isinstance(s, dict) and s.get("topic"):                 # clean_ext 와 같은 거름 조건
            c = s.get("category")
            cats.append(c if c in CATEGORIES else "기타")          # 목록 밖이면 '기타'
    return cats


def extract_one(llm, u, tb):
    """발화 하나 → 정리된 추출 결과(입장마다 category 포함)."""
    question = u.get("question") or NO_QUESTION                    # 질문–답 경계
    if llm is None:                                                 # 모의 모드: 모의 자료의 정답 구조를 그대로
        raw = u.get("_gold") or {"stances": []}
        meta = {"model": "mock"}
    else:
        text, meta = llm.chat(system=EXTRACT_SYSTEM, user=extract_prompt(question, u["text"], tb) + CATEGORY_RULE,
                              temperature=0, max_tokens=1500, seed=0, json_mode=True)   # 온도 0: 같은 입력이면 같은 추출
        raw = parse_json(text)
    ext = clean_ext(raw, u["text"])                                 # 형식 정리 + 구절이 원문에 있는지 표시
    for s, c in zip(ext["stances"], categories_from_raw(raw)):      # 정리된 입장에 범주를 붙임
        s["category"] = c
    for s in ext["stances"]:                                        # 범주가 빠진 입장은 '기타'
        s.setdefault("category", "기타")
    return ext, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="", help="자료 폴더 (없으면 run 안의 모의 자료 → data/influencers)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N발화만 (0=전체)")
    a = ap.parse_args()
    d = run_dir(a.run)
    persons, utts, _, _ = load_corpus(data_dir(a.run, a.data))

    keep, skipped = [], {"협찬": 0, "Train 밖": 0}
    for u in utts:
        if u.get("sponsored"):                                      # 협찬 표시 규칙
            skipped["협찬"] += 1
            continue
        if split_of(u["date"]) != "Train":                         # 시점 규칙 (MR7)
            skipped["Train 밖"] += 1
            continue
        keep.append(u)
    keep.sort(key=lambda u: (u["person"], u["date"], u["utt_id"]))  # 사람 → 날짜 → 발화 순 (재현 가능)
    if a.limit:
        keep = keep[:a.limit]

    out_p = os.path.join(d, "extract.jsonl")
    done = {r["utt_id"]: r for r in read_jsonl(out_p)}              # 이어서 실행
    tb = TagBook()                                                  # 꼬리표 목록: 읽어 나가며 자람 (사람 구분 없이 공유)
    for r in done.values():
        grow(tb, r["ext"])                                          # 이미 뽑은 꼬리표 복원
    llm = get_llm("tagger")
    with open(out_p, "a", encoding="utf-8") as f:
        for i, u in enumerate(keep):
            if u["utt_id"] in done:
                continue
            ext, meta = extract_one(llm, u, tb)
            grow(tb, ext)                                           # 새 꼬리표면 목록에 추가
            rec = {"utt_id": u["utt_id"], "person": u["person"], "video_id": u["video_id"], "date": u["date"],
                   "question": u.get("question"), "text": u["text"], "ext": ext, "model": meta.get("model")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if not is_mock() and (i + 1) % 10 == 0:
                print(f"[{i + 1}/{len(keep)}] {u['utt_id']}")
    write_json(os.path.join(d, "tags.json"), tb.dump())
    n = len(read_jsonl(out_p))
    print(f"추출 완료: {n}발화 (제외 — 협찬 {skipped['협찬']}, Train 밖 {skipped['Train 밖']}) → {out_p}")


if __name__ == "__main__":
    main()
