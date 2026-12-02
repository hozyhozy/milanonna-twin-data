#!/usr/bin/env python3
"""인터뷰 자료(data/anon 형식) → FitTwin 자료 형식(data/influencers) 변환. 중간 발표판(P01·P02)용.

python3 experiments/fittwin/prep_anon.py --src data/anon --person P01 --pseudonym 노라 --intro "패션 크리에이터"
python3 experiments/fittwin/prep_anon.py --src <P02 자료 폴더> --person P02 --pseudonym <가명> --intro "배우"

입력 폴더에는 Train.json · Holdout.json (선택: Retest.json)이 있어야 한다 (P01 파일럿과 같은 형식:
{"items": [{id, video_id, year, split, question, answer, ...}]}).
- 인터뷰 자료는 날짜가 '2021(추정)'처럼 흐려서 날짜로 나누지 않고, 자료에 이미 정해 둔 split(Train/Holdout)을 그대로 쓴다.
- Retest 문항은 같은 질문을 다시 물은 것이라 중간 발표판에서는 쓰지 않는다.
- 이미 있는 data/influencers 에 같은 사람이 있으면 그 사람 줄만 바꾼다 (다른 사람은 그대로).

출력: <out>/persons.json, <out>/utterances.jsonl  (out 폴더는 .gitignore — 자막 원문을 저장소에 올리지 않음)
"""
import argparse, os, json
from ftcommon import ROOT, read_json, read_jsonl, write_json, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Train.json·Holdout.json 이 있는 폴더 (저장소 기준 또는 절대 경로)")
    ap.add_argument("--person", required=True, help="사람 ID (P01, P02 …)")
    ap.add_argument("--pseudonym", default="", help="가명 (실명 금지)")
    ap.add_argument("--intro", default="", help="가명 기준 짧은 소개 (B0 기준선용)")
    ap.add_argument("--out", default="data/influencers", help="FitTwin 자료 폴더")
    a = ap.parse_args()
    src = a.src if os.path.isabs(a.src) else os.path.join(ROOT, a.src)        # 상대 경로면 저장소 기준
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)

    rows = []
    for split in ["Train", "Holdout"]:                                          # Retest 는 쓰지 않음
        p = os.path.join(src, f"{split}.json")
        if not os.path.exists(p):
            raise SystemExit(f"{p} 가 없습니다.")
        for x in read_json(p)["items"]:
            text = (x.get("answer") or "").strip()                              # 본인 답 (자막)
            if not text:                                                        # 답이 비면 건너뜀
                continue
            rows.append({"utt_id": f"{a.person}-{x['id']}",                    # 사람 ID를 붙여 겹치지 않게
                         "person": a.person, "video_id": x.get("video_id"),
                         "date": str(x.get("year") or ""),                      # 흐린 날짜 그대로 (기록용)
                         "split": split,                                        # 구간은 자료의 split 칸 (ftcommon.split_for)
                         "sponsored": False,                                    # 인터뷰 자료에는 협찬 발화가 없음
                         "question": x.get("question") or None,                 # 인터뷰 질문 (질문–답 경계)
                         "text": text})

    up = os.path.join(out, "utterances.jsonl")
    keep = [u for u in read_jsonl(up) if u["person"] != a.person]               # 다른 사람 줄은 그대로
    write_jsonl(up, keep + rows)
    pp = os.path.join(out, "persons.json")
    persons = read_json(pp) if os.path.exists(pp) else {}
    persons[a.person] = {"pseudonym": a.pseudonym or a.person, "intro": a.intro}
    write_json(pp, persons)
    n_tr = sum(r["split"] == "Train" for r in rows)
    print(f"{a.person}: Train {n_tr} · Holdout {len(rows) - n_tr} 발화 → {up} (전체 사람 {len(persons)}명)")


if __name__ == "__main__":
    main()
