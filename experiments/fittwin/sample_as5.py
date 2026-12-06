#!/usr/bin/env python3
"""외모·스타일 5명 표본 (12/06 결정: 뷰티 P01–P03 + 패션 P07·P08) — 사람마다 Train 300 · Dev 150 · Holdout 150 구간.

.venv-st/bin/python experiments/fittwin/sample_as5.py --out data/influencers/as5

- P01·P02 는 이미 추출한 표본(data/influencers/mid_yt · mid_yt_dev)을 그대로 쓴다 (같은 구간 → 추출을 다시 하지 않음).
- P03·P07·P08 은 새로 뽑는다.
  - Train(~2024-06) · Dev(2024-07~12): data/influencers/utterances.jsonl 의 비협찬 구간
  - Holdout(2025~): video_meta.csv 의 '평가2_홀드아웃' 영상 자막을 build_corpus.chunk 로 같은 방식으로 자른 구간
  - 영상마다 돌아가며 하나씩 고른다 (영상 안 순서는 random.Random(0) 으로 섞음, sample_dev_t6.py 와 같은 방식).
- 잡음 규칙 (사전에 정함): '[음악]' 같은 대괄호 표시를 지운 뒤 50자 미만 구간은 뺀다.
  P01·P02 기존 표본에도 같은 규칙을 적용해 해당 구간을 뺀다 (다시 뽑지 않음).
출력 폴더가 이미 있으면 멈춘다. 자막 전문이 들어 있으므로 로컬 전용 (.gitignore).
"""
import argparse, csv, json, os, random, re, shutil, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus import chunk                                     # Train 말뭉치와 같은 자르기

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = ("P01", "P02")
NEW = ("P03", "P07", "P08")
N = {"Train": 300, "Dev": 150, "Holdout": 150}
MIN_CHARS = 50


def clean_len(t):
    return len(re.sub(r"\[[^\]]*\]", "", t or "").strip())


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def pick(by_vid, n, rng):
    """영상마다 돌아가며 하나씩 n개."""
    vids = sorted(by_vid)
    for v in vids:
        rng.shuffle(by_vid[v])
    out, i = [], 0
    while len(out) < n and any(by_vid[v] for v in vids):
        v = vids[i % len(vids)]; i += 1
        if by_vid[v]:
            out.append(by_vid[v].pop())
    return out, len(vids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/influencers/as5"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    D = os.path.join(ROOT, "data/influencers")
    rows, dropped = [], defaultdict(int)

    # P01·P02: 기존 표본 + 잡음 규칙
    for u in rd(os.path.join(D, "mid_yt/utterances.jsonl")) + rd(os.path.join(D, "mid_yt_dev/utterances.jsonl")):
        if u["person"] in OLD:
            if clean_len(u["text"]) < MIN_CHARS:
                dropped[(u["person"], u["split"])] += 1
                continue
            rows.append(u)

    # P03·P07·P08: Train · Dev
    pool = {sp: defaultdict(lambda: defaultdict(list)) for sp in N}
    for u in rd(os.path.join(D, "utterances.jsonl")):
        if u["person"] not in NEW or u.get("sponsored") or clean_len(u["text"]) < MIN_CHARS:
            continue
        sp = "Train" if u["date"] <= "2024-06-30" else "Dev" if u["date"] <= "2024-12-31" else None
        if sp:
            pool[sp][u["person"]][u["video_id"]].append(u)

    # P03·P07·P08: Holdout (평가2_홀드아웃 영상 자막을 같은 방식으로 자름)
    raw = os.path.join(ROOT, "data/influencers_raw")
    with open(os.path.join(raw, "video_meta.csv"), encoding="utf-8-sig") as f:
        hold = [r for r in csv.DictReader(f) if r["person"] in NEW and r["split"] == "평가2_홀드아웃"]
    for m in hold:
        p = os.path.join(raw, "videos", m["video_id"] + ".json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        for i, (s, t) in enumerate(chunk(r["segments"])):
            if clean_len(t) < MIN_CHARS:
                continue
            pool["Holdout"][m["person"]][m["video_id"]].append(
                {"utt_id": f"{m['video_id']}_{i:03d}", "person": m["person"], "video_id": m["video_id"],
                 "date": m["upload_date"], "sponsored": False, "question": None, "text": t, "t_start": s,
                 "subtitle_kind": r["subtitle"]["kind"]})

    rng = random.Random(0)
    for p in NEW:
        for sp, n in N.items():
            got, nv = pick(pool[sp][p], n, rng)
            print(f"{p} {sp}: {len(got)}구간 / {nv}영상")
            rows += [{**u, "split": sp} for u in sorted(got, key=lambda u: (u["date"], u.get("t_start") or 0))]

    os.makedirs(a.out)
    with open(os.path.join(a.out, "utterances.jsonl"), "w", encoding="utf-8") as f:
        for u in rows:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    persons = json.load(open(os.path.join(D, "persons.json"), encoding="utf-8"))
    json.dump({k: persons[k] for k in OLD + NEW}, open(os.path.join(a.out, "persons.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if os.path.exists(os.path.join(D, "mid_yt/demo.json")):
        shutil.copy(os.path.join(D, "mid_yt/demo.json"), os.path.join(a.out, "demo.json"))   # P01·P02 만 있음 (B0 기준선)
    print("잡음 규칙으로 뺀 기존 구간:", dict(dropped))
    print(f"→ {os.path.relpath(a.out, ROOT)}/utterances.jsonl {len(rows)}구간")


if __name__ == "__main__":
    main()
