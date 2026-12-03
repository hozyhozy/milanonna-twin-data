#!/usr/bin/env python3
"""T6 개발 구간 표본 — 개발 구간(2024-07-01 ~ 12-31) 비협찬 발화에서 사람당 N구간을 영상마다 고르게 뽑아 새 자료 폴더에 쓴다.

.venv-st/bin/python experiments/fittwin/sample_dev_t6.py data/influencers data/influencers/mid_yt_dev 150

P01·P02 만. 영상마다 돌아가며 하나씩 (영상 안 순서는 random.Random(0) 로 섞음). 출력 폴더가 이미 있으면 멈춤.
다음 단계: extract_stances.py --split Dev → tune_t6.py (θ) · baselines_t6.py --split Dev (기준선 설정)
"""
import json, os, random, sys, shutil
from collections import defaultdict

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert not os.path.exists(out), f"이미 있음: {out}"
os.makedirs(out)
by = defaultdict(lambda: defaultdict(list))
for l in open(os.path.join(src, "utterances.jsonl"), encoding="utf-8"):
    u = json.loads(l)
    if u["person"] in ("P01", "P02") and "2024-07-01" <= u["date"] <= "2024-12-31" and not u.get("sponsored"):
        by[u["person"]][u["video_id"]].append(u)
rng = random.Random(0)
rows = []
for p in sorted(by):
    vids = sorted(by[p])
    for v in vids:
        rng.shuffle(by[p][v])
    pick, i = [], 0
    while len(pick) < n and any(by[p][v] for v in vids):          # 영상마다 돌아가며 하나씩
        v = vids[i % len(vids)]; i += 1
        if by[p][v]:
            pick.append(by[p][v].pop())
    for u in sorted(pick, key=lambda u: (u["date"], u.get("t_start") or 0)):
        rows.append({**u, "split": "Dev"})
    print(p, len(pick), "구간 /", len(vids), "영상")
with open(os.path.join(out, "utterances.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
shutil.copy(os.path.join(src, "mid_yt", "persons.json"), os.path.join(out, "persons.json"))
