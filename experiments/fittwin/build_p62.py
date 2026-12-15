#!/usr/bin/env python3
"""62명 말뭉치 (12/07): 기존 외모·스타일 5명(as5) + 거절 후보 57명(cands_p50.json) → Claude 추출용 run 자료.
12/08: C34 는 P02 와 같은 채널이라 뺀다 (EXCLUDE) → 61명.

.venv-st/bin/python experiments/fittwin/build_p62.py --run cc62

- 기존 5명: data/influencers/as5/utterances.jsonl 그대로 (구간 · 발화 ID 같음). 깨진 자막(garble.is_garbled)만 뺀다.
- 새 57명: 표본 자막(youtube_candidates/sample_subs, 비협찬 · 자기 마켓 제목 제외)을 build_corpus.chunk 로 자르고
  잡음 규칙(대괄호 표시 지운 뒤 50자 미만) · 깨진 자막 규칙으로 거른 뒤, 사람마다 100개: Train 50 · Dev 25 · Holdout 25.
  구간은 사람마다 영상 날짜 순: 앞 50% 영상 → Train, 다음 25% → Dev, 마지막 25% → Holdout (시간 누설 없음).
  구간 안에서는 영상마다 돌아가며 하나씩 (영상 안 순서는 random.Random(0) 으로 섞음, sample_as5.py 와 같은 방식).
- 가명: 거절 밀도 순으로 C01–C57. 가명 ↔ 채널 대응은 youtube_candidates/cand_pseudonyms.json (로컬 전용).
출력: runs/fittwin/<run>/data/{persons.json, utterances.jsonl} (있으면 멈춤, --force). 자막 전문 → 로컬 전용.
"""
import argparse, json, os, random, re, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_corpus import chunk  # noqa: E402
from collect_youtube import parse_json3  # noqa: E402
from ftcommon import run_dir  # noqa: E402
import garble  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
YC = os.path.join(ROOT, "data/influencers_raw/youtube_candidates")
MK = re.compile(r"마켓|market|공구|판매|런칭|launch|created|만든", re.I)
N = {"Train": 50, "Dev": 25, "Holdout": 25}
MIN_CHARS = 50
# 기존 5명과 같은 채널로 드러난 후보는 뺀다 (가명 번호는 그대로 두어 C01–C57 대응이 바뀌지 않게)
EXCLUDE = {"C34": "P02 와 같은 채널 (영상 19개 중 18개 겹침, 12/08 확인)"}


def clean_len(t):
    return len(re.sub(r"\[[^\]]*\]", "", t or "").strip())


def pick(by_vid, n, rng):
    """영상마다 돌아가며 하나씩 n개 (sample_as5.pick 과 같은 방식)."""
    q = {v: rng.sample(us, len(us)) for v, us in sorted(by_vid.items())}
    got = []
    while len(got) < n and any(q.values()):
        for v in sorted(q):
            if q[v] and len(got) < n:
                got.append(q[v].pop())
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="cc62")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join(run_dir(a.run), "data")
    if os.path.exists(os.path.join(out, "utterances.jsonl")) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    G = garble.model()
    rows, stat = [], {}

    # 기존 5명
    old = [json.loads(l) for l in open(os.path.join(ROOT, "data/influencers/as5/utterances.jsonl"), encoding="utf-8")]
    for u in old:
        if garble.is_garbled(u["text"], G):
            stat.setdefault(u["person"], Counter())["깨짐"] += 1
            continue
        rows.append(u); stat.setdefault(u["person"], Counter())[u["split"]] += 1
    persons = json.load(open(os.path.join(ROOT, "data/influencers/as5/persons.json"), encoding="utf-8"))

    # 새 57명
    cands = json.load(open(os.path.join(YC, "cands_p50.json"), encoding="utf-8"))
    meta = [json.loads(l) for l in open(os.path.join(YC, "sample_meta.jsonl"), encoding="utf-8")]
    pseu = {}
    old_vids = {u["video_id"] for u in rows}
    for i, c in enumerate(cands, 1):
        pid = f"C{i:02d}"
        pseu[pid] = {"cid": c["cid"], "name": c["name"], "dom": c.get("dom")}
        if pid in EXCLUDE:
            print(f"{pid} 뺌: {EXCLUDE[pid]}")
            continue
        persons[pid] = {"pseudonym": f"인플루언서 {pid}", "intro": f"{(c.get('dom') or '뷰티·패션').replace('/', '·')} 분야 유튜버"}  # 기준선에 정답 단서가 새지 않게 (12/08)
        vids, seen = {}, set()
        for r in meta:
            if r["cid"] != c["cid"] or r.get("status") != "ok" or r["vid"] in seen or MK.search(r.get("title") or ""):
                continue
            seen.add(r["vid"])
            f = os.path.join(YC, "sample_subs", f"{r['vid']}.{r['lang']}.json3")
            if not os.path.exists(f):
                continue
            d = r.get("date") or "00000000"
            date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            us = []
            for k, (s, t) in enumerate(chunk(parse_json3(open(f, encoding="utf-8").read()))):
                if clean_len(t) < MIN_CHARS:
                    continue
                if garble.is_garbled(t, G):
                    stat.setdefault(pid, Counter())["깨짐"] += 1
                    continue
                us.append({"utt_id": f"{r['vid']}_{k:03d}", "person": pid, "video_id": r["vid"], "date": date, "sponsored": False,
                           "question": None, "text": t, "t_start": s, "subtitle_kind": r.get("kind")})
            if us:
                vids[r["vid"]] = (date, us)
        if set(vids) & old_vids:
            print(f"경고: {pid} 영상 {len(set(vids) & old_vids)}개가 기존 5명 영상과 겹침 — 같은 채널인지 확인")
        order = sorted(vids, key=lambda v: (vids[v][0], v))
        nv = len(order)
        cut1, cut2 = round(nv * 0.5), round(nv * 0.75)
        groups = {"Train": order[:cut1], "Dev": order[cut1:cut2], "Holdout": order[cut2:]}
        rng = random.Random(0)
        for sp, vs in groups.items():
            got = pick({v: vids[v][1] for v in vs}, N[sp], rng)
            rows += [{**u, "split": sp} for u in sorted(got, key=lambda u: (u["date"], u.get("t_start") or 0))]
            stat.setdefault(pid, Counter())[sp] += len(got)
            stat[pid][f"{sp}영상"] = len(vs)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "utterances.jsonl"), "w", encoding="utf-8") as f:
        for u in rows:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    json.dump(persons, open(os.path.join(out, "persons.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(pseu, open(os.path.join(YC, "cand_pseudonyms.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p, s in stat.items():
        print(p, dict(s))
    tot = Counter(u["split"] for u in rows)
    print(f"→ {out}/utterances.jsonl {len(rows)}발화 {dict(tot)} · 사람 {len(stat)}")


if __name__ == "__main__":
    main()
