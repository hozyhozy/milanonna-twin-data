#!/usr/bin/env python3
"""T6 기준선 (중간 발표판) — eval_t6.py 와 같은 Holdout 질의로 프롬프트 기준선을 돌려 O2-HB 와 비교한다.

.venv-st/bin/python experiments/fittwin/baselines_t6.py --run mid_yt --data data/influencers/mid_yt

질의 = eval_t6_rows.csv 의 (사람, 대상, 종류, 도메인). 정답·질의 목록을 eval_t6.py 와 똑같이 쓰려고 그 표를 읽는다.
LLM 에게는 대상 이름만 주고 지지/조건부/거절 하나를 고르게 한다 (확신은 항상 '답', 보류 없음).

조건
  B1-RAG   가명 + 본인 Train 원문 발췌 k개 — 질의(대상·종류)와 가까운 발화를 e5로 찾음 (일반적인 RAG)
  B1-RAG+분포  B1-RAG + 본인 Train 입장 분포 한 줄 (지지·조건부·거절 비율, graph.json) — 기본 비율을 모르는 문제를 덜어 줌
           이름 뒤 @k 로 발췌 수 지정 (예: B1-RAG+분포@16). 없으면 --k
  B2-원문  가명 + 본인 Train 원문 전체 (긴 문맥, 검색 없음)
  B0-인구  가명 + 인구통계 정보만 (persons.json 의 intro, 또는 --demo 파일)
  G3-실명  실명(채널명)만, 자료 없음 — 모델이 이미 아는 정도 (real_names.json, 로컬 전용)

출력 (run 폴더): predictions_t6_baselines.jsonl, baselines_t6.md
표본 (--sample ids.json --sample-conds "B1-RAG+분포"): 비싼 조건은 표본 질의만 묻고, 모든 조건을 표본 질의에서 따로 비교하는 표를 덧붙인다 (12/08 cc62)
개발 구간 (--split Dev): tune_t6.py 가 만든 tune_t6_rows.csv 질의로 돌려 기준선 설정(k, 분포 유무)을 고른다.
  출력은 predictions_t6_baselines_dev.jsonl, baselines_t6_dev.md (O2-HB 비교는 predictions_t6_dev.jsonl)
"""
import argparse, csv, json, os, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, data_dir, load_corpus, split_for, get_llm, parse_json, sim_matrix, read_json, read_jsonl, STANCES, POL2STANCE  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402

SYSTEM = "너는 주어진 인물이 어떤 대상에 어떤 입장을 보일지 예측한다. JSON으로만 답한다.\n\n[인물]\n{person}"
USER = """[대상]
{topic} (종류: {kind} · 분야: {domain})

이 인물이 이 대상에 대해 공개적으로 말한다면 어떤 입장일까?
"지지", "조건부", "거절" 중 하나를 고르고 이유를 한 문장으로.
JSON: {{"stance": "지지|조건부|거절", "reason": "..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--conds", default="B1-RAG,B2-원문,B0-인구,G3-실명")
    ap.add_argument("--k", type=int, default=8, help="B1-RAG 발췌 수")
    ap.add_argument("--demo", default="", help="인구통계 소개 JSON {사람: 문장} (없으면 persons.json intro)")
    ap.add_argument("--real", default="", help="실명 JSON (기본: data/influencers/real_names.json)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", default="", help="표본 질의 ID JSON 목록")
    ap.add_argument("--sample-conds", default="", help="표본 질의만 물을 조건 (쉼표)")
    ap.add_argument("--extra", default="", help="표본 조건에 더 물을 질의 ID JSON (표본 표에는 안 넣음; 예: ④ 단계 전부)")
    ap.add_argument("--split", default="Holdout", choices=["Holdout", "Dev"], help="Dev = 개발 구간 질의(tune_t6_rows.csv)로 설정 고르기")
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = data_dir(a.run, a.data)
    persons, utts, _, _ = load_corpus(ddir)
    sfx = "_dev" if a.split == "Dev" else ""
    rows = list(csv.DictReader(open(os.path.join(d, "tune_t6_rows.csv" if sfx else "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows}
    conds = a.conds.split(",")
    samp = set(read_json(a.sample)) if a.sample else set()
    scond = set(a.sample_conds.split(",")) if a.sample_conds else set()
    ask_ids = samp | (set(read_json(a.extra)) if a.extra else set())
    stage = {r["질의 ID"]: r.get("본인 경험 단계", "") for r in rows}
    own_ev = {r["질의 ID"]: r.get("본인 근거", "") for r in rows}

    train = {p: [u for u in utts if u["person"] == p and split_for(u) == "Train" and not u.get("sponsored")] for p in persons}
    for p in train:
        train[p].sort(key=lambda u: (u["date"], u.get("t_start") or 0))
    pseud = {p: persons[p].get("pseudonym") or p for p in persons}
    demo = read_json(a.demo) if a.demo else {p: persons[p].get("intro", "") for p in persons}
    real_p = a.real or os.path.join(os.path.dirname(ddir.rstrip("/")), "real_names.json")
    real = read_json(real_p) if os.path.exists(real_p) else {}

    base = lambda c: c.split("@")[0]                                   # "B1-RAG+분포@16" → "B1-RAG+분포"
    kof = lambda c: int(c.split("@")[1]) if "@" in c else a.k
    # B1-RAG: 질의마다 본인 Train 발화를 가까운 순으로 (조건마다 앞의 k개를 씀)
    rag, rag_ids = {}, {}
    rag_k = [kof(c) for c in conds if base(c).startswith("B1-RAG")]
    if rag_k:
        for p in train:
            qs = [r for r in rows if r["사람"] == p]
            if not qs:
                continue
            S = sim_matrix([f"{r['대상']} ({r['종류']})" for r in qs], [u["text"] for u in train[p]], "B1-RAG 검색")
            for i, r in enumerate(qs):
                top = S[i].argsort()[::-1][:max(rag_k)]
                rag[r["질의 ID"]] = [f"- ({train[p][j]['date']}) {train[p][j]['text']}" for j in top]
                rag_ids[r["질의 ID"]] = [[train[p][j]["utt_id"], round(float(S[i][j]), 4)] for j in top]   # 검색 순위·점수 (로그)
    # B1-RAG+분포: 본인 Train 입장 분포 (관계도 상자의 찬반)
    dist = {}
    if any(base(c) == "B1-RAG+분포" for c in conds):
        boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
        for p in persons:
            st = [POL2STANCE[b["polarity"]] for b in boxes if b["holder"] == p and b["polarity"] in POL2STANCE]
            if st:
                dist[p] = f"[이 인물의 예전 입장 분포 — 학습 구간 입장 {len(st)}개]\n" + " · ".join(f"{k} {sum(x == k for x in st) / len(st):.0%}" for k in STANCES)

    def person_block(c, r):
        p = r["사람"]
        if base(c) in ("B1-RAG", "B1-RAG+분포"):
            blk = f"이름: {pseud[p]}\n\n[이 인물이 예전에 한 말 — 대상과 가까운 발췌]\n" + "\n".join(rag[r['질의 ID']][:kof(c)])
            return blk + (f"\n\n{dist[p]}" if base(c) == "B1-RAG+분포" else "")
        if c == "B2-원문":
            body = "\n".join(f"- ({u['date']}) {u['text']}" for u in train[p])
            return f"이름: {pseud[p]}\n\n[이 인물이 예전에 한 말 — 학습 구간 원문 전체]\n{body}"
        if c == "B0-인구":
            return f"이름: {pseud[p]}\n소개: {demo.get(p, '')}"
        if c == "G3-실명":
            return f"이름: {real[p]} (한국 유튜버)"
        raise ValueError(c)

    out_p = os.path.join(d, f"predictions_t6_baselines{sfx}.jsonl")
    done = {(x["cond"], x["mention_id"]): x for x in read_jsonl(out_p)} if os.path.exists(out_p) else {}
    llm = get_llm("generation")
    todo = [(c, r) for c in conds for r in sorted(rows, key=lambda r: r["사람"]) if (c, r["질의 ID"]) not in done
            and not (c == "G3-실명" and r["사람"] not in real)
            and not (c in scond and r["질의 ID"] not in ask_ids)]

    def ask(cr):
        c, r = cr
        text, meta = llm.chat(system=SYSTEM.format(person=person_block(c, r)),
                              user=USER.format(topic=r["대상"], kind=r["종류"], domain=r["도메인"]),
                              temperature=0, max_tokens=200, seed=0, json_mode=True)
        j = parse_json(text) or {}
        s = j.get("stance")
        x = {"cond": c, "mention_id": r["질의 ID"], "person": r["사람"], "pred": s if s in STANCES else "조건부",
             "confidence": "답", "reason": j.get("reason", ""), "tokens_in": meta.get("tokens_in"),
             "raw": text, "parse_ok": s in STANCES, "model": meta.get("model"), "tokens_out": meta.get("tokens_out")}   # 원시 응답·해석 성공 여부 (로그)
        if base(c).startswith("B1-RAG"):
            x["rag"] = rag_ids[r["질의 ID"]][:kof(c)]                                       # 프롬프트에 들어간 발췌 [utt_id, 유사도]
        if c != "G3-실명":                                                                  # 실명이 든 프롬프트는 저장하지 않음
            x["system"] = SYSTEM.format(person=person_block(c, r))
        return x

    print(f"기준선 {conds} · 질의 {len(rows)} · 남은 호출 {len(todo)}", flush=True)
    with open(out_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for i, x in enumerate(ex.map(ask, todo)):
            done[(x["cond"], x["mention_id"])] = x
            f.write(json.dumps(x, ensure_ascii=False) + "\n"); f.flush()
            if (i + 1) % 100 == 0:
                print(f"[{i + 1}/{len(todo)}]", flush=True)

    # 채점: O2-HB·MAJ·O1 은 eval_t6 의 예측을 그대로
    preds = {}
    for x in read_jsonl(os.path.join(d, f"predictions_t6{sfx}.jsonl")):
        if x["cond"] in ("MAJ", "O1", "O2-HB", "O3"):
            preds.setdefault(x["cond"], []).append(x)
    for (c, _), x in done.items():
        if c in conds:
            preds.setdefault(c, []).append(x)
    order = ["MAJ"] + conds + ["O1", "O2-HB", "O3"]
    L = ["# T6 기준선 비교 (중간 발표판)" + (" — 개발 구간 (설정 고르기용)" if sfx else ""), "",
         f"- 질의 {len(rows)}개 ({'tune_t6.py' if sfx else 'eval_t6.py'} 와 같은 질의·정답, 처음 보는 대상 {sum(r['처음 보는 대상'] == '예' for r in rows)}개)",
         "- 정답: LLM 정답(사람 확인 전)"]

    def table(ids, title):
        out = ["", f"## {title}", "",
               "| 조건 | n | macro-F1 | 정확도 | 예측 분포 (지지/조건부/거절) | O2-HB − 이 조건 | O3 − 이 조건 |", "|---|---|---|---|---|---|---|"]
        for c in order:
            rs = [x for x in preds.get(c, []) if ids is None or x["mention_id"] in ids]
            if not rs or (ids is None and c in scond):
                continue
            s = summarize(rs, gold)
            dist = "/".join(str(sum(r["pred"] == k for r in rs)) for k in STANCES)
            bs = {}
            for ref in ("O2-HB", "O3"):
                b = None if c == ref or ref not in preds else paired_bootstrap(preds[ref], rs, gold)
                bs[ref] = "" if b is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*b)
            out.append(f"| {c} | {s['n']} | {s['macro_f1_all']:.3f} | {s['acc_all']:.3f} | {dist} | {bs['O2-HB']} | {bs['O3']} |")
        return out
    # 강조: ④ 그 분야를 말한 적 없음 — 본인 자료가 없을 때 남의 의견을 빌려 오는 값어치 (12/08 요청)
    s4 = {i for i, v in stage.items() if v == "④"}
    if s4:
        L += table(s4, f"④ 그 분야를 말한 적 없는 질의 {len(s4)}개 — 본인 자료가 없을 때 (모든 조건 전수)")
    L += ["", "## 본인 경험 단계별 macro-F1 (n)", "",
          "① 같은 대상을 말해 봄 · ② 같은 종류만 · ③ 같은 분야의 다른 물건만 · ④ 그 분야를 말한 적 없음. 표본만 물은 조건은 n 이 작다.", "",
          "| 조건 | " + " | ".join(["①", "②", "③", "④", "본인 근거 적음"]) + " |", "|---|" + "---|" * 5]
    groups = [{i for i, v in stage.items() if v == k} for k in ["①", "②", "③", "④"]] + [{i for i, v in own_ev.items() if v == "적음"}]
    for c in order:
        cells = []
        for g in groups:
            rs = [x for x in preds.get(c, []) if x["mention_id"] in g]
            cells.append(f"{summarize(rs, gold)['macro_f1_all']:.3f} ({len(rs)})" if rs else "")
        if any(cells):
            L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += table(None, "전체 질의" + (f" (표본만 물은 조건 {sorted(scond)} 은 아래 표에)" if scond else ""))
    if samp:
        sg = [gold[i] for i in samp if i in gold]
        L += table(samp, f"표본 질의 {len(sg)}개 — 모든 조건을 같은 질의에서 비교")
        L += ["", "표본 정답 분포 (지지/조건부/거절): " + "/".join(str(sum(g == k for g in sg)) for k in STANCES)]
    L += ["", f"정답 분포 (지지/조건부/거절): " + "/".join(str(sum(g == k for g in gold.values())) for k in STANCES)]
    open(os.path.join(d, f"baselines_t6{sfx}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
