#!/usr/bin/env python3
"""온톨로지 → LLM, 입장 과제 (12/08 cc62) — O3 가 계산한 그 사람의 구조를 LLM 에게 주고 지지/조건부/거절을 고르게 한다.

CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/o3llm_stance_t6.py --run cc62
  → 답이 없으면 질문을 <폴더>/pending 에 남긴다 (claude_relay.py pack → 에이전트 → unpack → 같은 명령 다시)

왜
  '뒷광고' 같은 질의는 사람을 몰라도 상식으로 '거절' 을 맞힌다. O3 단독은 그 사람의 과거 속성 의견만 모으므로
  상식이 필요한 질의에서 진다. 상식은 LLM 에게 맡기고 '이 사람' 정보는 온톨로지가 주면 어떤가.
  상식 뚜렷 묶음에서는 LLM 조건이 모두 비슷할 것이고, 진짜 시험은 상식으로 안 갈리는 질의(약함·없음)에서
  O3→LLM 이 B0(소개만)·B1(발언 발췌) 보다 나은가이다.

질의: B1-RAG+분포 를 물은 질의 (표본 620 + ④ 전수 = 688) — B0 · B1 · O3 와 같은 질의
인물 칸 (B1-RAG+분포 와 다른 점은 '발언 발췌' 대신 '온톨로지 요약' 이라는 것뿐)
  - 소개 한 줄 (B0 와 같음)
  - 학습 구간 입장 분포 (B1-RAG+분포 와 같음)
  - 온톨로지 요약 (Train 상자로 만든 O3, Holdout 은 안 봄): 이 대상에 대한 π 상위 범주와 m · β̂ · n,
    본인 의견 비중, 그 밖에 뚜렷한 취향 범주 (asqp_o3llm_t6.py 와 같은 요약), 그리고 O3 의 계산 점수 U 와 그 입장
질문: baselines_t6.py 와 같은 글 (지지/조건부/거절 + 이유 한 문장)
출력: run 폴더 predictions_t6_o3llm.jsonl ({cond: "O3→LLM", mention_id, person, pred, confidence: "답", reason, system})
채점은 cs_split_t6.py (상식 뚜렷 / 약함·없음) 와 이 스크립트 끝의 표
"""
import argparse, csv, json, os, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, write_jsonl, get_llm, parse_json, T6_PARAMS, STANCES, POL2STANCE  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402
from baselines_t6 import USER  # noqa: E402  같은 질문 글
from metrics import summarize, paired_bootstrap  # noqa: E402

COND = "O3→LLM"
NPI = 6
SYSTEM = """너는 주어진 인물이 어떤 대상에 어떤 입장을 보일지 예측한다. JSON으로만 답한다.
인물 정보의 '온톨로지 요약' 은 이 인물(과 닮은 사람들)의 과거 발언에서 만든 관계도에서 계산한 값이다.
대상 자체에 대한 일반 지식과 이 요약을 함께 써서 판단한다. 요약은 참고 자료이고, 그대로 따를 필요는 없다.

[인물]
{intro}

{dist}

[온톨로지 요약 — 이 인물이 이 대상을 볼 때]
{onto}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-draws", type=int, default=1000)
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = run_dir(a.run)
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    cats_of, info = {}, {}
    for dom, v in cb["domains"].items():
        cs = v["categories"] if isinstance(v, dict) else v
        cats_of[dom] = [c["id"] for c in cs]
        for c in cs:
            info[c["id"]] = c
    allc = [c for dom in cats_of for c in cats_of[dom]]

    base = [x for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl"))]
    b1 = {x["mention_id"] for x in base if x["cond"] == "B1-RAG+분포"}
    intro = {}
    for x in base:
        if x.get("cond") == "B0-인구" and x.get("system") and "[인물]\n" in x["system"]:
            intro[x["mention_id"]] = x["system"].split("[인물]\n", 1)[1].strip()
    o3 = {x["mention_id"]: x for x in read_jsonl(os.path.join(d, "predictions_t6.jsonl")) if x["cond"] == "O3"}

    P = dict(T6_PARAMS)
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    dist = {}
    for p in persons:                                                               # B1-RAG+분포 와 같은 줄
        st = [POL2STANCE[b["polarity"]] for b in boxes if b["holder"] == p and b["polarity"] in POL2STANCE]
        if st:
            dist[p] = f"[이 인물의 예전 입장 분포 — 학습 구간 입장 {len(st)}개]\n" + " · ".join(f"{k} {sum(x == k for x in st) / len(st):.0%}" for k in STANCES)
    dq = make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    hq_all = make_queries(d, persons, amap, classes)
    ts = TextSim([x for b in boxes + dq + hq_all for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts={"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0})
    qs = [q for q in hq_all if q["id"] in b1]
    print("질의", len(qs), "/ B1 을 물은 질의", len(b1))

    def fmt(x, nd=2):
        return "없음" if x is None else f"{x:+.{nd}f}"

    def onto_of(q):
        p, dom = q["holder"], q["domain"]
        pi, m, borrowed, _ = tw.votes(p, q["topic"], q["kind"], dom, True)
        L = []
        if pi:
            L.append(f"관련 과거 의견에서 계산 (본인 의견 비중 {1 - borrowed:.0%}, 나머지는 닮은 사람에게서 빌림)")
            L.append("π = 이 대상에서 이 범주를 따질 가능성 · m = 이 대상이 그 범주의 + 쪽(+1)인지 − 쪽(−1)인지 추정 · "
                     "β̂ = 이 인물의 취향(+면 + 쪽을 좋아함, −면 − 쪽을 좋아함) · n = 이 범주에 대한 본인 의견 수")
            for f in sorted(pi, key=pi.get, reverse=True)[:NPI]:
                c = info.get(f, {"name": f})
                bh, n, *_ = tw.beta(p, f, dom, "cv")
                L.append(f"- {f} {c.get('name', '')} (+ {c.get('plus', '')} / − {c.get('minus', '')}): "
                         f"π {pi[f]:.2f} · m {fmt(m.get(f))} · β̂ {fmt(bh)} · n {n}")
        else:
            L.append("이 대상과 관련된 과거 의견이 없음")
        shown = set(sorted(pi, key=pi.get, reverse=True)[:NPI]) if pi else set()
        extra = []
        for f in cats_of.get(dom) or allc:
            if f in shown or len(tw.ev[p].get(f, [])) < 2:
                continue
            bh, n, *_ = tw.beta(p, f, dom, "cv")
            if bh is not None:
                extra.append((abs(bh), f, bh, n))
        if extra:
            L.append("그 밖에 이 인물이 뚜렷한 취향을 보인 범주 (본인 의견 2개 이상):")
            for _, f, bh, n in sorted(extra, reverse=True)[:5]:
                c = info.get(f, {"name": f})
                L.append(f"- {f} {c.get('name', '')} (+ {c.get('plus', '')} / − {c.get('minus', '')}): β̂ {fmt(bh)} · n {n}")
        x = o3.get(q["id"])
        if x:
            L.append(f"O3 계산 점수 U = Σ π·m·β̂ = {x['U']:+.3f} (±{P['theta']} 넘으면 지지/거절, 사이면 조건부) → '{x['pred']}' · "
                     f"본인 근거 비중 {x['c']:.2f} (확신: {x['confidence']})")
        return "\n".join(L)

    systems = {q["id"]: SYSTEM.format(intro=intro.get(q["id"], q["holder"]), dist=dist.get(q["holder"], ""), onto=onto_of(q))
               for q in qs}                                                         # HB 는 한 번만 (스레드 밖에서)
    llm = get_llm("generation")

    def ask(q):
        text, meta = llm.chat(system=systems[q["id"]], user=USER.format(topic=q["topic"], kind=q["kind"], domain=q["domain"]),
                              temperature=0, max_tokens=200, seed=0, json_mode=True)
        j = parse_json(text) or {}
        s = j.get("stance")
        return {"cond": COND, "mention_id": q["id"], "person": q["holder"], "pred": s if s in STANCES else "조건부",
                "confidence": "답", "reason": j.get("reason", ""), "raw": text, "parse_ok": s in STANCES,
                "model": meta.get("model"), "system": systems[q["id"]]}

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ask, qs))
    out = os.path.join(d, "predictions_t6_o3llm.jsonl")
    write_jsonl(out, res)
    print(f"→ {out} · {len(res)}줄 · 해석 실패 {sum(not r['parse_ok'] for r in res)}")

    # 같은 688 질의에서 비교
    rows = list(csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig")))
    gold = {r["질의 ID"]: r["정답"] for r in rows}
    ids = {r["mention_id"] for r in res}
    preds = {COND: res, "O3": [o3[i] for i in ids if i in o3]}
    for x in base:
        if x["cond"] in ("B0-인구", "B1-RAG+분포") and x["mention_id"] in ids:
            preds.setdefault(x["cond"], []).append(x)
    for c in ["B0-인구", "B1-RAG+분포", "O3", COND]:
        s = summarize(preds[c], gold)
        b = "" if c == COND else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired_bootstrap(res, preds[c], gold))
        print(f"{c}: n {s['n']} · macro-F1 {s['macro_f1_all']:.3f} · 정확도 {s['acc_all']:.3f} · O3→LLM − 이 조건 {b}")


if __name__ == "__main__":
    main()
