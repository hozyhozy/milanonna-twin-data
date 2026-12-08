#!/usr/bin/env python3
"""온톨로지 → LLM 생성형 (12/08 cc62) — O3 가 계산한 그 사람의 구조를 LLM 에게 주고, 빈칸 문장으로 답하게 한다.

CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/asqp_o3llm_t6.py --run cc62
  → 답이 없으면 질문을 <폴더>/pending 에 남긴다 (claude_relay.py pack → 에이전트 → unpack → 같은 명령 다시)

왜
  ASQP식 채점에서 LLM 기준선(B0·B1)이 O3 보다 높았다. 차이는 주로 ① 범주 고르기 — LLM 은 대상 이름만 보고도
  그 물건에서 흔히 따지는 범주를 안다. 물건 지식은 LLM 에게 맡기고, '이 사람이 그중 무엇을 따지고 어느 쪽을 좋아하나'
  는 온톨로지가 주면 어떤가. B1(발언 원문 발췌 RAG)과 같은 LLM · 같은 질의에서 비교한다.

질의: B1-RAG+분포 를 물은 질의 (표본 + ④, predictions_asqp_llm.jsonl 의 B1 행) — B0 · B1 · O3 와 같은 질의
인물 칸
  - 소개 한 줄 (B0 가 받은 것과 같음)
  - 온톨로지 요약 (Train 상자로 만든 O3, Holdout 은 안 봄): 이 대상에 대한 π 상위 범주와 m · β̂ · n,
    본인 의견 비중, 그 밖에 이 사람이 뚜렷한 취향을 보인 범주
답 형식 (Paraphrase, Zhang 외 2021 을 따른 빈칸 문장)
  "{범주 ID} {범주 이름}은(는) {좋다|나쁘다}, 왜냐하면 이 대상이 {그 범주의 어느 쪽 설명} [+|-] 쪽이기 때문이다."
  → 범주 · 감성 · 방향을 문장에서 다시 뽑는다
질문 두 가지 (asqp_llm_t6.py 와 같음 — ② 는 정답 범주를 보여 주므로 따로 묻는다)
  ① 범주 3개를 골라 문장 3개   ② 정답 범주마다 문장 하나
출력: run 폴더 predictions_asqp_o3llm.jsonl ({cond: "O3→LLM", mention_id, cats, sent, dirs, sentences})
"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, write_jsonl, get_llm, parse_json, T6_PARAMS  # noqa: E402
from graph import load_maps  # noqa: E402
from infer_t6 import TextSim, TwinV3  # noqa: E402
from eval_t6 import make_queries  # noqa: E402

COND = "O3→LLM"
K = 3
NPI = 6                                                                             # 온톨로지 요약에 보일 π 상위 범주 수
SYSTEM = """너는 주어진 인물이 어떤 대상을 이야기할 때 무엇을 따지고 그것을 좋게 볼지 나쁘게 볼지 예측한다. JSON으로만 답한다.
인물 정보의 '온톨로지 요약' 은 이 인물(과 닮은 사람들)의 과거 발언에서 만든 관계도에서 계산한 값이다.
대상 자체에 대한 일반 지식과 이 요약을 함께 써서 판단한다.

[인물]
{intro}

[온톨로지 요약 — 이 인물이 이 대상을 볼 때]
{onto}"""
TEMPLATE = "{범주 ID} {범주 이름}은(는) {좋다 또는 나쁘다}, 왜냐하면 이 대상이 {그 범주의 + 쪽 또는 − 쪽 설명} [+ 또는 -] 쪽이기 때문이다."
USER1 = """[대상]
{topic} (종류: {kind} · 분야: {domain})

[속성 범주 목록]
{cats}

이 인물이 이 대상에 대해 공개적으로 말한다면, 위 목록에서 어떤 속성 범주를 따질까? 가장 가능성이 높은 {k}개를 고르고,
범주마다 아래 틀에 맞춘 문장 하나를 쓴다. 범주 ID 는 목록에 있는 것만 쓰고, 틀의 단어 '좋다' · '나쁘다' 와 [+] · [-] 표시는 그대로 쓴다.
틀: {template}
JSON: {{"sentences": ["문장", ...]}}"""
USER2 = """[대상]
{topic} (종류: {kind} · 분야: {domain})

이 인물이 이 대상을 이야기하면서 아래 속성 범주들을 언급했다.
{cats}

범주마다 아래 틀에 맞춘 문장 하나를 쓴다 (위의 모든 범주). 틀의 단어 '좋다' · '나쁘다' 와 [+] · [-] 표시는 그대로 쓴다.
틀: {template}
JSON: {{"sentences": ["문장", ...]}}"""

CAT_RE = re.compile(r"((?:D\d{2}|S)-\d{2})")


def parse_sentence(s):
    """빈칸 문장 → (범주 ID, 감성 ±1, 방향 ±1 또는 None). 못 풀면 None."""
    m = CAT_RE.search(s or "")
    if not m:
        return None
    head = s.split("왜냐하면", 1)[0]
    if "나쁘다" in head:
        sent = -1
    elif "좋다" in head:
        sent = 1
    else:
        return None
    tail = s.split("왜냐하면", 1)[1] if "왜냐하면" in s else ""
    d = 1 if "[+]" in tail else (-1 if ("[-]" in tail or "[−]" in tail) else None)
    return m.group(1), sent, d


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
    line = lambda c: f"- {c['id']} {c['name']}: {c.get('definition', '')} (+ {c.get('plus', '')} / − {c.get('minus', '')})"
    allc = [c for dom in cats_of for c in cats_of[dom]]

    # 같은 질의: B1 을 물은 질의
    b1 = {x["mention_id"] for x in read_jsonl(os.path.join(d, "predictions_asqp_llm.jsonl")) if x["cond"] == "B1-RAG+분포"}
    intro = {}
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        if x.get("cond") == "B0-인구" and x.get("system") and "[인물]\n" in x["system"]:
            intro[x["mention_id"]] = x["system"].split("[인물]\n", 1)[1].strip()

    P = dict(T6_PARAMS)
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    dq = make_queries(d, persons, amap, classes, fname="extract_dev.jsonl", prefix="DQ")
    hq_all = make_queries(d, persons, amap, classes)
    ts = TextSim([x for b in boxes + dq + hq_all for x in (b["topic"], b["kind"])])
    tw = TwinV3(boxes, P, ts, hb_opts={"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0})
    qs = [q for q in hq_all if q["id"] in b1 and any(o.get("cat") for o in q.get("opinions") or [])]
    print("질의", len(qs), "(B1 을 물은 질의 중 A 범주 정답이 있는 것)")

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
        return "\n".join(L)

    ontos = {q["id"]: onto_of(q) for q in qs}                                        # HB 는 한 번만 (스레드 밖에서)
    llm = get_llm("generation")

    def ask(q):
        sysm = SYSTEM.format(intro=intro.get(q["id"], q["holder"]), onto=ontos[q["id"]])
        cand = cats_of.get(q["domain"]) or allc
        t1, _ = llm.chat(system=sysm, user=USER1.format(topic=q["topic"], kind=q["kind"], domain=q["domain"], k=K,
                                                        template=TEMPLATE, cats="\n".join(line(info[i]) for i in cand)),
                         temperature=0, max_tokens=500, seed=0, json_mode=True)
        gc = []
        for o in q["opinions"]:
            if o.get("cat") and o.get("sentiment") in (1, -1) and o["cat"] not in gc:
                gc.append(o["cat"])
        t2 = ""
        if gc:
            t2, _ = llm.chat(system=sysm, user=USER2.format(topic=q["topic"], kind=q["kind"], domain=q["domain"],
                                                            template=TEMPLATE, cats="\n".join(line(info[i]) for i in gc)),
                             temperature=0, max_tokens=500, seed=0, json_mode=True)

        def parsed(t, allowed):
            out, ss = [], (parse_json(t) or {}).get("sentences") or []
            for s in ss:
                r = parse_sentence(s if isinstance(s, str) else "")
                if r and r[0] in allowed and r[0] not in [x[0] for x in out]:
                    out.append(list(r))
            return out, ss
        c1, s1 = parsed(t1, set(cand))
        c1 = c1[:K]
        c2, s2 = parsed(t2, set(gc))
        return {"cond": COND, "mention_id": q["id"], "person": q["holder"],
                "cats": [[f, s] for f, s, _ in c1], "sent": {f: s for f, s, _ in c2},
                "dirs": {f: dd for f, _, dd in c1 + c2 if dd is not None},
                "sentences": {"q1": s1, "q2": s2}, "ok1": bool(c1), "ok2": (not gc) or len(c2) == len(gc)}

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ask, qs))
    out = os.path.join(d, "predictions_asqp_o3llm.jsonl")
    write_jsonl(out, res)
    print(f"→ {out} · {len(res)}줄 · ① 빈 답 {sum(not r['ok1'] for r in res)} · ② 빠진 범주 있음 {sum(not r['ok2'] for r in res)}")


if __name__ == "__main__":
    main()
