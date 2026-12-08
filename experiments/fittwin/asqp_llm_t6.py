#!/usr/bin/env python3
"""ASQP 방식 평가의 LLM 기준선 (12/08 cc62) — B0 · B1 이 (속성 범주, 좋다·싫다) 를 직접 내게 한다.

CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/asqp_llm_t6.py --run cc62
  → 답이 없으면 질문을 <폴더>/pending 에 남긴다 (claude_relay.py pack → 에이전트 → unpack → 같은 명령 다시)

asqp_t6.py 와 같은 Holdout 질의(정답 의견 중 A 범주가 붙은 것이 있는 질의)만 묻는다.
인물 정보는 입장 기준선(baselines_t6.py)이 실제로 받은 것을 그대로 쓴다 (predictions_t6_baselines.jsonl 의 system 의 [인물] 칸).
그래서 B1-RAG+분포 는 입장 기준선에서 물었던 질의(표본 620 + ④ 전수)만 묻는다.

질문 두 가지 (따로 묻는다 — ② 는 정답 범주를 보여 주므로 ① 과 섞으면 ① 에 정답이 샌다)
  ① 무엇을 말할까 + 어떻게: 그 분야 속성 범주 목록에서 이 인물이 따질 범주 k(=3, O3-π 와 같은 수) 개와 각각 좋다(+1)·싫다(−1)
     → asqp_t6 의 ① (범주 집합) 과 ③ (범주, 감성) 묶음에 쓴다
  ② 범주가 주어졌을 때: 정답 의견의 범주들을 보여 주고 각각 좋다·싫다 → asqp_t6 의 ② 에 쓴다
분야가 코드북에 없는 질의('기타')는 모든 분야의 범주를 보여 준다.
출력: run 폴더 predictions_asqp_llm.jsonl ({cond, mention_id, cats: [[범주, ±1]…], sent: {범주: ±1}})
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, write_jsonl, get_llm, parse_json  # noqa: E402
from graph import load_maps  # noqa: E402
from eval_t6 import make_queries  # noqa: E402

K = 3
SYSTEM = "너는 주어진 인물이 어떤 대상을 이야기할 때 무엇을 따지고 그것을 좋게 볼지 나쁘게 볼지 예측한다. JSON으로만 답한다.\n\n[인물]\n{person}"
USER1 = """[대상]
{topic} (종류: {kind} · 분야: {domain})

[속성 범주 목록]
{cats}

이 인물이 이 대상에 대해 공개적으로 말한다면, 위 목록에서 어떤 속성 범주를 따질까? 가장 가능성이 높은 {k}개를 고르고,
각 범주에 대해 이 대상을 좋게 말할지(1) 나쁘게 말할지(-1) 정한다. 범주 ID 는 목록에 있는 것만 쓴다.
JSON: {{"items": [{{"cat": "범주 ID", "sentiment": 1 또는 -1}}, ...]}}"""
USER2 = """[대상]
{topic} (종류: {kind} · 분야: {domain})

이 인물이 이 대상을 이야기하면서 아래 속성 범주들을 언급했다.
{cats}

각 범주에 대해 이 대상을 좋게 말했을지(1) 나쁘게 말했을지(-1) 예측한다. 위의 모든 범주에 답한다.
JSON: {{"items": [{{"cat": "범주 ID", "sentiment": 1 또는 -1}}, ...]}}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--conds", default="B0-인구,B1-RAG+분포")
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

    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    qs = [q for q in make_queries(d, {b["holder"] for b in boxes}, amap, classes) if any(o.get("cat") for o in q.get("opinions") or [])]
    person = {}                                                                   # (조건, 질의) → 입장 기준선이 받은 인물 칸
    for x in read_jsonl(os.path.join(d, "predictions_t6_baselines.jsonl")):
        if x.get("system") and "[인물]\n" in x["system"]:
            person[(x["cond"], x["mention_id"])] = x["system"].split("[인물]\n", 1)[1]
    conds = [c for c in a.conds.split(",") if c]
    todo = [(c, q) for c in conds for q in qs if (c, q["id"]) in person]
    print("질의", len(qs), "· 물을 것", {c: sum(1 for cc, _ in todo if cc == c) for c in conds})
    llm = get_llm("generation")

    def ask(cq):
        c, q = cq
        sysm = SYSTEM.format(person=person[(c, q["id"])])
        cand = cats_of.get(q["domain"]) or allc
        t1, _ = llm.chat(system=sysm, user=USER1.format(topic=q["topic"], kind=q["kind"], domain=q["domain"], k=K,
                                                        cats="\n".join(line(info[i]) for i in cand)),
                         temperature=0, max_tokens=300, seed=0, json_mode=True)
        gc = []
        for o in q["opinions"]:
            if o.get("cat") and o.get("sentiment") in (1, -1) and o["cat"] not in gc:
                gc.append(o["cat"])
        t2 = ""
        if gc:
            t2, _ = llm.chat(system=sysm, user=USER2.format(topic=q["topic"], kind=q["kind"], domain=q["domain"],
                                                            cats="\n".join(line(info[i]) for i in gc)),
                             temperature=0, max_tokens=300, seed=0, json_mode=True)

        def items(t, allowed):
            out = []
            for it in (parse_json(t) or {}).get("items") or []:
                f, s = it.get("cat"), it.get("sentiment")
                try:
                    s = int(s)
                except (TypeError, ValueError):
                    continue
                if f in allowed and s in (1, -1) and f not in [x[0] for x in out]:
                    out.append([f, s])
            return out
        c1 = items(t1, set(cand))[:K]
        s2 = {f: s for f, s in items(t2, set(gc))}
        return {"cond": c, "mention_id": q["id"], "person": q["holder"], "cats": c1, "sent": s2,
                "ok1": bool(c1), "ok2": (not gc) or len(s2) == len(gc)}

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ask, todo))
    out = os.path.join(d, "predictions_asqp_llm.jsonl")
    write_jsonl(out, res)
    bad1 = sum(not r["ok1"] for r in res)
    bad2 = sum(not r["ok2"] for r in res)
    print(f"→ {out} · {len(res)}줄 · ① 빈 답 {bad1} · ② 빠진 범주 있음 {bad2}")


if __name__ == "__main__":
    main()
