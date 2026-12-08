#!/usr/bin/env python3
"""바탕(LLM-m + δ개인) → LLM, 입장 과제 (12/08 cc62) — 지식 그래프를 LLM 이 참고해 답하게 하는 방식.

CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/basellm_stance_t6.py --run cc62 [--theta 0.04]
  → 답이 없으면 질문을 <폴더>/pending 에 남긴다 (claude_relay.py pack → 에이전트 → unpack → 같은 명령 다시)

왜
  O3→LLM(o3llm_stance_t6.py) 은 새 질문(본인 경험 ③④)에서 RAG(B1) 보다 나았다. 바탕(O3+LLMm+δ개인) 은
  m 을 'LLM 이 본 대상의 일반적 위치 m_LLM + 이 인물의 치우침 δ개인' 으로 바꿔 계산만으로 O3 보다 나았다.
  둘을 합치면(바탕의 관계도를 LLM 이 참고) 더 나은가.

공정한 비교를 위해 O3→LLM 과 '온톨로지 요약' 의 m 줄과 점수 줄만 다르다
  - O3→LLM 의 system 글(predictions_t6_o3llm.jsonl) 을 그대로 가져와
  - 상위 범주 줄의 m 을 바탕의 m 으로 바꾸고 (일반 위치 m_LLM 과 이 인물 치우침 δ개인 을 함께 적음)
  - 'O3 계산 점수' 줄을 바탕의 U(±θ, Dev 에서 고른 값) 와 그 입장으로 바꾼다
  소개 · 입장 분포 · π · β̂ · n · '그 밖의 취향' 은 같다. 질문 글도 같다 (baselines_t6.USER).
질문 글: 대상 = eval_t6_rows.csv 의 '대상' (O3→LLM 이 쓴 글과 688개 모두 같음)
입력 (run 폴더): predictions_t6_o3llm.jsonl · llm_m_values_holdout.json · llm_m_delta.json · llm_m_U_holdout.json · eval_t6_rows.csv
출력: predictions_t6_basellm.jsonl ({cond: "바탕→LLM", mention_id, person, pred, reason, system})
"""
import argparse, csv, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_jsonl, write_jsonl, get_llm, parse_json, STANCES  # noqa: E402
from baselines_t6 import USER  # noqa: E402
from metrics import summarize, paired_bootstrap  # noqa: E402

COND = "바탕→LLM"
LINE = re.compile(r"^- (D\d\d-\d\d) (.*): π ([\d.]+) · m (없음|[+-]?\d+\.\d+) · β̂ (\S+) · n (\d+)$")
ULINE = re.compile(r"^O3 계산 점수 U = .*· 본인 근거 비중 ([\d.]+) \(확신: ([^)]*)\)$")
OLD_EXPL = "m = 이 대상이 그 범주의 + 쪽(+1)인지 − 쪽(−1)인지 추정"
NEW_EXPL = ("m = 이 인물에게 이 대상이 그 범주의 + 쪽(+1)인지 − 쪽(−1)인지 = 일반적 위치(같은 종류 안에서, 사람 정보 없이 추정) "
            "+ 이 인물의 치우침(남들보다 어느 쪽으로 느끼는지)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--theta", type=float, default=0.04, help="바탕의 θ (Dev 에서 고른 값, PR #24)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = run_dir(a.run)
    clip = lambda x: max(-1.0, min(1.0, x))                                          # noqa: E731

    o3llm = read_jsonl(os.path.join(d, "predictions_t6_o3llm.jsonl"))
    rows = {r["질의 ID"]: r for r in csv.DictReader(open(os.path.join(d, "eval_t6_rows.csv"), encoding="utf-8-sig"))}
    mllm = {}
    for x in json.load(open(os.path.join(d, "llm_m_values_holdout.json"), encoding="utf-8")):
        mllm[(x["topic"], x["kind"], x["domain"], x["cat"])] = x["m_llm"]
    dj = json.load(open(os.path.join(d, "llm_m_delta.json"), encoding="utf-8"))
    mu = dj["mu"]
    dper = {(x["person"], x["cat"]): x["delta"] - mu.get(x["cat"], 0.0) for x in dj["delta"]}   # δ개인 = δ̂ − μ_f
    U = json.load(open(os.path.join(d, "llm_m_U_holdout.json"), encoding="utf-8"))["U"]["O3+LLMm+δ개인"]
    th = a.theta

    def cut(u):
        return "지지" if u >= th else "거절" if u <= -th else "조건부"

    stat = {"줄": 0, "m_LLM 있음": 0, "U 줄": 0}

    def rewrite(x):
        q = rows[x["mention_id"]]
        p = x["person"]
        out = []
        for ln in x["system"].split("\n"):
            if OLD_EXPL in ln:
                ln = ln.replace(OLD_EXPL, NEW_EXPL)
            g = LINE.match(ln)
            if g:
                f, name, pi, m0, bh, n = g.groups()
                ml = mllm.get((q["대상"], q["종류"], q["도메인"], f))                   # 질의 대상 이름 = eval_t6_rows 의 '대상' (중립화한 이름)
                dp = dper.get((p, f), 0.0)
                base = ml if ml is not None else (None if m0 == "없음" else float(m0))
                stat["줄"] += 1
                stat["m_LLM 있음"] += ml is not None
                if base is None:
                    mtxt = "없음"
                else:
                    src = f"일반 {base:+.2f}" if ml is not None else f"일반 {base:+.2f}(관련 의견에서)"
                    mtxt = f"{clip(base + dp):+.2f} ({src}, 이 인물 치우침 {dp:+.2f})"
                ln = f"- {f} {name}: π {pi} · m {mtxt} · β̂ {bh} · n {n}"
            gu = ULINE.match(ln)
            if gu:
                u = U[x["mention_id"]]
                stat["U 줄"] += 1
                ln = (f"계산 점수 U = Σ π·m·β̂ = {u:+.3f} (±{th} 넘으면 지지/거절, 사이면 조건부) → '{cut(u)}' · "
                      f"본인 근거 비중 {gu.group(1)} (확신: {gu.group(2)})")
            out.append(ln)
        return "\n".join(out)

    systems = {x["mention_id"]: rewrite(x) for x in o3llm}
    print("질의", len(systems), "·", stat)
    llm = get_llm("generation")

    def ask(x):
        q = rows[x["mention_id"]]
        text, meta = llm.chat(system=systems[x["mention_id"]], user=USER.format(topic=q["대상"], kind=q["종류"], domain=q["도메인"]),
                              temperature=0, max_tokens=200, seed=0, json_mode=True)
        j = parse_json(text) or {}
        s = j.get("stance")
        return {"cond": COND, "mention_id": x["mention_id"], "person": x["person"], "pred": s if s in STANCES else "조건부",
                "confidence": "답", "reason": j.get("reason", ""), "raw": text, "parse_ok": s in STANCES,
                "model": meta.get("model"), "system": systems[x["mention_id"]], "stage": q["본인 경험 단계"]}

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ask, o3llm))
    out = os.path.join(d, "predictions_t6_basellm.jsonl")
    write_jsonl(out, res)
    print(f"→ {out} · {len(res)}줄 · 해석 실패 {sum(not r['parse_ok'] for r in res)}")

    gold = {i: r["정답"] for i, r in rows.items()}
    for c, rs in [("O3→LLM", o3llm), ("바탕 계산", [{"mention_id": i, "pred": cut(U[i]), "confidence": "답"} for i in systems])]:
        s = summarize(rs, gold)
        print(f"{c}: macro-F1 {s['macro_f1_all']:.3f} · 바탕→LLM − 이 조건 " +
              "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired_bootstrap(res, rs, gold)))
    s = summarize(res, gold)
    print(f"{COND}: macro-F1 {s['macro_f1_all']:.3f} · 정확도 {s['acc_all']:.3f}")


if __name__ == "__main__":
    main()
