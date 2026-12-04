#!/usr/bin/env python3
"""T6 평가 (중간 발표판) — Holdout 답의 입장을 정답으로, 트윈이 처음 보는 대상의 찬반을 맞히는지 본다.

python3 experiments/fittwin/eval_t6.py --run mid
python3 experiments/fittwin/eval_t6.py --run mid --gold-check labeling/2_Holdout_정답_확인.xlsx   # 사람이 확인한 정답으로

정답
  - Holdout 발화에서 같은 추출기(T1–T2)로 뽑은 입장 (extract_holdout.jsonl). 관계도(graph.json)에는 들어가지 않는다.
  - 사람이 확인한 양식(--gold-check)을 주면: '입장 아님'은 빼고, 사람이 고른 찬반으로 바꾼다.
    확인 전 결과는 'LLM 정답(확인 전)'으로 표시한다.
질의
  - 정답 입장 하나 = 질의 하나: (사람, 대상, 종류, 도메인). 질의에는 찬반·이유를 주지 않는다.
  - '처음 보는 대상': 그 사람의 Train 대상 중 같은 대상(임베딩 ≥ tau_topic)이 없음. 본 대상과 나눠서도 보고한다.
보고
  - 조건별 macro-F1 · 정확도 · 커버리지(보류 제외) · 확신별 정확도
  - 사람별 / 처음 보는 대상 / 본인 근거 많음·적음(O1의 c ≥ 0.5) 나눠서
  - 속성 일치: 투표 1위 속성 범주 = 정답 입장의 A 속성 범주 (속성 인식이 맞았나)
  - O2-HB − O1, O2-HB − O2-simprior 의 macro-F1 차이와 95% 부트스트랩 구간 (전체 · 근거 적음)
  - Layer 1 가중치 민감도: w_A = 0, 0.25, 0.5, 0.75, 1 (w_V = 1 − w_A) 의 O2-HB 성능을 **고르지 않고 전부** 보고
    (중간 발표 자료에는 개발 구간이 없어 0.5/0.5 를 미리 정함 — 결과가 가중치에 얼마나 흔들리는지 보이기 위함, MR7)
  - Layer 3 HB 적합 점검: R̂ 최대 · 발산 수 · σ_e, 속성별 μ·σ·κ (사람 수가 적으면 사전분포 영향이 큼)
  - v3 (12/04): O3 와 제거 실험(O3-noV·noC·noAC·L3mu·V4), O3 − (각 조건) 부트스트랩,
    본인 경험 단계별 macro-F1 (① 같은 대상을 말해 봄 ② 같은 종류만 ③ 같은 분야의 다른 물건만 ④ 그 분야를 말한 적 없음),
    Layer 1 v3 가중치 민감도 (w_C = 0 … 1, w_V = 1 − w_C), 사람 단위 S_C·S_V·Sim 표, 결과(C) 범주가 붙은 의견 비율

파라미터: run 폴더에 params_t6.json(tune_t6.py, 개발 구간에서 고른 θ)이 있으면 그 θ, 없으면 T6_PARAMS 기본값

출력: eval_t6.md, eval_t6_rows.csv, sens_w_t6.csv (가중치 민감도), predictions_t6.jsonl, sim_t6.csv, hb_taste.csv (사람 × 속성 취향 점수)
"""
import argparse, os
from collections import defaultdict
import numpy as np
from ftcommon import (run_dir, read_jsonl, read_json, write_jsonl, write_csv, T6_PARAMS, POL2STANCE, STANCES)
from graph import build, load_maps
from infer_t6 import Twin, TwinV3, TextSim, majority, make_twins, CONDS, DEFAULT_CONDS, V3_CONDS
from metrics import summarize, paired_bootstrap, macro_f1


def read_gold_check(path):
    """사람이 채운 2_Holdout_정답_확인.xlsx → {질의 ID: (입장 맞나, 정답 찬반)}."""
    import pandas as pd
    s = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    df = pd.read_excel(path, sheet_name="확인", dtype=str)
    return {s(r.get("질의 ID")): (s(r.get("입장이 있나")), s(r.get("정답 찬반"))) for _, r in df.iterrows() if s(r.get("질의 ID"))}


def make_queries(d, persons, amap, classes, check=None, fname="extract_holdout.jsonl", prefix="HQ"):
    """Holdout(또는 개발 구간) 추출 → 질의 목록 (graph.build 와 같은 형식, ID 는 HQ-… / 개발 구간 DQ-…)."""
    recs = [r for r in read_jsonl(os.path.join(d, fname)) if r["person"] in persons]
    qs = [b for b in build(recs, classes, amap, prefix=prefix) if b["polarity"] in POL2STANCE]
    for b in qs:
        b["gold"] = POL2STANCE[b["polarity"]]                                       # 찬성/조건부/반대 → 지지/조건부/거절
    if check:                                                                       # 사람 확인 반영
        out = []
        for b in qs:
            ok, pol = check.get(b["id"], ("", ""))
            if ok == "아니오":                                                       # 입장이 아님 → 뺌
                continue
            if pol in POL2STANCE:
                b["gold"] = POL2STANCE[pol]
            out.append(b)
        qs = out
    return qs


def table(res, conds):
    """조건별 지표 표 (마크다운 줄 목록)."""
    L = ["| 조건 | n | macro-F1 | 정확도 | 커버리지 | 답할 때 정확도 | 확신별 정확도 (답·단서·보류) |", "|---|---|---|---|---|---|---|"]
    for c in conds:
        r = res.get(c)
        if not r or not r["n"]:
            continue
        bc = " · ".join(f"{k} {v[0]:.2f}({v[1]})" for k, v in r["acc_by_conf"].items())
        L.append(f"| {c} | {r['n']} | {r['macro_f1_all']:.3f} | {r['acc_all']:.3f} | {r['coverage']:.2f} | {r['acc_answered']:.3f} | {bc} |")
    return L


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--persons", default="", help="이 사람들만 (예: P01,P02)")
    ap.add_argument("--gold-check", default="", help="사람이 채운 2_Holdout_정답_확인.xlsx")
    ap.add_argument("--conds", default=",".join(DEFAULT_CONDS), help="쉼표로. 모든 조건: " + ",".join(CONDS))
    ap.add_argument("--hb-draws", type=int, default=1000, help="Layer 3 HB 표본 수 (체인마다)")
    ap.add_argument("--hb-chains", type=int, default=2)
    ap.add_argument("--w-grid", default="0,0.25,0.5,0.75,1",
                    help="v2 Layer 1 가중치 민감도: 쉼표로 w_A 값들 (w_V = 1 − w_A). 빈 문자열이면 건너뜀")
    ap.add_argument("--wcv-grid", default="0,0.25,0.5,0.75,1",
                    help="v3 Layer 1 가중치 민감도: 쉼표로 w_C 값들 (w_V = 1 − w_C). 빈 문자열이면 건너뜀")
    a = ap.parse_args()
    hbo = {"draws": a.hb_draws, "tune": a.hb_draws, "chains": a.hb_chains, "seed": 0}   # HB 표집 설정
    d = run_dir(a.run)
    P = dict(T6_PARAMS)
    tuned = read_json(os.path.join(d, "params_t6.json")) if os.path.exists(os.path.join(d, "params_t6.json")) else None
    if tuned:                                                                       # tune_t6.py 가 개발 구간에서 고른 θ
        P["theta"] = tuned["theta"]
    graph = read_json(os.path.join(d, "graph.json"))
    classes, amap = load_maps(d)
    boxes = graph["boxes"]
    persons = sorted({b["holder"] for b in boxes} & ({x.strip() for x in a.persons.split(",") if x.strip()} or {b["holder"] for b in boxes}))
    check = read_gold_check(a.gold_check) if a.gold_check else None
    qs = make_queries(d, set(persons), amap, classes, check)
    if not qs:
        raise SystemExit("질의가 없습니다. extract_stances.py --split Holdout 을 먼저 실행하세요.")

    ts = TextSim([x for b in boxes + qs for x in (b["topic"], b["kind"])])             # Stage 0: 이름 유사도표 한 번에
    conds = [c.strip() for c in a.conds.split(",") if c.strip() and (c.strip() != "O2-HB-class" or classes)]   # 클래스가 없으면 class 조건 생략
    twins = make_twins(boxes, P, ts, hbo, conds, flat_tags=[b["A_tag"] for b in boxes if b.get("A_tag")], classes=classes)
    n_ops = sum(len(b.get("opinions") or []) for b in boxes)
    n_cc = sum(1 for b in boxes for o in b.get("opinions") or [] if o.get("C_cat"))   # 결과 범주가 붙은 의견 수 (v3 S_C·A·C 의 재료)
    maj = majority(boxes)
    own_topics = defaultdict(list)
    for b in boxes:
        own_topics[b["holder"]].append((b["topic"], b["kind"], b["domain"]))

    preds = {c: [] for c in conds}
    for q in qs:
        own = own_topics[q["holder"]]
        q["seen"] = any(ts(q["topic"], t) >= P["tau_topic"] and dm == q["domain"]          # 본 대상인가 (같은 분야 안에서)
                        for t, _, dm in own)
        # 본인 경험 단계 (v3 보고): ① 같은 대상 ② 같은 종류만 ③ 같은 분야의 다른 물건만 ④ 그 분야를 말한 적 없음
        q["level"] = ("①" if q["seen"] else
                      "②" if any(ts(q["kind"], k) >= P["tau_kind"] and dm == q["domain"] for _, k, dm in own) else
                      "③" if any(dm == q["domain"] for _, _, dm in own) else "④")
        for c in conds:
            if c == "MAJ":
                r = {"pred": maj.get(q["holder"], "지지"), "confidence": "답", "U": 0, "c": 1, "borrowed": 0, "pi": {}}
            else:
                r = twins[c].predict(q["holder"], q["topic"], q["kind"], q["domain"], c)
            if tuned and c in tuned.get("theta_by_cond", {}) and "U" in r:              # 조건마다 개발 구간에서 고른 θ 로 자름
                th = tuned["theta_by_cond"][c]
                r = dict(r, pred="지지" if r["U"] >= th else "거절" if r["U"] <= -th else "조건부", theta=th)
            preds[c].append({"cond": c, "mention_id": q["id"], "person": q["holder"], **r})
    o1c = {r["mention_id"]: r["c"] for r in preds.get("O1", [])}
    for q in qs:
        q["own_ev"] = "많음" if o1c.get(q["id"], 0) >= 0.5 else "적음"               # 본인 근거 많음/적음 (조건과 무관)
    gold = {q["id"]: q["gold"] for q in qs}

    def summ(filter_):
        ids = {q["id"] for q in qs if filter_(q)}
        return {c: summarize([r for r in preds[c] if r["mention_id"] in ids], gold) for c in conds}, len(ids)

    L = ["# T6 평가 — 처음 보는 대상의 찬반 예측 (중간 발표판)", "",
         f"- 사람: {', '.join(persons)} · 질의 {len(qs)}개 (처음 보는 대상 {sum(not q['seen'] for q in qs)})",
         f"- 정답: {'사람 확인 반영 (' + os.path.basename(a.gold_check) + ')' if check else 'LLM 정답(확인 전) — 사람 확인 후 다시 계산할 것'}",
         f"- 코드북: {'v1 확정' if (amap or {}).get('reviewed') else '초안(검토 전)'} · 파라미터: " + ("θ 개발 구간에서 정함 (tune_t6.py, params_t6.json): " + ", ".join(f"{k} {v:g}" for k, v in tuned.get("theta_by_cond", {}).items()) + f", 그 밖의 조건 {P['theta']:g} · 나머지 파라미터는 미리 정한 기본값" if tuned else "미리 정한 기본값") + " (Holdout으로 조정하지 않음)",
         f"- 정답 분포: " + ", ".join(f"{s} {sum(q['gold'] == s for q in qs)}" for s in STANCES), ""]
    L.insert(-1, f"- 결과(C) 범주가 붙은 의견: {n_cc} / {n_ops}" + (" — 0이면 v3 의 S_C·A·C 관련도가 작동하지 않음 (추출 v2 → codebook.py --slot C → assign.py --slot C 먼저)"
                                                             if n_cc == 0 else ""))
    res, n = summ(lambda q: True)
    L += ["## 전체", ""] + table(res, conds) + [""]
    lv_conds = [c for c in ["MAJ", "O1", "O2-HB"] + V3_CONDS if c in conds]
    L += ["## 본인 경험 단계별 macro-F1 (질의 수)", "",
          "① 같은 대상을 말해 봄 · ② 같은 종류만 · ③ 같은 분야의 다른 물건만 · ④ 그 분야를 말한 적 없음. 질의가 30개 미만인 칸은 해석하지 않는다.", "",
          "| 단계 | 질의 | " + " | ".join(lv_conds) + " |", "|---|---|" + "---|" * len(lv_conds)]
    for lv in ["①", "②", "③", "④"]:
        r_, n_ = summ(lambda q, lv=lv: q["level"] == lv)
        if n_:
            L.append(f"| {lv} | {n_} | " + " | ".join(f"{r_[c]['macro_f1_all']:.3f}" if r_[c]["n"] else "–" for c in lv_conds) + " |")
    L.append("")
    for title, f in [("처음 보는 대상만", lambda q: not q["seen"]), ("본인 근거 적음 (O1 c < 0.5)", lambda q: q["own_ev"] == "적음"),
                     ("본인 근거 많음 (O1 c ≥ 0.5)", lambda q: q["own_ev"] == "많음")] + \
                    [(f"사람 {p}", (lambda p_: lambda q: q["holder"] == p_)(p)) for p in persons]:
        r, n = summ(f)
        if n:
            L += [f"## {title} (질의 {n})", ""] + table(r, conds) + [""]

    L += ["## 속성 일치 — 투표 1위 속성 범주가 정답 입장의 속성 의견 범주 중 하나인가", ""]
    gcats = {q["id"]: {o["cat"] for o in q.get("opinions") or [] if o["cat"]} for q in qs}
    for c in [x for x in ["O1", "O2-HB", "O2-HB-Vonly", "O2-HB-Aonly"] + V3_CONDS if x in conds]:
        pr = {r["mention_id"]: r.get("top") for r in preds[c]}
        hit = [pr.get(q["id"]) in gcats[q["id"]] for q in qs if gcats[q["id"]]]
        L.append(f"- {c}: {np.mean(hit):.3f} (A 범주가 있는 질의 {len(hit)}개)" if hit else f"- {c}: 해당 질의 없음")
    L.append("")
    pairs = [("O2-HB", "O1"), ("O2-HB", "O2-simprior")] + [("O3", b) for b in ["O2-HB", "O1"] + V3_CONDS[1:]]
    for top, base in pairs:                                                         # 제안 vs 비교 조건 (v2·v3)
        if base not in conds or top not in conds:
            continue
        L += [f"## {top} − {base} (macro-F1, 같은 질의끼리 짝지은 부트스트랩 95% 구간)", ""]
        for title, f in [("전체", lambda q: True), ("본인 근거 적음", lambda q: q["own_ev"] == "적음"),
                         ("③·④ 단계 (같은 종류를 말한 적 없음)", lambda q: q["level"] in ("③", "④"))]:
            ids = {q["id"] for q in qs if f(q)}
            bt = paired_bootstrap([r for r in preds[top] if r["mention_id"] in ids],
                                  [r for r in preds[base] if r["mention_id"] in ids], gold) if ids else None
            L.append(f"- {title} (질의 {len(ids)}): " + (f"{bt[0]:+.3f} [{bt[1]:+.3f}, {bt[2]:+.3f}]" if bt else "질의 없음"))
        L.append("")
    wrows = []
    grid = [float(x) for x in a.w_grid.split(",") if x.strip()] if a.w_grid else []
    if grid and "O2-HB" in conds:                                                   # Layer 1 가중치 민감도 (고르지 않고 전부 보고)
        L += ["## Layer 1 가중치 민감도 (O2-HB, w_V = 1 − w_A)", "",
              f"- 미리 정한 값은 w_A = {P['w'][0]} (동일 가중, 사전 근거 없음). 아래는 **고르지 않고 전부** 보고한 것이며 Holdout으로 조정하지 않음 (MR7)",
              "- 두 명뿐이면 가중치는 '상대 표를 본인 표에 비해 얼마나 무겁게 볼지'만 바꿔서 차이가 작을 수 있음", "",
              "| w_A | w_V | macro-F1 전체 | 처음 보는 대상 | 본인 근거 적음 | 커버리지 | 답할 때 정확도 | 평균 빌린 비중 |",
              "|---|---|---|---|---|---|---|---|"]
        groups = [("전체", lambda q: True), ("처음", lambda q: not q["seen"]), ("적음", lambda q: q["own_ev"] == "적음")]
        for wa in grid:
            tw = Twin(boxes, dict(P, w=[wa, round(1 - wa, 6)]), ts, "cat", hb_opts=hbo)   # HB 적합은 같은 자료라 캐시를 씀
            rows = []
            for q in qs:
                r = tw.predict(q["holder"], q["topic"], q["kind"], q["domain"], "O2-HB")
                rows.append({"cond": "O2-HB", "mention_id": q["id"], "person": q["holder"], **r})
            f1 = {}
            for name, f in groups:
                ids = {q["id"] for q in qs if f(q)}
                sub = [r for r in rows if r["mention_id"] in ids]
                f1[name] = summarize(sub, gold) if sub else None
            al = f1["전체"]
            cell = lambda x: f"{x['macro_f1_all']:.3f}" if x else "–"
            bor = float(np.mean([r.get("borrowed", 0) for r in rows])) if rows else 0.0
            mark = " (미리 정함)" if abs(wa - P["w"][0]) < 1e-9 else ""
            L.append(f"| {wa:g}{mark} | {1 - wa:g} | {cell(al)} | {cell(f1['처음'])} | {cell(f1['적음'])} | "
                     f"{al['coverage']:.2f} | {al['acc_answered']:.3f} | {bor:.3f} |")
            wrows.append([wa, round(1 - wa, 6)] + [round(f1[k]["macro_f1_all"], 4) if f1[k] else "" for k, _ in groups]
                         + [round(al["coverage"], 4), round(al["acc_answered"], 4), round(bor, 4)])
        L.append("")
    cgrid = [float(x) for x in a.wcv_grid.split(",") if x.strip()] if a.wcv_grid else []
    if cgrid and "O3" in conds:                                                     # v3 Layer 1 가중치 민감도 (고르지 않고 전부 보고)
        L += ["## v3 Layer 1 가중치 민감도 (O3, w_V = 1 − w_C)", "",
              f"- 미리 정한 값은 w_C = {P['w_cv'][0]} (동일 가중, 사전 근거 없음). 고르지 않고 전부 보고 (MR7)", "",
              "| w_C | w_V | macro-F1 전체 | 처음 보는 대상 | ③·④ 단계 | 평균 빌린 비중 |", "|---|---|---|---|---|---|"]
        for wc in cgrid:
            tw3 = TwinV3(boxes, dict(P, w_cv=[wc, round(1 - wc, 6)]), ts, hb_opts=hbo)   # HB 적합은 캐시
            rows = [{"cond": "O3", "mention_id": q["id"], "person": q["holder"],
                     **tw3.predict(q["holder"], q["topic"], q["kind"], q["domain"], "O3")} for q in qs]
            f1 = {}
            for name, f in [("전체", lambda q: True), ("처음", lambda q: not q["seen"]), ("먼", lambda q: q["level"] in ("③", "④"))]:
                ids = {q["id"] for q in qs if f(q)}
                sub = [r for r in rows if r["mention_id"] in ids]
                f1[name] = f"{summarize(sub, gold)['macro_f1_all']:.3f}" if sub else "–"
            bor = float(np.mean([r.get("borrowed", 0) for r in rows])) if rows else 0.0
            mark = " (미리 정함)" if abs(wc - P["w_cv"][0]) < 1e-9 else ""
            L.append(f"| {wc:g}{mark} | {1 - wc:g} | {f1['전체']} | {f1['처음']} | {f1['먼']} | {bor:.3f} |")
        L.append("")
    hrows = []
    hb_tw = next((twins[c] for c in ["O2-HB", "O3", "O3-L3mu"] + list(twins) if c in twins and c != "O2-HB-flat"), None)
    if hb_tw is not None and any(c in conds for c in ["O2-HB", "O2-HB-Vonly", "O2-HB-Aonly"] + V3_CONDS):   # Layer 3 HB 적합 점검
        from assign import load_book
        hb = hb_tw.hb()
        cname_ = {c["id"]: c["name"] for cats in load_book(d)[0]["domains"].values() for c in cats}
        ok = hb["rhat_max"] < 1.01 and hb["divergences"] == 0
        L += ["## Layer 3 HB 적합 (사람 × 속성 취향)", "",
              f"- 사람 {len(hb['persons'])}명 · 속성 {len(hb['feats'])}개 · 의견 {hb['n_obs']}개 · "
              f"R̂ 최대 {hb['rhat_max']:.3f} · 발산 {hb['divergences']} → {'수렴' if ok else '수렴 의심 — --hb-draws 를 늘려 다시'}",
              f"- σ_e (같은 사람 안의 흔들림) {hb['sig_e']:.2f}" + (" · 사람이 적어 σ_d 는 사전분포 영향이 큼" if len(hb["persons"]) < 5 else ""),
              "- κ = σ_e²/σ_d²: 작을수록 사람마다 취향이 갈려 본인 근거를 믿음, 클수록 전체 평균 쪽으로 당김", "",
              "| 속성 | 의견 수 | μ (전체 평균) | σ_d (사람 간 퍼짐) | κ |", "|---|---|---|---|---|"]
        cnt = {f: sum(v for (p_, f_), v in hb["n"].items() if f_ == f) for f in hb["feats"]}
        for f in sorted(hb["feats"], key=lambda f_: -cnt[f_])[:15]:                    # 의견이 많은 속성 15개
            L.append(f"| {f} {cname_.get(f, '')} | {cnt[f]} | {hb['mu'][f]:+.2f} | {hb['sigma'][f]:.2f} | {hb['kappa'][f]:.2f} |")
        L.append("")
        for (p_, f), b_ in sorted(hb["beta"].items()):
            n_ = hb["n"].get((p_, f), 0)
            own = hb_tw.ev[p_].get(f, [])
            hrows.append([p_, f, cname_.get(f, ""), n_, round(float(np.mean(own)), 3) if own else "",
                          round(b_, 3), round(hb["mu"][f], 3), round(hb["kappa"][f], 3)])
    srows = []
    if "O3" in twins:                                                               # v3 사람 유사도 (분야와 상관없는 사람 단위)
        t3 = twins["O3"]
        L += ["## 사람 유사도 v3 (Layer 1, 사람 단위: 결과 C · 가치 V)", "",
              f"- 결과 범주 {len(t3.c_index)}개 · 가치 {P.get('v_level', '19')}칸 · w_C {P['w_cv'][0]} / w_V {P['w_cv'][1]} · 하한 λ {P['lam']}", "",
              "| P | Q | S_C | S_V | Sim |", "|---|---|---|---|---|"]
        for i, p in enumerate(persons):
            for q_ in persons[i + 1:]:
                s_c, s_v = t3.parts3(p, q_)
                L.append(f"| {p} | {q_} | {s_c:.2f} | {s_v:.2f} | {t3.sim(p, q_):.2f} |")
                srows.append([p, q_, "(v3 사람 단위)", "", round(s_v, 3), "", round(t3.sim(p, q_), 3), round(s_c, 3)])
        L.append("")
    tw = next((twins[c] for c in ["O2-HB", "O1"] if c in twins), None) or Twin(boxes, P, ts, "cat", hb_opts=hbo)
    L += ["## 사람 유사도 v2 (Layer 1, 분야별 — 비교용)", "", "| P | Q | 도메인 | S_A | S_V | 짝 수 | Sim |", "|---|---|---|---|---|---|---|"]
    for i, p in enumerate(persons):
        for q_ in persons[i + 1:]:
            for dom in sorted({b["domain"] for b in boxes}):
                s_a, s_v, npair = tw.parts(p, q_, dom)
                srows.append([p, q_, dom, round(s_a, 3), round(s_v, 3), npair, round(tw.sim(p, q_, dom), 3), ""])
                L.append(f"| {p} | {q_} | {dom} | {s_a:.2f} | {s_v:.2f} | {npair} | {tw.sim(p, q_, dom):.2f} |")
    L += ["", "읽는 법: 조건부가 많으면 macro-F1이 정확도보다 낮게 나온다. 질의가 적은 칸(30 미만)은 수치를 해석하지 않는다."]
    open(os.path.join(d, "eval_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    write_jsonl(os.path.join(d, "predictions_t6.jsonl"), [r for c in conds for r in preds[c]])
    write_csv(os.path.join(d, "sim_t6.csv"), ["P", "Q", "도메인", "S_A", "S_V", "짝 수", "Sim", "S_C (v3)"], srows)
    if wrows:
        write_csv(os.path.join(d, "sens_w_t6.csv"), ["w_A", "w_V", "macro-F1 전체", "처음 보는 대상", "본인 근거 적음",
                                                      "커버리지", "답할 때 정확도", "평균 빌린 비중"], wrows)
    if hrows:
        write_csv(os.path.join(d, "hb_taste.csv"), ["사람", "속성 ID", "속성 이름", "의견 수 n", "본인 평균 e", "β̂ (HB)", "μ (전체)", "κ"], hrows)
    byq = {c: {r["mention_id"]: r for r in preds[c]} for c in conds}
    from assign import load_book
    cname = {c["id"]: c["name"] for cats in load_book(d)[0]["domains"].values() for c in cats}   # 범주 ID → 이름
    nm = lambda pi: ", ".join(f"{cname.get(k, k)} {v:.2f}" for k, v in pi.items())
    main_c = "O3" if "O3" in byq else "O2-HB"                                      # 자세히 적을 제안 조건 (v3 가 있으면 v3)
    write_csv(os.path.join(d, "eval_t6_rows.csv"),
              ["질의 ID", "사람", "질문", "대상", "종류", "도메인", "처음 보는 대상", "본인 경험 단계", "본인 근거", "정답"] + [f"{c} 예측" for c in conds]
              + [f"{main_c} 확신", f"{main_c} 빌린 비중", f"{main_c} 속성 투표(상위 3)", "정답 의견 꼬리표", "정답 의견 (범주 방향·감성)"],
              [[q["id"], q["holder"], q.get("question") or "", q["topic"], q["kind"], q["domain"], "예" if not q["seen"] else "",
                q["level"], q["own_ev"], q["gold"]] + [byq[c][q["id"]]["pred"] for c in conds]
               + ([byq[main_c][q["id"]]["confidence"], byq[main_c][q["id"]]["borrowed"], nm(byq[main_c][q["id"]]["pi"])] if main_c in byq else ["", "", ""])
               + [" | ".join(o["tag"] for o in q.get("opinions") or []),
                  " | ".join(f"{cname.get(o['cat'], '미배정')}{({1: '+', -1: '−'}.get(o['dir'], ''))}·{({1: '긍정', -1: '부정', 0: '중립'}[o['sentiment']])}"
                             for o in q.get("opinions") or [])] for q in qs])
    print("\n".join(L[:6]))
    print("\n".join(table(res, conds)))
    print(f"→ {os.path.join(d, 'eval_t6.md')}")


if __name__ == "__main__":
    main()
