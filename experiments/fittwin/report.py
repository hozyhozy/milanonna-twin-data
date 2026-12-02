#!/usr/bin/env python3
"""퍼포먼스 리포트 만들기 — 리포트 문서(report.md) + 교수님용 엑셀(report.xlsx) + 코딩 양식(coding_blind.xlsx).

python3 experiments/fittwin/report.py --run mock                                   # 처음: 코딩 양식 생성 + 리포트(평가 1은 빈칸)
python3 experiments/fittwin/report.py --run real --coding-in c1.xlsx,c2.xlsx       # 코더 둘이 채운 뒤: κ + 정확도
python3 experiments/fittwin/report.py --run real --coding-in c1.xlsx,c2.xlsx --gold agreed.xlsx   # 합의본을 정답으로

두 질문에 답하는 구성
  Q1 구조화가 얼마나 정확한가 (평가 1)
     - 사람 코딩(블라인드)과 모델 입장 상자를 발화 안에서 짝지어 채점: 입장 찾기 P/R/F1, 엄격 F1, 클래스 F1, 칸별 정확도,
       어려운 사례 F1, 코더 간 κ
  Q2 새 브랜드에서 다른 사람의 인식을 빌려 더 잘 답했나 (평가 2)
     - 조건 비교: 최다범주·G3·B0·B1·O1·O1-list·O1-noborrow·O1-Vonly·O1-pol
       핵심 비교: O1(인식만 빌림) vs O1-noborrow(빌리지 않음) vs O1-pol(찬반까지 빌림, 대조군)
     - 빌림 추적: Holdout 언급마다 누구의 어떤 상자가 몇 표로 무엇을 빌려 줬고, 본인 규칙으로 어떻게 답했는지
     - 빌림 효과: 다른 사람 표 비중 / 빌려 준 사람의 유사도 수준별로 세 조건 비교, 문항별 승패

입력: 같은 run 폴더의 extract.jsonl, classes.json, graph.json, brand_map.json, params.json, predictions_*.jsonl
      (run_all.py 로 baseline·infer 까지 돌린 뒤 실행)
출력: report.md, report.xlsx, coding_blind.xlsx (+ coding_sample.json: 표본 발화 ID, 다시 실행해도 같은 표본)
"""
import argparse, os, glob
from collections import Counter
import numpy as np
from ftcommon import (run_dir, read_json, read_jsonl, write_json, data_dir, load_corpus, load_params, split_of)
from common import SCHWARTZ
from metrics import summarize, paired_bootstrap
from infer import Twin, relevance
from brand_map import feature_signs
import coding as CD

ORDER = ["최다범주", "G3", "B0", "B1", "O1", "O1-list", "O1-noborrow", "O1-Vonly", "O1-pol"]
DESC = {"최다범주": "항상 지지 (바닥선)", "G3": "실명만, 자료 없음", "B0": "가명 + 소개", "B1": "가명 + 원문 발췌",
        "O1": "MECOL 전체 (인식만 빌림)", "O1-list": "사슬 연결 제거", "O1-noborrow": "빌리지 않음 (투표 제거)",
        "O1-Vonly": "가치만", "O1-pol": "찬반까지 빌림 (대조군)"}


def level(x, hi, lo):
    return "높음" if x >= hi else "낮음" if x < lo else "중간"


# ---------------- Q1: 구조화 정확도 ----------------
def model_stances(graph, classes):
    """graph.json 상자 → {발화 ID: [입장]} (클래스는 대표 이름으로 — 코더가 고르는 목록과 같은 말)."""
    lab = {c["id"]: c["label"] for k in ("A", "C") for c in classes[k]}
    out = {}
    for b in graph["boxes"]:
        for u in b["evidence"]:
            out.setdefault(u, []).append({"topic": b["topic"], "polarity": b["polarity"] or "",
                                          "A_tag": b["A_tag"] or "", "A": lab.get(b["A"], "") if b["A"] else "",
                                          "C_tag": b["C_tag"] or "", "C": lab.get(b["C"], "") if b["C"] else "",
                                          "V": (b["V"] or [""])[0], "box": b["id"]})
    return out


def q1(a, d, recs, graph, classes):
    """코딩 양식을 만들고(없으면), 채운 양식이 있으면 채점. 반환: (결과 사전 또는 None, 표본, 비교 행)."""
    samp_p = os.path.join(d, "coding_sample.json")
    if os.path.exists(samp_p) and not a.new_form:
        ids = set(read_json(samp_p))
        sample = [r for r in recs if r["utt_id"] in ids]                       # 예전 표본 그대로
    else:
        sample = CD.sample_utterances(recs, a.per_person, a.seed)
        write_json(samp_p, [r["utt_id"] for r in sample])
    form_p = os.path.join(d, "coding_blind.xlsx")
    if not os.path.exists(form_p) or a.new_form:
        shared = lambda k: [c["label"] for c in classes[k] if c["status"] == "클래스"]
        CD.write_blind_form(form_p, sample, shared("A"), shared("C"), list(SCHWARTZ))
    model = model_stances(graph, classes)
    if not a.coding_in:
        return None, sample, model
    files = [f.strip() for f in a.coding_in.split(",") if f.strip()]
    forms = [CD.read_form(f) for f in files]
    gold, hard = CD.read_form(a.gold) if a.gold else forms[0]                   # 합의본이 없으면 코더 1을 정답으로
    utts = sorted(gold)
    res = {"gold_from": os.path.basename(a.gold or files[0]), "all": CD.score(model, gold, hard, utts)}
    hu = CD.hard_utts(gold, hard)
    res["hard"] = CD.score(model, gold, hard, hu) if hu else None
    res["hard_types"] = Counter(t for u in hu for t in (hard.get(u) or {"입장 여러 개"}))
    res["agree"] = CD.coder_agreement(forms[0][0], forms[1][0]) if len(forms) >= 2 else None
    res["gold"] = gold
    return res, sample, model


# ---------------- Q2: 빌림 추적 ----------------
def q2(a, d, persons, brands, mentions, graph, classes, bmap):
    hold = [m for m in mentions if split_of(m["date"]) == "Holdout" and not m.get("sponsored")]
    gold = {m["mention_id"]: m["polarity"] for m in hold}
    preds = {}
    for p in glob.glob(os.path.join(d, "predictions_*.jsonl")):
        rows = [r for r in read_jsonl(p) if r["mention_id"] in gold]
        if rows:
            preds[rows[0]["cond"]] = {r["mention_id"]: r for r in rows}
    conds = [c for c in ORDER if c in preds] + [c for c in preds if c not in ORDER]
    P = load_params(a.run)
    twin = Twin(graph, classes, P)
    lab = {c["id"]: c["label"] for k in ("A", "C") for c in classes[k]}
    ids = list(bmap)
    R = relevance(twin, [bmap[i] for i in ids])
    rel = {bid: R[i] for i, bid in enumerate(ids)}
    nbox = Counter((b["holder"], b["A"]) for b in graph["boxes"] if b["A"])     # 사람 × 특징별 본인 상자 수
    trace = []
    for m in hold:
        p, bid = m["person"], m["brand_id"]
        if p not in twin.bp:
            continue
        vl = [v for v in twin.vote_list(p, rel[bid], P["k"]) if v[3] > 0]
        tot = sum(v[3] for v in vl)
        own_w = sum(v[3] for v in vl if v[0]["holder"] == p)
        oth = [v for v in vl if v[0]["holder"] != p]
        oth_w = sum(v[3] for v in oth)
        lend_sim = sum(v[2] * v[3] for v in oth) / oth_w if oth_w else None   # 빌려 준 사람의 (표 무게 가중) 유사도
        o1 = preds.get("O1", {}).get(m["mention_id"], {})
        bh = twin.bh(p)
        sgn = feature_signs(bmap[bid])                                         # 브랜드가 반대를 내세운 특징은 −1
        feats = [f"{lab.get(c, c)}{'(반대)' if s < 0 else ''}" for c, s in zip(bmap[bid]["feature_classes"], bmap[bid].get("feature_signs", [])) if c]
        trace.append({
            "mention_id": m["mention_id"], "person": p, "brand_id": bid, "brand_text": brands[bid]["text"],
            "brand_feats": ", ".join(feats), "date": m["date"],
            "votes": " | ".join(f"{v[0]['holder']}·{lab.get(v[0]['A'], v[0]['A'])}·관련 {v[1]:.2f}·유사 {v[2]:.2f}·무게 {v[3]:.2f}"
                                for v in sorted(vl, key=lambda v: -v[3])[:5]),
            "own_share": own_w / tot if tot else 0.0, "other_share": oth_w / tot if tot else 0.0, "lend_sim": lend_sim,
            "pi": ", ".join(f"{lab.get(k, k)} {v:.0%}" for k, v in (o1.get("pi") or {}).items()),
            "own_rules": ", ".join(f"{lab.get(k, k)} {bh[k]:+.2f} (n={nbox[(p, k)]})" + (" ×(−1) 브랜드가 반대를 내세움" if sgn.get(k, 1) < 0 else "")
                                   for k in (o1.get("pi") or {}) if k in bh) or "(없음)",
            "U": o1.get("U"), "c": o1.get("c"), "confidence": o1.get("confidence"), "evidence": ", ".join(o1.get("evidence") or []),
            "preds": {c: preds[c].get(m["mention_id"], {}).get("pred", "") for c in conds}, "gold": gold[m["mention_id"]],
        })
    return trace, preds, gold, conds


def borrow_effect(trace):
    """빌림 효과 표: 다른 사람 표 비중·빌려 준 사람 유사도를 각각 3등분(하위·중위·상위 ⅓)해 O1 / O1-noborrow / O1-pol 정확도.
    고정 문턱 대신 자료의 3등분을 쓰는 이유: 사람 수·자료 양에 따라 값의 범위가 달라 고정 문턱이면 한 칸에 몰림."""
    rows = []
    for name, key in [("다른 사람 표 비중", "other_share"), ("빌려 준 사람의 유사도", "lend_sim")]:
        ts_all = [t for t in trace if t[key] is not None]
        if not ts_all:
            continue
        v = np.array([t[key] for t in ts_all])
        q1_, q2_ = np.quantile(v, [1 / 3, 2 / 3])
        groups = [("하위 ⅓", lambda x: x <= q1_), ("중위 ⅓", lambda x: q1_ < x <= q2_), ("상위 ⅓", lambda x: x > q2_)]
        for g, f in groups:
            ts = [t for t in ts_all if f(t[key])]
            if not ts:
                continue
            rng = f"{min(t[key] for t in ts):.2f}–{max(t[key] for t in ts):.2f}"
            acc = lambda c: float(np.mean([t["preds"].get(c) == t["gold"] for t in ts])) if c in ts[0]["preds"] else None
            rows.append([name, f"{g} ({rng})", len(ts), acc("O1"), acc("O1-noborrow"), acc("O1-pol")])
        none = [t for t in trace if t[key] is None]
        if none:
            acc = lambda c: float(np.mean([t["preds"].get(c) == t["gold"] for t in none])) if c in none[0]["preds"] else None
            rows.append([name, "빌림 없음", len(none), acc("O1"), acc("O1-noborrow"), acc("O1-pol")])
    return rows


def win_tie_loss(trace, a_, b_):
    w = t_ = l = 0
    for t in trace:
        x, y = t["preds"].get(a_) == t["gold"], t["preds"].get(b_) == t["gold"]
        w += x and not y; l += y and not x; t_ += x == y
    return w, t_, l


# ---------------- 엑셀 ----------------
def write_xlsx(path, a, q1res, sample, model, trace, preds, gold, conds, eff, wtl, boot, summ, run_d, classes):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.comments import Comment
    F, B = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    HEAD, FILL = PatternFill("solid", fgColor="D9D9D9"), PatternFill("solid", fgColor="FFF2CC")
    wb = Workbook()

    def sheet(title, header, rows, widths=None, wrap=()):
        ws = wb.create_sheet(title)
        for j, h in enumerate(header, 1):
            c = ws.cell(1, j, h); c.font = B; c.fill = HEAD; c.alignment = Alignment(wrap_text=True, vertical="top")
        for i, r in enumerate(rows, 2):
            for j, v in enumerate(r, 1):
                c = ws.cell(i, j, v); c.font = F
                c.alignment = Alignment(wrap_text=(j in wrap), vertical="top")
        for j, w in enumerate(widths or [], 1):
            ws.column_dimensions[ws.cell(1, j).column_letter].width = w
        ws.freeze_panes = "A2"
        return ws

    ws = wb.active
    ws.title = "읽는 법"
    lines = [
        ("FitTwin 퍼포먼스 리포트 — 엑셀 자료", True),
        (f"run: {a.run} · Holdout 언급 {len(gold)}건 · 코딩 표본 {len(sample)}발화", False),
        ("", False),
        ("[요약] 조건별 정확도(수식)와 macro-F1(report.py 계산)", True),
        ("[Q1 구조화 정확도] 사람 코딩과 모델 입장 상자 비교 결과 (코딩 전이면 비어 있음)", True),
        ("[Q1 모델 추출 표본] 코딩 표본 발화에서 모델이 뽑은 입장·A·C·V — 교수님이 분해 결과를 직접 보시는 시트", True),
        ("[Q2 조건 비교] 평가 2 조건별 macro-F1·커버리지·확신별 정확도", True),
        ("[Q2 빌림 추적] Holdout 언급마다: 누구의 어떤 상자가 몇 표로 특징을 빌려 줬고(찬반은 안 빌림), 본인 규칙으로 어떻게 답했나", True),
        ("   · 표 = '사람·특징·관련성·사람 유사도·표 무게' (상위 5개) · 다른 사람 표 비중이 클수록 빌린 몫이 큼", False),
        ("   · O1 = 인식만 빌림, O1-noborrow = 빌리지 않음, O1-pol = 찬반까지 빌림(대조군) · 맞음 열은 수식(1=맞음)", False),
        ("[Q2 빌림 효과] 다른 사람 표 비중·빌려 준 사람 유사도 수준별 세 조건 정확도", True),
        ("[사람 유사도] S_AC(공유 이유) · S_V(가치) · Sim", True),
        ("[꼬리표 코드북] 공유 클래스(2명 이상)와 대기 꼬리표", True),
        ("[브랜드 연결] 브랜드 꼬리표가 어느 클래스에 같음/반대로 붙었는지 — '사람 검수' 열(연노랑)에 맞음/틀림 기록", True),
        ("", False),
        ("숫자 중 수식이 아닌 값(macro-F1, κ, 구간 등)은 report.py(metrics.py, coding.py)가 계산한 값입니다.", False),
        ("Claude가 정한 기준값(문턱 등)은 각 시트 머리글 메모에 적었습니다.", False),
    ]
    for i, (t, b) in enumerate(lines, 1):
        ws.cell(i, 1, t).font = B if b else F
    ws.column_dimensions["A"].width = 120

    # Q2 빌림 추적 (수식 열 포함)
    hdr = ["언급 ID", "사람", "브랜드", "브랜드 문구", "브랜드 특징 (클래스)", "투표 상위 5 (사람·특징·관련·유사·무게)",
           "본인 표 비중", "다른 사람 표 비중", "빌려 준 사람 유사도", "특징 분포 π", "본인 규칙 β̂", "U", "c", "확신", "근거 상자"] + \
          [f"예측 {c}" for c in conds] + ["정답"]
    rows = [[t["mention_id"], t["person"], t["brand_id"], t["brand_text"], t["brand_feats"], t["votes"],
             round(t["own_share"], 3), round(t["other_share"], 3), None if t["lend_sim"] is None else round(t["lend_sim"], 3),
             t["pi"], t["own_rules"], t["U"], t["c"], t["confidence"], t["evidence"]] + [t["preds"][c] for c in conds] + [t["gold"]]
            for t in trace]
    ws = sheet("Q2 빌림 추적", hdr, rows, [9, 6, 7, 30, 20, 60, 8, 8, 8, 24, 30, 7, 6, 6, 18] + [9] * len(conds) + [7], wrap=(4, 6, 11))
    gcol = ws.cell(1, len(hdr)).column_letter                         # 정답 열
    first_pred = 16
    extra = ["O1 맞음", "O1-noborrow 맞음", "O1-pol 맞음", "O1 − noborrow", "O1 − pol"]
    base = len(hdr)
    for j, h in enumerate(extra, 1):
        c = ws.cell(1, base + j, h); c.font = B; c.fill = HEAD
    pc = {c: ws.cell(1, first_pred + i).column_letter for i, c in enumerate(conds)}
    n = len(rows)
    for i in range(2, n + 2):
        for j, cname in enumerate(["O1", "O1-noborrow", "O1-pol"], 1):
            col = pc.get(cname)
            ws.cell(i, base + j, f'=IF({col}{i}={gcol}{i},1,0)' if col else "").font = F
        L = lambda k: ws.cell(1, base + k).column_letter
        ws.cell(i, base + 4, f"={L(1)}{i}-{L(2)}{i}").font = F
        ws.cell(i, base + 5, f"={L(1)}{i}-{L(3)}{i}").font = F
    ws.cell(1, base + 4).comment = Comment("+1 = 빌려서 맞힘, −1 = 빌려서 틀림, 0 = 같음", "report.py")
    ws.cell(1, 9).comment = Comment("다른 사람 상자들의 사람 유사도를 표 무게로 평균 (빌림 효과 시트에서 3등분)", "report.py")

    # 요약 (수식: 빌림 추적 시트를 참조)
    ws2 = wb.create_sheet("요약", 1)
    ws2["A1"], ws2["B1"], ws2["C1"], ws2["D1"] = "조건", "설명", "정확도 (수식)", "macro-F1 (report.py)"
    for c in "ABCD":
        ws2[f"{c}1"].font = B; ws2[f"{c}1"].fill = HEAD
    for i, c in enumerate(conds, 2):
        ws2.cell(i, 1, c).font = F
        ws2.cell(i, 2, DESC.get(c, "")).font = F
        col = pc[c]
        cell = ws2.cell(i, 3, f"=IFERROR(SUMPRODUCT(--('Q2 빌림 추적'!{col}2:{col}{n + 1}='Q2 빌림 추적'!{gcol}2:{gcol}{n + 1}))/{max(n, 1)},0)")
        cell.font = F; cell.number_format = "0.0%"
        mf = ws2.cell(i, 4, round(summ[c]["macro_f1_all"], 4)); mf.font = F; mf.number_format = "0.000"
    r0 = len(conds) + 3
    ws2.cell(r0, 1, "O1 vs O1-noborrow (빌려서 맞힘 / 빌려서 틀림)").font = B
    ws2.cell(r0, 3, f"=COUNTIF('Q2 빌림 추적'!{ws.cell(1, base + 4).column_letter}2:{ws.cell(1, base + 4).column_letter}{n + 1},1)").font = F
    ws2.cell(r0, 4, f"=COUNTIF('Q2 빌림 추적'!{ws.cell(1, base + 4).column_letter}2:{ws.cell(1, base + 4).column_letter}{n + 1},-1)").font = F
    ws2.cell(r0, 2, "C = 빌려서 맞힘 수, D = 빌려서 틀림 수").font = F
    ws2.cell(r0 + 1, 1, "O1 vs O1-pol (인식만 / 찬반까지)").font = B
    ws2.cell(r0 + 1, 3, f"=COUNTIF('Q2 빌림 추적'!{ws.cell(1, base + 5).column_letter}2:{ws.cell(1, base + 5).column_letter}{n + 1},1)").font = F
    ws2.cell(r0 + 1, 4, f"=COUNTIF('Q2 빌림 추적'!{ws.cell(1, base + 5).column_letter}2:{ws.cell(1, base + 5).column_letter}{n + 1},-1)").font = F
    ws2.cell(r0 + 1, 2, "C = O1만 맞힘 수, D = O1-pol만 맞힘 수").font = F
    for c, w in zip("ABCD", [34, 30, 18, 20]):
        ws2.column_dimensions[c].width = w

    # Q2 조건 비교
    rows = []
    for c in conds:
        s = summ[c]
        bc = s["acc_by_conf"]
        rows.append([c, DESC.get(c, ""), s["n"], round(s["macro_f1_all"], 4), round(s["coverage"], 4), round(s["acc_answered"], 4),
                     *[f"{bc[k][0]:.2f} (n={bc[k][1]})" if k in bc else "-" for k in ["답", "단서", "보류"]],
                     *(["{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot[c])] if boot.get(c) else ["-"])])
    sheet("Q2 조건 비교", ["조건", "설명", "n", "macro-F1", "커버리지", "답한 문항 정확도", "확신 답", "확신 단서", "확신 보류",
                         "O1 − 조건 macro-F1 [95% 구간]"], rows, [12, 26, 6, 10, 10, 12, 14, 14, 14, 28])
    sheet("Q2 빌림 효과", ["구분", "수준", "n", "O1 정확도", "O1-noborrow 정확도", "O1-pol 정확도"],
          [[r[0], r[1], r[2]] + [None if x is None else round(x, 3) for x in r[3:]] for r in eff], [22, 12, 6, 12, 18, 14])

    # Q1
    if q1res:
        al, hd, ag = q1res["all"], q1res["hard"], q1res["agree"]
        rows = [["정답 기준", q1res["gold_from"], ""], ["발화 수", al["utts"], ""], ["정답 입장 / 모델 입장 / 짝", f"{al['gold']} / {al['model']} / {al['matched']}", ""],
                ["입장 찾기 P / R / F1", f"{al['P']:.3f} / {al['R']:.3f} / {al['F1']:.3f}", "대상 이름이 비슷하면(2-gram 자카드 ≥ 0.3) 같은 입장으로 짝지음"],
                ["엄격 F1", round(al["strict_F1"], 3), "찬반·A 꼬리표·C 꼬리표·V가 글자까지 같음"],
                ["클래스 F1", round(al["class_F1"], 3), "찬반·A 클래스·C 클래스·V가 같음"]]
        rows += [[f"칸별 정확도 — {k}", round(v, 3), "짝지은 입장 중 맞힌 비율"] for k, v in al["slot_acc"].items()]
        if hd:
            rows += [["어려운 사례 발화 수", hd["utts"], ", ".join(f"{k} {v}" for k, v in q1res["hard_types"].items())],
                     ["어려운 사례 입장 F1 / 클래스 F1", f"{hd['F1']:.3f} / {hd['class_F1']:.3f}", ""]]
        if ag:
            rows += [["코더 간 입장 찾기 F1", round(ag["stance_F1"], 3), f"짝 {ag['pairs']}개"]]
            rows += [[f"코더 간 κ — {k}", None if v != v else round(v, 3), "0.7 이상이면 정답지를 믿을 만함"] for k, v in ag["kappa"].items()]
        sheet("Q1 구조화 정확도", ["지표", "값", "설명"], rows, [30, 22, 60])
    else:
        sheet("Q1 구조화 정확도", ["지표", "값", "설명"],
              [["(코딩 전)", "", "coding_blind.xlsx 를 코더 두 명이 채운 뒤 report.py --coding-in 으로 다시 실행하면 채워집니다."]], [30, 22, 80])

    mrows = []
    for x in sample:
        st = model.get(x["utt_id"], [])
        if not st:
            mrows.append([x["utt_id"], x["person"], x["text"], "(입장 없음)", "", "", "", "", "", "", "", ""])
        for s in st:
            mrows.append([x["utt_id"], x["person"], x["text"], s["topic"], s["polarity"], s["A_tag"], s["A"], s["C_tag"], s["C"], s["V"], s["box"], ""])
    ws = sheet("Q1 모델 추출 표본", ["발화 ID", "사람", "발화 원문", "대상", "찬반", "A 꼬리표", "A 클래스", "C 꼬리표", "C 클래스", "V", "상자", "검토 메모"],
               mrows, [10, 6, 60, 16, 8, 16, 14, 16, 14, 10, 10, 30], wrap=(3,))
    for i in range(2, len(mrows) + 2):
        ws.cell(i, 12).fill = FILL

    sim_p = os.path.join(run_d, "sim_persons.csv")
    if os.path.exists(sim_p):
        import csv
        rr = list(csv.reader(open(sim_p, encoding="utf-8-sig")))
        sheet("사람 유사도", rr[0], [[float(x) if x.replace(".", "", 1).isdigit() else x for x in r] for r in rr[1:]], [8, 8, 10, 10, 10])
    sheet("꼬리표 코드북", ["칸", "클래스 ID", "대표 이름", "정의", "묶인 꼬리표", "사용 횟수", "사람 수", "상태"],
          [[k, c["id"], c["label"], c["definition"], " | ".join(c["members"]), c["n"], len(c["persons"]), c["status"]]
           for k in ("A", "C") for c in classes[k]], [5, 9, 16, 30, 50, 8, 7, 7], wrap=(5,))
    bl_p = os.path.join(run_d, "brand_links.csv")
    if os.path.exists(bl_p):
        import csv
        rr = list(csv.reader(open(bl_p, encoding="utf-8-sig")))
        ws = sheet("브랜드 연결", rr[0] + ["사람 검수"], [r + [""] for r in rr[1:]], [7, 5, 18, 24, 9, 7, 40, 10])
        dv = DataValidation(type="list", formula1='"맞음,틀림,애매"', allow_blank=True)
        last = len(rr)
        dv.add(f"H2:H{max(last, 2)}")
        ws.add_data_validation(dv)
        for i in range(2, last + 1):
            ws.cell(i, 8).fill = FILL
    wb.save(path)


# ---------------- 리포트 문서 ----------------
def write_md(path, a, q1res, trace, conds, summ, eff, wtl, boot, n_hold):
    L = ["# FitTwin 퍼포먼스 리포트", "",
         f"run `{a.run}` · Holdout 비협찬 언급 {n_hold}건 · 자세한 행 단위 자료는 `report.xlsx`", "",
         "## 0. 요약", "",
         "| 질문 | 결과 | 판단 |", "|---|---|---|"]
    if q1res:
        L.append(f"| Q1 구조화가 정확한가 | 클래스 F1 {q1res['all']['class_F1']:.2f} · 입장 찾기 F1 {q1res['all']['F1']:.2f} | (기준과 비교해 적기) |")
    else:
        L.append("| Q1 구조화가 정확한가 | 코딩 전 | - |")
    if "O1" in summ and "O1-noborrow" in summ:
        L.append(f"| Q2 빌려서 더 잘 답했나 | O1 {summ['O1']['macro_f1_all']:.2f} vs 빌리지 않음 {summ['O1-noborrow']['macro_f1_all']:.2f}"
                 + (f" vs 찬반까지 빌림 {summ['O1-pol']['macro_f1_all']:.2f}" if "O1-pol" in summ else "") + " (macro-F1) | (기준과 비교해 적기) |")
    L += ["", "## 1. 자료", "", "(인플루언서 표, 자료 깔때기, 시점 분할 그림 — 수집 후 채움)", "",
          "## 2. Q1 — A·C·V 분해가 정확한가", ""]
    if q1res:
        al = q1res["all"]
        L += [f"정답 기준: `{q1res['gold_from']}` · 발화 {al['utts']}개 · 정답 입장 {al['gold']} / 모델 입장 {al['model']} / 짝 {al['matched']}", ""]
        if q1res["agree"]:
            ag = q1res["agree"]
            L += ["**코더 간 일치도 (정답지를 믿을 수 있나)**", "", "| 칸 | κ |", "|---|---|"]
            L += [f"| {k} | {v:.2f} |" for k, v in ag["kappa"].items() if v == v]
            L += [f"| 입장 찾기 F1 (코더 1 vs 2) | {ag['stance_F1']:.2f} |", ""]
        L += ["**정확도**", "", "| 범위 | 입장 찾기 P / R / F1 | 엄격 F1 | 클래스 F1 | 찬반 | A | C | V |", "|---|---|---|---|---|---|---|---|"]
        for name, s in [("전체", al), ("어려운 사례", q1res["hard"])]:
            if s:
                sa = s["slot_acc"]
                L.append(f"| {name} (발화 {s['utts']}) | {s['P']:.2f} / {s['R']:.2f} / {s['F1']:.2f} | {s['strict_F1']:.2f} | {s['class_F1']:.2f} | "
                         f"{sa['찬반']:.2f} | {sa['A']:.2f} | {sa['C']:.2f} | {sa['V']:.2f} |")
        L += ["", "- 엄격: 찬반·A·C 꼬리표·V가 글자까지 같음 / 클래스: 꼬리표 표현은 달라도 같은 클래스 / 칸별: 짝지은 입장에서 각 칸을 맞힌 비율",
              "- M0(스키마 없음)·M2(규칙만)와의 비교는 해당 추출을 따로 돌린 뒤 같은 방식으로 채점해 추가", ""]
    else:
        L += ["코딩 전입니다. `coding_blind.xlsx`를 코더 두 명이 따로 채운 뒤 `report.py --coding-in 코더1.xlsx,코더2.xlsx`로 다시 실행하면 채워집니다.",
              "모델이 뽑은 분해 결과는 `report.xlsx`의 'Q1 모델 추출 표본' 시트에서 바로 볼 수 있습니다.", ""]
    L += ["## 3. Q2 — 새 브랜드에서 다른 사람의 인식을 빌려 더 잘 답했나", "",
          "### 3-1. 조건 비교 (Holdout)", "",
          "| 조건 | 설명 | macro-F1 | 커버리지 | 답한 문항 정확도 | O1 − 조건 [95% 구간] |", "|---|---|---|---|---|---|"]
    for c in conds:
        s = summ[c]
        L.append(f"| {c} | {DESC.get(c, '')} | {s['macro_f1_all']:.3f} | {s['coverage']:.2f} | {s['acc_answered']:.3f} | "
                 + ("{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot[c]) if boot.get(c) else "-") + " |")
    L += ["", "핵심 비교: **O1(인식만 빌림) > O1-noborrow(빌리지 않음)** 이면 빌림이 도움이 된 것, **O1 > O1-pol(찬반까지 빌림)** 이면 \"찬반은 본인 것\"이라는 설계가 맞은 것.", "",
          "### 3-2. 문항별 승패", "", "| 비교 | O1이 맞힘·상대는 틀림 | 같음 | O1이 틀림·상대는 맞힘 |", "|---|---|---|---|"]
    for k, (w, t, l) in wtl.items():
        L.append(f"| O1 vs {k} | {w} | {t} | {l} |")
    L += ["", "### 3-3. 누구에게, 얼마나 빌렸을 때 도움이 됐나", "",
          "| 구분 | 수준 | n | O1 | O1-noborrow | O1-pol |", "|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else f"{x:.2f}"
    for r in eff:
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {fmt(r[3])} | {fmt(r[4])} | {fmt(r[5])} |")
    L += ["", "- 다른 사람 표 비중: 투표 상위 k개 상자의 표 무게 중 본인 아닌 사람 몫 — 자료를 3등분",
          "- 빌려 준 사람의 유사도: 다른 사람 상자들의 사람 유사도를 표 무게로 평균 — 3등분. 상위일수록 O1이 좋아야 Layer 1이 제 역할", "",
          "### 3-4. 빌림 추적 사례", ""]
    picks = [("빌려서 맞힘", lambda t: t["preds"].get("O1") == t["gold"] and t["preds"].get("O1-noborrow") != t["gold"]),
             ("찬반까지 빌리면 틀림", lambda t: t["preds"].get("O1") == t["gold"] and t["preds"].get("O1-pol") != t["gold"]),
             ("빌려서 틀림", lambda t: t["preds"].get("O1") != t["gold"] and t["preds"].get("O1-noborrow") == t["gold"])]
    for title, f in picks:
        ts = sorted([t for t in trace if f(t)], key=lambda t: -t["other_share"])[:1]
        for t in ts:
            L += [f"**[{title}] {t['mention_id']} · {t['person']} × {t['brand_id']}**", "",
                  f"- 브랜드 문구: {t['brand_text']}",
                  f"- 브랜드 특징: {t['brand_feats'] or '(연결 없음)'}",
                  f"- 투표 상위: {t['votes']}",
                  f"- 다른 사람 표 비중 {t['other_share']:.0%} · 빌려 준 사람 유사도 " + ("-" if t["lend_sim"] is None else f"{t['lend_sim']:.2f}"),
                  f"- 특징 분포 π: {t['pi']} → 본인 규칙: {t['own_rules']}",
                  f"- U {t['U']} · c {t['c']} · 확신 {t['confidence']} · 근거 {t['evidence']}",
                  "- 예측: " + " / ".join(f"{c} {t['preds'][c]}" for c in ["O1", "O1-noborrow", "O1-pol"] if c in t["preds"]) + f" · **정답 {t['gold']}**", ""]
    L += ["## 4. 한계와 다음 단계", "", "(작성)", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="")
    ap.add_argument("--per-person", type=int, default=25, help="코딩 표본: 사람당 발화 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-form", action="store_true", help="표본과 코딩 양식을 새로 만듦 (기존 것을 덮어씀)")
    ap.add_argument("--coding-in", default="", help="채운 코딩 엑셀 (쉼표로 2개면 코더 간 κ도 계산)")
    ap.add_argument("--gold", default="", help="합의본 코딩 엑셀 (없으면 --coding-in 첫 파일을 정답으로)")
    a = ap.parse_args()
    d = run_dir(a.run)
    persons, _, brands, mentions = load_corpus(data_dir(a.run, a.data))
    recs = read_jsonl(os.path.join(d, "extract.jsonl"))
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    bmap = read_json(os.path.join(d, "brand_map.json"))

    q1res, sample, model = q1(a, d, recs, graph, classes)
    trace, preds, gold, conds = q2(a, d, persons, brands, mentions, graph, classes, bmap)
    summ = {c: summarize(list(preds[c].values()), gold) for c in conds}
    boot = {c: paired_bootstrap(list(preds["O1"].values()), list(preds[c].values()), gold) for c in conds if c != "O1" and "O1" in preds}
    eff = borrow_effect(trace)
    wtl = {c: win_tie_loss(trace, "O1", c) for c in ["O1-noborrow", "O1-pol"] if c in conds}
    write_xlsx(os.path.join(d, "report.xlsx"), a, q1res, sample, model, trace, preds, gold, conds, eff, wtl, boot, summ, d, classes)
    write_md(os.path.join(d, "report.md"), a, q1res, trace, conds, summ, eff, wtl, boot, len(gold))
    print(f"리포트: {os.path.join(d, 'report.md')} · 엑셀: report.xlsx · 코딩 양식: coding_blind.xlsx (표본 {len(sample)}발화)"
          + ("" if q1res else " — 평가 1은 코딩 후 --coding-in 으로 다시 실행"))


if __name__ == "__main__":
    main()
