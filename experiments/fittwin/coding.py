"""평가 1(구조화 정확도)용 사람 코딩 — 표본 뽑기, 블라인드 코딩 양식 만들기, 채운 양식 읽기, 채점.

report.py 가 불러 씁니다. 직접 실행하지 않습니다.

흐름
  1) sample_utterances  Train 기간 비협찬 발화를 사람별로 같은 수씩 무작위로 뽑음 (입장이 없는 발화도 섞임)
  2) write_blind_form   코더용 엑셀: 발화 원문만 보이고 모델 결과는 없음 (모델 답에 끌려가지 않게)
  3) read_form          코더가 채운 엑셀 → {발화 ID: [입장 ...]}
  4) score              모델 입장 ↔ 정답 입장을 발화 안에서 짝지어 채점
       - 입장 찾기  P / R / F1 (대상이 비슷하면 같은 입장으로 짝지음)
       - 엄격       짝지은 입장의 찬반·A 꼬리표·C 꼬리표·V가 글자까지 같음
       - 클래스     찬반·A 클래스·C 클래스·V가 같음 (꼬리표 표현은 달라도 됨)
       - 칸별       짝지은 입장에서 찬반·A·C·V 각각 맞힌 비율
       - 어려운 사례  정답 입장이 2개 이상이거나, 코더가 '어려움'을 표시한 발화만
  5) kappa              코더 두 명의 칸별 일치도 (Cohen's κ)
"""
import random
from collections import Counter
import numpy as np

SLOTS_PER_UTT = 3                                                    # 발화 하나에 적을 수 있는 입장 수
POLS = ["찬성", "조건부", "반대"]
V_EVID = ["직접 진술", "추론"]
HARD = ["", "입장 여러 개", "부정·반대말", "자막 오류", "이유가 떨어져 있음", "기타"]
FORM_COLS = ["발화 ID", "사람", "질문", "발화 원문", "입장 번호", "대상", "찬반", "A 꼬리표", "A 클래스",
             "C 꼬리표", "C 클래스", "V (Schwartz)", "V 근거", "어려운 사례", "메모"]


# ---------------- 1) 표본 ----------------
def sample_utterances(recs, per_person, seed=0):
    """사람별로 per_person개씩 무작위 (재현 가능). recs = extract.jsonl 레코드."""
    r = random.Random(seed)
    by = {}
    for x in recs:
        by.setdefault(x["person"], []).append(x)
    out = []
    for p in sorted(by):
        xs = sorted(by[p], key=lambda x: x["utt_id"])                 # 순서 고정 후 섞기
        r.shuffle(xs)
        out += xs[:per_person]
    return out


# ---------------- 2) 블라인드 양식 ----------------
def write_blind_form(path, sample, a_labels, c_labels, schwartz):
    """코더용 엑셀. 시트: 읽는 법 / 예시 / 코딩 / 목록(드롭다운 원천)."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    F = Font(name="Arial", size=10)
    B = Font(name="Arial", size=10, bold=True)
    HEAD = PatternFill("solid", fgColor="D9D9D9")
    FILL = PatternFill("solid", fgColor="FFF2CC")                     # 코더가 채울 칸 (연노랑)
    wb = Workbook()

    ws = wb.active
    ws.title = "읽는 법"
    guide = [
        "이 파일은 평가 1(A·C·V 분해 정확도)의 정답지를 만드는 코딩 양식입니다.",
        "모델 결과는 일부러 넣지 않았습니다. 모델 답을 보고 고치면 정확도가 부풀려지기 때문입니다.",
        "",
        "[채우는 곳] '코딩' 시트의 연노랑 칸만 채웁니다. 발화마다 3줄이 있고, 입장 하나당 한 줄입니다.",
        "  - 입장이 없으면 그 발화의 '대상' 칸을 모두 비워 둡니다.",
        "  - 입장이 4개 이상이면 '메모'에 적습니다.",
        "",
        "[입장] 한 사람이 어떤 대상(제품·브랜드·소비 방식 등)에 대해 찬성 / 조건부 / 반대를 밝힌 것",
        "[A 특징] 그 대상이 어떤 것이라고 보나 — 대상의 성질 (예: 한철이다, 손이 많이 간다)",
        "[C 결과] 그래서 본인에게 무엇이 생기나 (예: 쓸모가 금방 끝난다) — 가치 이름을 쓰지 않음",
        "[V 가치] 그게 왜 중요한가 — Schwartz 칸 하나. 말하지 않았으면 비우고, 맥락상 분명하면 '추론'으로",
        "[꼬리표] 10자 안팎의 짧은 말. 원문 표현을 살려도 됨",
        "[클래스] '목록' 시트의 공유 클래스 중 같은 뜻을 고름. 맞는 것이 없으면 '(새 개념)'",
        "[어려운 사례] 입장이 여러 개, 부정·반대말, 자막 오류, 이유와 결론이 떨어져 있음 — 해당하면 고름",
        "",
        "다 채운 파일은 이름을 바꿔 저장한 뒤(예: coding_coder1.xlsx) report.py --coding-in 으로 넣습니다.",
    ]
    for i, t in enumerate(guide, 1):
        ws.cell(i, 1, t).font = B if t.startswith("[") or i == 1 else F
    ws.column_dimensions["A"].width = 110

    ex = wb.create_sheet("예시")
    for j, h in enumerate(FORM_COLS, 1):
        c = ex.cell(1, j, h); c.font = B; c.fill = HEAD
    ex_row = ["P01-U001", "P01", "", "유행하는 옷은 안 사요. 한철 지나면 못 입거든요.", 1, "유행하는 옷", "반대",
              "한철이다", a_labels[0] if a_labels else "(새 개념)", "못 입는다", c_labels[0] if c_labels else "(새 개념)",
              "", "", "", "V는 말하지 않아서 비움"]
    for j, v in enumerate(ex_row, 1):
        ex.cell(2, j, v).font = F

    ws = wb.create_sheet("코딩")
    for j, h in enumerate(FORM_COLS, 1):
        c = ws.cell(1, j, h); c.font = B; c.fill = HEAD
    row = 2
    for x in sample:
        for k in range(1, SLOTS_PER_UTT + 1):
            vals = [x["utt_id"], x["person"], x.get("question") or "", x["text"], k]
            for j, v in enumerate(vals, 1):
                c = ws.cell(row, j, v); c.font = F; c.alignment = Alignment(wrap_text=(j == 4), vertical="top")
            for j in range(6, len(FORM_COLS) + 1):
                c = ws.cell(row, j); c.fill = FILL; c.font = F
            row += 1
    last = row - 1
    widths = [12, 6, 24, 60, 6, 16, 8, 16, 16, 16, 16, 12, 10, 14, 24]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    ws.freeze_panes = "F2"

    lst = wb.create_sheet("목록")
    cols = {"A": ["A 클래스"] + a_labels + ["(새 개념)"], "B": ["C 클래스"] + c_labels + ["(새 개념)"],
            "C": ["Schwartz"] + list(schwartz), "D": ["찬반"] + POLS, "E": ["V 근거"] + V_EVID, "F": ["어려운 사례"] + HARD[1:]}
    for col, vals in cols.items():
        for i, v in enumerate(vals, 1):
            lst[f"{col}{i}"] = v
            lst[f"{col}{i}"].font = B if i == 1 else F
        lst.column_dimensions[col].width = 22

    def dv(src_col, n, target):                                      # 드롭다운: '목록' 시트의 열을 원천으로
        d = DataValidation(type="list", formula1=f"='목록'!${src_col}$2:${src_col}${n}", allow_blank=True)
        d.add(f"{target}2:{target}{last}")
        ws.add_data_validation(d)
    dv("D", len(cols["D"]), "G")                                      # 찬반
    dv("A", len(cols["A"]), "I")                                      # A 클래스
    dv("B", len(cols["B"]), "K")                                      # C 클래스
    dv("C", len(cols["C"]), "L")                                      # V
    dv("E", len(cols["E"]), "M")                                      # V 근거
    dv("F", len(cols["F"]), "N")                                      # 어려운 사례
    wb.save(path)


# ---------------- 3) 채운 양식 읽기 ----------------
def _s(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def read_form(path):
    """채운 코딩 엑셀 → ({발화 ID: [입장]}, {발화 ID: 어려운 사례 표시 집합}). 대상이 빈 줄은 입장이 아님."""
    import pandas as pd
    df = pd.read_excel(path, sheet_name="코딩", dtype=str)
    gold, hard = {}, {}
    for _, r in df.iterrows():
        u = _s(r.get("발화 ID"))
        if not u:
            continue
        gold.setdefault(u, [])
        if _s(r.get("어려운 사례")):
            hard.setdefault(u, set()).add(_s(r.get("어려운 사례")))
        if not _s(r.get("대상")):
            continue
        gold[u].append({"topic": _s(r.get("대상")), "polarity": _s(r.get("찬반")),
                        "A_tag": _s(r.get("A 꼬리표")), "A": _s(r.get("A 클래스")),
                        "C_tag": _s(r.get("C 꼬리표")), "C": _s(r.get("C 클래스")),
                        "V": _s(r.get("V (Schwartz)")), "V_evid": _s(r.get("V 근거"))})
    return gold, hard


# ---------------- 4) 채점 ----------------
def _bigrams(t):
    t = "".join(t.split())
    return {t[i:i + 2] for i in range(len(t) - 1)} or {t}


def topic_sim(a, b):
    """대상 이름의 문자 2-gram 자카드 (예: '유행하는 옷' vs '유행 옷' → 높음)."""
    A, B = _bigrams(a), _bigrams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def match(model, gold, thr=0.3):
    """발화 하나 안에서 모델 입장 ↔ 정답 입장 짝짓기 (대상 유사도가 큰 쌍부터, 문턱 이상만)."""
    pairs = sorted(((topic_sim(m["topic"], g["topic"]), i, j) for i, m in enumerate(model) for j, g in enumerate(gold)),
                   reverse=True)
    used_m, used_g, out = set(), set(), []
    for s, i, j in pairs:
        if s < thr or i in used_m or j in used_g:
            continue
        used_m.add(i); used_g.add(j); out.append((model[i], gold[j]))
    return out


def norm(t):
    return "".join((t or "").split())                                 # 공백 차이는 무시


def score(model_by_utt, gold_by_utt, hard_by_utt=None, utts=None):
    """모델 입장 {발화: [입장]} vs 정답 {발화: [입장]} → 지표 사전. 입장 사전 키: topic, polarity, A_tag, A, C_tag, C, V."""
    utts = utts if utts is not None else sorted(gold_by_utt)
    n_m = n_g = tp = strict = klass = 0
    slot = Counter()
    for u in utts:
        m, g = model_by_utt.get(u, []), gold_by_utt.get(u, [])
        n_m += len(m); n_g += len(g)
        for a, b in match(m, g):
            tp += 1
            ok = {"찬반": a["polarity"] == b["polarity"], "A": norm(a["A"]) == norm(b["A"]),
                  "C": norm(a["C"]) == norm(b["C"]), "V": norm(a["V"]) == norm(b["V"])}
            for k, v in ok.items():
                slot[k] += v
            if ok["찬반"] and norm(a["A_tag"]) == norm(b["A_tag"]) and norm(a["C_tag"]) == norm(b["C_tag"]) and ok["V"]:
                strict += 1
            if all(ok.values()):
                klass += 1
    f1 = lambda x: 2 * x / (n_m + n_g) if (n_m + n_g) else 0.0       # 짝 수 기준 F1 = 2·맞음 / (모델 수 + 정답 수)
    return {"utts": len(utts), "model": n_m, "gold": n_g, "matched": tp,
            "P": tp / n_m if n_m else 0.0, "R": tp / n_g if n_g else 0.0, "F1": f1(tp),
            "strict_F1": f1(strict), "class_F1": f1(klass),
            "slot_acc": {k: slot[k] / tp if tp else 0.0 for k in ["찬반", "A", "C", "V"]}}


def hard_utts(gold_by_utt, hard_by_utt):
    """어려운 사례: 정답 입장 2개 이상 또는 코더 표시가 있는 발화."""
    return sorted(u for u in gold_by_utt if len(gold_by_utt[u]) >= 2 or (hard_by_utt or {}).get(u))


# ---------------- 5) 코더 간 일치도 ----------------
def cohen_kappa(a, b):
    """두 코더의 같은 항목 라벨 목록 → κ. 우연 일치를 뺀 일치도 (1 완전 일치, 0 우연 수준)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n                        # 실제 일치율
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)      # 우연 일치율
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def coder_agreement(g1, g2):
    """코더 1·2 → 입장 찾기 F1(서로를 정답으로) + 짝지은 입장의 칸별 κ."""
    utts = sorted(set(g1) & set(g2))
    s = score(g1, g2, utts=utts)
    lab = {k: ([], []) for k in ["찬반", "A", "C", "V"]}
    for u in utts:
        for a, b in match(g1.get(u, []), g2.get(u, [])):
            for k, key in [("찬반", "polarity"), ("A", "A"), ("C", "C"), ("V", "V")]:
                lab[k][0].append(norm(a[key]) or "(빈칸)"); lab[k][1].append(norm(b[key]) or "(빈칸)")
    return {"stance_F1": s["F1"], "pairs": s["matched"], "kappa": {k: cohen_kappa(*v) for k, v in lab.items()}}
