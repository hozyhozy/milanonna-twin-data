#!/usr/bin/env python3
"""사람 라벨링 양식 (중간 발표판) — 만들기와 채점. 양식은 runs/fittwin/<run>/labeling/ 에 생긴다 (로컬 전용).

python3 experiments/fittwin/forms.py --run mid                                  # 양식 2·3·4 만들기 (1은 codebook.py 가 만듦)
python3 experiments/fittwin/forms.py --run mid --score-assign 3_채운것.xlsx       # 속성 범주 배정 일치도 (LLM vs 사람)
python3 experiments/fittwin/forms.py --run mid --score-coding 4_코더1.xlsx,4_코더2.xlsx   # 추출 정확도 (+ 코더 간 κ)

양식
  1_코드북_검토.xlsx           (codebook.py)  범주마다 유지/수정/삭제/합치기 · 선행연구 대응         → codebook.py --apply
  2_Holdout_정답_확인.xlsx     T6 정답 확인: 이 대상에 대한 입장이 답에 있나 · 찬반 (모델 찬반은 숨김) → eval_t6.py --gold-check
  3_속성범주_배정_확인.xlsx    T4 배정 확인: 꼬리표마다 범주·방향을 사람이 고름 (모델 답은 숨김)      → --score-assign
  4_추출_코딩.xlsx             T1–T2 추출 확인: 발화 원문만 보고 입장·A·C·V를 적음 (기존 coding.py 양식) → --score-coding
모델 답은 양식에 넣지 않고 labeling/_key_*.json 에 따로 둔다 (사람이 모델 답에 끌려가지 않게).
"""
import argparse, os, random
from collections import Counter, defaultdict
from ftcommon import run_dir, read_jsonl, read_json, write_json, POL2STANCE
from graph import build, load_maps
from common import SCHWARTZ
import coding as CD

GUIDE_FONT = ("Arial", 10)


def _wb():
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    return Workbook(), Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), \
        PatternFill("solid", fgColor="D9D9D9"), PatternFill("solid", fgColor="FFF2CC"), Alignment


def _sheet(wb, title, cols, rows, fill_from, widths, F, B, HEAD, FILL, AL):
    """머리줄 + 행 + 사람이 채울 칸(연노랑) 시트."""
    ws = wb.create_sheet(title)
    for j, c in enumerate(cols, 1):
        x = ws.cell(1, j, c); x.font = B; x.fill = HEAD
    for i, r in enumerate(rows, 2):
        for j, v in enumerate(r, 1):
            x = ws.cell(i, j, v); x.font = F; x.alignment = AL(wrap_text=True, vertical="top")
        for j in range(fill_from, len(cols) + 1):
            ws.cell(i, j).fill = FILL
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    return ws


def _guide(wb, lines, F):
    ws = wb.active
    ws.title = "읽는 법"
    for i, t in enumerate(lines, 1):
        ws.cell(i, 1, t).font = F
    ws.column_dimensions["A"].width = 120


def _dv(ws, values, rng):
    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(rng)


# ---------------- 2) Holdout 정답 확인 ----------------
def form_gold(d, path, persons, classes, amap):
    recs = {r["utt_id"]: r for r in read_jsonl(os.path.join(d, "extract_holdout.jsonl")) if r["person"] in persons}
    qs = [b for b in build(list(recs.values()), classes, amap, prefix="HQ") if b["polarity"] in POL2STANCE]
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, [
        "T6 평가의 정답을 확인하는 양식입니다. 한 줄 = 질의 하나 = (사람, 대상).",
        "'답 원문'을 읽고 연노랑 칸을 채웁니다. 모델이 고른 찬반은 일부러 보여 주지 않습니다.",
        "  입장이 있나: 이 대상에 대해 본인이 좋다/싫다/조건부라는 입장을 말했으면 '예', 언급만 했거나 남의 말이면 '아니오'.",
        "  정답 찬반: 찬성 / 조건부 / 반대 중 하나 (입장이 '아니오'면 비워 둠).",
        "  대상 수정: 대상 이름이 틀렸으면 맞는 이름을 적습니다 (선택).",
        "두 사람이 따로 채우면 일치도를 낼 수 있습니다. 한 사람만 채워도 eval_t6.py --gold-check 로 반영됩니다.",
    ], F)
    rows = [[q["id"], q["holder"], q.get("question") or "", recs[q["evidence"][0]]["text"], q["topic"], q["kind"], q["domain"]]
            for q in qs]
    ws = _sheet(wb, "확인", ["질의 ID", "사람", "질문", "답 원문", "대상", "종류", "도메인", "입장이 있나", "정답 찬반", "대상 수정", "메모"],
                rows, 8, [9, 6, 28, 60, 14, 10, 10, 10, 10, 14, 20], F, B, HEAD, FILL, AL)
    n = len(rows) + 1
    _dv(ws, ["예", "아니오"], f"H2:H{max(n, 2)}")
    _dv(ws, ["찬성", "조건부", "반대"], f"I2:I{max(n, 2)}")
    wb.save(path)
    write_json(os.path.join(os.path.dirname(path), "_key_gold.json"), {q["id"]: q["polarity"] for q in qs})
    return len(rows)


# ---------------- 3) 속성 범주 배정 확인 ----------------
def form_assign(d, path, persons, n, seed):
    from assign import load_book, allowed
    book, _ = load_book(d)
    am = read_json(os.path.join(d, "assign.json"))["map"]
    graph = read_json(os.path.join(d, "graph.json"))
    seen, pool = set(), defaultdict(list)
    for b in graph["boxes"]:
        if b["holder"] in persons and b.get("A_tag") and (b["domain"], b["A_tag"]) not in seen:
            seen.add((b["domain"], b["A_tag"]))
            pool[b["holder"]].append(b)
    r = random.Random(seed)
    sample = []
    for p in sorted(pool):                                                         # 사람마다 같은 수
        xs = sorted(pool[p], key=lambda b: b["id"])
        r.shuffle(xs)
        sample += xs[:max(1, n // max(1, len(pool)))]
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, [
        "T4 속성 범주 배정을 확인하는 양식입니다. 한 줄 = 특징(A) 꼬리표 하나.",
        "'범주 목록' 시트를 보고, 꼬리표마다 범주 하나와 방향(+/−)을 고릅니다. 모델 답은 숨겨 두었습니다.",
        "  범주: 그 줄의 도메인 범주 또는 공통(G-) 범주에서 고릅니다. 맞는 것이 없거나 평가어·결과면 '없음'.",
        "  방향: 대상이 그 범주의 + 쪽 성질이면 +, − 쪽이면 −.",
        "다 채우면: python3 experiments/fittwin/forms.py --run <run> --score-assign 이 파일 → 일치율·κ",
    ], F)
    labels = ["없음"] + [f"{c['id']} {c['name']}" for cats in book["domains"].values() for c in cats]
    rows = [[i + 1, b["holder"], b["domain"], b["topic"], b["A_tag"], (b.get("phrases") or {}).get("A") or ""] for i, b in enumerate(sample)]
    ws = _sheet(wb, "배정", ["번호", "사람", "도메인", "대상", "A 꼬리표", "원문 구절", "범주", "방향", "메모"],
                rows, 7, [6, 6, 10, 16, 22, 36, 22, 6, 20], F, B, HEAD, FILL, AL)
    lst = wb.create_sheet("범주 목록")
    for j, c in enumerate(["도메인", "범주", "정의", "+ 쪽", "− 쪽"], 1):
        lst.cell(1, j, c).font = B
    k = 2
    for dom, cats in book["domains"].items():
        for c in cats:
            for j, v in enumerate([dom, f"{c['id']} {c['name']}", c.get("definition", ""), c.get("plus", ""), c.get("minus", "")], 1):
                lst.cell(k, j, v).font = F
            k += 1
    for j, w in enumerate([10, 22, 40, 20, 20], 1):
        lst.column_dimensions[lst.cell(1, j).column_letter].width = w
    lst.cell(k, 2, "없음").font = F
    _dv(ws, ["+", "−"], f"H2:H{len(rows) + 1}")
    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", formula1=f"='범주 목록'!$B$2:$B${k}", allow_blank=True)   # 범주 목록 시트에서 고르기
    ws.add_data_validation(dv)
    dv.add(f"G2:G{len(rows) + 1}")
    wb.save(path)
    key = {str(i + 1): am.get(b["domain"], {}).get(b["A_tag"], {"cat": None, "dir": 0}) for i, b in enumerate(sample)}
    write_json(os.path.join(os.path.dirname(path), "_key_assign.json"), key)
    return len(rows)


def score_assign(d, path):
    import pandas as pd
    s = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    key = read_json(os.path.join(d, "labeling", "_key_assign.json"))
    df = pd.read_excel(path, sheet_name="배정", dtype=str)
    hm, mm, hd, md_ = [], [], [], []
    for _, r in df.iterrows():
        no = s(r.get("번호"))
        h = s(r.get("범주"))
        if not no or not h or no not in key:
            continue
        hc = None if h == "없음" else h.split()[0]                                 # "D01-03 지속성" → "D01-03"
        mc = key[no]["cat"]
        hm.append(hc or "없음"); mm.append(mc or "없음")
        if hc and hc == mc:                                                        # 같은 범주일 때만 방향 비교
            hd.append(-1 if s(r.get("방향")) in ("−", "-") else 1); md_.append(key[no]["dir"])
    if not hm:
        raise SystemExit("채운 줄이 없습니다.")
    agree = sum(a == b for a, b in zip(hm, mm)) / len(hm)
    print(f"속성 범주 배정 — 사람 {len(hm)}줄: 범주 일치 {agree:.3f}, κ {CD.cohen_kappa(hm, mm):.3f}"
          + (f" · 같은 범주 {len(hd)}줄의 방향 일치 {sum(a == b for a, b in zip(hd, md_)) / len(hd):.3f}" if hd else ""))
    top = Counter((a, b) for a, b in zip(hm, mm) if a != b).most_common(5)
    for (a, b), n in top:
        print(f"  자주 엇갈림: 사람 {a} ↔ 모델 {b} ({n}회)")


# ---------------- 4) 추출 코딩 ----------------
def model_by_utt(graph, book):
    """graph 상자 → {발화 ID: [입장]} (A 는 속성 범주 이름, C 는 꼬리표 그대로 비교)."""
    name = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    out = defaultdict(list)
    for b in graph["boxes"]:
        for u in b["evidence"]:
            out[u].append({"topic": b["topic"], "polarity": b["polarity"] or "", "A_tag": b["A_tag"] or "",
                           "A": name.get(b.get("A_cat"), ""), "C_tag": b["C_tag"] or "", "C": b["C_tag"] or "",
                           "V": (b["V"] or [""])[0]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--persons", default="", help="이 사람들만 (예: P01,P02)")
    ap.add_argument("--n-assign", type=int, default=100, help="양식 3 꼬리표 수 (사람마다 같은 수)")
    ap.add_argument("--per-person", type=int, default=20, help="양식 4 발화 수 (사람마다)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-assign", default="")
    ap.add_argument("--score-coding", default="", help="채운 4_추출_코딩.xlsx (쉼표로 두 코더)")
    a = ap.parse_args()
    d = run_dir(a.run)
    lab = os.path.join(d, "labeling")
    os.makedirs(lab, exist_ok=True)
    if a.score_assign:
        return score_assign(d, a.score_assign)
    from assign import load_book
    book, _ = load_book(d)
    graph = read_json(os.path.join(d, "graph.json"))
    if a.score_coding:                                                             # 추출 정확도 (+ 코더 간 κ)
        files = [f.strip() for f in a.score_coding.split(",") if f.strip()]
        forms = [CD.read_form(f) for f in files]
        gold, hard = forms[0]
        for ss in gold.values():                                                   # C 는 범주가 없어 꼬리표끼리 비교 (엄격)
            for g in ss:
                g["C"] = g["C_tag"]
        res = CD.score(model_by_utt(graph, book), gold, hard, sorted(gold))
        print(f"추출 — 발화 {res['utts']}: 입장 P {res['P']:.3f} R {res['R']:.3f} F1 {res['F1']:.3f} · "
              f"칸별 정확도 " + ", ".join(f"{k} {v:.3f}" for k, v in res["slot_acc"].items()) + " (A = 속성 범주 이름, C = 꼬리표 글자 비교)")
        if len(forms) >= 2:
            ag = CD.coder_agreement(forms[0][0], forms[1][0])
            print(f"코더 간: 입장 F1 {ag['stance_F1']:.3f} · κ " + ", ".join(f"{k} {v:.2f}" for k, v in ag["kappa"].items()))
        return
    persons = {x.strip() for x in a.persons.split(",") if x.strip()} or {b["holder"] for b in graph["boxes"]}
    classes, amap = load_maps(d)
    n2 = form_gold(d, os.path.join(lab, "2_Holdout_정답_확인.xlsx"), persons, classes, amap)
    n3 = form_assign(d, os.path.join(lab, "3_속성범주_배정_확인.xlsx"), persons, a.n_assign, a.seed)
    recs = [r for r in read_jsonl(os.path.join(d, "extract.jsonl")) if r["person"] in persons]
    sample = CD.sample_utterances(recs, a.per_person, a.seed)
    write_json(os.path.join(lab, "_key_coding_sample.json"), [r["utt_id"] for r in sample])
    names = [c["name"] for cats in book["domains"].values() for c in cats]
    CD.write_blind_form(os.path.join(lab, "4_추출_코딩.xlsx"), sample, names, [], list(SCHWARTZ))
    print(f"양식: 2_Holdout_정답_확인 {n2}줄 · 3_속성범주_배정_확인 {n3}줄 · 4_추출_코딩 {len(sample)}발화 → {lab}\n"
          f"(1_코드북_검토.xlsx 는 codebook.py 가 만듦. 4번 양식의 'A 클래스' 칸에는 속성 범주 이름을 고릅니다.)")


if __name__ == "__main__":
    main()
