#!/usr/bin/env python3
"""사람 라벨링 양식 (중간 발표판) — 만들기와 채점. 양식은 runs/fittwin/<run>/labeling/ 에 생긴다 (로컬 전용).

python3 experiments/fittwin/forms.py --run mid                                  # 양식 2·3·4 만들기 (1은 codebook.py 가 만듦)
python3 experiments/fittwin/forms.py --run mid --score-assign 3_채운것.xlsx       # 속성 범주 배정 일치도 (LLM vs 사람)
python3 experiments/fittwin/forms.py --run mid --score-assign-c 3b_채운것.xlsx    # 결과 범주 배정 일치도 (LLM vs 사람)
python3 experiments/fittwin/forms.py --run mid --score-coding 4_코더1.xlsx,4_코더2.xlsx   # 추출 정확도 (+ 코더 간 κ)

양식
  1_코드북_검토.xlsx           (codebook.py)  범주마다 유지/수정/삭제/합치기 · 선행연구 대응         → codebook.py --apply
  2_Holdout_정답_확인.xlsx     T6 정답 확인: 이 대상에 대한 입장이 답에 있나 · 찬반 (모델 찬반은 숨김) → eval_t6.py --gold-check
  3_속성범주_배정_확인.xlsx    T4 배정 확인: 꼬리표마다 범주·방향을 사람이 고름 (모델 답은 숨김)      → --score-assign
  3b_결과범주_배정_확인.xlsx   T4-C 배정 확인: 결과 꼬리표마다 결과 범주·방향을 사람이 고름 (assign_c.json 이 있을 때만,
                               이미 있으면 덮어쓰지 않음)                                           → --score-assign-c
  4_추출_코딩.xlsx             T1–T2 추출 확인: 발화 원문만 보고 확장 ASQP + V 를 적음 (입장 · 속성 의견 · V) → --score-coding
모델 답은 양식에 넣지 않고 labeling/_key_*.json 에 따로 둔다 (사람이 모델 답에 끌려가지 않게).
"""
import argparse, os, random
from collections import Counter, defaultdict
from ftcommon import run_dir, read_jsonl, read_json, write_json, POL2STANCE
from graph import build, load_maps
from ftcommon import SCHWARTZ19 as SCHWARTZ                     # v3: 코딩 양식의 가치 목록도 19칸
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
    from assign import load_book, active_cats
    book, _ = load_book(d)
    cats_by = active_cats(book)                                                    # 채택 안 된 공통 후보는 빼고
    am = read_json(os.path.join(d, "assign.json"))["map"]
    graph = read_json(os.path.join(d, "graph.json"))
    seen, pool = set(), defaultdict(list)
    for b in graph["boxes"]:                                                        # 속성 의견마다 (꼬리표가 겹치면 한 번)
        for o in b.get("opinions") or []:
            if b["holder"] in persons and (b["domain"], o["tag"]) not in seen:
                seen.add((b["domain"], o["tag"]))
                pool[b["holder"]].append({**b, "A_tag": o["tag"], "phrases": {"A": o.get("phrase")}})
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
        "  범주: 그 줄의 도메인 범주(작은 도메인은 소분야 S- 범주) 또는 공통(G-) 범주에서 고릅니다. 맞는 것이 없거나 평가어·결과면 '없음'.",
        "  방향: 대상이 그 범주의 + 쪽 성질이면 +, − 쪽이면 −.",
        "다 채우면: python3 experiments/fittwin/forms.py --run <run> --score-assign 이 파일 → 일치율·κ",
    ], F)
    labels = ["없음"] + [f"{c['id']} {c['name']}" for cats in cats_by.values() for c in cats]
    rows = [[i + 1, b["holder"], b["domain"], b["topic"], b["A_tag"], (b.get("phrases") or {}).get("A") or ""] for i, b in enumerate(sample)]
    ws = _sheet(wb, "배정", ["번호", "사람", "도메인", "대상", "A 꼬리표", "원문 구절", "범주", "방향", "메모"],
                rows, 7, [6, 6, 10, 16, 22, 36, 22, 6, 20], F, B, HEAD, FILL, AL)
    lst = wb.create_sheet("범주 목록")
    for j, c in enumerate(["도메인", "범주", "정의", "+ 쪽", "− 쪽"], 1):
        lst.cell(1, j, c).font = B
    k = 2
    for dom, cats in cats_by.items():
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


def form_assign_c(d, path, persons, n, seed):
    """3b: 결과(C) 범주 배정 확인 — 결과 꼬리표 표본마다 사람이 결과 범주·방향을 고른다 (모델 답은 _key_assign_c.json 에 숨김)."""
    from assign import load_book
    from ftcommon import C_GROUP
    book, _ = load_book(d, "C")
    cats = [c for c in book["domains"].get(C_GROUP, []) if not c.get("candidate")]
    am = read_json(os.path.join(d, "assign_c.json"))["map"]
    graph = read_json(os.path.join(d, "graph.json"))
    seen, pool = set(), defaultdict(list)
    for b in graph["boxes"]:                                                        # 결과 꼬리표마다 (분야 공통이라 꼬리표로만 겹침 판단)
        for o in b.get("opinions") or []:
            t = o.get("C_tag")
            if t and b["holder"] in persons and t not in seen:
                seen.add(t)
                pool[b["holder"]].append({"holder": b["holder"], "domain": b["domain"], "topic": b["topic"], "id": b["id"],
                                          "A_tag": o.get("tag") or "", "C_tag": t, "C_phrase": o.get("C_phrase") or ""})
    r = random.Random(seed)
    sample = []
    for p in sorted(pool):                                                         # 사람마다 같은 수 (모자라면 있는 만큼)
        xs = sorted(pool[p], key=lambda x: (x["id"], x["C_tag"]))
        r.shuffle(xs)
        sample += xs[:max(1, n // max(1, len(pool)))]
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, [
        "T4-C 결과 범주 배정을 확인하는 양식입니다. 한 줄 = 결과(C) 꼬리표 하나.",
        "결과 꼬리표는 '그 성질 때문에 쓰는 사람에게 생기는 일'입니다. LLM이 원문의 단서 구절을 보고 추론해서 적었습니다.",
        "'결과 범주 목록' 시트를 보고, 꼬리표마다 결과 범주 하나와 방향(+/−)을 고릅니다. 모델 답은 숨겨 두었습니다.",
        "  범주: 결과 범주 목록에서 고릅니다. 결과 범주는 분야를 나누지 않습니다 (모든 분야가 같은 목록).",
        "  '없음': 맞는 범주가 없을 때. 또는 꼬리표가 결과가 아닐 때 — 제품의 성질(A, 예: 지속력이 좋다), 평가어(좋다·편하다), 가치(자신감·안전).",
        "  방향: 꼬리표가 그 범주의 + 쪽이면 +, − 쪽이면 −. 예: '날씬해 보인다' → 체형 인상 +, '뚱뚱해 보인다' → 체형 인상 −",
        "  참고 칸(대상 · 특성 A 꼬리표 · 단서 구절)은 판단을 돕는 정보입니다. 결과 꼬리표가 단서 구절과 맞지 않으면 메모에 적습니다.",
        "다 채우면: python3 experiments/fittwin/forms.py --run <run> --score-assign-c 이 파일 → 범주 일치율 · κ · 방향 일치율",
    ], F)
    rows = [[i + 1, x["holder"], x["domain"], x["topic"], x["A_tag"], x["C_tag"], x["C_phrase"]] for i, x in enumerate(sample)]
    ws = _sheet(wb, "배정", ["번호", "사람", "도메인", "대상", "특성(A) 꼬리표", "결과(C) 꼬리표", "단서 구절", "범주", "방향", "메모"],
                rows, 8, [6, 6, 10, 16, 18, 22, 34, 22, 6, 20], F, B, HEAD, FILL, AL)
    lst = wb.create_sheet("결과 범주 목록")
    for j, c in enumerate(["범주", "정의", "+ 쪽", "− 쪽", "예시 꼬리표"], 1):
        lst.cell(1, j, c).font = B
    k = 2
    for c in cats:
        for j, v in enumerate([f"{c['id']} {c['name']}", c.get("definition", ""), c.get("plus", ""), c.get("minus", ""),
                               " | ".join(c.get("examples", [])[:3])], 1):
            lst.cell(k, j, v).font = F
        k += 1
    lst.cell(k, 1, "없음").font = F
    for j, w in enumerate([22, 40, 20, 20, 40], 1):
        lst.column_dimensions[lst.cell(1, j).column_letter].width = w
    _dv(ws, ["+", "−"], f"I2:I{len(rows) + 1}")
    from openpyxl.worksheet.datavalidation import DataValidation
    dv = DataValidation(type="list", formula1=f"='결과 범주 목록'!$A$2:$A${k}", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"H2:H{len(rows) + 1}")
    wb.save(path)
    key = {str(i + 1): am.get(x["C_tag"], {"cat": None, "dir": 0}) for i, x in enumerate(sample)}
    write_json(os.path.join(os.path.dirname(path), "_key_assign_c.json"), key)
    return len(rows)


def score_assign(d, path, key_name="_key_assign.json", label="속성 범주"):
    """채운 배정 확인 양식(3 또는 3b) → 사람 vs 모델 범주 일치율 · κ · (같은 범주일 때) 방향 일치율."""
    import pandas as pd
    s = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    key = read_json(os.path.join(d, "labeling", key_name))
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
    print(f"{label} 배정 — 사람 {len(hm)}줄: 범주 일치 {agree:.3f}, κ {CD.cohen_kappa(hm, mm):.3f}"
          + (f" · 같은 범주 {len(hd)}줄의 방향 일치 {sum(a == b for a, b in zip(hd, md_)) / len(hd):.3f}" if hd else ""))
    top = Counter((a, b) for a, b in zip(hm, mm) if a != b).most_common(5)
    for (a, b), n in top:
        print(f"  자주 엇갈림: 사람 {a} ↔ 모델 {b} ({n}회)")


# ---------------- 4) 추출 코딩 (확장 ASQP + V) ----------------
COLS4 = ["발화 ID", "사람", "질문", "발화 원문", "줄", "입장 번호", "대상", "전체 찬반", "의견어 (원문 그대로)",
         "속성 범주", "방향", "감성", "결과 C (말했을 때만)", "가치 V (Schwartz)", "V 근거", "어려운 사례", "메모"]
ROWS_PER_UTT = 5


def form_coding(path, sample, book):
    from openpyxl.worksheet.datavalidation import DataValidation
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, [
        "T1–T2 추출을 확인하는 양식입니다 (확장 ASQP + V). 모델 결과는 넣지 않았습니다 — 원문만 보고 적습니다.",
        "한 줄 = 속성 의견 하나. 같은 입장의 의견이 여러 개면 '입장 번호'·'대상'·'전체 찬반'을 같게 적고 줄을 나눕니다.",
        "  입장이 있는데 속성 의견이 없으면, 그 입장을 한 줄로 적고 의견 칸은 비웁니다. 입장이 없는 발화는 모두 비웁니다.",
        "[대상] 찬반의 대상 (짧은 명사구) · [전체 찬반] 대상 전체에 대해 찬성 / 조건부 / 반대",
        "[의견어] 대상의 성질을 말한 원문 구절을 그대로 복사 (예: 한철이라)",
        "[속성 범주] '목록' 시트의 범주 중 하나. 맞는 것이 없으면 '없음'",
        "[방향] 대상이 그 범주의 + 쪽 성질이면 +, − 쪽이면 − (예: 한철이라 → 지속성 −)",
        "[감성] 본인이 그 성질을 좋게 보면 긍정, 나쁘게 보면 부정 (예: 한철이라 → 부정). 방향과 따로 적습니다.",
        "[결과 C] 본인이 '그래서 나에게 무엇이 생기는지' 말했을 때만 짧게. 아니면 비움",
        "[가치 V] Schwartz 칸 하나. 말하지 않았으면 비우고, 맥락상 분명하면 V 근거를 '추론'으로",
        "다 채우면: python3 experiments/fittwin/forms.py --run <run> --score-coding 이 파일[,두 번째 코더 파일]",
    ], F)
    ex = _sheet(wb, "예시", COLS4, [
        ["P01-001", "P01", "", "명품 가방은 디자인은 예쁜데 한철이라 안 들게 돼요.", 1, 1, "명품 가방", "반대", "디자인은 예쁜데",
         "디자인", "+", "긍정", "", "", "", "입장 여러 개", ""],
        ["P01-001", "P01", "", "", 2, 1, "명품 가방", "반대", "한철이라", "지속성", "−", "부정", "", "", "", "", ""]],
        99, [10, 6, 16, 40, 5, 7, 14, 9, 22, 14, 6, 7, 16, 14, 9, 12, 16], F, B, HEAD, FILL, AL)
    rows = []
    for x in sample:
        for k in range(1, ROWS_PER_UTT + 1):
            rows.append([x["utt_id"], x["person"], x.get("question") or "", x["text"] if k == 1 else "", k])
    ws = _sheet(wb, "코딩", COLS4, rows, 6, [10, 6, 20, 60, 5, 7, 14, 9, 22, 16, 6, 7, 16, 14, 9, 12, 16], F, B, HEAD, FILL, AL)
    ws.freeze_panes = "F2"
    lst = wb.create_sheet("목록")
    from assign import active_cats
    cats = ["없음"] + [f"{c['id']} {c['name']}" for cats_ in active_cats(book).values() for c in cats_]
    cols = {"A": cats, "B": list(SCHWARTZ), "C": ["찬성", "조건부", "반대"], "D": ["직접 진술", "추론"], "E": CD.HARD[1:]}
    for col, vals in cols.items():
        for i, v in enumerate(vals, 1):
            lst[f"{col}{i}"] = v
    n = len(rows) + 1
    for src, k, tgt in [("A", len(cats), "J"), ("B", len(SCHWARTZ), "N"), ("C", 3, "H"), ("D", 2, "O"), ("E", len(CD.HARD) - 1, "P")]:
        dv = DataValidation(type="list", formula1=f"='목록'!${src}$1:${src}${k}", allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{tgt}2:{tgt}{n}")
    _dv(ws, ["+", "−"], f"K2:K{n}")
    _dv(ws, ["긍정", "부정", "중립"], f"L2:L{n}")
    wb.save(path)


def read_coding(path):
    """채운 양식 → {발화 ID: [입장 {topic, pol, ops: [(범주, 방향, 감성)], V}]}, {발화 ID: 어려운 사례}."""
    import pandas as pd
    s_ = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    df = pd.read_excel(path, sheet_name="코딩", dtype=str)
    out, hard, idx = defaultdict(list), {}, {}
    for _, r in df.iterrows():
        u, k, topic = s_(r.get("발화 ID")), s_(r.get("입장 번호")) or "1", s_(r.get("대상"))
        if s_(r.get("어려운 사례")):
            hard[u] = s_(r.get("어려운 사례"))
        if not u or not topic:
            continue
        key = (u, k)
        if key not in idx:
            idx[key] = {"topic": topic, "pol": s_(r.get("전체 찬반")), "ops": [], "V": s_(r.get("가치 V (Schwartz)"))}
            out[u].append(idx[key])
        cat = s_(r.get("속성 범주"))
        if cat and cat != "없음":
            idx[key]["ops"].append((cat.split()[0], -1 if s_(r.get("방향")) in ("−", "-") else 1,
                                    {"긍정": 1, "부정": -1}.get(s_(r.get("감성")), 0)))
        if s_(r.get("가치 V (Schwartz)")):
            idx[key]["V"] = s_(r.get("가치 V (Schwartz)"))
    return out, hard


def model_coding(graph, utts):
    """graph 상자 → 같은 형식 (발화 ID 기준)."""
    out = defaultdict(list)
    for b in graph["boxes"]:
        for u in b["evidence"]:
            if u in utts:
                out[u].append({"topic": b["topic"], "pol": b["polarity"] or "",
                               "ops": [(o["cat"], o["dir"], o["sentiment"]) for o in b.get("opinions") or [] if o["cat"]],
                               "V": (b["V"] or [""])[0]})
    return out


def _jac(a, b):
    g = lambda t: {t[i:i + 2] for i in range(len(t) - 1)} or {t}
    A, B_ = g(a.replace(" ", "")), g(b.replace(" ", ""))
    return len(A & B_) / len(A | B_) if A | B_ else 0.0


def compare(model, gold, utts):
    """입장 F1 · 전체 찬반 정확도 · 의견 F1 (범주 / 범주+방향 / 범주+방향+감성) · V 일치."""
    from collections import Counter as C_
    tp = fp = fn = 0
    pol_ok, pol_n, v_ok, v_n, pols = 0, 0, 0, 0, ([], [])
    op = {k: [0, 0, 0] for k in ("범주", "범주+방향", "범주+방향+감성")}           # tp, 모델 수, 정답 수
    proj = {"범주": lambda o: o[0], "범주+방향": lambda o: o[:2], "범주+방향+감성": lambda o: o}
    for u in utts:
        m, g = list(model.get(u, [])), list(gold.get(u, []))
        used = set()
        for gs in g:
            best, bj = None, 0.3
            for i, ms in enumerate(m):
                j = _jac(gs["topic"], ms["topic"])
                if i not in used and j >= bj:
                    best, bj = i, j
            mo = m[best]["ops"] if best is not None else []
            for k, f in proj.items():
                a, b_ = C_(f(o) for o in mo), C_(f(o) for o in gs["ops"])
                op[k][0] += sum((a & b_).values()); op[k][1] += sum(a.values()); op[k][2] += sum(b_.values())
            if best is None:
                fn += 1
                continue
            used.add(best); tp += 1
            pol_n += 1; pol_ok += m[best]["pol"] == gs["pol"]; pols[0].append(m[best]["pol"]); pols[1].append(gs["pol"])
            if gs["V"]:
                v_n += 1; v_ok += m[best]["V"] == gs["V"]
        for i, ms in enumerate(m):
            if i not in used:
                fp += 1
                for k, f in proj.items():
                    op[k][1] += len(ms["ops"])
    f1 = lambda t, pm, pg: (2 * t / (pm + pg)) if pm + pg else 0.0
    return {"입장 F1": f1(tp, tp + fp, tp + fn), "입장 P": tp / (tp + fp) if tp + fp else 0.0, "입장 R": tp / (tp + fn) if tp + fn else 0.0,
            "전체 찬반 정확도": pol_ok / pol_n if pol_n else 0.0, "찬반 κ": CD.cohen_kappa(*pols) if pols[0] else 0.0,
            **{f"의견 F1 ({k})": f1(*v) for k, v in op.items()}, "V 일치": v_ok / v_n if v_n else 0.0, "발화": len(utts)}


def score_coding(d, files):
    graph = read_json(os.path.join(d, "graph.json"))
    utts = set(read_json(os.path.join(d, "labeling", "_key_coding_sample.json")))
    forms = [read_coding(f) for f in files]
    gold, hard = forms[0]
    show = lambda r: " · ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items())
    print("모델 vs 코더1 — " + show(compare(model_coding(graph, utts), gold, sorted(utts))))
    hu = sorted(u for u in utts if u in hard)
    if hu:
        print(f"  어려운 사례 {len(hu)}발화만 — " + show(compare(model_coding(graph, utts), gold, hu)))
    if len(forms) >= 2:
        print("코더2 vs 코더1 (코더 간 일치) — " + show(compare(forms[1][0], gold, sorted(utts))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--persons", default="", help="이 사람들만 (예: P01,P02)")
    ap.add_argument("--n-assign", type=int, default=100, help="양식 3 꼬리표 수 (사람마다 같은 수)")
    ap.add_argument("--per-person", type=int, default=20, help="양식 4 발화 수 (사람마다)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-assign", default="")
    ap.add_argument("--n-assign-c", type=int, default=100, help="양식 3b 결과 꼬리표 수 (사람마다 같은 수, 모자라면 있는 만큼)")
    ap.add_argument("--score-assign-c", default="", help="채운 3b_결과범주_배정_확인.xlsx")
    ap.add_argument("--score-coding", default="", help="채운 4_추출_코딩.xlsx (쉼표로 두 코더)")
    a = ap.parse_args()
    d = run_dir(a.run)
    lab = os.path.join(d, "labeling")
    os.makedirs(lab, exist_ok=True)
    if a.score_assign:
        return score_assign(d, a.score_assign)
    if a.score_assign_c:
        return score_assign(d, a.score_assign_c, "_key_assign_c.json", "결과 범주")
    from assign import load_book
    book, _ = load_book(d)
    graph = read_json(os.path.join(d, "graph.json"))
    if a.score_coding:                                                             # 추출 정확도 (+ 코더 간 일치)
        return score_coding(d, [f.strip() for f in a.score_coding.split(",") if f.strip()])
    persons = {x.strip() for x in a.persons.split(",") if x.strip()} or {b["holder"] for b in graph["boxes"]}
    classes, amap = load_maps(d)
    n2 = form_gold(d, os.path.join(lab, "2_Holdout_정답_확인.xlsx"), persons, classes, amap)
    n3 = form_assign(d, os.path.join(lab, "3_속성범주_배정_확인.xlsx"), persons, a.n_assign, a.seed)
    recs = [r for r in read_jsonl(os.path.join(d, "extract.jsonl")) if r["person"] in persons]
    sample = CD.sample_utterances(recs, a.per_person, a.seed)
    write_json(os.path.join(lab, "_key_coding_sample.json"), [r["utt_id"] for r in sample])
    form_coding(os.path.join(lab, "4_추출_코딩.xlsx"), sample, book)
    p3b = os.path.join(lab, "3b_결과범주_배정_확인.xlsx")
    if not os.path.exists(os.path.join(d, "assign_c.json")):
        msg3b = "3b 없음 (assign.py --slot C 를 먼저)"
    elif os.path.exists(p3b):                                                      # 사람이 채운 표를 지키려고 덮어쓰지 않음
        msg3b = "3b 이미 있음 (덮어쓰지 않음)"
    else:
        msg3b = f"3b_결과범주_배정_확인 {form_assign_c(d, p3b, persons, a.n_assign_c, a.seed)}줄"
    print(f"양식: 2_Holdout_정답_확인 {n2}줄 · 3_속성범주_배정_확인 {n3}줄 · {msg3b} · 4_추출_코딩 {len(sample)}발화 → {lab}\n"
          f"(1_코드북_검토.xlsx · 1b_결과코드북_검토.xlsx 는 codebook.py 가 만듦)")


if __name__ == "__main__":
    main()
