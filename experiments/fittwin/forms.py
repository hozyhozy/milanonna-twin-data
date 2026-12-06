#!/usr/bin/env python3
"""사람 라벨링 양식 (중간 발표판) — 만들기와 채점. 양식은 runs/fittwin/<run>/labeling/ 에 생긴다 (로컬 전용).

python3 experiments/fittwin/forms.py --run mid                                  # 양식 2·3·4 만들기 (1은 codebook.py 가 만듦)
python3 experiments/fittwin/forms.py --run mid --score-assign 3_채운것.xlsx       # 속성 범주 배정 일치도 (LLM vs 사람)
python3 experiments/fittwin/forms.py --run mid --score-assign-c 3b_채운것.xlsx    # 결과 범주 배정 일치도 (LLM vs 사람)
python3 experiments/fittwin/forms.py --run mid --score-coding 4_코더1.xlsx,4_코더2.xlsx   # 추출 정확도 (+ 코더 간 κ)
python3 experiments/fittwin/forms.py --run mid --score-quiz 0_응시_코더1.xlsx,0_응시_코더2.xlsx  # 코더 자격 시험 (9/10 통과)

양식
  0_코더_자격시험.xlsx         (12/06) 코딩 전 10문항 시험, 9문항 이상 통과 (Boughanmi et al., 2025). 문항은 실제 Train 구절로 만들고,
                               정답 초안은 0_코더_자격시험_정답.xlsx 에 따로 둔다 (연구자가 확인). 이미 있으면 덮어쓰지 않음 → --score-quiz
  1_코드북_검토.xlsx           (codebook.py)  범주마다 유지/수정/삭제/합치기 · 선행연구 대응         → codebook.py --apply
  2_Holdout_정답_확인.xlsx     T6 정답 확인: 이 대상에 대한 입장이 답에 있나 · 찬반 (모델 찬반은 숨김) → eval_t6.py --gold-check
  3_속성범주_배정_확인.xlsx    T4 배정 확인: 꼬리표마다 범주·방향을 사람이 고름 (모델 답은 숨김)      → --score-assign
  3b_결과범주_배정_확인.xlsx   T4-C 배정 확인: 결과 꼬리표마다 결과 범주·방향을 사람이 고름 (assign_c.json 이 있을 때만,
                               이미 있으면 덮어쓰지 않음)                                           → --score-assign-c
  4_추출_코딩.xlsx             T1–T2 추출 확인: 발화 원문만 보고 확장 ASQP + V 사슬을 적음 (입장 · 속성 의견 → 결과 → 가치) → --score-coding
                               (12/06) 한 세션 20발화. 결과 범주 · 사슬 가치 칸으로 연결(A→C, C→V) 일치도까지 잰다
모델 답은 양식에 넣지 않고 labeling/_key_*.json 에 따로 둔다 (사람이 모델 답에 끌려가지 않게).
(12/06) 사람이 채우는 양식(0 · 2 · 3 · 3b · 4)은 이미 있으면 덮어쓰지 않는다. 짝인 정답 열쇠(_key_*.json)도 그대로 둔다.
        새 빈 양식이 필요하면 (다시 추출 · 코드북 변경 뒤) 예전 파일의 이름을 바꾸거나 옮긴 뒤 다시 실행한다.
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


# ---------------- 4) 추출 코딩 (확장 ASQP + V, v3 사슬) ----------------
COLS4 = ["세션", "발화 ID", "사람", "질문", "발화 원문", "줄", "입장 번호", "대상", "전체 찬반", "의견어 (원문 그대로)",
         "속성 범주", "방향", "감성", "결과 C 단서 (원문 그대로)", "결과 범주", "결과 방향", "가치 V (이 결과가 왜 중요한가)", "V 근거",
         "입장 가치 V (결과와 무관한 이유)", "어려운 사례", "메모"]
ROWS_PER_UTT = 5
SESSION_SIZE = 20                                         # 한 세션에 코딩할 발화 수 (피로 줄이기 — 논문은 한 세션 리뷰 5건)


def _col(name):
    from openpyxl.utils import get_column_letter
    return get_column_letter(COLS4.index(name) + 1)


def form_coding(path, sample, book, book_c=None):
    from openpyxl.worksheet.datavalidation import DataValidation
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, [
        "T1–T2 추출을 확인하는 양식입니다 (확장 ASQP + V, v3 사슬 A → C → V). 모델 결과는 넣지 않았습니다 — 원문만 보고 적습니다.",
        "시작 전에 0_코더_자격시험.xlsx 를 풉니다. 10문항 중 9문항 이상 맞혀야 코딩에 참여합니다.",
        f"'세션' 칸: 한 번에 한 세션({SESSION_SIZE}발화)만 코딩하고 쉽니다 (피로 때문에 판단이 흔들리지 않게).",
        "한 줄 = 속성 의견 하나 = 사슬 하나. 같은 입장의 의견이 여러 개면 '입장 번호'·'대상'·'전체 찬반'을 같게 적고 줄을 나눕니다.",
        "  입장이 있는데 속성 의견이 없으면, 그 입장을 한 줄로 적고 의견 칸은 비웁니다. 입장이 없는 발화는 모두 비웁니다.",
        "[대상] 찬반의 대상 (짧은 명사구) · [전체 찬반] 대상 전체에 대해 찬성 / 조건부 / 반대",
        "[의견어] 대상의 성질을 말한 원문 구절을 그대로 복사 (예: 한철이라)",
        "[속성 범주] '목록' 시트의 범주 중 하나. 맞는 것이 없으면 '없음'",
        "[방향] 대상이 그 범주의 + 쪽 성질이면 +, − 쪽이면 − (예: 한철이라 → 지속성 −)",
        "[감성] 본인이 그 성질을 좋게 보면 긍정, 나쁘게 보면 부정, 어느 쪽도 아니면 중립. 방향과 따로 적습니다.",
        "[결과 C] 그 성질 때문에 '쓰는 사람에게 무엇이 생기는지' 단서가 원문에 있을 때만: 단서 구절 + 결과 범주 + 방향. 아니면 비움",
        "  예: '아침 저녁 편하게 쓸 수 있는' → 결과 범주 '피부 부담' + (부담이 적은 쪽). 성질(A) 두 개를 나열한 것은 결과가 아닙니다.",
        "[가치 V (이 결과가 왜 중요한가)] 그 결과가 본인에게 왜 중요한지 말했을 때만 Schwartz 칸 하나. 결과가 없으면 비웁니다.",
        "  맥락상 분명하면 V 근거를 '추론'으로 적습니다.",
        "[입장 가치 V] 이유가 어느 결과와도 이어지지 않고 대상 전체에 대한 것일 때만 (입장 번호의 첫 줄에). 같은 가치를 두 곳에 쓰지 않습니다.",
        "다 채우면: python3 experiments/fittwin/forms.py --run <run> --score-coding 이 파일[,두 번째 코더 파일]",
        "  사람 코딩이 쌓이면: validate_t6.py (일치도·α · 언급 분포 KS · 상관 구조 Jennrich · 연결 일치도 · 사람 코딩 트윈 비교)",
    ], F)
    _sheet(wb, "예시", COLS4, [
        [1, "P01-001", "P01", "", "명품 가방은 디자인은 예쁜데 한철이라 안 들게 돼요. 금방 질려서 돈 아깝거든요.", 1, 1, "명품 가방", "반대",
         "디자인은 예쁜데", "디자인", "+", "긍정", "", "", "", "", "", "", "입장 여러 개", ""],
        [1, "P01-001", "P01", "", "", 2, 1, "명품 가방", "반대", "한철이라", "지속성", "−", "부정", "금방 질려서", "쓸모 기간", "−",
         "안전–개인", "추론", "", "", "결과 단서 → 가치는 추론"]],
        99, [5, 10, 6, 16, 40, 5, 7, 14, 9, 22, 14, 6, 7, 20, 14, 6, 16, 9, 16, 12, 16], F, B, HEAD, FILL, AL)
    rows = []
    for i, x in enumerate(sample):
        for k in range(1, ROWS_PER_UTT + 1):
            rows.append([i // SESSION_SIZE + 1, x["utt_id"], x["person"], x.get("question") or "", x["text"] if k == 1 else "", k])
    ws = _sheet(wb, "코딩", COLS4, rows, COLS4.index("입장 번호") + 1,
                [5, 10, 6, 20, 60, 5, 7, 14, 9, 22, 16, 6, 7, 20, 16, 6, 16, 9, 16, 12, 16], F, B, HEAD, FILL, AL)
    ws.freeze_panes = "G2"
    lst = wb.create_sheet("목록")
    from assign import active_cats
    cats = ["없음"] + [f"{c['id']} {c['name']}" for cats_ in active_cats(book).values() for c in cats_]
    ccats = ["없음"] + ([f"{c['id']} {c['name']}" for cats_ in active_cats(book_c).values() for c in cats_] if book_c else [])
    cols = {"A": cats, "B": list(SCHWARTZ), "C": ["찬성", "조건부", "반대"], "D": ["직접 진술", "추론"], "E": CD.HARD[1:], "F": ccats}
    for col, vals in cols.items():
        for i, v in enumerate(vals, 1):
            lst[f"{col}{i}"] = v
    n = len(rows) + 1
    for src, k, tgt in [("A", len(cats), "속성 범주"), ("B", len(SCHWARTZ), "가치 V (이 결과가 왜 중요한가)"),
                        ("B", len(SCHWARTZ), "입장 가치 V (결과와 무관한 이유)"), ("C", 3, "전체 찬반"), ("D", 2, "V 근거"),
                        ("E", len(CD.HARD) - 1, "어려운 사례"), ("F", len(ccats), "결과 범주")]:
        dv = DataValidation(type="list", formula1=f"='목록'!${src}$1:${src}${k}", allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{_col(tgt)}2:{_col(tgt)}{n}")
    _dv(ws, ["+", "−"], f"{_col('방향')}2:{_col('방향')}{n}")
    _dv(ws, ["+", "−"], f"{_col('결과 방향')}2:{_col('결과 방향')}{n}")
    _dv(ws, ["긍정", "부정", "중립"], f"{_col('감성')}2:{_col('감성')}{n}")
    wb.save(path)


def read_coding(path):
    """채운 양식 → {발화 ID: [입장 {topic, pol, ops: [(범주, 방향, 감성)], chains: [{A, C, V}], V, V_stance}]}, {발화 ID: 어려운 사례}.
    예전 양식(결과·사슬 칸 없음)도 읽는다 — 없는 칸은 빈 값."""
    import pandas as pd
    s_ = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    first = lambda x: x.split()[0] if x and x != "없음" else None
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
            idx[key] = {"topic": topic, "pol": s_(r.get("전체 찬반")), "ops": [], "chains": [], "V": "", "V_stance": ""}
            out[u].append(idx[key])
        st = idx[key]
        cat = first(s_(r.get("속성 범주")))
        ccat = first(s_(r.get("결과 범주")))
        cv = s_(r.get("가치 V (이 결과가 왜 중요한가)")) or None
        old_v = s_(r.get("가치 V (Schwartz)"))                                        # 예전 양식
        if cat:
            st["ops"].append((cat, -1 if s_(r.get("방향")) in ("−", "-") else 1, {"긍정": 1, "부정": -1}.get(s_(r.get("감성")), 0)))
        if cat or ccat:
            st["chains"].append({"A": cat, "C": ccat, "C_dir": -1 if s_(r.get("결과 방향")) in ("−", "-") else 1,
                                 "V": cv if ccat else None})
        if s_(r.get("입장 가치 V (결과와 무관한 이유)")):
            st["V_stance"] = s_(r.get("입장 가치 V (결과와 무관한 이유)"))
        st["V"] = st["V"] or cv or st["V_stance"] or old_v
    return out, hard


def model_coding(graph, utts):
    """graph 상자 → 같은 형식 (발화 ID 기준). v3: 의견마다 사슬 {A, C, V}."""
    out = defaultdict(list)
    for b in graph["boxes"]:
        for u in b["evidence"]:
            if u in utts:
                ops = b.get("opinions") or []
                out[u].append({"topic": b["topic"], "pol": b["polarity"] or "",
                               "ops": [(o["cat"], o["dir"], o["sentiment"]) for o in ops if o["cat"]],
                               "chains": [{"A": o.get("cat"), "C": o.get("C_cat"), "C_dir": o.get("C_dir") or 0,
                                           "V": (o.get("V") or [None])[0] if o.get("C_cat") else None}
                                          for o in ops if o.get("cat") or o.get("C_cat")],
                               "V": (b["V"] or [""])[0], "V_stance": (b.get("V_stance") or [""])[0]})
    return out


def _jac(a, b):
    g = lambda t: {t[i:i + 2] for i in range(len(t) - 1)} or {t}
    A, B_ = g(a.replace(" ", "")), g(b.replace(" ", ""))
    return len(A & B_) / len(A | B_) if A | B_ else 0.0


def utt_sets(stances):
    """발화 하나의 입장들 → 층별 요소 집합 (입장 짝짓기 없이 발화 단위로 비교: 결과·가치·연결)."""
    ch = [c for s in stances for c in s.get("chains") or []]
    vs = {c["V"] for c in ch if c.get("V")} | {s.get("V_stance") for s in stances if s.get("V_stance")}
    return {"A": {c["A"] for c in ch if c.get("A")}, "C": {c["C"] for c in ch if c.get("C")}, "V": vs,
            "A→C": {(c["A"], c["C"]) for c in ch if c.get("A") and c.get("C")},
            "C→V": {(c["C"], c["V"]) for c in ch if c.get("C") and c.get("V")}}


def compare(model, gold, utts):
    """입장 F1 · 전체 찬반 정확도 · 의견 F1 (범주 / 범주+방향 / 범주+방향+감성) · V 일치
    + (v3) 발화 단위 F1: 결과 범주 · 가치 · 연결 A→C · 연결 C→V."""
    from collections import Counter as C_
    tp = fp = fn = 0
    pol_ok, pol_n, v_ok, v_n, pols = 0, 0, 0, 0, ([], [])
    op = {k: [0, 0, 0] for k in ("범주", "범주+방향", "범주+방향+감성")}           # tp, 모델 수, 정답 수
    lay = {k: [0, 0, 0] for k in ("결과 범주", "가치", "연결 A→C", "연결 C→V")}
    key = {"결과 범주": "C", "가치": "V", "연결 A→C": "A→C", "연결 C→V": "C→V"}
    proj = {"범주": lambda o: o[0], "범주+방향": lambda o: o[:2], "범주+방향+감성": lambda o: o}
    for u in utts:
        m, g = list(model.get(u, [])), list(gold.get(u, []))
        ms, gs_ = utt_sets(m), utt_sets(g)
        for k, kk in key.items():
            lay[k][0] += len(ms[kk] & gs_[kk]); lay[k][1] += len(ms[kk]); lay[k][2] += len(gs_[kk])
        used = set()
        for gs in g:
            best, bj = None, 0.3
            for i, ms_ in enumerate(m):
                j = _jac(gs["topic"], ms_["topic"])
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
        for i, ms_ in enumerate(m):
            if i not in used:
                fp += 1
                for k, f in proj.items():
                    op[k][1] += len(ms_["ops"])
    f1 = lambda t, pm, pg: (2 * t / (pm + pg)) if pm + pg else 0.0
    return {"입장 F1": f1(tp, tp + fp, tp + fn), "입장 P": tp / (tp + fp) if tp + fp else 0.0, "입장 R": tp / (tp + fn) if tp + fn else 0.0,
            "전체 찬반 정확도": pol_ok / pol_n if pol_n else 0.0, "찬반 κ": CD.cohen_kappa(*pols) if pols[0] else 0.0,
            **{f"의견 F1 ({k})": f1(*v) for k, v in op.items()}, "V 일치": v_ok / v_n if v_n else 0.0,
            **{f"{k} F1": f1(*v) for k, v in lay.items()}, "발화": len(utts)}


# ---------------- 0) 코더 자격 시험 (10문항, 9문항 이상 통과) ----------------
QUIZ_PASS = 9


def _pools(graph, persons):
    """시험 문항 재료: 실제 Train 상자의 구절들."""
    P = defaultdict(list)
    for b in graph["boxes"]:
        if persons and b["holder"] not in persons:
            continue
        ops = b.get("opinions") or []
        for o in ops:
            if o.get("phrase") and o.get("grounded") is not False:
                P["A"].append((b, o))
                P[f"sent{o['sentiment']}"].append((b, o))
                if o.get("cat"):
                    P["cat"].append((b, o))
            if o.get("C_phrase") and o.get("C_cat"):
                P["C"].append((b, o))
                if o.get("V") and o.get("V_phrase") and o["V_phrase"] != o["C_phrase"]:   # 가치 구절이 결과 구절과 따로 있을 때만
                    P["V"].append((b, o))
        if len(ops) >= 2 and not any(o.get("C_tag") for o in ops) and all(o.get("phrase") for o in ops[:2]):
            P["trap"].append((b, ops[:2]))
    return P


def form_quiz(lab, graph, book, book_c, persons, seed=0):
    """0_코더_자격시험.xlsx (응시용) + 0_코더_자격시험_정답.xlsx (연구자가 확인·고침). 이미 있으면 만들지 않음."""
    pq, pk = os.path.join(lab, "0_코더_자격시험.xlsx"), os.path.join(lab, "0_코더_자격시험_정답.xlsx")
    if os.path.exists(pq) or os.path.exists(pk):
        return "0 이미 있음 (덮어쓰지 않음)"
    r = random.Random(seed)
    P = _pools(graph, persons)
    pick = lambda k: r.choice(P[k]) if P[k] else None
    cname = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    ccname = {c["id"]: c["name"] for cats in (book_c or {}).get("domains", {}).values() for c in cats}
    from assign import allowed
    items = []                                                   # (유형, 문항, 보기, 정답 초안, 근거)
    x = pick("A")
    items.append(("층 구분", f"\"{x[1]['phrase'] if x else '저자극'}\" 은 A(특성), C(결과), V(가치) 중 무엇입니까?", "A / C / V", "A",
                  f"A 꼬리표: {x[1]['tag']}" if x else "예시 문장"))
    x = pick("C")
    items.append(("층 구분", f"\"{x[1]['C_phrase'] if x else '아침 저녁 편하게 쓸 수 있는'}\" 은 A, C, V 중 무엇입니까?", "A / C / V", "C",
                  f"C 꼬리표: {x[1]['C_tag']}" if x else "예시 문장"))
    x = pick("V")
    items.append(("층 구분", f"\"{x[1]['V_phrase'] if x else '남들한테 피곤해 보인다는 말 듣는 게 싫거든요'}\" 은 A, C, V 중 무엇입니까?",
                  "A / C / V", "V", f"가치: {', '.join(x[1]['V'])}" if x else "예시 문장 (자료에 사슬 가치가 없음)"))
    for _ in range(2):                                           # 범주 배정 2문항
        x = pick("cat")
        if not x:
            items.append(("범주 배정", "(자료에 배정된 의견이 없어 문항을 만들지 못함 — 연구자가 채움)", "", "", ""))
            continue
        b, o = x
        others = [c for c in allowed(book, b["domain"]) if c["id"] != o["cat"] and not c.get("candidate")]
        opts = [cname.get(o["cat"], o["cat"])] + [c["name"] for c in r.sample(others, min(3, len(others)))]
        r.shuffle(opts)
        items.append(("범주 배정", f"[{b['topic']}] \"{o['phrase']}\" 는 A 코드북의 어느 범주입니까?", " / ".join(opts),
                      cname.get(o["cat"], o["cat"]), f"꼬리표 {o['tag']} · 방향 {'+' if o['dir'] == 1 else '−'}"))
    x = pick("C")
    items.append(("연결 판단", f"\"{x[1]['phrase']} … {x[1]['C_phrase']}\" 에 A→C 연결이 있습니까?" if x else
                  "\"저자극 … 아침 저녁 편하게 쓸 수 있는\" 에 A→C 연결이 있습니까?", "있음 / 없음", "있음",
                  f"{x[1]['tag']} → {x[1]['C_tag']}" if x else "자극이 적다 → 피부에 부담이 없다"))
    x = pick("trap")                                             # 함정: 성질 두 개를 나열만 함
    items.append(("연결 판단", f"\"{x[1][0]['phrase']}. {x[1][1]['phrase']}.\" 에 A→C 연결이 있습니까?" if x else
                  "\"컬러는 좋아요. 1호는 좀 밝은 감이 있지만.\" 에 A→C 연결이 있습니까?", "있음 / 없음", "없음",
                  "A 두 개가 나열됨 (함정 문항)"))
    x = pick("V")
    items.append(("연결 판단", f"\"{x[1]['C_phrase']} … {x[1]['V_phrase']}\" 에서 C→V 연결은 무엇입니까? (결과 범주 → 가치)" if x else
                  "\"다크서클이 가려지니까요 … 피곤해 보인다는 말 듣는 게 싫거든요\" 에서 C→V 연결은 무엇입니까?", "결과 범주 → Schwartz 가치",
                  f"{ccname.get(x[1]['C_cat'], x[1]['C_cat'])} → {x[1]['V'][0]}" if x else "다크서클 가림 → 체면", "사슬 가치"))
    for k, ans in (("sent-1", "부정"), ("sent0", "중립")):
        x = pick(k) or pick("sent1")
        items.append(("감성", f"[{x[0]['topic']}] \"{x[1]['phrase']}\" 의 감성은 무엇입니까?" if x else "(재료 없음 — 연구자가 채움)",
                      "부정 / 중립 / 긍정", {1: "긍정", -1: "부정", 0: "중립"}[x[1]["sentiment"]] if x else ans,
                      f"꼬리표 {x[1]['tag']}" if x else ""))
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, ["코더 자격 시험 (10문항). 코드북('목록' 시트 또는 1_코드북_검토)과 4_추출_코딩의 '읽는 법'을 먼저 읽습니다.",
                f"{QUIZ_PASS}문항 이상 맞히면 코딩에 참여합니다. 떨어지면 틀린 문항 설명을 듣고, 문항을 바꿔 다시 봅니다.",
                "'답' 칸(연노랑)만 채웁니다. 범주 문항은 보기의 이름을 그대로 적습니다. C→V 문항은 '결과 → 가치' 꼴로 적습니다.",
                "채점: python3 experiments/fittwin/forms.py --run <run> --score-quiz 이 파일[,다른 응시자 파일]"], F)
    _sheet(wb, "시험", ["번호", "유형", "문항", "보기", "답"], [[i, t, q, o] for i, (t, q, o, _, _) in enumerate(items, 1)], 5,
           [5, 10, 70, 40, 24], F, B, HEAD, FILL, AL)
    wb.save(pq)
    wb, F, B, HEAD, FILL, AL = _wb()
    _guide(wb, ["자격 시험 정답지 — 연구자만 봅니다. '정답(초안)'은 LLM 추출·배정에서 만든 값이라 틀릴 수 있습니다.",
                "문항마다 확인하고, 고칠 것은 '확정 정답'에 적습니다 (비우면 초안을 정답으로 씀). 문항 자체를 바꿔도 됩니다 (응시용 파일도 같이).",
                "함정 문항(7번: A 두 개 나열)은 나열된 A 를 연결로 잘못 읽는 코더를 거릅니다."], F)
    _sheet(wb, "정답", ["번호", "유형", "문항", "정답(초안)", "근거", "확정 정답"], [[i, t, q, a, e] for i, (t, q, _, a, e) in enumerate(items, 1)],
           6, [5, 10, 70, 24, 30, 24], F, B, HEAD, FILL, AL)
    wb.save(pk)
    return f"0_코더_자격시험 {len(items)}문항 (+ 정답지: 연구자 확인)"


def score_quiz(lab, files):
    """응시 파일들 채점 → 사람마다 점수·통과 여부. 정답지의 '확정 정답'(없으면 초안)."""
    import pandas as pd
    s_ = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
    key = pd.read_excel(os.path.join(lab, "0_코더_자격시험_정답.xlsx"), sheet_name="정답", dtype=str)
    ans = {s_(r["번호"]): (s_(r.get("확정 정답")) or s_(r.get("정답(초안)"))) for _, r in key.iterrows()}
    unconf = sum(1 for _, r in key.iterrows() if not s_(r.get("확정 정답")))
    norm = lambda t: t.replace(" ", "").replace("→", ">").replace("->", ">")
    for f in files:
        df = pd.read_excel(f, sheet_name="시험", dtype=str)
        ok, wrong = 0, []
        for _, r in df.iterrows():
            k, a = s_(r["번호"]), s_(r.get("답"))
            good = bool(a) and (norm(a) == norm(ans.get(k, "")) or (">" in norm(ans.get(k, "")) and
                                                                     all(x in norm(a) for x in norm(ans[k]).split(">"))))
            ok += good
            if not good:
                wrong.append(k)
        print(f"{os.path.basename(f)}: {ok}/{len(df)} → {'통과' if ok >= QUIZ_PASS else '재시험'}"
              + (f" (틀린 문항 {', '.join(wrong)})" if wrong else ""))
    if unconf:
        print(f"주의: 확정 정답이 빈 문항 {unconf}개는 LLM 초안 정답으로 채점했습니다 (정답지를 먼저 확인하세요).")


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
    ap.add_argument("--score-quiz", default="", help="코더 자격 시험 응시 파일 (쉼표로 여러 명)")
    a = ap.parse_args()
    d = run_dir(a.run)
    lab = os.path.join(d, "labeling")
    os.makedirs(lab, exist_ok=True)
    if a.score_assign:
        return score_assign(d, a.score_assign)
    if a.score_assign_c:
        return score_assign(d, a.score_assign_c, "_key_assign_c.json", "결과 범주")
    if a.score_quiz:
        return score_quiz(lab, [f.strip() for f in a.score_quiz.split(",") if f.strip()])
    from assign import load_book
    book, _ = load_book(d)
    graph = read_json(os.path.join(d, "graph.json"))
    if a.score_coding:                                                             # 추출 정확도 (+ 코더 간 일치)
        return score_coding(d, [f.strip() for f in a.score_coding.split(",") if f.strip()])
    persons = {x.strip() for x in a.persons.split(",") if x.strip()} or {b["holder"] for b in graph["boxes"]}
    classes, amap = load_maps(d)
    try:
        book_c, _ = load_book(d, "C")
    except SystemExit:                                                             # 결과 코드북이 아직 없음
        book_c = None

    # 사람이 채우는 양식은 이미 있으면 덮어쓰지 않는다 (채운 답을 지키려고). 양식과 정답 열쇠(_key_*.json)는
    # 짝이라서 함께 건너뛴다 — 열쇠만 새로 쓰면 남아 있는 양식과 맞지 않게 된다.
    # 새 빈 양식이 필요하면 예전 파일의 이름을 바꾸거나 옮긴 뒤 다시 실행한다.
    def keep(name, key):
        if not os.path.exists(os.path.join(lab, name)):
            return None
        if key and not os.path.exists(os.path.join(lab, key)):
            return f"{name[:-5]} 이미 있음 (덮어쓰지 않음, 주의: 정답 열쇠 {key} 가 없어 채점할 수 없음)"
        return f"{name[:-5]} 이미 있음 (덮어쓰지 않음)"

    f2, f3, f4 = "2_Holdout_정답_확인.xlsx", "3_속성범주_배정_확인.xlsx", "4_추출_코딩.xlsx"
    msg2 = keep(f2, "_key_gold.json") or f"{f2[:-5]} {form_gold(d, os.path.join(lab, f2), persons, classes, amap)}줄"
    msg3 = keep(f3, "_key_assign.json") or f"{f3[:-5]} {form_assign(d, os.path.join(lab, f3), persons, a.n_assign, a.seed)}줄"
    msg4 = keep(f4, "_key_coding_sample.json")
    if not msg4:
        recs = [r for r in read_jsonl(os.path.join(d, "extract.jsonl")) if r["person"] in persons]
        sample = CD.sample_utterances(recs, a.per_person, a.seed)
        write_json(os.path.join(lab, "_key_coding_sample.json"), [r["utt_id"] for r in sample])
        form_coding(os.path.join(lab, f4), sample, book, book_c)
        msg4 = f"{f4[:-5]} {len(sample)}발화"
    msg0 = form_quiz(lab, graph, book, book_c, persons, a.seed)
    p3b = os.path.join(lab, "3b_결과범주_배정_확인.xlsx")
    if not os.path.exists(os.path.join(d, "assign_c.json")):
        msg3b = "3b 없음 (assign.py --slot C 를 먼저)"
    else:
        msg3b = keep("3b_결과범주_배정_확인.xlsx", "_key_assign_c.json") or \
            f"3b_결과범주_배정_확인 {form_assign_c(d, p3b, persons, a.n_assign_c, a.seed)}줄"
    print(f"양식: {msg0} · {msg2} · {msg3} · {msg3b} · {msg4} → {lab}\n"
          f"(1_코드북_검토.xlsx · 1b_결과코드북_검토.xlsx 는 codebook.py 가 만듦. "
          f"이미 있는 양식은 그대로 둠 — 새 빈 양식이 필요하면 예전 파일 이름을 바꾸고 다시 실행)")


if __name__ == "__main__":
    main()
