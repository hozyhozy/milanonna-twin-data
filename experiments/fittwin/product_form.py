#!/usr/bin/env python3
"""제품 정보 수집 양식 (12/07) — 처음 보는 제품의 속성 위치(m_제품)를 사람이 모으기 위한 목록과 항목표.

.venv-st/bin/python experiments/fittwin/product_form.py --run as5
→ run 폴더 labeling/5_제품정보_수집.xlsx (새 파일. 이미 있으면 멈춘다 — 사람이 채우는 양식이라 덮어쓰지 않음)

시트
  읽어 주세요   목적 · 지킬 규칙 (정답을 보지 않음, 그 인플루언서의 리뷰를 쓰지 않음, 출처 날짜)
  수집 목록     뷰티 · 패션 Holdout · Dev 질의의 대상을 '대상 하나 = 한 줄'로. 정답(찬반)은 넣지 않는다.
                우선 표본 = Holdout 거절 전부 + 같은 수의 지지 · 조건부 (무작위, seed 0) + Dev 200 (무작위). 어느 줄이 어느 정답인지는 적지 않는다.
  속성 위치     (선택) 대상 × A 범주마다 제품이 + 쪽인지 − 쪽인지와 근거 원문
  수집 항목     분야별로 모을 정보와 대응하는 A 범주
  A 범주        뷰티 · 패션 A 코드북 (정의 · + 쪽 · − 쪽)
"""
import argparse, os, random, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json  # noqa: E402
from graph import load_maps  # noqa: E402
from eval_t6 import make_queries  # noqa: E402

DOMS = ("뷰티", "패션")
FIELDS = {
    "뷰티": [
        ("식별", "브랜드 · 정확한 제품명 · 호수/색상명", "—"),
        ("식별", "출시 시기 (연-월)", "—"),
        ("가격", "정가 · 용량 (원/ml 계산용)", "D02-14 경제성"),
        ("제형", "제형 · 텍스처 (예: 크림, 젤, 오일, 쿠션, 파우더, 펄 유무)", "D02-01 제형"),
        ("마무리", "마무리감 (매트 · 세미매트 · 글로우 · 촉촉)", "D02-07 사용감 · D02-01 제형"),
        ("발림", "발림 · 밀착 설명", "D02-02 발림성 · D02-03 흡수력"),
        ("커버", "커버력 주장 (라이트 · 미디엄 · 풀)", "D02-06 커버력"),
        ("지속", "지속력 주장 (예: 24시간, 묻어남 방지)", "D02-04 지속력"),
        ("색", "발색 · 색감 (쿨/웜 톤, 채도)", "D02-05 발색"),
        ("향", "향 유무 · 종류", "D02-08 향"),
        ("성분", "주요 성분 · 무첨가 표시", "D02-09 성분"),
        ("피부", "권장 피부 타입 · 민감 피부 표시", "D02-10 피부적합성"),
        ("효과", "기능 주장 (미백 · 주름 · SPF/PA 등)", "D02-11 효과"),
        ("안전", "자극 테스트 · 인증", "D02-13 안전성"),
        ("용기", "용기 · 도구 형태 (튜브, 펌프, 퍼프, 브러시)", "D02-12 편의성 · D02-15 디자인"),
        ("남의 평", "다른 소비자 평: 평점 · 리뷰 수 · 자주 나오는 장점 3 · 단점 3 (출처 · 기준 날짜)", "여러 범주"),
    ],
    "패션": [
        ("식별", "브랜드 · 정확한 제품명 · 색상", "—"),
        ("식별", "출시 시즌 (연-계절)", "—"),
        ("가격", "정가 · 할인가", "D01-08 가격"),
        ("소재", "소재 혼용률 (예: 면 100%, 울 70 · 나일론 30)", "D01-02 소재"),
        ("착용", "두께 · 신축성 · 안감 · 비침", "D01-01 착용감"),
        ("핏", "핏 (오버 · 레귤러 · 슬림 · 와이드)", "D01-05 핏"),
        ("치수", "실측 사이즈 · 기장 · 사이즈 범위", "D01-14 신체적합"),
        ("색", "색상 · 색상 수", "D01-03 색상"),
        ("디자인", "디자인 디테일 (칼라, 포켓, 패턴, 로고)", "D01-04 디자인"),
        ("스타일", "스타일 분류 (캐주얼 · 미니멀 · 클래식 · 스트릿 등)", "D01-06 스타일 · D01-15 스타일링"),
        ("관리", "세탁 · 관리법 (드라이, 손세탁, 보풀)", "D01-12 관리성"),
        ("실용", "수납 · 계절 활용 · 다용도", "D01-07 실용성"),
        ("희소", "한정판 · 콜라보 여부", "D01-09 희소성"),
        ("브랜드", "브랜드 위치 (가격대 · 국내/해외)", "D01-10 브랜드"),
        ("남의 평", "다른 소비자 평: 평점 · 리뷰 수 · 품질 · 사이즈 후기 장단점 3개씩 (출처 · 기준 날짜)", "D01-11 품질 · D01-14 신체적합"),
    ],
}
README = [
    "목적: 처음 보는 제품이 각 속성에서 어느 쪽인지(예: 지속력 + / −)를 모아 트윈의 m_제품(f) 자리에 넣는다.",
    "규칙 1. 이 양식에는 정답(그 사람의 찬반)이 없다. 수집하는 사람은 정답이나 그 인플루언서의 해당 영상 평가를 보지 않는다.",
    "규칙 2. 그 인플루언서 본인의 리뷰 · 영상 · 글은 출처로 쓰지 않는다 (정답이 새어 들어감).",
    "규칙 3. 출처 날짜가 영상 날짜보다 앞서면 가장 좋다. 날짜를 모르면 '모름'이라고 적는다.",
    "규칙 4. 출처 URL 과 날짜를 적고, 속성 근거는 원문 그대로 붙인다 (나중에 범주로 바꿀 때 확인하기 위함).",
    "규칙 5. 사이트 이용 약관을 지킨다. 자동 대량 수집은 허용된 곳에서만 한다.",
    "구체성: 제품(브랜드+제품명) / 브랜드·라인 / 일반 종류(예: 청바지, 다크 컬러 섀도우) / 제품 아님. 자동 추정은 '대상 = 종류'만 '일반 종류'로 적었고 나머지는 '확인 필요'다.",
    "일반 종류는 제품 페이지가 없다. 이름 자체가 속성을 말하면(예: 스웨이드 로퍼 → 소재) 속성 위치 시트에만 적는다.",
    "자막 오인식으로 이름이 틀릴 수 있다 (예: '파타이 재형'). 영상 ID 와 날짜로 실제 제품을 확인하되, 그 장면의 평가는 기록하지 않는다.",
    "최소로 할 일: 우선 표본 줄에 브랜드 · 제품명 · 공식 설명 원문 · 출처를 채운다. 속성 위치는 우리가 범주로 바꿀 수 있다.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dev-n", type=int, default=200)
    a = ap.parse_args()
    d = run_dir(a.run)
    out = os.path.join(d, "labeling", "5_제품정보_수집.xlsx")
    if os.path.exists(out):
        raise SystemExit(f"이미 있음 — 사람이 채우는 양식이라 덮어쓰지 않습니다: {out}")
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    boxes = read_json(os.path.join(d, "graph.json"))["boxes"]
    classes, amap = load_maps(d)
    persons = {b["holder"] for b in boxes}
    cb = read_json(os.path.join(d, "codebook.json"))
    rng = random.Random(0)

    def load(fname, prefix):
        return [q for q in make_queries(d, persons, amap, classes, fname=fname, prefix=prefix) if q["domain"] in DOMS]
    hq, dq = load("extract_holdout.jsonl", "HQ"), load("extract_dev.jsonl", "DQ")
    own = defaultdict(set)                                                         # 처음 보는 대상 (이름이 같은지만, 대략)
    for b in boxes:
        own[b["holder"]].add(b["topic"].strip())
    pri = set()
    by = defaultdict(list)
    for q in hq:
        by[q["gold"]].append(q["id"])
    k = len(by["거절"])
    pri |= set(by["거절"])
    for g in ("지지", "조건부"):
        pri |= set(rng.sample(by[g], min(k, len(by[g]))))
    pri |= set(rng.sample([q["id"] for q in dq], min(a.dev_n, len(dq))))

    T = {}                                                                         # 대상 한 줄
    for split, qs in (("Holdout", hq), ("Dev", dq)):
        for q in qs:
            key = (q["topic"].strip(), q["kind"].strip(), q["domain"])
            t = T.setdefault(key, {"ids": [], "splits": set(), "persons": set(), "videos": set(), "dates": set(), "pri": False, "unseen": False})
            t["ids"].append(q["id"])
            t["splits"].add(split)
            t["persons"].add(q["holder"])
            t["pri"] |= q["id"] in pri
            t["unseen"] |= split == "Holdout" and key[0] not in own[q["holder"]]
            for e in q.get("evidence") or []:
                t["videos"].add(str(e).rsplit("_", 1)[0])
            if q.get("date"):
                t["dates"].add(q["date"])
    items = sorted(T.items(), key=lambda kv: (not kv[1]["pri"], "Holdout" not in kv[1]["splits"], kv[0][2], kv[0][1], kv[0][0]))

    wb = Workbook()
    H = Font(bold=True)
    fill = PatternFill("solid", fgColor="FFF2CC")
    ws = wb.active
    ws.title = "읽어 주세요"
    ws.append(["제품 정보 수집 양식 (product_form.py, run " + a.run + ")"])
    ws["A1"].font = Font(bold=True, size=13)
    for line in README:
        ws.append([line])
    ws.append([])
    ws.append([f"대상 {len(items)}개 (Holdout 질의 {len(hq)} · Dev 질의 {len(dq)}, 뷰티 · 패션만). 우선 표본 대상 {sum(t['pri'] for _, t in items)}개 — 이것부터 채운다."])
    ws.column_dimensions["A"].width = 130

    ws = wb.create_sheet("수집 목록")
    head = ["대상 번호", "우선 표본", "구간", "분야", "종류", "대상 이름 (자막)", "처음 보는 대상", "사람 (가명)", "영상 ID", "영상 날짜", "질의 ID",
            "구체성", "브랜드", "정확한 제품명 · 호수/색상", "정가 (원)", "출시 시기", "공식 설명 원문", "다른 소비자 평 요약 (장점 · 단점)",
            "출처 1 URL", "출처 1 종류", "출처 1 날짜", "출처 2 URL", "출처 2 종류", "출처 2 날짜", "메모"]
    ws.append(head)
    for c in ws[1]:
        c.font = H
    for i, ((topic, kind, dom), t) in enumerate(items, 1):
        ws.append([f"T{i:04d}", "예" if t["pri"] else "", " · ".join(sorted(t["splits"])), dom, kind, topic,
                   "예" if t["unseen"] else "", " · ".join(sorted(t["persons"])), " · ".join(sorted(t["videos"])),
                   " · ".join(sorted(t["dates"])), " · ".join(t["ids"]), "일반 종류" if topic == kind else "확인 필요"])
        for col in range(13, len(head) + 1):
            ws.cell(row=i + 1, column=col).fill = fill
    dv = DataValidation(type="list", formula1='"제품,브랜드·라인,일반 종류,제품 아님,확인 필요"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"공식 상세,쇼핑몰 리뷰,기사·보도,다른 블로그·영상,기타"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"L2:L{len(items) + 1}")
    for col in ("T", "W"):
        dv2.add(f"{col}2:{col}{len(items) + 1}")
    for col, w in zip("ABCDEFGHIJKLMNOPQRSTUVWXY", [9, 8, 13, 7, 12, 28, 8, 12, 16, 12, 18, 12, 14, 26, 10, 10, 40, 40, 30, 12, 11, 30, 12, 11, 20]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "G2"
    ws.auto_filter.ref = f"A1:Y{len(items) + 1}"

    ws = wb.create_sheet("속성 위치")
    ws.append(["대상 번호", "A 범주 ID", "A 범주 이름", "제품 위치 (+ / − / 중간)", "근거 원문", "출처 URL", "출처 날짜"])
    for c in ws[1]:
        c.font = H
    dv3 = DataValidation(type="list", formula1='"+,−,중간"', allow_blank=True)
    ws.add_data_validation(dv3)
    dv3.add("D2:D3000")
    for col, w in zip("ABCDEFG", [10, 10, 14, 14, 60, 30, 11]):
        ws.column_dimensions[col].width = w

    ws = wb.create_sheet("수집 항목")
    ws.append(["분야", "묶음", "모을 정보", "대응 A 범주"])
    for c in ws[1]:
        c.font = H
    for dom, rows in FIELDS.items():
        for r in rows:
            ws.append([dom, *r])
    for col, w in zip("ABCD", [7, 9, 70, 28]):
        ws.column_dimensions[col].width = w

    ws = wb.create_sheet("A 범주")
    ws.append(["분야", "ID", "이름", "정의", "+ 쪽", "− 쪽", "예"])
    for c in ws[1]:
        c.font = H
    for dom in DOMS:
        for c in cb["domains"][dom]:
            ws.append([dom, c["id"], c["name"], c.get("definition", ""), c.get("plus", ""), c.get("minus", ""), " · ".join(c.get("examples", []))])
    for col, w in zip("ABCDEFG", [7, 9, 12, 50, 40, 40, 30]):
        ws.column_dimensions[col].width = w
    for s in wb.worksheets:
        for row in s.iter_rows():
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(out)
    print("→", out, f"· 대상 {len(items)} (우선 표본 {sum(t['pri'] for _, t in items)}) · Holdout 질의 {len(hq)} · Dev 질의 {len(dq)}")


if __name__ == "__main__":
    main()
