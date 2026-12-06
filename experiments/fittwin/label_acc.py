#!/usr/bin/env python3
"""(12/06) 라벨 정확도 점검 — TnT-LLM 식 짝 비교 (Wan et al., 2024). 사람은 범주를 통합하지 않고 검증만 한다.

python3 experiments/fittwin/label_acc.py --run mid_yt_v3                       # LLM 판정(전체) + 사람 양식 3c (100문항)
python3 experiments/fittwin/label_acc.py --run mid_yt_v3 --score 3c_채움.xlsx    # 사람 판정 채점 → label_acc.md
python3 experiments/fittwin/label_acc.py --run mid_yt_v4 --judge-slots A --extra 400    # LLM 은 A 만 판정 + 다른 판정자용 추가 표본
python3 experiments/fittwin/label_acc.py --run mid_yt_v4 --score 3c_..._Claude판정.xlsx --who Claude   # 사람이 아닌 판정자 (따로 표시)

무엇을
  배정된 꼬리표마다 '배정된 범주'와 '같은 묶음의 다른 범주 하나(무작위)'를 순서를 섞어 보여 주고 더 맞는 쪽을 고르게 한다
  (둘 다 맞지 않으면 0). 배정된 범주를 고른 비율 = 라벨 정확도. TnT 는 정답 라벨과 무작위 오답 라벨 중 고르게 했다.
  - LLM 판정: 배정된 꼬리표 전체 (20개씩 한 번 호출, 값쌈)
  - 사람 판정: 그중 표본 (기본 A 50 + C 50) → labeling/3c_라벨정확도_확인.xlsx (이미 있으면 덮어쓰지 않음)
  - 채점: 사람 정확도, 같은 문항의 LLM 정확도, 사람–LLM 판정 일치(비율 · Cohen κ). 일치가 높으면 전체에 대한 LLM 판정을 믿을 근거
  - (12/06) --judge-slots A: LLM(DeepSeek) 판정을 A 칸만 한다 (C 는 사람·다른 판정자만). 판정 안 한 칸은 '—'.
  - (12/06) --extra N: 사람 양식에 없는 문항 N개를 더 뽑아 3c_추가표본.xlsx 로 만든다 (다른 판정자용, 정확도 추정 표본 늘리기).
  - (12/06) --who 이름: 채점할 파일을 누가 채웠는지. 기본 '사람'. Claude 등이 채운 판정은 '## Claude 판정' 절로 따로 적는다
    (사람 판정으로 보고하지 않는다).
양식 3·3b(배정 확인, κ)와 함께 쓴다: 3·3b 는 '범주 목록 전체에서 고르기', 3c 는 '둘 중 고르기'라 부담이 작다.
입력: codebook.json · codebook_c.json · assign.json · assign_c.json (assign.py 를 먼저)
"""
import argparse, os, random
from collections import Counter
from ftcommon import run_dir, read_jsonl, read_json, write_json, get_llm, parse_json, C_GROUP
import assign as AS

SYSTEM = "너는 소비자 연구의 코딩 검토자다. 꼬리표마다 두 범주 중 더 맞는 쪽을 고른다. JSON으로만 답한다."
USER = """{what}
각 문항에서 꼬리표에 더 맞는 범주를 1 또는 2로 고르라. 둘 다 맞지 않으면 0.
{items}
JSON: {{"items": [{{"no": 번호, "choice": 0 또는 1 또는 2}}]}}"""
WHAT = {"A": "속성(A) 범주: 대상의 성질을 재는 양극 척도다.", "C": "결과(C) 범주: 쓰는 사람에게 생기는 일을 재는 양극 척도다."}


def cat_line(c):
    return f"{c['name']} ({c.get('definition', '')}; + {c.get('plus', '')} / − {c.get('minus', '')})"


def build_items(d, seed):
    """→ [{slot, dom, tag, ex, cat, other, correct(1|2), opt1, opt2}] 배정된 꼬리표 전체."""
    recs = read_jsonl(os.path.join(d, "extract.jsonl")) + read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    rnd = random.Random(seed)
    items = []
    book, _ = AS.load_book(d)
    info = AS.collect(recs)
    amap = read_json(os.path.join(d, "assign.json"))["map"]
    byid = {c["id"]: c for cats in book["domains"].values() for c in cats}
    for (dom, t), v in sorted(info.items()):
        cid = (amap.get(dom, {}).get(t) or {}).get("cat")
        if not cid or cid not in byid:
            continue
        others = [c for c in AS.allowed(book, dom) if c["id"] != cid]
        if not others:
            continue
        items.append(("A", dom, t, v["ex"], byid[cid], rnd.choice(others)))
    if os.path.exists(os.path.join(d, "assign_c.json")):
        book_c, _ = AS.load_book(d, "C")
        cats = book_c["domains"].get(C_GROUP, [])
        byid_c = {c["id"]: c for c in cats}
        info_c = AS.collect_c(recs)
        amap_c = read_json(os.path.join(d, "assign_c.json"))["map"]
        for t, v in sorted(info_c.items()):
            cid = (amap_c.get(t) or {}).get("cat")
            if not cid or cid not in byid_c or len(cats) < 2:
                continue
            items.append(("C", C_GROUP, t, v["ex"], byid_c[cid], rnd.choice([c for c in cats if c["id"] != cid])))
    out = []
    for slot, dom, t, ex, cat, other in items:
        first = rnd.random() < 0.5
        out.append({"slot": slot, "dom": dom, "tag": t, "ex": ex, "cat": cat["id"], "other": other["id"],
                    "correct": 1 if first else 2, "opt1": cat_line(cat if first else other), "opt2": cat_line(other if first else cat)})
    return out


def llm_judge(llm, items):
    """→ 문항마다 0/1/2. 모의 모드는 정답을 고른다 (형식 점검용)."""
    if llm is None:
        return [it["correct"] for it in items]
    res = [None] * len(items)
    for slot in ("A", "C"):
        idx = [i for i, it in enumerate(items) if it["slot"] == slot]
        for s in range(0, len(idx), 20):
            chunk = idx[s:s + 20]
            lines = "\n".join(f"{j + 1}. 꼬리표: {items[i]['tag']} (예: {items[i]['ex']})\n   1) {items[i]['opt1']}\n   2) {items[i]['opt2']}"
                              for j, i in enumerate(chunk))
            text, _ = llm.chat(system=SYSTEM, user=USER.format(what=WHAT[slot], items=lines), temperature=0, max_tokens=1500,
                               seed=0, json_mode=True)
            got = {}
            for it in ((parse_json(text) or {}).get("items") or []):
                try:
                    got[int(it.get("no")) - 1] = int(it.get("choice"))
                except (TypeError, ValueError):
                    continue
            for j, i in enumerate(chunk):
                res[i] = got.get(j) if got.get(j) in (0, 1, 2) else None
    return res


def kappa(x, y):
    n = len(x)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def acc_line(items, ch):
    ok = [c == it["correct"] for it, c in zip(items, ch) if c is not None]
    return (sum(ok) / len(ok) if ok else float("nan")), len(ok)


def form(path, sample):
    import openpyxl
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = openpyxl.Workbook()
    g = wb.active
    g.title = "읽는 법"
    for i, s in enumerate([
        "3c 라벨 정확도 확인 (TnT-LLM 식 짝 비교). 사람은 범주를 만들거나 합치지 않고, 배정이 맞는지만 확인합니다.",
        "문항마다 꼬리표(원문에서 뽑은 짧은 말)와 범주 두 개가 있습니다. 꼬리표에 더 맞는 범주를 '고른 것' 칸에 1 또는 2로 적습니다.",
        "둘 다 맞지 않으면 0. 어느 쪽이 모델이 고른 범주인지는 숨겼습니다 (순서는 무작위).",
        "칸 A = 속성 범주 (대상의 성질), 칸 C = 결과 범주 (쓰는 사람에게 생기는 일).",
        "다 채우면: python3 experiments/fittwin/label_acc.py --run <run> --score 이 파일"], 1):
        g.cell(i, 1, s)
    g.column_dimensions["A"].width = 120
    ws = wb.create_sheet("확인")
    head = ["번호", "칸", "꼬리표", "예 (대상: 구절)", "범주 1", "범주 2", "고른 것 (1/2/0)", "메모"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
    for n, it in enumerate(sample, 1):
        ws.append([n, it["slot"], it["tag"], it["ex"], it["opt1"], it["opt2"], None, None])
    for col, w in zip("ABCDEFGH", (6, 5, 28, 40, 50, 50, 12, 20)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"1,2,0"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"G2:G{len(sample) + 1}")
    wb.save(path)


def score(d, path, rep, who="사람"):
    import openpyxl
    kname = "_key_label_acc_extra.json" if "추가표본" in os.path.basename(path) else "_key_label_acc.json"
    key = read_json(os.path.join(d, "labeling", kname))
    ws = openpyxl.load_workbook(path)["확인"]
    hum, lm, its = [], [], []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None or r[6] in (None, ""):
            continue
        k = key[str(int(r[0]))]
        try:
            hum.append(int(r[6]))
        except (TypeError, ValueError):
            continue
        lm.append(k["llm"])
        its.append(k)
    L = rep + ["", f"## {who} 판정 ({os.path.basename(path)})", "", f"| 칸 | 문항 | {who} 정확도 | 같은 문항 LLM 정확도 | {who}–LLM 일치 | Cohen κ |",
               "|---|---|---|---|---|---|"]
    for slot in ("A", "C", "전체"):
        idx = [i for i, k in enumerate(its) if slot == "전체" or k["slot"] == slot]
        if not idx:
            continue
        h = [hum[i] for i in idx]
        hacc = sum(h[j] == its[i]["correct"] for j, i in enumerate(idx)) / len(idx)
        both = [(hum[i], lm[i], its[i]) for i in idx if lm[i] is not None]   # LLM 이 판정한 문항만 (--judge-slots)
        if both:
            macc = f"{sum(m == k['correct'] for _, m, k in both) / len(both):.1%}"
            agree = f"{sum(x == m for x, m, _ in both) / len(both):.1%}"
            kap = f"{kappa([x for x, _, _ in both], [m for _, m, _ in both]):.3f}"
        else:
            macc = agree = kap = "— (LLM 판정 안 함)"
        L.append(f"| {slot} | {len(idx)} | {hacc:.1%} | {macc} | {agree} | {kap} |")
    L += ["", f"- {who} 정확도 = '배정된 범주'를 고른 비율. 낮으면 배정이나 범주 정의가 문제.",
          f"- {who}–LLM 일치가 높으면 전체 LLM 판정을 믿을 근거가 된다 (TnT 도 LLM 평가자와 사람의 일치를 보고)."]
    if who != "사람":
        L.append(f"- 주의: {who} 판정은 사람 판정이 아니다. 같은 모델이 만든 범주·배정을 판정하면 독립 검증이 아니다.")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=50, help="사람 양식에 넣을 칸당 문항 수 (A·C 각각)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", default="", help="사람이 채운 3c_라벨정확도_확인.xlsx")
    ap.add_argument("--who", default="사람", help="--score 파일을 채운 판정자 (기본 사람; 예: Claude)")
    ap.add_argument("--judge-slots", default="A,C", help="LLM 이 판정할 칸 (쉼표). 예: A = C 는 LLM 판정 안 함")
    ap.add_argument("--extra", type=int, default=0, help="사람 양식 밖 문항 N개로 3c_추가표본.xlsx 만들기 (다른 판정자용)")
    a = ap.parse_args()
    d = run_dir(a.run)
    lab = os.path.join(d, "labeling")
    os.makedirs(lab, exist_ok=True)
    rep_p = os.path.join(d, "label_acc.md")
    if a.score:
        base = open(rep_p, encoding="utf-8").read().splitlines() if os.path.exists(rep_p) else ["# 라벨 정확도"]
        path = a.score if os.path.exists(a.score) else os.path.join(lab, a.score)
        head = f"## {a.who} 판정 ({os.path.basename(path)})"
        i0 = next((i for i, x in enumerate(base) if x == head), None)     # 같은 판정자·같은 파일의 예전 결과만 바꿔 씀
        if i0 is not None:
            i1 = next((i for i in range(i0 + 1, len(base)) if base[i].startswith("## ")), len(base))
            base = base[:i0] + base[i1:]
            while base and base[-1] == "":
                base.pop()
        open(rep_p, "w", encoding="utf-8").write("\n".join(score(d, path, base, a.who)) + "\n")
        print(f"→ {rep_p}")
        return
    items = build_items(d, a.seed)
    if not items:
        raise SystemExit("배정된 꼬리표가 없습니다. assign.py (A) · assign.py --slot C 를 먼저 실행하세요.")
    llm = get_llm("tagger")
    js = {x.strip() for x in a.judge_slots.split(",") if x.strip()}
    sel = [i for i, it in enumerate(items) if it["slot"] in js]
    got = llm_judge(llm, [items[i] for i in sel])
    ch = [None] * len(items)
    for i, c in zip(sel, got):
        ch[i] = c
    L = ["# 라벨 정확도 (TnT-LLM 식 짝 비교) — label_acc.py", "",
         "- 문항 = 배정된 꼬리표 하나 × (배정된 범주 vs 같은 묶음의 다른 범주 하나, 순서 무작위). 0 = 둘 다 아님",
         "- 정확도 = 배정된 범주를 고른 비율 (우연이면 약 50%)", "", "## LLM 판정 (배정된 꼬리표 전체)", "",
         "| 칸 | 문항 | 정확도 | 둘 다 아님 | 답 없음 |", "|---|---|---|---|---|"]
    for slot in ("A", "C"):
        sub = [(it, c) for it, c in zip(items, ch) if it["slot"] == slot]
        if not sub:
            continue
        if slot not in js:
            L.append(f"| {slot} | {len(sub)} | — (LLM 판정 안 함: --judge-slots) | — | — |")
            continue
        acc, n = acc_line([x for x, _ in sub], [c for _, c in sub])
        L.append(f"| {slot} | {len(sub)} | {acc:.1%} | {sum(c == 0 for _, c in sub)} | {sum(c is None for _, c in sub)} |")
    wrong = [(it, c) for it, c in zip(items, ch) if c is not None and c != it["correct"]]
    if wrong:
        L += ["", "### LLM 이 배정과 다르게 고른 예 (최대 15개)", "", "| 칸 | 꼬리표 | 배정된 범주 | LLM 이 고른 것 |", "|---|---|---|---|"]
        for it, c in wrong[:15]:
            got = "둘 다 아님" if c == 0 else (it["opt1"] if c == 1 else it["opt2"]).split(" (")[0]
            L.append(f"| {it['slot']} | {it['tag']} | {(it['opt1'] if it['correct'] == 1 else it['opt2']).split(' (')[0]} | {got} |")
    open(rep_p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    # 사람 양식 (이미 있으면 덮어쓰지 않음 — 채운 답 보호)
    fp = os.path.join(lab, "3c_라벨정확도_확인.xlsx")
    kp = os.path.join(lab, "_key_label_acc.json")
    if os.path.exists(fp):
        msg = "3c 이미 있음 (덮어쓰지 않음)"
    else:
        rnd = random.Random(a.seed + 1)
        sample = []
        for slot in ("A", "C"):
            pool = [(it, c) for it, c in zip(items, ch) if it["slot"] == slot]
            sample += rnd.sample(pool, min(a.n, len(pool)))
        rnd.shuffle(sample)
        form(fp, [it for it, _ in sample])
        write_json(kp, {str(n): {"slot": it["slot"], "dom": it["dom"], "tag": it["tag"], "cat": it["cat"], "other": it["other"],
                                 "correct": it["correct"], "llm": c} for n, (it, c) in enumerate(sample, 1)})
        msg = f"3c_라벨정확도_확인 {len(sample)}문항"
    if a.extra:
        ep = os.path.join(lab, "3c_추가표본.xlsx")
        if os.path.exists(ep):
            msg += " · 3c_추가표본 이미 있음 (덮어쓰지 않음)"
        else:
            used = {(k["slot"], k["dom"], k["tag"]) for k in read_json(kp).values()}
            pool = [(it, c) for it, c in zip(items, ch) if (it["slot"], it["dom"], it["tag"]) not in used]
            ext = random.Random(a.seed + 2).sample(pool, min(a.extra, len(pool)))
            form(ep, [it for it, _ in ext])
            write_json(os.path.join(lab, "_key_label_acc_extra.json"),
                       {str(n): {"slot": it["slot"], "dom": it["dom"], "tag": it["tag"], "cat": it["cat"], "other": it["other"],
                                 "correct": it["correct"], "llm": c} for n, (it, c) in enumerate(ext, 1)})
            msg += f" · 3c_추가표본 {len(ext)}문항"
    print(f"LLM 판정 {len(sel)}문항 (칸 {a.judge_slots}) → {rep_p} · 사람 양식: {msg} → {lab}")


if __name__ == "__main__":
    main()
