#!/usr/bin/env python3
"""추출 검증 (사람 코딩 vs 모델) — Boughanmi et al. (2025)의 검증 순서 가–라 + MECOL 의 마(연결 일치도).

.venv-st/bin/python experiments/fittwin/validate_t6.py --run mid --coding labeling/4_코더1.xlsx[,4_코더2.xlsx]
.venv-st/bin/python experiments/fittwin/validate_t6.py --run mid --coding 4_합의.xlsx --twins --persons P01,P02

사람 코딩 = forms.py 의 4_추출_코딩.xlsx (표본 발화 labeling/_key_coding_sample.json). 모델 = 같은 발화의 graph.json 상자.
코더가 둘이면 코더1을 정답으로 쓰고, 코더 간 일치도 함께 보고한다 (합의본이 있으면 그것을 코더1 자리에).

  가. 일치도 · Krippendorff α — 층별 (A 속성 범주 · C 결과 범주 · V 가치) '발화 × 요소' 있음/없음 단위,
      + 감성 (둘 다 같은 A 범주를 낸 의견의 긍정/중립/부정)
  나. 언급 분포 KS — 발화마다 언급한 요소 수의 분포 (사람 vs 모델), 층별. 범주별 언급률 차이 표도 함께
  다. 상관 구조 Jennrich — A 범주 있음/없음의 상관 행렬 (사람 vs 모델). 같은 발화라 독립 가정이 깨지므로 기술 지표로만
  라. (--twins) 외부 기준 예측 — 표본 발화만으로 트윈을 두 번 만든다 (사람 코딩 / 모델 추출).
      같은 Holdout 질의의 찬반 macro-F1 을 비교한다 (논문: 사람·LLM 감성이 평점을 같은 R² .74 로 예측).
      표본이 작아 트윈이 약하다. 비교가 목적이다 (두 값이 비슷한가).
  마. 연결 일치도 — A→C · C→V 짝의 F1 과 α (HVM 의 재료가 사람과 같은가)

출력: run 폴더 validate_t6.md (+ --twins 면 <run>__twin_human, <run>__twin_model 폴더)
"""
import argparse, os, re, shutil, subprocess, sys
from collections import Counter, defaultdict
import numpy as np
from ftcommon import run_dir, read_json, read_jsonl, write_json, write_jsonl, SCHWARTZ19, COMMON, SMALL
import agree as AG
import forms as FM

HERE = os.path.dirname(os.path.abspath(__file__))


def universes(d, gold_sets, model_sets):
    """층마다 요소 목록. A·C 는 코드북 범주 전체, V 는 19칸, 연결은 한 번이라도 쓰인 짝."""
    from assign import load_book, active_cats
    book, _ = load_book(d)
    A = sorted({c["id"] for cats in active_cats(book).values() for c in cats})
    try:
        bc, _ = load_book(d, "C")
        C = sorted({c["id"] for cats in active_cats(bc).values() for c in cats})
    except SystemExit:
        C = []
    seen = lambda k: sorted({x for S in (gold_sets, model_sets) for s in S.values() for x in s.get(k, set())}, key=str)
    return {"A": A, "C": C or seen("C"), "V": list(SCHWARTZ19), "A→C": seen("A→C"), "C→V": seen("C→V")}


def sentiment_pairs(model, gold, utts):
    """둘 다 같은 A 범주를 낸 의견의 감성 짝 (발화 안에서 범주로 맞춤)."""
    pairs = []
    for u in utts:
        m = {o[0]: o[2] for s in model.get(u, []) for o in s["ops"]}
        g = {o[0]: o[2] for s in gold.get(u, []) for o in s["ops"]}
        pairs += [(m[k], g[k]) for k in m.keys() & g.keys()]
    return pairs


def layer_report(model, gold, utts, U, L, title):
    """가 · 나 · 마 를 한 번에. → 표 줄들, 요약 사전."""
    ms = {u: FM.utt_sets(model.get(u, [])) for u in utts}
    gs = {u: FM.utt_sets(gold.get(u, [])) for u in utts}
    L += [f"## {title}", "", "| 층 | 요소 수 | 단위 | 일치도 | α | 사람 언급 | 모델 언급 | 둘 다 | F1 | KS D (발화당 언급 수) | KS p |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for k in ("A", "C", "V", "A→C", "C→V"):
        units = AG.presence_units(ms, gs, utts, k, U[k])
        agr, al = AG.agreement(units), AG.alpha_nominal([(a, b) for *_, a, b in units])
        nm, ng = sum(a for *_, a, _ in units), sum(b for *_, b in units)
        both = sum(a and b for *_, a, b in units)
        f1 = 2 * both / (nm + ng) if nm + ng else float("nan")
        D, p = AG.ks_2samp([len(ms[u][k]) for u in utts], [len(gs[u][k]) for u in utts])
        out[k] = {"agree": agr, "alpha": al, "f1": f1}
        L.append(f"| {k} | {len(U[k])} | {len(units)} | {agr:.3f} | {al:.3f} | {ng} | {nm} | {both} | {f1:.3f} | {D:.3f} | {p:.3f} |")
    sp = sentiment_pairs(model, gold, utts)
    out["감성"] = {"alpha": AG.alpha_nominal(sp), "agree": sum(a == b for a, b in sp) / len(sp) if sp else float("nan"), "n": len(sp)}
    L += ["", f"- 감성 (둘 다 같은 A 범주를 낸 의견 {len(sp)}개): 일치도 {out['감성']['agree']:.3f} · α {out['감성']['alpha']:.3f}",
          "- 일치도는 '없음–없음'이 많아 부풀기 쉽다. α 와 F1(있음끼리의 일치)을 함께 본다.",
          "- KS: 발화마다 언급한 요소 수의 분포가 같은가 (p 가 크면 다르다는 증거가 없음; 논문 A 언급 KS p = .788)", ""]
    return out, ms, gs


def rate_table(ms, gs, utts, U, k, names, L, top=10):
    """범주별 언급률 (사람 vs 모델) 차이가 큰 순."""
    n = len(utts) or 1
    rows = []
    for e in U[k]:
        rg = sum(e in gs[u][k] for u in utts) / n
        rm = sum(e in ms[u][k] for u in utts) / n
        if rg or rm:
            rows.append((abs(rg - rm), e, rg, rm))
    if rows:
        L += [f"### 범주별 언급률 ({k}) — 차이가 큰 순 {top}개", "", "| 요소 | 이름 | 사람 | 모델 | 차이 |", "|---|---|---|---|---|"]
        L += [f"| {e} | {names.get(e, '')} | {rg:.1%} | {rm:.1%} | {rm - rg:+.1%} |" for _, e, rg, rm in sorted(rows, reverse=True)[:top]]
        L.append("")


def jennrich_report(ms, gs, utts, U, L, min_n=5):
    """다. A 범주 있음/없음의 상관 구조 (사람 vs 모델)."""
    cols = [e for e in U["A"] if sum(e in gs[u]["A"] for u in utts) >= min_n and sum(e in ms[u]["A"] for u in utts) >= min_n]
    L += ["## 다. 상관 구조 (Jennrich 검정, A 범주)", ""]
    if len(cols) < 3:
        L += [f"- 사람·모델 모두 {min_n}번 이상 나온 A 범주가 {len(cols)}개라 검정하지 않음 (3개 이상 필요). 사람 코딩을 더 모으세요.", ""]
        return
    G = np.array([[int(e in gs[u]["A"]) for e in cols] for u in utts])
    M = np.array([[int(e in ms[u]["A"]) for e in cols] for u in utts])
    keep = [j for j in range(len(cols)) if G[:, j].std() > 0 and M[:, j].std() > 0]
    if len(keep) < 3:
        L += ["- 분산이 0 인 범주를 빼니 3개 미만이라 검정하지 않음.", ""]
        return
    chi2, df, p = AG.jennrich(AG.corr_of(G[:, keep]), AG.corr_of(M[:, keep]), len(utts), len(utts))
    L += [f"- 범주 {len(keep)}개 · 발화 {len(utts)} · χ² = {chi2:.2f}, 자유도 {df}, p = {p:.3f} (논문: χ²₄₅ = 48.99, p = .316)",
          "- 주의: 같은 발화를 사람과 모델이 코딩해 두 표본이 독립이 아니다. 기술 지표로만 해석한다.", ""]


def to_human_ext(gold, model_graph_boxes, utt_text, book):
    """사람 코딩 → extract.jsonl 레코드 꼴 (트윈 비교용). 꼬리표 자리에 '⟨범주 방향⟩' 을 넣고 배정표에 그대로 등록한다.
    사람 양식에는 분야·종류 칸이 없어, 같은 발화의 모델 입장(대상 이름이 가장 비슷한 것)에서 가져온다. 없으면 '기타'·대상 이름."""
    from assign import active_cats
    cat_dom = {c["id"]: dom for dom, cats in active_cats(book).items() for c in cats}
    by_u = defaultdict(list)
    for b in model_graph_boxes:
        for u in b["evidence"]:
            by_u[u].append(b)
    recs, amap, cmap = [], defaultdict(dict), {}
    for u, sts in gold.items():
        if u not in utt_text:
            continue
        out = []
        for s in sts:
            best = max(by_u.get(u, []), key=lambda b: FM._jac(s["topic"], b["topic"]), default=None)
            ok = best is not None and FM._jac(s["topic"], best["topic"]) >= 0.3
            first_a = next((c["A"] for c in s.get("chains") or [] if c.get("A")), None)
            dom = best["domain"] if ok else (cat_dom.get(first_a) if cat_dom.get(first_a) not in (None, COMMON, SMALL) else "기타")
            pol = s["pol"] if s["pol"] in ("찬성", "조건부", "반대") else None
            ops = []
            for (cat, dr, sent), ch in zip(s["ops"], [c for c in s.get("chains") or [] if c.get("A")]):
                tag = f"⟨{cat}{'+' if dr > 0 else '−'}⟩"
                amap[dom][tag] = {"cat": cat, "dir": dr}
                cons = None
                if ch.get("C"):
                    ctag = f"⟨{ch['C']}{'+' if ch.get('C_dir', 1) > 0 else '−'}⟩"
                    cmap[ctag] = {"cat": ch["C"], "dir": ch.get("C_dir", 1)}
                    val = {"words": ch["V"], "schwartz": [ch["V"]], "effect": "지킴", "phrase": "", "evidence": "직접 진술"} \
                        if ch.get("V") in SCHWARTZ19 else None
                    cons = {"tag": ctag, "phrase": "(사람 코딩)", "grounded": None, "value": val}
                ops.append({"tag": tag, "phrase": "", "grounded": None, "sentiment": {1: "긍정", -1: "부정"}.get(sent, "중립"),
                            "consequence": cons})
            sv = s.get("V_stance")
            out.append({"topic": s["topic"], "domain": dom, "kind": best["kind"] if ok else s["topic"], "category": dom,
                        "polarity": pol, "evidence": "직접 진술", "trigger": "", "trigger_grounded": None, "opinions": ops,
                        "value": {"words": sv, "schwartz": [sv], "effect": "지킴", "phrase": "", "evidence": "직접 진술"}
                        if sv in SCHWARTZ19 else None, "attribute": None, "consequence": None})
        recs.append({**utt_text[u], "ext": {"stances": out, "schema": "human"}, "model": "human"})
    return recs, amap, cmap


COPY = ["extract_holdout.jsonl", "extract_dev.jsonl", "params_t6.json", "params.json", "codebook.json", "codebook_draft.json",
        "codebook_c.json", "codebook_c_draft.json", "assign.json", "assign_c.json", "tags.json", "classes.json"]


def make_twin(src, name, recs, amap_add=None, cmap_add=None):
    """src run 의 설정을 복사한 새 run 폴더에 extract.jsonl(표본만)을 쓰고 배정표에 사람 꼬리표를 더한다."""
    d = run_dir(name)
    for f in COPY:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(d, f))
    write_jsonl(os.path.join(d, "extract.jsonl"), recs)
    if amap_add:
        a = read_json(os.path.join(d, "assign.json"))
        for dom, m in amap_add.items():
            a["map"].setdefault(dom, {}).update(m)
        write_json(os.path.join(d, "assign.json"), a)
    if cmap_add:
        p = os.path.join(d, "assign_c.json")
        c = read_json(p) if os.path.exists(p) else {"map": {}}
        c["map"].update(cmap_add)
        write_json(p, c)
    return d


def twin_scores(d, run, persons, conds):
    """graph.py → eval_t6.py 를 돌리고 eval_t6.md 의 '전체' 표에서 조건별 macro-F1 을 읽는다."""
    py = sys.executable
    for cmd in ([py, os.path.join(HERE, "graph.py"), "--run", run],
                [py, os.path.join(HERE, "eval_t6.py"), "--run", run, "--persons", persons, "--conds", conds]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return {"오류": (r.stderr or r.stdout)[-300:]}
    txt = open(os.path.join(d, "eval_t6.md"), encoding="utf-8").read().split("## 전체", 1)[-1].split("##", 1)[0]
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9.]+) \|", txt, re.M)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--coding", required=True, help="채운 4_추출_코딩.xlsx (쉼표로 두 코더: 첫 파일을 정답으로)")
    ap.add_argument("--twins", action="store_true", help="라. 사람 코딩 트윈 vs 모델 트윈의 Holdout 찬반 비교 (graph·eval 을 두 번 돌림)")
    ap.add_argument("--persons", default="", help="--twins 평가 사람 (예: P01,P02)")
    ap.add_argument("--conds", default="O1,O2-HB,O3", help="--twins 에서 비교할 조건")
    a = ap.parse_args()
    d = run_dir(a.run)
    utts = sorted(read_json(os.path.join(d, "labeling", "_key_coding_sample.json")))
    graph = read_json(os.path.join(d, "graph.json"))
    files = [f.strip() for f in a.coding.split(",") if f.strip()]
    gold, hard = FM.read_coding(files[0])
    model = FM.model_coding(graph, set(utts))
    gs0 = {u: FM.utt_sets(gold.get(u, [])) for u in utts}
    ms0 = {u: FM.utt_sets(model.get(u, [])) for u in utts}
    U = universes(d, gs0, ms0)
    names = {}
    for stem in ("codebook", "codebook_c"):
        for f in (f"{stem}.json", f"{stem}_draft.json"):
            if os.path.exists(os.path.join(d, f)):
                names.update({c["id"]: c["name"] for cats in read_json(os.path.join(d, f))["domains"].values() for c in cats})
                break
    L = ["# 추출 검증 — 사람 코딩 vs 모델 (validate_t6.py)", "",
         f"- 표본 발화 {len(utts)} · 사람 코딩 {os.path.basename(files[0])} · 모델 = graph.json (같은 발화)",
         "- 단위 = 발화 × 요소 (있음/없음). A·C 는 코드북 범주 전체, V 는 Schwartz 19칸, 연결은 한 번이라도 쓰인 짝", ""]
    res, ms, gs = layer_report(model, gold, utts, U, L, "가 · 나 · 마. 층별 일치도 · α · F1 · 언급 분포 KS (마 = A→C, C→V 줄)")
    for k in ("A", "C", "V"):
        rate_table(ms, gs, utts, U, k, names, L)
    jennrich_report(ms, gs, utts, U, L)
    if len(files) >= 2:                                               # 코더 간 일치 (같은 계산, 코더2 를 '모델' 자리에)
        g2, _ = FM.read_coding(files[1])
        layer_report(g2, gold, utts, U, L, "참고: 코더 간 일치 (코더2 vs 코더1)")
    if a.twins:                                                       # 라. 외부 기준 예측
        from assign import load_book
        book, _ = load_book(d)
        ext = {r["utt_id"]: r for r in read_jsonl(os.path.join(d, "extract.jsonl"))}
        base = {u: {k: ext[u][k] for k in ("utt_id", "person", "video_id", "date", "split", "question", "text")} for u in utts if u in ext}
        h_recs, amap, cmap = to_human_ext(gold, graph["boxes"], base, book)
        m_recs = [ext[u] for u in utts if u in ext]
        persons = a.persons or ",".join(sorted({r["person"] for r in m_recs}))
        out = {}
        for nm, recs, am, cm in (("model", m_recs, None, None), ("human", h_recs, amap, cmap)):
            run = f"{a.run}__twin_{nm}"
            out[nm] = twin_scores(make_twin(d, run, recs, am, cm), run, persons, a.conds)
        L += ["## 라. 외부 기준 예측 — 표본으로 만든 두 트윈의 Holdout 찬반 macro-F1", "",
              f"- 트윈 재료: 표본 발화 {len(utts)}개만 (모델 추출 / 사람 코딩). Holdout 정답·질의는 같다 (LLM 정답, 사람 확인 전).",
              "- 두 값이 비슷하면 'LLM 추출이 사람 코딩만큼 쓸 만하다'는 근거가 된다. 표본이 작아 절대 점수는 낮다.", "",
              "| 조건 | 모델 추출 트윈 | 사람 코딩 트윈 | 차이 (사람 − 모델) |", "|---|---|---|---|"]
        for c in a.conds.split(","):
            mv, hv = out["model"].get(c), out["human"].get(c)
            L.append(f"| {c} | {'–' if mv is None else f'{mv:.3f}'} | {'–' if hv is None else f'{hv:.3f}'} | "
                     f"{'–' if mv is None or hv is None else f'{hv - mv:+.3f}'} |")
        for nm in out:
            if "오류" in out[nm]:
                L.append(f"- {nm} 트윈 실행 오류: {out[nm]['오류']}")
        L.append("")
    open(os.path.join(d, "validate_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:30]))
    print(f"→ {os.path.join(d, 'validate_t6.md')}")


if __name__ == "__main__":
    main()
