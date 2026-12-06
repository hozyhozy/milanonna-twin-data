#!/usr/bin/env python3
"""HVM (위계적 가치 지도) — 추출 v3 사슬(A → C → V)로 함의 행렬과 지도를 만든다.

.venv-st/bin/python experiments/fittwin/hvm.py --run mid                       # 전체 + 사람별
.venv-st/bin/python experiments/fittwin/hvm.py --run mid --cutoff 3 --domain 뷰티

방법 (Reynolds & Gutman, 1988 의 래더링 분석을 따름)
  1) 요소: A = 속성 범주(assign.json), C = 결과 범주(assign_c.json), V = Schwartz 19칸. 꼬리표가 아니라 범주로 센다.
  2) 사슬: 의견 하나 = 사슬 하나. A → C (의견에 결과 범주가 있을 때), C → V (결과 안에 가치가 있을 때).
     사슬 A → C → V 에서 A → V 는 간접 연결이다.
  3) 함의 행렬: 칸 (i, j) = i 에서 j 로 가는 직접 연결 수 · 간접 연결 수 ("직접.간접" 표기도 함께).
     연결 수의 단위: 사슬(언급) 수와 사람 수를 둘 다 센다. --unit 으로 지도에 쓸 단위를 고른다.
  4) 자르는 값(cutoff): 연결 수가 cutoff 이상인 직접 연결만 지도에 그린다. 자르는 값마다
     남는 연결 수 · 남는 언급 비율을 표로 보고한다 (Pieters et al., 1995 처럼 자르는 값의 영향을 함께 밝힘). 기본 3.
  5) 지도: 아래 A → 가운데 C → 위 V. Mermaid 로 그려 hvm.md 에 넣는다 (GitHub·Obsidian 에서 바로 보임).
  - 결과와 이어지지 않은 입장 가치(상자의 V_stance)는 연결로 세지 않는다. '상자 단위 C–V 동시 출현'으로 따로 보고한다.
  - Train 관계도(graph.json)만 쓴다 (MR7).

출력 (run 폴더 hvm/): implication_matrix.csv, links.csv, hvm.md, (사람별) hvm_<사람>.md
"""
import argparse, csv, os
from collections import Counter, defaultdict
from ftcommon import run_dir, read_json


def load_names(d):
    """범주 ID → 이름 (A 코드북 + C 코드북, 확정본 우선)."""
    names = {}
    for stem in ("codebook", "codebook_c"):
        for f in (f"{stem}.json", f"{stem}_draft.json"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                for cats in read_json(p)["domains"].values():
                    for c in cats:
                        names.setdefault(c["id"], c["name"])
                break
    return names


def chains(boxes, domain=""):
    """상자들 → 사슬 목록 [(사람, A 요소, C 요소 또는 None, V 요소 목록)]. 요소 이름은 'A:ID' 'C:ID' 'V:이름'."""
    out = []
    for b in boxes:
        if domain and b.get("domain") != domain:
            continue
        for o in b.get("opinions") or []:
            a = f"A:{o['cat']}" if o.get("cat") else None
            c = f"C:{o['C_cat']}" if o.get("C_cat") else None
            vs = [f"V:{x}" for x in (o.get("V") or [])] if c else []      # 결과 없는 가치는 사슬이 아님 (N17)
            if a or c:
                out.append((b["holder"], a, c, vs))
    return out


def count_links(ch):
    """→ {(i, j): {"direct": 사슬 수, "indirect": 사슬 수, "persons_d": 사람 집합, "persons_i": 사람 집합}}, 요소 언급 수."""
    L = defaultdict(lambda: {"direct": 0, "indirect": 0, "persons_d": set(), "persons_i": set()})
    mention = Counter()
    for p, a, c, vs in ch:
        for e in [a, c] + vs:
            if e:
                mention[e] += 1
        if a and c:
            L[(a, c)]["direct"] += 1; L[(a, c)]["persons_d"].add(p)
        for v in vs:
            L[(c, v)]["direct"] += 1; L[(c, v)]["persons_d"].add(p)
            if a:                                                     # 사슬 A → C → V 의 간접 연결
                L[(a, v)]["indirect"] += 1; L[(a, v)]["persons_i"].add(p)
    return L, mention


def strength(x, unit):
    return x["direct"] if unit == "chains" else len(x["persons_d"])


def cutoff_table(L, unit, upto=10):
    """자르는 값 k 마다: 남는 직접 연결 수 · 남는 연결 언급 비율 · 쓰인 칸 중 남는 비율."""
    direct = {k: v for k, v in L.items() if v["direct"]}
    tot = sum(strength(v, unit) for v in direct.values()) or 1
    rows = []
    for k in range(1, upto + 1):
        keep = [v for v in direct.values() if strength(v, unit) >= k]
        rows.append((k, len(keep), sum(strength(v, unit) for v in keep) / tot, len(keep) / max(1, len(direct))))
    return rows


def label(e, names, mention):
    kind, x = e.split(":", 1)
    nm = names.get(x, x) if kind in ("A", "C") else x
    return f"{nm} ({mention.get(e, 0)})"


def mermaid(L, mention, names, unit, cut):
    """BT 방향(아래 A → 위 V) Mermaid 지도. 직접 연결 중 cut 이상만."""
    keep = [(k, v) for k, v in L.items() if v["direct"] and strength(v, unit) >= cut]
    nodes = sorted({e for (i, j), _ in keep for e in (i, j)})
    nid = {e: f"n{i}" for i, e in enumerate(nodes)}
    lines = ["```mermaid", "flowchart BT"]
    for kind, title in (("V", "가치 V"), ("C", "결과 C"), ("A", "속성 A")):
        group = [e for e in nodes if e.startswith(kind + ":")]
        if group:
            lines.append(f"  subgraph {kind}[\"{title}\"]")
            lines += [f"    {nid[e]}[\"{label(e, names, mention)}\"]" for e in group]
            lines.append("  end")
    for (i, j), v in sorted(keep, key=lambda kv: -strength(kv[1], unit)):
        lines.append(f"  {nid[i]} -->|{strength(v, unit)}| {nid[j]}")
    lines.append("```")
    return lines, len(keep)


def matrix_rows(L, mention, names):
    """함의 행렬 (행 = 출발 요소 A·C, 열 = 도착 요소 C·V). 칸 = '직접.간접' (Reynolds & Gutman, 1988 표기)."""
    src = sorted({i for (i, _), v in L.items()}, key=lambda e: ("AC".index(e[0]), e))
    dst = sorted({j for (_, j), v in L.items()}, key=lambda e: ("CV".index(e[0]), e))
    head = ["출발 \\ 도착"] + [label(e, names, mention) for e in dst]
    rows = []
    for i in src:
        r = [label(i, names, mention)]
        for j in dst:
            v = L.get((i, j))
            r.append(f"{v['direct']}.{v['indirect']:02d}" if v and (v["direct"] or v["indirect"]) else "")
        rows.append(r)
    return head, rows


def stance_cooccur(boxes, domain=""):
    """결과와 이어지지 않은 입장 가치: 상자 안 결과 범주 × 그 가치 동시 출현 수 (연결로 세지 않음, 참고용)."""
    co = Counter()
    for b in boxes:
        if domain and b.get("domain") != domain:
            continue
        for v in b.get("V_stance") or []:
            for c in {o["C_cat"] for o in b.get("opinions") or [] if o.get("C_cat")}:
                co[(f"C:{c}", f"V:{v}")] += 1
    return co


def write_report(path, title, ch, boxes, names, unit, cut, domain, persons):
    L, mention = count_links(ch)
    n_ac = sum(1 for _, a, c, _ in ch if a and c)
    n_cv = sum(len(vs) for *_, vs in ch)
    n_full = sum(1 for _, a, c, vs in ch if a and c and vs)
    lines = [f"# {title}", "",
             f"- 사람: {', '.join(persons)} · 분야: {domain or '전체'} · 의견(사슬) {len(ch)}개",
             f"- 사슬 길이: A→C {n_ac} · C→V {n_cv} · A→C→V 끝까지 {n_full}",
             f"- 지도 단위: {'사슬(언급) 수' if unit == 'chains' else '사람 수'} · 자르는 값 {cut} (이 값 이상인 직접 연결만 그림)",
             "- 요소는 범주 단위 (A 속성 범주 · C 결과 범주 · V Schwartz 19칸). 괄호 안 숫자 = 언급 수", ""]
    if not n_ac and not n_cv:
        lines += ["**연결이 없습니다.** 결과(C) 범주가 붙은 의견이 없으면 HVM 을 만들 수 없습니다.",
                  "추출 v3(extract_stances.py) → codebook.py --slot C → assign.py --slot C → graph.py 를 먼저 돌리세요.", ""]
    lines += ["## 자르는 값별로 남는 연결", "", "| 자르는 값 | 남는 직접 연결 | 남는 연결 언급 비율 | 쓰인 칸 중 남는 비율 |", "|---|---|---|---|"]
    lines += [f"| {k}{' ← 지도' if k == cut else ''} | {n} | {r:.0%} | {c:.0%} |" for k, n, r, c in cutoff_table(L, unit)]
    mm, n_keep = mermaid(L, mention, names, unit, cut)
    lines += ["", f"## 지도 (직접 연결 {n_keep}개)", ""] + mm
    head, rows = matrix_rows(L, mention, names)
    if rows:
        lines += ["", "## 함의 행렬 (칸 = 직접.간접, 사슬 수)", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
    co = stance_cooccur(boxes, domain)
    if co:
        lines += ["", "## 참고: 결과와 이어지지 않은 입장 가치 — 상자 단위 C–V 동시 출현 (지도에 넣지 않음)", "",
                  "| 결과 | 가치 | 상자 수 |", "|---|---|---|"]
        lines += [f"| {label(c, names, mention)} | {v[2:]} | {n} |" for (c, v), n in co.most_common(15)]
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return L, mention


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--cutoff", type=int, default=3, help="지도에 그릴 직접 연결의 최소 수 (기본 3). 표를 보고 고른다")
    ap.add_argument("--unit", default="chains", choices=["chains", "persons"], help="연결 수 단위: 사슬(언급) 수 / 사람 수")
    ap.add_argument("--domain", default="", help="한 분야만 (예: 뷰티). 비우면 전체")
    ap.add_argument("--no-person", action="store_true", help="사람별 지도를 만들지 않음")
    a = ap.parse_args()
    d = run_dir(a.run)
    g = read_json(os.path.join(d, "graph.json"))
    boxes = g["boxes"]
    names = load_names(d)
    out = os.path.join(d, "hvm")
    os.makedirs(out, exist_ok=True)
    persons = sorted({b["holder"] for b in boxes})
    ch = chains(boxes, a.domain)
    L, mention = write_report(os.path.join(out, "hvm.md"), "HVM — 전체", ch, boxes, names, a.unit, a.cutoff, a.domain, persons)
    with open(os.path.join(out, "links.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["출발", "출발 이름", "도착", "도착 이름", "직접(사슬)", "간접(사슬)", "직접(사람)", "간접(사람)"])
        for (i, j), v in sorted(L.items(), key=lambda kv: -kv[1]["direct"]):
            w.writerow([i, label(i, names, mention), j, label(j, names, mention), v["direct"], v["indirect"],
                        len(v["persons_d"]), len(v["persons_i"])])
    head, rows = matrix_rows(L, mention, names)
    with open(os.path.join(out, "implication_matrix.csv"), "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([head] + rows)
    if not a.no_person:                                               # 사람별 지도: 사람 수 단위는 뜻이 없어 사슬 수로
        for p in persons:
            pb = [b for b in boxes if b["holder"] == p]
            write_report(os.path.join(out, f"hvm_{p}.md"), f"HVM — {p}", chains(pb, a.domain), pb, names, "chains",
                         max(1, a.cutoff - 1), a.domain, [p])
    n_links = sum(1 for v in L.values() if v["direct"])
    print(f"HVM: 사슬 {len(ch)} · 직접 연결 {n_links}종 · 자르는 값 {a.cutoff} ({a.unit}) → {out}/hvm.md, implication_matrix.csv, links.csv"
          + ("" if a.no_person else f", 사람별 {len(persons)}개"))


if __name__ == "__main__":
    main()
