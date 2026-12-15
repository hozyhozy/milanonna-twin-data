#!/usr/bin/env python3
"""T4 속성 범주 배정 — 특징(A) 꼬리표를 고정 코드북의 범주 하나 + 방향(+/−)에 배정 (닫힌 배정, 설계 요구 MR3).

python3 experiments/fittwin/assign.py --run mid

규칙
  - 코드북: codebook.json(사람 검토 후 v1)이 있으면 그것, 없으면 codebook_draft.json (결과에 '검토 전' 표시).
  - 꼬리표마다 그 입장의 도메인 범주 + '공통' 범주 중에서만 고른다 (목록 밖 범주를 만들지 않음).
    꼬리표가 적어 '소분야'로 모인 도메인은 소분야 범주(S-) + 공통 범주. 공통 후보는 사람이 채택한 뒤에만 쓴다.
  - 방향: 대상이 그 범주의 + 쪽 성질이면 +1, − 쪽이면 −1. 반대말을 따로 범주로 두지 않는다 (공리 N11).
  - 맞는 범주가 없거나 평가어·결과라서 특징이 아니면 '없음' → 대기열(queue.csv).
    대기열에서 2명 이상 · 3회 이상 쓴 꼬리표는 '새 개념 후보'로 표시 → 사람이 코드북에 범주를 더할지 정한다.
  - Train과 Holdout 추출의 꼬리표를 모두 배정한다 (Holdout 배정은 평가 때 '속성 일치'를 보는 데만 씀).
  - 같은 꼬리표는 한 번만 묻는다 (25개씩 묶어 LLM 한 번).
  - (12/06) 범주 목록 순서: 호출마다 섞는다 (--order shuffle, 기본). LLM 은 목록 앞쪽(또는 뒤쪽) 범주를 더 자주 고른다
    (위치 편향). 섞은 seed 는 assign_seeds.jsonl 에 남긴다. Boughanmi et al. (2025)도 범주를 무작위 순서로 제시했다.
  - (12/06) --reps K: 순서만 바꿔 K번 배정하고 다수결. 답이 한 번이라도 바뀐 꼬리표는 '경계 모호'로 표시해
    assign_unstable.csv 와 대기열에 넣는다 (사람이 확인).
  - (12/06) 코드북 점검표 codebook_check.md: 포괄률(범주에 배정된 의견 비율 — 논문 기준 약 76%)과
    의견의 1% 미만인 범주(지울 후보, 사람이 판단).
모의 모드는 모의 자료의 정답 묶음(_mock_synonyms.json, '!'는 반대쪽)으로 배정한다.

(12/07) 축 방식 코드북 (induce.py --axis, 범주에 kind 가 있음): 지시문 USER_AXIS 를 쓴다.
  - 방향 = 대상이 그 축의 어느 끝(사실)인가. 좋다·싫다로 정하지 않는다 (예: "기름져서 별로" → 유분 축의 '많다' 끝).
  - 평가만 있고 사실이 없는 꼬리표("좋다")는 '없음'.
출력: assign.json {"codebook_version", "reviewed", "map": {도메인: {꼬리표: {"cat": 범주 ID|None, "dir": ±1|0}}}}
      assign.csv (사람이 훑어보는 표), queue.csv (새 개념 대기열)

v3 (12/04): T4-C 결과 배정 — python3 experiments/fittwin/assign.py --run mid --slot C
  - 결과(C) 꼬리표를 결과 코드북(codebook_c.json, 없으면 codebook_c_draft.json)의 범주 하나 + 방향에 닫힌 배정.
  - 결과는 분야를 나누지 않으므로 꼬리표마다 한 번만 배정한다.
  - 출력: assign_c.json {"map": {결과 꼬리표: {"cat", "dir"}}}, assign_c.csv, queue_c.csv
  - (12/06) --manual 파일.json: LLM 을 부르지 않고, 사람이나 Claude 가 미리 정한 배정을 읽어 같은 형식으로 쓴다.
    파일: {"assigned_by": "claude" | "human", "map": {결과 꼬리표: {"cat": 범주 ID 또는 "없음", "dir": "+" 또는 "-"}}}
    추출의 결과 꼬리표가 파일에 하나라도 없으면 멈춘다 (빠진 꼬리표를 '없음'으로 몰래 채우지 않음).
"""
import argparse, json, os, random
from collections import Counter, defaultdict
from ftcommon import (run_dir, read_jsonl, read_json, write_json, write_csv, get_llm, parse_json, data_dir, COMMON, SMALL, C_GROUP)

SYSTEM = "너는 코드북에 따라 꼬리표를 분류하는 코더다. 정해진 범주 목록 밖의 범주를 만들지 않는다. JSON으로만 답한다."
USER = """도메인: {dom}
[속성 범주 목록] (ID · 이름 · 정의 · + 쪽 / − 쪽)
{cats}

[분류할 특징 꼬리표] (번호 · 꼬리표 · 대상: 원문 구절)
{items}

각 꼬리표를 범주 하나와 방향에 배정하라.
- 대상이 그 범주의 + 쪽 성질이면 "+", − 쪽 성질이면 "-".
- 맞는 범주가 없거나, 평가어(좋다·아쉽다)·본인에게 생기는 결과·가치라서 대상의 성질이 아니면 category 를 "없음"으로.
JSON: {{"items": [{{"no": 번호, "category": "범주 ID 또는 없음", "direction": "+ 또는 -"}}]}}"""


USER_AXIS = """도메인: {dom}
[속성 축 목록] (ID · 이름 · 정의 · 한 끝(+) / 반대 끝(−) · 종류)
{cats}

[분류할 특징 꼬리표] (번호 · 꼬리표 · 대상: 원문 구절)
{items}

각 꼬리표를 축 하나와 방향에 배정하라.
- 방향은 대상이 그 축의 어느 끝에 있는가(사실)로만 정한다: + 끝이면 "+", − 끝이면 "-". 말한 사람이 좋아했는지 싫어했는지는 따지지 않는다.
  예: "기름져서 별로다" 와 "촉촉하게 유분감이 있어 좋다" 는 둘 다 유분 축의 '많다' 끝이다.
- 평가어(좋다·아쉽다)만 있고 대상의 사실이 없거나, 본인에게 생기는 결과·가치이거나, 맞는 축이 없으면 category 를 "없음"으로.
JSON: {{"items": [{{"no": 번호, "category": "범주 ID 또는 없음", "direction": "+ 또는 -"}}]}}"""


def load_book(d, slot="A"):
    """확정 코드북 → 없으면 초안. (코드북 사전, 확정 여부). slot C 는 결과 코드북 (v3)."""
    stem = "codebook_c" if slot == "C" else "codebook"
    p = os.path.join(d, f"{stem}.json")
    if os.path.exists(p):
        return read_json(p), True
    p = os.path.join(d, f"{stem}_draft.json")
    if not os.path.exists(p):
        raise SystemExit(f"{stem}_draft.json 이 없습니다. codebook.py{' --slot C' if slot == 'C' else ''} 를 먼저 실행하세요.")
    return read_json(p), False


def active_cats(book):
    """도메인 → 쓸 수 있는 범주. 채택되지 않은 공통 후보(candidate)는 뺀다."""
    return {dom: [c for c in cats if not c.get("candidate")] for dom, cats in book["domains"].items()}


def allowed(book, dom):
    """이 도메인 입장이 고를 수 있는 범주: 그 도메인 범주(작은 도메인이면 소분야 범주) + 공통 범주."""
    cats = active_cats(book)
    if dom in (COMMON, SMALL):
        own = cats.get(dom, [])
    elif dom in cats:                                                     # 범주를 따로 만든 큰 도메인
        own = cats[dom]
    else:                                                                 # 소분야로 모인 도메인 (또는 Train에 없던 도메인)
        own = cats.get(SMALL, [])
    return own + (cats.get(COMMON, []) if dom != COMMON else [])


def collect(recs):
    """(도메인, 꼬리표) → {n, persons, ex}. Train·Holdout 추출을 함께."""
    out = defaultdict(lambda: {"n": 0, "persons": set(), "ex": ""})
    for r in recs:
        for s in r["ext"]["stances"]:
            ops = s.get("opinions")                                       # 확장 ASQP: 속성 의견 여러 개
            if ops is None:
                ops = [s["attribute"]] if s.get("attribute") else []
            for a in ops:
                if not a or not a.get("tag"):
                    continue
                t = out[(s.get("domain", "기타"), a["tag"])]
                t["n"] += 1
                t["persons"].add(r["person"])
                t["ex"] = t["ex"] or f"{s['topic']}: {(a.get('phrase') or '')[:30]}"
    return out


USER_C = """[결과 범주 목록] (ID · 이름 · 정의 · + 쪽 / − 쪽)
{cats}

[분류할 결과 꼬리표] (번호 · 꼬리표 · 대상 · 특성: 단서 구절)
{items}

각 결과 꼬리표를 결과 범주 하나와 방향에 배정하라.
- 결과 범주는 쓰는 사람에게 생기는 일이다. 꼬리표가 제품의 성질(A)이거나 평가어라면 category 를 "없음"으로.
- 꼬리표가 그 범주의 + 쪽이면 "+", − 쪽이면 "-". 예: "날씬해 보인다" → 체형 인상 +, "뚱뚱해 보인다" → 체형 인상 −
- 맞는 범주가 없으면 "없음". 억지로 고르지 않는다 ("없음"은 대기열로 가서 사람이 검토한다).
JSON: {{"items": [{{"no": 번호, "category": "범주 ID 또는 없음", "direction": "+ 또는 -"}}]}}"""


def collect_c(recs):
    """결과(C) 꼬리표 → {n, persons, ex}. Train·Holdout 추출을 함께, 분야는 나누지 않는다."""
    out = defaultdict(lambda: {"n": 0, "persons": set(), "ex": ""})
    for r in recs:
        for s in r["ext"]["stances"]:
            for o in s.get("opinions") or []:
                c = o.get("consequence")
                if not c or not c.get("tag"):
                    continue
                t = out[c["tag"]]
                t["n"] += 1
                t["persons"].add(r["person"])
                t["ex"] = t["ex"] or f"{s['topic']} · {o['tag']}: {(c.get('phrase') or '')[:30]}"
    return out


def parse_dir(x):
    """방향 글자 → +1 / −1 (모르면 +1)."""
    x = str(x or "").strip()
    return -1 if x in ("-", "−", "–", "－", "minus") else 1


def order_seed(base, dom, i, rep):
    """호출 하나의 섞기 seed (재현용). 같은 (기본 seed, 도메인, 묶음 번호, 반복 번호)면 같은 순서."""
    return (base * 1000003 + sum(ord(ch) for ch in str(dom)) * 7919 + i * 131 + rep * 17) % (2 ** 31)


def assign_llm(llm, dom, cats, tags, user=None, order="shuffle", seed=0, rep=0, log=None):
    """한 도메인의 꼬리표 목록을 25개씩 배정. {꼬리표: {"cat", "dir"}}. user: 결과(C) 배정이면 USER_C.
    order: shuffle 이면 호출마다 범주 목록 순서를 섞는다 (위치 편향 줄이기). log: 섞은 seed 기록 목록."""
    ids = {c["id"] for c in cats}
    line = lambda c: (f"- {c['id']} · {c['name']} · {c.get('definition', '')} · + {c.get('plus', '')} / − {c.get('minus', '')}"
                      + (f" · {c['kind']}" if c.get("kind") else ""))
    axis = user is None and any(c.get("kind") for c in cats)            # (12/07) 축 방식 코드북
    out = {}
    for i in range(0, len(tags), 25):
        chunk = tags[i:i + 25]
        cs = list(cats)
        if order == "shuffle":
            sd = order_seed(seed, dom, i // 25, rep)
            random.Random(sd).shuffle(cs)
            if log is not None:
                log.append({"slot": "C" if user else "A", "domain": dom, "batch": i // 25, "rep": rep, "seed": sd,
                            "order": [c["id"] for c in cs]})
        catlines = "\n".join(line(c) for c in cs)
        items = "\n".join(f"{j + 1}. {t} · {ex}" for j, (t, ex) in enumerate(chunk))
        if user is None:                                                  # 속성(A) 배정: 도메인 이름을 함께 준다
            prompt = (USER_AXIS if axis else USER).format(dom=dom, cats=catlines, items=items)
        else:                                                             # 결과(C) 배정: 분야 공통이라 도메인 없음
            prompt = user.format(cats=catlines, items=items)
        text, _ = llm.chat(system=SYSTEM, user=prompt,
                           temperature=0, max_tokens=1500, seed=0, json_mode=True)   # 온도 0 (같은 순서면 같은 답)
        got = {}
        for it in ((parse_json(text) or {}).get("items") or []):
            try:
                got[int(it.get("no")) - 1] = it
            except (TypeError, ValueError):
                continue
        for j, (t, _) in enumerate(chunk):
            it = got.get(j, {})
            cid = str(it.get("category") or "").strip()
            out[t] = {"cat": cid if cid in ids else None, "dir": parse_dir(it.get("direction")) if cid in ids else 0}
    return out


def assign_reps(run_one, reps):
    """run_one(rep) → {꼬리표: {cat, dir}} 를 reps 번 → (다수결 결과, 불안정 꼬리표 {꼬리표: [답들]}).
    같은 표가 나오면 먼저 나온 답. 범주가 한 번이라도 다르면 불안정 (방향만 다른 것도 불안정)."""
    runs = [run_one(k) for k in range(max(1, reps))]
    final, unstable = {}, {}
    for t in runs[0]:
        answers = [(r.get(t) or {}).get("cat") for r in runs]
        dirs = [(r.get(t) or {}).get("dir", 0) for r in runs]
        pairs = list(zip(answers, dirs))
        top = Counter(pairs).most_common()
        best = max(top, key=lambda kv: (kv[1], -pairs.index(kv[0])))[0]
        final[t] = {"cat": best[0], "dir": best[1]}
        if len(set(pairs)) > 1:
            unstable[t] = [f"{a or '없음'}{({1: '+', -1: '−'}.get(dd, ''))}" for a, dd in pairs]
    return final, unstable


def coverage_report(path, title, groups, name):
    """코드북 점검표: 포괄률(배정된 의견 비율)과 의견 1% 미만 범주. groups: {묶음: [(범주 ID 또는 None, 의견 수)]}."""
    L = [f"# {title}", "",
         "- 포괄률 = 범주에 배정된 의견 수 / 전체 의견 수. 낮으면 범주 목록이 모자란다 (Boughanmi et al., 2025: 범주 목록이 리뷰 내용의 약 76%를 포괄)",
         "- 1% 미만 = 그 묶음 의견의 1% 미만에서 쓰인 범주. 지울지 사람이 판단한다 (논문은 표본 리뷰 1% 미만 항목을 뺌)", "",
         "| 묶음 | 의견 | 배정 | 포괄률 | 1% 미만 범주 |", "|---|---|---|---|---|"]
    detail = []
    for g, rows in groups.items():
        tot = sum(n for _, n in rows)
        cnt = Counter()
        for cid, n in rows:
            if cid:
                cnt[cid] += n
        ok = sum(cnt.values())
        low = [c for c in name.get(g, {}) if cnt.get(c, 0) < 0.01 * tot]
        L.append(f"| {g} | {tot} | {ok} | {ok / tot:.0%} | " + (", ".join(f"{c} {name[g][c]} ({cnt.get(c, 0)})" for c in low) or "없음")
                 + " |" if tot else f"| {g} | 0 | 0 | – | – |")
        detail += [f"| {g} | {c} | {name[g].get(c, '')} | {cnt.get(c, 0)} | {cnt.get(c, 0) / tot:.1%} |" for c in name.get(g, {})] if tot else []
    L += ["", "## 범주별 의견 수", "", "| 묶음 | 범주 | 이름 | 의견 | 비율 |", "|---|---|---|---|---|"] + detail
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def assign_mock(book, keys, syn):
    """모의 모드: 꼬리표 → 잠재 특징(이름이 같은 범주), '!'면 −1."""
    by_name = {c["name"]: c["id"] for cats in book["domains"].values() for c in cats}
    out = defaultdict(dict)
    for dom, t in keys:
        f = syn.get(t)
        cid = by_name.get(f.lstrip("!")) if f else None
        out[dom][t] = {"cat": cid, "dir": (-1 if f.startswith("!") else 1) if cid else 0}
    return out


def write_seed_log(d, log, sfx=""):
    """범주 순서를 섞은 seed 기록 (재현용)."""
    with open(os.path.join(d, f"assign_seeds{sfx}.jsonl"), "w", encoding="utf-8") as f:
        for x in log:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--data", default="")
    ap.add_argument("--slot", default="A", choices=["A", "C"], help="A = 속성 범주 배정 (기본) / C = 결과 범주 배정 (v3)")
    ap.add_argument("--order", default="shuffle", choices=["shuffle", "fixed"], help="범주 목록 순서: 호출마다 섞기 (기본) / 고정")
    ap.add_argument("--reps", type=int, default=1, help="순서만 바꿔 몇 번 배정할지 (2–3이면 다수결 + 경계 모호 표시)")
    ap.add_argument("--seed", type=int, default=0, help="섞기 기본 seed (assign_seeds.jsonl 에 기록)")
    ap.add_argument("--out-suffix", default="", help="(요인 시험용) 출력 파일 이름 뒤에 붙일 말")
    ap.add_argument("--manual", default="", help="(--slot C) LLM 대신 이 JSON 의 배정을 쓴다 (Claude·사람이 정한 배정)")
    a = ap.parse_args()
    if a.manual and a.slot != "C":
        raise SystemExit("--manual 은 지금 --slot C 에서만 씁니다.")
    d = run_dir(a.run)
    if a.slot == "C":
        return main_c(a, d)
    book, reviewed = load_book(d)
    recs = read_jsonl(os.path.join(d, "extract.jsonl")) + read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    info = collect(recs)
    llm = get_llm("tagger")
    if llm is None:
        syn = read_json(os.path.join(data_dir(a.run, a.data), "_mock_synonyms.json"))
        amap = assign_mock(book, list(info), syn)
    else:
        by_dom = defaultdict(list)
        for (dom, t), v in sorted(info.items(), key=lambda kv: (kv[0][0], -kv[1]["n"], kv[0][1])):
            by_dom[dom].append((t, v["ex"]))
        amap, unstable, log = {}, {}, []
        for dom, tags in by_dom.items():
            amap[dom], u = assign_reps(lambda k: assign_llm(llm, dom, allowed(book, dom), tags, order=a.order, seed=a.seed,
                                                            rep=k, log=log), a.reps if a.order == "shuffle" else 1)
            unstable.update({(dom, t): v for t, v in u.items()})
        write_seed_log(d, log, a.out_suffix)
    if llm is None:
        unstable = {}
    sfx = a.out_suffix
    name = {c["id"]: c["name"] for cats in book["domains"].values() for c in cats}
    write_json(os.path.join(d, f"assign{sfx}.json"), {"codebook_version": book.get("version"), "reviewed": reviewed,
                                                 "codebook_method": book.get("method", "human"),   # tnt = induce.py 자동 귀납
                                                 "assigned_by": "claude-relay" if os.environ.get("CLAUDE_RELAY") else "llm",
                                                 "order": a.order, "reps": a.reps, "seed": a.seed,
                                                 "unstable": [{"domain": dm, "tag": t, "answers": v} for (dm, t), v in unstable.items()],
                                                 "map": {dom: dict(m) for dom, m in amap.items()}})
    rows, queue = [], []
    for (dom, t), v in sorted(info.items(), key=lambda kv: (kv[0][0], -kv[1]["n"])):
        m = amap.get(dom, {}).get(t, {"cat": None, "dir": 0})
        rows.append([dom, t, m["cat"] or "없음", name.get(m["cat"], ""), {1: "+", -1: "−"}.get(m["dir"], ""), v["n"], len(v["persons"]), v["ex"]])
        um = unstable.get((dom, t))
        if not m["cat"] or um:
            cand = "예" if (len(v["persons"]) >= 2 and v["n"] >= 3) else ""     # 새 개념 후보 규칙
            queue.append([dom, t, v["n"], len(v["persons"]), cand, " / ".join(um) if um else "", v["ex"]])
    write_csv(os.path.join(d, f"assign{sfx}.csv"), ["도메인", "꼬리표", "범주 ID", "범주 이름", "방향", "횟수", "사람 수", "예"], rows)
    write_csv(os.path.join(d, f"queue{sfx}.csv"), ["도메인", "꼬리표", "횟수", "사람 수", "새 개념 후보(2명·3회 이상)",
                                                  "경계 모호 (순서별 답)", "예"], queue)
    write_csv(os.path.join(d, f"assign_unstable{sfx}.csv"), ["도메인", "꼬리표", "순서별 답"],
              [[dm, t, " / ".join(v)] for (dm, t), v in unstable.items()])
    names = defaultdict(dict)
    for dom, cats in active_cats(book).items():
        for c in cats:
            names[dom][c["id"]] = c["name"]
    groups = defaultdict(list)                                           # 묶음(범주를 만든 도메인) → (범주, 의견 수)
    for (dom, t), v in info.items():
        g = dom if dom in names else SMALL if SMALL in names else COMMON if COMMON in names else dom   # 범주를 가진 묶음
        groups[g].append((amap.get(dom, {}).get(t, {}).get("cat"), v["n"]))
    coverage_report(os.path.join(d, f"codebook_check{sfx}.md"), "속성(A) 코드북 점검 — 포괄률 · 1% 미만 범주", groups, names)
    n_ok = sum(1 for r in rows if r[2] != "없음")
    print(f"배정: 꼬리표 {len(rows)} 중 {n_ok} 배정, 대기열 {len(queue)} (새 개념 후보 {sum(q[4] == '예' for q in queue)}, "
          f"경계 모호 {len(unstable)}) · 순서 {a.order}{f' × {a.reps}번' if a.reps > 1 else ''}"
          f" · 코드북 {('v1 자동 귀납' if book.get('method') == 'tnt' else 'v1 확정') if reviewed else '초안(검토 전)'} · 점검표 codebook_check{sfx}.md")


def main_c(a, d):
    """T4-C: 결과(C) 꼬리표 → 결과 범주 + 방향 (닫힌 배정). 분야를 나누지 않는다."""
    book, reviewed = load_book(d, "C")
    cats = [c for c in book["domains"].get(C_GROUP, []) if not c.get("candidate")]
    recs = read_jsonl(os.path.join(d, "extract.jsonl")) + read_jsonl(os.path.join(d, "extract_holdout.jsonl"))
    info = collect_c(recs)
    by = "claude-relay" if os.environ.get("CLAUDE_RELAY") else "llm"
    if a.manual:                                                          # Claude·사람이 정한 배정을 그대로 씀
        man = read_json(a.manual)
        by = man.get("assigned_by", "manual")
        ids = {c["id"] for c in cats}
        miss = [t for t in info if t not in man["map"]]
        bad = sorted({str(m.get("cat")) for m in man["map"].values() if m.get("cat") not in ids and m.get("cat") not in (None, "없음")})
        if miss or bad:
            raise SystemExit(f"--manual 파일 문제: 빠진 꼬리표 {len(miss)}개 (예: {miss[:5]}), 코드북에 없는 범주 {bad[:5]}. 아무것도 쓰지 않았습니다.")
        amap = {}
        for t in info:
            m = man["map"][t]
            cid = m.get("cat") if m.get("cat") in ids else None
            amap[t] = {"cat": cid, "dir": parse_dir(m.get("dir")) if cid else 0}
    llm = None if a.manual else get_llm("tagger")
    if a.manual:
        pass
    elif llm is None:                                                     # 모의 모드: 결과 표현 → 잠재 결과 이름
        syn_c = read_json(os.path.join(data_dir(a.run, a.data), "_mock_c_synonyms.json"))
        by_name = {c["name"]: c["id"] for c in cats}
        amap = {}
        for t in info:
            f = syn_c.get(t)
            cid = by_name.get(f.lstrip("!")) if f else None
            amap[t] = {"cat": cid, "dir": (-1 if f.startswith("!") else 1) if cid else 0}
    else:
        tags = [(t, v["ex"]) for t, v in sorted(info.items(), key=lambda kv: (-kv[1]["n"], kv[0]))]
        log = []
        amap, unstable = assign_reps(lambda k: assign_llm(llm, C_GROUP, cats, tags, user=USER_C, order=a.order, seed=a.seed,
                                                          rep=k, log=log), a.reps if a.order == "shuffle" else 1)
        write_seed_log(d, log, "_c" + a.out_suffix)
    if llm is None:
        unstable = {}
    sfx = a.out_suffix
    name = {c["id"]: c["name"] for c in cats}
    if a.manual:
        a.order, a.reps = "manual", 1
    write_json(os.path.join(d, f"assign_c{sfx}.json"), {"codebook_version": book.get("version"), "reviewed": reviewed,
                                                     "codebook_method": book.get("method", "human"),
                                                     "assigned_by": by,   # llm | claude | human
                                                     "order": a.order, "reps": a.reps, "seed": a.seed,
                                                     "unstable": [{"tag": t, "answers": v} for t, v in unstable.items()], "map": amap})
    rows, queue = [], []
    for t, v in sorted(info.items(), key=lambda kv: -kv[1]["n"]):
        m = amap.get(t, {"cat": None, "dir": 0})
        rows.append([t, m["cat"] or "없음", name.get(m["cat"], ""), {1: "+", -1: "−"}.get(m["dir"], ""), v["n"], len(v["persons"]), v["ex"]])
        if not m["cat"] or t in unstable:
            queue.append([t, v["n"], len(v["persons"]), "예" if (len(v["persons"]) >= 2 and v["n"] >= 3) else "",
                          " / ".join(unstable.get(t, [])), v["ex"]])
    write_csv(os.path.join(d, f"assign_c{sfx}.csv"), ["결과 꼬리표", "결과 범주 ID", "결과 범주 이름", "방향", "횟수", "사람 수", "예"], rows)
    write_csv(os.path.join(d, f"queue_c{sfx}.csv"), ["결과 꼬리표", "횟수", "사람 수", "새 개념 후보(2명·3회 이상)", "경계 모호 (순서별 답)", "예"], queue)
    write_csv(os.path.join(d, f"assign_c_unstable{sfx}.csv"), ["결과 꼬리표", "순서별 답"], [[t, " / ".join(v)] for t, v in unstable.items()])
    coverage_report(os.path.join(d, f"codebook_c_check{sfx}.md"), "결과(C) 코드북 점검 — 포괄률 · 1% 미만 범주",
                    {C_GROUP: [(amap.get(t, {}).get("cat"), v["n"]) for t, v in info.items()]}, {C_GROUP: name})
    n_ok = sum(1 for r in rows if r[1] != "없음")
    meth = {"tnt": "v1 자동 귀납", "claude": "v1 Claude 작성"}.get(book.get("method"), "v1 확정")
    print(f"결과 배정 ({by}): 꼬리표 {len(rows)} 중 {n_ok} 배정, 대기열 {len(queue)} (경계 모호 {len(unstable)}) · 순서 {a.order}"
          f"{f' × {a.reps}번' if a.reps > 1 else ''} · 결과 코드북 {meth if reviewed else '초안(검토 전)'} · 점검표 codebook_c_check{sfx}.md")


if __name__ == "__main__":
    main()
