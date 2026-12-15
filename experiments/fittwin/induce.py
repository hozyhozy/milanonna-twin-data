#!/usr/bin/env python3
"""(12/06) 코드북 자동 귀납 — TnT-LLM 식 (Wan et al., 2024, arXiv:2403.12173). 사람 통합(1·1b 검토)을 대신한다.

python3 experiments/fittwin/induce.py --run mid_yt_v3 --trials 5 --human-book experiments/runs/fittwin/mid_yt/codebook.json

왜
  - 예전 초안(codebook.py)은 LLM 을 한 번 불러 많이 쓴 꼬리표 상위 150–200개만 보고 범주를 만들고, 사람이 합치고 고쳤다(통합).
    꼬리표가 많으면 대부분을 보지 못하고(결과 562개 중 200개), 통합은 사람 손에 달렸다.
  - 여기서는 통합을 정해진 절차로 대신하고, 사람은 검증만 한다 (label_acc.py, forms.py 양식 3·3b).
    상위 틀(A–C–V, Schwartz 19 가치)은 이론으로 고정하고, A·C 범주만 데이터에서 귀납한다.

절차 (묶음 = A 는 분야별(작은 분야는 소분야로 모음, codebook.py 와 같은 규칙), C 는 분야 공통 하나)
  ① 귀납 (TnT Phase 1): Train 꼬리표를 무작위 순서로 --batch 개씩 나눈다. 첫 묶음 → 초기 범주(codebook.py 와 같은 지시문),
     다음 묶음마다 '갱신' 지시문 (새 꼬리표에 비추어 합치기·고치기·새로 만들기, 범주 수 상한 유지),
     마지막에 '검토' 지시문 (겹침·수준(A/C 경계)·양극 척도 꼴 점검). 범주마다 from(이어받은 이전 범주 이름)을 적게 해
     단계마다 새로 생김·합침·빠짐을 센다 → ③ 포화 곡선.
     온도는 0 (재현성). 실행마다 다른 것은 꼬리표 순서뿐 (seed 기록). TnT 는 생성 0.5·갱신 0.2 를 썼다고 보고됨.
  ② 여러 번 실행 · 선택 · 안정성: --trials 번 (순서만 바꿔) 귀납한다.
     - 선택: 검증 꼬리표(개발 구간 extract_dev.jsonl, 없으면 Train 발화 20% 를 떼어 둔 것)를 각 후보 코드북에 배정해
       포괄률(범주에 들어간 언급 비율)이 가장 높은 후보를 고른다 (0.5%p 안이면 다른 후보와 더 닮은 쪽).
       TnT 도 10번 돌려 검증 세트에서 가장 나은 것을 골랐다.
     - 안정성: Train 꼬리표를 후보마다 배정해, 후보 두 개씩 묶음 안 분할이 얼마나 같은지 ARI(adjusted Rand index)로 본다.
  ③ 포화 곡선: 묶음을 더할 때마다 새로 생긴 범주 수 (꼬리표는 문자열이 같을 때만 같아 포화하지 않으므로 범주 단위로 본다).
  ⑤ 사람 코드북과 비교 (--human-book): 같은 Train 속성 꼬리표를 사람이 검토한 코드북에도 배정해
     자동 범주 ↔ 사람 범주의 분할 일치(ARI)와 대응표, 검증 꼬리표 포괄률을 나란히 낸다. (결과 C 는 사람 코드북이 없어 A 만)

출력 (run 폴더)
  codebook.json · codebook_c.json   고른 후보 (version v1-tnt, method tnt). 이미 있으면 멈춤 (--force 로 덮어씀)
  induction/                        후보마다 trial{k}_A.json · trial{k}_C.json, 단계 기록 steps.jsonl, saturation.csv
  induction.md                      선택 · 안정성 · 포화 · 사람 코드북 비교 보고
다음: assign.py (A) · assign.py --slot C → label_acc.py (라벨 정확도) · forms.py (양식 3·3b)
모의 모드(MOCK_LLM=1): 모의 자료의 잠재 특징을 범주로 쓴다 (형식 점검용, 후보가 모두 같다).

(12/08) --from-trials: 귀납(①)은 Claude 서브에이전트가 한다 (claude_induce.py). 이 스크립트는 후보 평가(검증 꼬리표 배정)·선택·보고만.
  배정도 Claude 로 하려면 CLAUDE_RELAY=<폴더> 로 실행한다 (claude_relay.py).

(12/07) 축 방식 --axis (A 만): 양 끝은 사실, 좋다·싫다는 사람 쪽 감성에만 둔다 (codebook.AXIS_RULES, axis_diag_t6.md).
  - 축마다 kind (취향 / 품질). 품질 축만 plus = 대부분이 좋아하는 끝.
  - 검토 단계에 '양 끝에 평가가 섞였는가 · 여러 성질을 모았는가 · kind' 점검을 더한다.
  - 코드북에 "axis": true · version v2-axis → assign.py 가 축 방식 배정 지시문(방향 = 사실의 끝)을 쓴다.
  --domains 뷰티,패션 : 이 분야만 귀납하고, 나머지 분야는 --base-book 의 범주를 그대로 옮긴다 (후보 평가도 이 분야 꼬리표만).
  --max-cats N : A 분야당 범주 상한 (기본 15, --axis 면 25 — 모음 범주를 쪼개면 축이 늘어난다).
  --ari-on dev : 안정성 ARI 를 Train 대신 검증(Dev) 꼬리표 배정으로 계산 (후보마다 배정을 한 번만 해 비용을 줄임).
"""
import argparse, json, os, random
from collections import Counter, defaultdict
from ftcommon import run_dir, read_jsonl, read_json, write_json, write_csv, get_llm, data_dir, COMMON, SMALL, C_GROUP
import codebook as CB
import assign as AS

RULES = {
    "A": "범주 하나는 대상의 성질 하나를 재는 양극 척도다 (반대말은 같은 범주의 − 쪽). 이름은 2–6자 일반 명사. "
         "평가어(좋다·아쉽다)·본인에게 생기는 결과·가치는 범주로 만들지 않는다.",
    "C": "범주 하나는 쓰는 사람에게 생기는 일 하나를 재는 양극 척도다 (반대말은 같은 범주의 − 쪽). 성질 바로 위 한 단계의 결과만 "
         "범주로 만든다. 제품의 성질(A: 발색·지속력·커버력처럼 '제품이 어떤가')·평가어(만족스럽다)·가치는 범주로 만들지 않는다. "
         "이름은 2–6자 일반 명사로, 여러 분야에 함께 쓸 수 있게.",
}
RULES_AXIS = ("축 하나는 대상의 사실 성질 하나를 재는 양극 척도다 (반대말은 같은 축의 다른 끝). 양 끝은 관찰할 수 있는 사실로 적고 "
              "좋다·나쁘다를 담지 않는다 (좋은 예: 제형 농도 꾸덕하다 / 묽다. 나쁜 예: 흡수력 잘 스며든다 / 겉돌고 끈적인다). "
              "꼬리표에 섞인 평가는 버리고 그 밑의 사실만 본다. 여러 성질을 한 축에 모으지 않는다. "
              "kind: 사람마다 좋아하는 끝이 갈릴 수 있으면 취향, 거의 모두 같은 끝을 좋아하면 품질 (품질 축만 plus = 대부분이 좋아하는 끝). "
              "이름은 2–8자 일반 명사. 결과 · 가치는 축으로 만들지 않는다.")
FMT_AXIS = ('JSON: {"categories": [{"name": "이름", "definition": "한 줄 정의", "plus": "한 끝 (사실)", "minus": "반대 끝 (사실)", '
            '"kind": "취향 또는 품질", "examples": ["꼬리표 3개까지"], "from": ["이어받은 지금 목록의 범주 이름"]}]}')
REVIEW_AXIS = ("4. 축마다 점검한다: (가) plus · minus 에 평가(좋다·잘·아쉽다·나쁘다·편하다 같은 말)가 있으면 사실로 고친다. "
               "한 끝만 칭찬이면 그 밑의 사실 축으로 바꾼다. (나) 여러 성질을 모은 축(\"특정 성질이 있다/없다\")은 쪼갠다. "
               "(다) kind 가 맞는지 본다 — 사람마다 좋아하는 끝이 갈릴 수 있으면 취향, 거의 모두 같은 끝을 좋아하면 품질.")
FMT = ('JSON: {{"categories": [{{"name": "이름", "definition": "한 줄 정의", "plus": "+ 쪽 뜻", "minus": "− 쪽 뜻", '
       '"examples": ["꼬리표 3개까지"], "from": ["이어받은 지금 목록의 범주 이름"]}}]}}')
FROM_RULE = ("각 범주의 from 에는 이어받은 지금 목록의 범주 이름을 그대로 적는다: 바뀌지 않았거나 고쳤으면 그 이름 하나, "
             "합쳤으면 합친 이름 모두, 새로 만들었으면 빈 목록.")
UPDATE = """{head}[지금 범주 목록] (이름 · 정의 · + 쪽 / − 쪽)
{cats}

[새 꼬리표 묶음 {k}/{K}] (꼬리표 · 사용 횟수 · 사람 수 · 예)
{items}

새 묶음에 비추어 범주 목록을 고쳐라. 범주 수는 {lo}–{hi}개를 지킨다.
1. 먼저 새 꼬리표가 지금 범주에 들어가는지 본다. 들어가면 목록을 바꾸지 않는다.
2. 들어갈 곳이 없는 성질이 여러 꼬리표에 되풀이될 때만 범주를 새로 만든다. 한두 개에만 나오면 만들지 않는다.
3. 뜻이 겹치는 범주는 하나로 합친다. 정의가 모호하면 고친다. 이유 없이 이름을 바꾸지 않는다.
4. {rules}
{from_rule}
{fmt}"""
REVIEW = """{head}[최종 후보 범주 목록] (이름 · 정의 · + 쪽 / − 쪽)
{cats}

이 목록을 검토해 최종본을 내라. 범주 수는 {lo}–{hi}개.
1. 뜻이 겹치는 범주를 합친다.
2. 규칙에 어긋난 범주는 규칙에 맞게 고치거나(같은 뜻을 맞는 수준의 말로) 뺀다. 규칙: {rules}
3. 정의 · + 쪽 · − 쪽이 같은 척도의 양 끝인지, 이름이 {nlen} 일반 명사인지 본다.
{extra}{from_rule}
{fmt}"""


def lines_tags(items):
    return "\n".join(f"- {t} · {v['n']}회 · {len(v['persons'])}명 · {(v['ex'][0] if isinstance(v['ex'], list) and v['ex'] else v['ex'] or '')}"
                     for t, v in items)


def lines_cats(cats):
    return "\n".join(f"- {c['name']} · {c.get('definition', '')} · + {c.get('plus', '')} / − {c.get('minus', '')}"
                     + (f" · {c['kind']}" if c.get("kind") else "") for c in cats)


def step_counts(prev, new):
    """이전 목록 → 새 목록의 변화 (from 으로 셈): 새로 생김 · 합침(둘 이상 이어받음) · 빠짐(아무도 이어받지 않음)."""
    names = {c["name"] for c in prev}
    froms = [[f for f in (c.get("from") or []) if f in names] for c in new]
    used = {f for fs in froms for f in fs}
    return {"n": len(new), "added": sum(1 for fs in froms if not fs), "merged": sum(1 for fs in froms if len(fs) >= 2),
            "dropped": len(names - used)}


def induce_group(llm, slot, dom, tags, batch, seed, log, axis=False, max_a=15):
    """한 묶음(분야 또는 결과 공통)의 꼬리표 → 범주 목록 (① 귀납). log 에 단계 기록을 더한다.
    axis: 축 방식 (A 만) · max_a: A 범주 상한."""
    axis = axis and slot == "A"
    rules, fmt, extra, nlen = (RULES_AXIS, FMT_AXIS, REVIEW_AXIS + "\n", "2–8자") if axis else (RULES[slot], FMT, "", "2–6자")
    items = sorted(tags.items())
    random.Random(seed).shuffle(items)
    batches = [items[i:i + batch] for i in range(0, len(items), batch)] or [[]]
    K = len(batches)
    lo, hi = (4, min(25, max(5, len(tags) // 6))) if slot == "C" else (3, min(max_a, max(4, len(tags) // 6)))
    head = "" if slot == "C" else f"도메인: {dom}\n"
    if slot == "C":
        user = CB.USER_C.format(items=lines_tags(batches[0]), lo=lo, hi=hi)
        system = CB.SYSTEM_C
    else:
        user = (CB.USER_AXIS if axis else CB.USER).format(dom=dom, items=lines_tags(batches[0]), lo=lo, hi=hi)
        system = CB.SYSTEM
    text, _ = llm.chat(system=system, user=user, temperature=0, max_tokens=8000, seed=0, json_mode=True)
    cats = CB.parse_cats(text, f"귀납 초기 ({slot} {dom})")
    seen = len(batches[0])
    log.append({"slot": slot, "group": dom, "step": "초기", "batch": 1, "tags_seen": seen, **step_counts([], cats)})
    for k in range(1, K):
        user = UPDATE.format(head=head, cats=lines_cats(cats), k=k + 1, K=K, items=lines_tags(batches[k]), lo=lo, hi=hi,
                             rules=rules, from_rule=FROM_RULE, fmt=fmt)
        text, _ = llm.chat(system=system, user=user, temperature=0, max_tokens=8000, seed=0, json_mode=True)
        new = CB.parse_cats(text, f"귀납 갱신 {k + 1}/{K} ({slot} {dom})")
        seen += len(batches[k])
        log.append({"slot": slot, "group": dom, "step": "갱신", "batch": k + 1, "tags_seen": seen, **step_counts(cats, new)})
        cats = new
    user = REVIEW.format(head=head, cats=lines_cats(cats), lo=lo, hi=hi, rules=rules, extra=extra, nlen=nlen, from_rule=FROM_RULE, fmt=fmt)
    text, _ = llm.chat(system=system, user=user, temperature=0, max_tokens=8000, seed=0, json_mode=True)
    new = CB.parse_cats(text, f"귀납 검토 ({slot} {dom})")
    log.append({"slot": slot, "group": dom, "step": "검토", "batch": K, "tags_seen": seen, **step_counts(cats, new)})
    return [{k: c[k] for k in ("name", "definition", "plus", "minus", "kind", "examples") if k in c} for c in new]


def make_book(slot, groups_cats, small, axis=False, kept=None):
    """kept: --domains 로 귀납하지 않은 분야 → 기존 코드북 범주 (ID 그대로 옮김)."""
    doms = {g: [{"id": f"{CB.dom_code(g)}-{i + 1:02d}", **c} for i, c in enumerate(cats)] for g, cats in groups_cats.items()}
    doms.update(kept or {})
    book = {"version": "v2-axis" if axis else "v1-tnt", "reviewed": False, "method": "tnt-axis" if axis else "tnt",
            "domains": doms, "alias": {}, "small_domains": small}
    if axis:
        book["axis"] = True
        book["axis_domains"] = sorted(groups_cats)
    if slot == "C":
        book["slot"] = "C"
    return book


# ---------- 배정 (후보 평가용) ----------
def assign_A(llm, book, info, syn=None, seed=0):
    """info: {(도메인, 꼬리표): {n, persons, ex}} → {(도메인, 꼬리표): 범주 ID 또는 None}."""
    if llm is None:
        m = AS.assign_mock(book, list(info), syn)
        return {(dom, t): m[dom][t]["cat"] for dom, t in info}
    by = defaultdict(list)
    for (dom, t), v in sorted(info.items()):
        by[dom].append((t, v["ex"]))
    out = {}
    for dom, tags in by.items():
        m = AS.assign_llm(llm, dom, AS.allowed(book, dom), tags, order="shuffle", seed=seed)
        out.update({(dom, t): x["cat"] for t, x in m.items()})
    return out


def assign_C(llm, book, info, syn_c=None, seed=0):
    cats = [c for c in book["domains"].get(C_GROUP, [])]
    if llm is None:
        by_name = {c["name"]: c["id"] for c in cats}
        return {t: by_name.get((syn_c.get(t) or "").lstrip("!")) for t in info}
    m = AS.assign_llm(llm, C_GROUP, cats, [(t, v["ex"]) for t, v in sorted(info.items())], user=AS.USER_C,
                      order="shuffle", seed=seed)
    return {t: x["cat"] for t, x in m.items()}


def coverage(amap, info):
    tot = sum(v["n"] for v in info.values())
    return sum(v["n"] for k, v in info.items() if amap.get(k)) / tot if tot else float("nan")


def ari_within(a, b, group_of):
    """묶음마다 ARI 를 내고 꼬리표 수로 가중 평균. 배정 없음('없음')도 한 무리로 본다."""
    from sklearn.metrics import adjusted_rand_score
    by = defaultdict(list)
    for k in a:
        if k in b:
            by[group_of(k)].append((a[k] or "없음", b[k] or "없음"))
    tot, s = 0, 0.0
    for g, pairs in by.items():
        if len(pairs) < 2:
            continue
        x, y = zip(*pairs)
        s += adjusted_rand_score(x, y) * len(pairs)
        tot += len(pairs)
    return s / tot if tot else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--slots", default="A,C", help="귀납할 칸 (A, C 또는 A,C)")
    ap.add_argument("--trials", type=int, default=5, help="순서만 바꿔 몇 번 귀납할지 (TnT 는 10번)")
    ap.add_argument("--batch", type=int, default=200, help="미니배치 꼬리표 수 (TnT 실험 200)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-tags", type=int, default=12, help="이보다 꼬리표가 적은 분야는 소분야로 모음 (codebook.py 와 같음)")
    ap.add_argument("--human-book", default="", help="⑤ 비교할 사람 검토 속성 코드북 (예: experiments/runs/fittwin/mid_yt/codebook.json)")
    ap.add_argument("--force", action="store_true", help="codebook.json · codebook_c.json 이 있어도 덮어씀")
    ap.add_argument("--axis", action="store_true", help="(12/07) A 를 축 방식으로 귀납 (양 끝 = 사실, kind 취향/품질)")
    ap.add_argument("--domains", default="", help="(12/07) A 를 이 분야만 귀납 (쉼표로). 나머지는 --base-book 에서 옮김")
    ap.add_argument("--base-book", default="", help="(12/07) --domains 밖 분야의 범주를 가져올 코드북")
    ap.add_argument("--max-cats", type=int, default=0, help="(12/07) A 분야당 범주 상한 (0 = 기본: 15, --axis 면 25)")
    ap.add_argument("--from-trials", action="store_true",
                    help="(12/08) 귀납을 건너뛰고 induction/trial{k}_{칸}.json (claude_induce.py 가 만든 후보)을 평가·선택만 한다")
    ap.add_argument("--ari-on", default="train", choices=["train", "dev"], help="(12/07) 안정성 ARI 를 어느 꼬리표로 볼지")
    a = ap.parse_args()
    max_a = a.max_cats or (25 if a.axis else 15)
    only = [x.strip() for x in a.domains.split(",") if x.strip()]
    if only and not a.base_book:
        raise SystemExit("--domains 를 쓰면 나머지 분야를 옮겨 올 --base-book 이 필요합니다.")
    d = run_dir(a.run)
    slots = [s.strip() for s in a.slots.split(",") if s.strip()]
    outs = {"A": os.path.join(d, "codebook.json"), "C": os.path.join(d, "codebook_c.json")}
    exist = [outs[s] for s in slots if os.path.exists(outs[s])]
    if exist and not a.force:
        raise SystemExit("이미 확정 코드북이 있습니다 (사람 검토본일 수 있음): " + ", ".join(exist) + "\n덮어쓰려면 --force")

    train = read_jsonl(os.path.join(d, "extract.jsonl"))
    if not train:
        raise SystemExit("extract.jsonl 이 없습니다.")
    dev_p = os.path.join(d, "extract_dev.jsonl")
    if os.path.exists(dev_p):                                           # 검증 = 개발 구간 (MR7 시점 규칙)
        induce_recs, val_recs, val_name = train, read_jsonl(dev_p), f"개발 구간 extract_dev.jsonl ({len(read_jsonl(dev_p))}발화)"
    else:                                                               # 없으면 Train 발화 20% 를 떼어 검증으로
        ids = sorted(r["utt_id"] for r in train)
        hold = set(random.Random(a.seed).sample(ids, max(1, len(ids) // 5)))
        induce_recs = [r for r in train if r["utt_id"] not in hold]
        val_recs = [r for r in train if r["utt_id"] in hold]
        val_name = f"Train 발화 20% 떼어 둠 ({len(val_recs)}발화, 개발 구간 추출이 없어서) — 귀납은 나머지 {len(induce_recs)}발화"

    llm = get_llm("tagger")
    ddir = data_dir(a.run, a.data)
    syn = read_json(os.path.join(ddir, "_mock_synonyms.json")) if llm is None else None
    syn_c = read_json(os.path.join(ddir, "_mock_c_synonyms.json")) if llm is None else None
    os.makedirs(os.path.join(d, "induction"), exist_ok=True)
    rep = {"slots": {}, "val": val_name}
    steps = []
    if a.from_trials:                                                   # 귀납 단계 기록은 claude_induce.py ingest 가 쓴 것
        sp = os.path.join(d, "induction", "steps.jsonl")
        steps = read_jsonl(sp) if os.path.exists(sp) else []

    for slot in slots:
        if slot == "A":
            by_dom = CB.collect(induce_recs)
            groups, small = CB.groups_by_size(by_dom, a.min_tags)
            info_tr = AS.collect(train)                                 # 안정성·사람 비교: Train 꼬리표 전체
            info_val = AS.collect(val_recs)
            kept = None
            if only:                                                    # 이 분야만 귀납, 나머지는 기존 코드북에서
                miss = [g for g in only if g not in groups]
                if miss:
                    raise SystemExit(f"--domains 의 분야가 귀납 묶음에 없습니다: {miss} (묶음: {list(groups)})")
                base = read_json(a.base_book)
                kept = {g: cats for g, cats in base["domains"].items() if g not in only}
                groups = {g: t for g, t in groups.items() if g in only}
                info_tr = {k: v for k, v in info_tr.items() if k[0] in only}
                info_val = {k: v for k, v in info_val.items() if k[0] in only}
            if a.ari_on == "dev":
                info_tr = info_val
        else:
            groups, small = {C_GROUP: CB.collect_c(induce_recs)}, []
            info_tr, info_val = AS.collect_c(train), AS.collect_c(val_recs)
            kept = None
        n_tags = sum(len(g) for g in groups.values())
        cands = []
        for k in range(a.trials):
            sd = a.seed * 1000 + k
            if a.from_trials:                                           # (12/08) Claude 서브에이전트가 만든 후보 (claude_induce.py)
                book = read_json(os.path.join(d, "induction", f"trial{k + 1}_{slot}.json"))
            else:
                if llm is None:                                         # 모의: 잠재 특징 = 범주 (후보가 모두 같음)
                    gc = {COMMON: CB.draft_mock(syn)} if slot == "A" else {C_GROUP: CB.draft_mock_c(syn_c)}
                    steps.append({"trial": k + 1, "slot": slot, "group": list(gc)[0], "step": "모의", "batch": 1, "tags_seen": n_tags,
                                  "n": len(list(gc.values())[0]), "added": len(list(gc.values())[0]), "merged": 0, "dropped": 0})
                else:
                    log = []
                    gc = {g: induce_group(llm, slot, g, tags, a.batch, sd, log, axis=a.axis, max_a=max_a) for g, tags in groups.items()}
                    steps += [{"trial": k + 1, "seed": sd, **x} for x in log]
                book = make_book(slot, gc, small, axis=a.axis and slot == "A", kept=kept)
                book["trial"], book["seed"] = k + 1, sd
                write_json(os.path.join(d, "induction", f"trial{k + 1}_{slot}.json"), book)
            amap_val = (assign_A if slot == "A" else assign_C)(llm, book, info_val, syn if slot == "A" else syn_c, seed=sd)
            amap_tr = amap_val if info_tr is info_val else \
                (assign_A if slot == "A" else assign_C)(llm, book, info_tr, syn if slot == "A" else syn_c, seed=sd)
            cands.append({"k": k + 1, "book": book, "cov": coverage(amap_val, info_val), "tr": amap_tr,
                          "n_cats": sum(len(v) for v in book["domains"].values())})
            print(f"[{slot}] 후보 {k + 1}/{a.trials}: 범주 {cands[-1]['n_cats']}개 · 검증 포괄률 {cands[-1]['cov']:.1%}")
        group_of = (lambda key: key[0]) if slot == "A" else (lambda key: C_GROUP)
        if slot == "A":                                                 # 분야 → 범주를 만든 묶음 (작은 분야는 소분야)
            gmap = {dom: (dom if dom in groups else SMALL) for dom in {k[0] for k in info_tr}}
            group_of = lambda key: gmap.get(key[0], SMALL)
        ari = {}
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                ari[(i, j)] = ari_within(cands[i]["tr"], cands[j]["tr"], group_of)
        mean_ari = {i: (sum(v for (x, y), v in ari.items() if i in (x, y)) / max(1, len(cands) - 1)) if len(cands) > 1 else 1.0
                    for i in range(len(cands))}
        best_cov = max(c["cov"] for c in cands)
        pick = max(range(len(cands)), key=lambda i: (cands[i]["cov"] >= best_cov - 0.005, mean_ari[i], cands[i]["cov"]))
        chosen = cands[pick]["book"]
        write_json(outs[slot], chosen)
        rep["slots"][slot] = {"cands": cands, "ari": ari, "mean_ari": mean_ari, "pick": pick, "n_tags": n_tags,
                              "groups": {g: len(t) for g, t in groups.items()}, "info_tr": info_tr, "info_val": info_val,
                              "group_of": group_of}
        print(f"[{slot}] 고름: 후보 {pick + 1} → {outs[slot]}")

    human = None
    if a.human_book and "A" in rep["slots"]:                            # ⑤ 사람 코드북과 비교
        hb = read_json(a.human_book)
        r = rep["slots"]["A"]
        h_tr = assign_A(llm, hb, r["info_tr"], syn, seed=a.seed)
        h_val = assign_A(llm, hb, r["info_val"], syn, seed=a.seed)
        auto = r["cands"][r["pick"]]["tr"]
        human = {"path": a.human_book, "book": hb, "tr": h_tr, "cov_val": coverage(h_val, r["info_val"]),
                 "cov_tr": coverage(h_tr, r["info_tr"]), "auto_cov_tr": coverage(auto, r["info_tr"]),
                 "ari": ari_within(auto, h_tr, lambda key: key[0])}   # 사람 코드북은 묶음이 달라 분야 단위로 비교
        print(f"[A] 사람 코드북 비교: ARI {human['ari']:.3f} · 검증 포괄률 사람 {human['cov_val']:.1%}")

    with open(os.path.join(d, "induction", "steps.jsonl"), "w", encoding="utf-8") as f:
        for x in steps:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    write_csv(os.path.join(d, "induction", "saturation.csv"),
              ["후보", "칸", "묶음", "단계", "미니배치", "본 꼬리표", "범주 수", "새로 생김", "합침", "빠짐"],
              [[x.get("trial"), x["slot"], x["group"], x["step"], x["batch"], x["tags_seen"], x["n"], x["added"], x["merged"], x["dropped"]]
               for x in steps])
    write_report(d, a, rep, steps, human)


def write_report(d, a, rep, steps, human):
    L = ["# 코드북 자동 귀납 (TnT-LLM 식) — induce.py", "",
         f"- 후보 {a.trials}개 (꼬리표 순서만 다름, 온도 0) · 미니배치 {a.batch}개 · 검증: {rep['val']}",
         "- 절차: 초기(첫 묶음) → 갱신(묶음마다 합치기·고치기·새로 만들기) → 검토(겹침·A/C 수준·양극 척도). 사람 통합 대신 (Wan et al., 2024)",
         "- 선택: 검증 꼬리표 포괄률이 가장 높은 후보 (0.5%p 안이면 다른 후보들과 더 닮은 쪽). 사람은 검증만 (label_acc.py · 양식 3·3b)", ""]
    for slot, r in rep["slots"].items():
        nm = "속성(A)" if slot == "A" else "결과(C)"
        L += [f"## {nm}", "", f"- 귀납에 쓴 꼬리표 {r['n_tags']}개 · 묶음: " + ", ".join(f"{g} {n}" for g, n in r["groups"].items()), "",
              "### ② 후보 비교 · 선택", "", "| 후보 | 범주 수 | 검증 포괄률 | 다른 후보와 평균 ARI | 고름 |", "|---|---|---|---|---|"]
        for i, c in enumerate(r["cands"]):
            L.append(f"| {c['k']} | {c['n_cats']} | {c['cov']:.1%} | {r['mean_ari'][i]:.3f} | {'✔' if i == r['pick'] else ''} |")
        vals = list(r["ari"].values())
        if vals:
            L += ["", f"- 안정성: 후보 두 개씩 {len(vals)}쌍의 ARI 평균 {sum(vals) / len(vals):.3f} (최소 {min(vals):.3f}, 최대 {max(vals):.3f}). "
                  "ARI = Train 꼬리표를 두 코드북에 배정했을 때 묶음 안 분할이 같은 정도 (1 = 같음, 0 = 우연 수준)"]
        L += ["", "### ③ 포화 곡선 (미니배치마다 범주 변화, 고른 후보)", "",
              "| 묶음 | 단계 | 미니배치 | 본 꼬리표 | 범주 수 | 새로 생김 | 합침 | 빠짐 |", "|---|---|---|---|---|---|---|---|"]
        k = r["cands"][r["pick"]]["k"]
        for x in steps:
            if x["slot"] == slot and x.get("trial") == k:
                L.append(f"| {x['group']} | {x['step']} | {x['batch']} | {x['tags_seen']} | {x['n']} | {x['added']} | {x['merged']} | {x['dropped']} |")
        L += ["", "- 갱신이 이어질수록 '새로 생김'이 0 에 가까워지면 목록이 수렴한 것. 전체 후보 기록은 induction/saturation.csv", "",
              "### 고른 범주", "", "| ID | 이름 | + 쪽 / − 쪽 | 종류 | 예 |", "|---|---|---|---|---|"]
        for g, cats in r["cands"][r["pick"]]["book"]["domains"].items():
            for c in cats:
                L.append(f"| {c['id']} | {c['name']} | {c.get('plus', '')} / {c.get('minus', '')} | {c.get('kind', '')} | "
                         f"{', '.join((c.get('examples') or [])[:3])} |")
        L.append("")
    if human:
        r = rep["slots"]["A"]
        auto, h = r["cands"][r["pick"]]["tr"], human["tr"]
        aname = {c["id"]: c["name"] for cats in r["cands"][r["pick"]]["book"]["domains"].values() for c in cats}
        hname = {c["id"]: c["name"] for cats in human["book"]["domains"].values() for c in cats}
        L += ["## ⑤ 사람이 통합한 코드북과 비교 (속성 A)", "",
              f"- 사람 코드북: `{os.path.basename(os.path.dirname(human['path']))}/{os.path.basename(human['path'])}` "
              f"(version {human['book'].get('version')}, 범주 {sum(len(v) for v in human['book']['domains'].values())}개)",
              f"- 같은 Train 꼬리표 {len(auto)}개를 두 코드북에 배정",
              f"- 분할 일치 ARI (분야 안): {human['ari']:.3f}",
              f"- 포괄률 — Train: 자동 {human['auto_cov_tr']:.1%} / 사람 {human['cov_tr']:.1%} · 검증: 자동 "
              f"{r['cands'][r['pick']]['cov']:.1%} / 사람 {human['cov_val']:.1%}", "",
              "### 자동 범주 ↔ 사람 범주 (자동 범주에 든 꼬리표가 사람 코드북에서 가장 많이 간 범주)", "",
              "| 자동 범주 | 꼬리표 | 사람 범주 (가장 많이) | 비율 |", "|---|---|---|---|"]
        by = defaultdict(Counter)
        for key, c in auto.items():
            if c:
                by[c][h.get(key) or "없음"] += 1
        for c, cnt in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
            top, n = cnt.most_common(1)[0]
            L.append(f"| {c} {aname.get(c, '')} | {sum(cnt.values())} | {top} {hname.get(top, '')} | {n / sum(cnt.values()):.0%} |")
        L.append("")
    L += ["## 해석할 때", "",
          "- 포괄률은 범주가 넓을수록 높아진다. 범주 수 상한(A 분야당 15, C 25)이 이를 막는다. 민감도(상한 바꾸기)는 다음 단계.",
          "- ARI 는 '없음'(배정 안 됨)도 한 무리로 본다. 꼬리표 하나는 가중치 1 (사용 횟수로 가중하지 않음).",
          "- TnT-LLM 의 세부 설정(온도 등)은 부록을 확인하지 못했다. 인용 전 원문 확인."]
    open(os.path.join(d, "induction.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"→ {os.path.join(d, 'induction.md')}")


if __name__ == "__main__":
    main()
