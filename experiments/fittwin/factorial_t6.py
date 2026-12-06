#!/usr/bin/env python3
"""추출 설정 2 × 2 × 2 요인 시험 (Boughanmi et al., 2025 의 요인 설계를 MECOL 에 맞춤).

요인 (각 2수준, 8조합 모두 실행)
  맥락   ctx0 = 이 구간만          / ctx1 = 앞뒤 구간을 맥락으로 (extract_stances.py --context 1)
  층     joint = A·C·V 한 번에     / staged = A → C → V 따로 세 번 (--layers staged)
  순서   fixed = 범주 목록 고정     / shuffle = 호출마다 섞기 (assign.py --order)
같은 표본 발화를 8조합으로 추출·배정하고, 사람 코딩(양식 4f)과 비교한다.

.venv-st/bin/python experiments/fittwin/factorial_t6.py --run mid --n 100 --persons P01,P02   # 1) 표본 + 코딩 양식 4f
.venv-st/bin/python experiments/fittwin/factorial_t6.py --run mid --extract                    # 2) 4 추출 × 2 배정 = 8조합
.venv-st/bin/python experiments/fittwin/factorial_t6.py --run mid --score labeling/4f_채운것.xlsx   # 3) 일치도 + 로지스틱 회귀

  - 코드북·꼬리표 목록은 그 run 의 것을 쓴다 (codebook*.json, tags.json). 표본 꼬리표는 run 의 꼬리표 목록에 섞지 않는다.
  - 추출은 LLM 캐시를 쓰므로 같은 설정을 다시 돌리면 비용이 들지 않는다. 호출 수·토큰은 설정마다 보고한다.
  - 분석: 단위 = 발화 × 요소 (A·C 범주, V 19칸) 있음/없음. 종속변수 = 사람과 같은가(1/0).
    독립변수 = 세 요인 더미 + 두 요인·세 요인 상호작용 + 층 더미(C, V). 논문처럼 로지스틱 회귀.
  - 표본이 작으면 '없음–없음' 단위가 대부분이라 효과가 작게 나온다. 층별 F1·α 표를 함께 본다.

출력: run 폴더 factorial/ (설정별 extract·assign·graph), labeling/4f_요인시험_코딩.xlsx, factorial_t6.md
"""
import argparse, itertools, json, os, random
from collections import defaultdict
from ftcommon import run_dir, read_json, read_jsonl, write_json, load_corpus, data_dir, split_for, get_llm, C_GROUP
import extract_stances as EX
import assign as AS
import graph as GR
import forms as FM
import agree as AG
from common import TagBook

CTX, LAYERS, ORDERS = (0, 1), ("joint", "staged"), ("fixed", "shuffle")


def cfg_name(ctx, layers):
    return f"ctx{ctx}_{layers}"


def sample(d, data, persons, n, seed):
    """Train 기간 · 협찬 아님 발화에서 사람마다 같은 수 (영상이 겹치지 않게 먼저 영상마다 하나씩)."""
    _, utts, _, _ = load_corpus(data_dir(os.path.basename(d), data))
    pool = defaultdict(lambda: defaultdict(list))
    for u in utts:
        if u.get("sponsored") or split_for(u) != "Train" or (persons and u["person"] not in persons):
            continue
        pool[u["person"]][u["video_id"]].append(u)
    r = random.Random(seed)
    per = max(1, n // max(1, len(pool)))
    out = []
    for p in sorted(pool):
        vids = sorted(pool[p])
        r.shuffle(vids)
        for v in vids:
            r.shuffle(pool[p][v])
        pick, i = [], 0
        while len(pick) < per and any(pool[p][v] for v in vids):
            v = vids[i % len(vids)]; i += 1
            if pool[p][v]:
                pick.append(pool[p][v].pop())
        out += pick
    return out, utts


def run_extract(d, data, ids):
    """4 추출 설정 × 표본 → factorial/<설정>/extract.jsonl (이어서 실행)."""
    _, utts, _, _ = load_corpus(data_dir(os.path.basename(d), data))
    by_id = {u["utt_id"]: u for u in utts}
    keep = [by_id[i] for i in ids if i in by_id]
    nb = EX.neighbors(utts)
    llm = get_llm("tagger")
    base_tags = read_json(os.path.join(d, "tags.json")) if os.path.exists(os.path.join(d, "tags.json")) else {}
    for ctx, layers in itertools.product(CTX, LAYERS):
        out_d = os.path.join(d, "factorial", cfg_name(ctx, layers))
        os.makedirs(out_d, exist_ok=True)
        p = os.path.join(out_d, "extract.jsonl")
        done = {r["utt_id"] for r in read_jsonl(p)}
        tb = TagBook()
        tb.tags = {k: dict(v) for k, v in base_tags.items()}           # 설정마다 같은 꼬리표 목록에서 시작 (공정하게)
        with open(p, "a", encoding="utf-8") as f:
            for u in keep:
                if u["utt_id"] in done:
                    continue
                ext, meta = EX.extract_one(llm, u, tb, ctx, layers, *nb.get(u["utt_id"], ("", "")))
                rec = {"utt_id": u["utt_id"], "person": u["person"], "video_id": u["video_id"], "date": u["date"], "split": "Train",
                       "question": u.get("question"), "text": u["text"], "ext": ext, "model": meta.get("model"),
                       "setting": {"context": ctx, "layers": layers},
                       "usage": {k: meta.get(k) for k in ("calls", "tokens_in", "tokens_out", "cached")}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"추출 {cfg_name(ctx, layers)}: {len(read_jsonl(p))}발화")


def run_assign(d, data):
    """추출 설정마다 × 순서 2 → 배정표 + 상자 (factorial/<설정>/graph_<순서>.json)."""
    book, _ = AS.load_book(d)
    try:
        book_c, _ = AS.load_book(d, "C")
        ccats = [c for c in book_c["domains"].get(C_GROUP, []) if not c.get("candidate")]
    except SystemExit:
        ccats = []
    llm = get_llm("tagger")
    for ctx, layers in itertools.product(CTX, LAYERS):
        out_d = os.path.join(d, "factorial", cfg_name(ctx, layers))
        recs = read_jsonl(os.path.join(out_d, "extract.jsonl"))
        info, info_c = AS.collect(recs), AS.collect_c(recs)
        for order in ORDERS:
            if llm is None:                                            # 모의 모드: 정답 묶음으로 배정 (순서 효과 없음)
                ddir = data_dir(os.path.basename(d), data)
                amap = AS.assign_mock(book, list(info), read_json(os.path.join(ddir, "_mock_synonyms.json")))
                syn_c = read_json(os.path.join(ddir, "_mock_c_synonyms.json")) if os.path.exists(os.path.join(ddir, "_mock_c_synonyms.json")) else {}
                by_name = {c["name"]: c["id"] for c in ccats}
                cmap = {t: ({"cat": by_name.get(syn_c[t].lstrip("!")), "dir": -1 if syn_c[t].startswith("!") else 1}
                            if t in syn_c and by_name.get(syn_c[t].lstrip("!")) else {"cat": None, "dir": 0}) for t in info_c}
            else:
                by_dom = defaultdict(list)
                for (dom, t), v in sorted(info.items(), key=lambda kv: (kv[0][0], -kv[1]["n"], kv[0][1])):
                    by_dom[dom].append((t, v["ex"]))
                amap = {dom: AS.assign_llm(llm, dom, AS.allowed(book, dom), tags, order=order) for dom, tags in by_dom.items()}
                tags_c = [(t, v["ex"]) for t, v in sorted(info_c.items(), key=lambda kv: (-kv[1]["n"], kv[0]))]
                cmap = AS.assign_llm(llm, C_GROUP, ccats, tags_c, user=AS.USER_C, order=order) if ccats and tags_c else {}
            boxes = GR.build(recs, None, {"map": amap, "c_map": cmap}, prefix="FX")
            write_json(os.path.join(out_d, f"graph_{order}.json"), {"boxes": boxes, "order": order})
        print(f"배정 {cfg_name(ctx, layers)}: 고정·섞기 2가지")


def usage_of(d, ctx, layers):
    recs = read_jsonl(os.path.join(d, "factorial", cfg_name(ctx, layers), "extract.jsonl"))
    s = lambda k: sum((r.get("usage") or {}).get(k) or 0 for r in recs)
    return len(recs), s("calls"), s("tokens_in"), s("tokens_out")


def score(d, coding):
    """사람 코딩 vs 8조합 → 층별 F1·α + 로지스틱 회귀 → factorial_t6.md."""
    ids = read_json(os.path.join(d, "labeling", "_key_factorial_sample.json"))
    gold, _ = FM.read_coding(coding)
    gs = {u: FM.utt_sets(gold.get(u, [])) for u in ids}
    from validate_t6 import universes
    rows, units_all = [], []
    models = {}
    for ctx, layers, order in itertools.product(CTX, LAYERS, ORDERS):
        g = read_json(os.path.join(d, "factorial", cfg_name(ctx, layers), f"graph_{order}.json"))
        models[(ctx, layers, order)] = FM.model_coding(g, set(ids))
    allm = {u: {} for u in ids}
    for m in models.values():                                         # 연결 요소 목록은 모든 조합 + 사람의 합
        for u in ids:
            for k, v in FM.utt_sets(m.get(u, [])).items():
                allm[u].setdefault(k, set()).update(v)
    U = universes(d, gs, allm)
    L = ["# 추출 설정 2 × 2 × 2 요인 시험 (factorial_t6.py)", "",
         f"- 표본 발화 {len(ids)} · 사람 코딩 {os.path.basename(coding)}",
         "- 단위 = 발화 × 요소 (A 속성 범주 · C 결과 범주 · V 19칸) 있음/없음. 값 = 사람과 같은가", "",
         "| 맥락 | 층 | 순서 | A F1 | C F1 | V F1 | A→C F1 | C→V F1 | 단위 일치도 | α (A·C·V) | 입장 F1 | 호출 | 입력 토큰 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ctx, layers, order), m in models.items():
        ms = {u: FM.utt_sets(m.get(u, [])) for u in ids}
        f1 = {}
        units = []
        for k in ("A", "C", "V", "A→C", "C→V"):
            un = AG.presence_units(ms, gs, ids, k, U[k])
            nm, ng = sum(a for *_, a, _ in un), sum(b for *_, b in un)
            both = sum(a and b for *_, a, b in un)
            f1[k] = 2 * both / (nm + ng) if nm + ng else float("nan")
            if k in ("A", "C", "V"):
                units += [(k, a, b) for *_, a, b in un]
        units_all += [(ctx, layers, order, k, int(a == b)) for k, a, b in units]
        cmp_ = FM.compare(m, gold, ids)
        n, calls, tin, _ = usage_of(d, ctx, layers)
        L.append(f"| {ctx} | {layers} | {order} | {f1['A']:.3f} | {f1['C']:.3f} | {f1['V']:.3f} | {f1['A→C']:.3f} | {f1['C→V']:.3f} | "
                 f"{AG.agreement([(0, 0, a, b) for _, a, b in units]):.3f} | {AG.alpha_nominal([(a, b) for _, a, b in units]):.3f} | "
                 f"{cmp_['입장 F1']:.3f} | {calls} | {tin} |")
    # 로지스틱 회귀: 일치 ~ 맥락 + 층 + 순서 + 상호작용 + 층 더미
    names = ["절편", "맥락(앞뒤)", "층별 추출", "순서 섞기", "맥락×층별", "맥락×섞기", "층별×섞기", "맥락×층별×섞기", "층 C", "층 V"]
    X, y = [], []
    for ctx, layers, order, k, ok in units_all:
        c, s, o = ctx, int(layers == "staged"), int(order == "shuffle")
        X.append([1, c, s, o, c * s, c * o, s * o, c * s * o, int(k == "C"), int(k == "V")])
        y.append(ok)
    fit = AG.logit(y, X, names)
    L += ["", "## 로지스틱 회귀 — 사람과 같은가(1/0) ~ 세 요인 + 상호작용 + 층", "",
          f"- 단위 {len(y)}개 (8조합 × 발화 × 요소). 계수 > 0 이면 그 설정이 사람과 더 잘 맞음", ""]
    if fit is None:
        L += ["- 회귀를 맞추지 못함 (모든 단위가 같거나 완전 분리 — 모의 자료이거나 표본이 너무 작음)."]
    else:
        L += ["| 항 | 계수 | 표준오차 | z | p |", "|---|---|---|---|---|"]
        L += [f"| {nm} | {b:+.3f} | {s:.3f} | {z:+.2f} | {p:.3f} |" for nm, b, s, z, p in fit]
    L += ["", "- 해석: 주효과는 다른 두 요인이 수준 1(이 구간만 · 한 번에 · 고정)일 때의 효과다. 상호작용이 있으면 함께 읽는다.",
          "- 비용: 층별 추출은 호출이 약 3배, 앞뒤 맥락은 입력 토큰이 약 3배다. 전체 자료(약 10만 구간)에 쓸 때 함께 따진다."]
    open(os.path.join(d, "factorial_t6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--data", default="")
    ap.add_argument("--n", type=int, default=100, help="표본 발화 수 (사람마다 같은 수로 나눔)")
    ap.add_argument("--persons", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extract", action="store_true", help="8조합 추출·배정 (표본을 먼저 만든 뒤)")
    ap.add_argument("--score", default="", help="사람이 채운 4f_요인시험_코딩.xlsx")
    a = ap.parse_args()
    d = run_dir(a.run)
    lab = os.path.join(d, "labeling")
    os.makedirs(lab, exist_ok=True)
    key = os.path.join(lab, "_key_factorial_sample.json")
    if a.score:
        return score(d, a.score)
    if a.extract:
        if not os.path.exists(key):
            raise SystemExit("표본이 없습니다. 먼저 --n 으로 표본과 코딩 양식을 만드세요.")
        run_extract(d, a.data, read_json(key))
        run_assign(d, a.data)
        print("다음: 사람이 4f_요인시험_코딩.xlsx 를 채우면 --score 로 채점")
        return
    if os.path.exists(key):
        raise SystemExit(f"표본이 이미 있습니다 ({key}). 바꾸려면 직접 지우고 다시 실행하세요 (사람이 채우던 양식을 지키려고 덮어쓰지 않음).")
    persons = {p.strip() for p in a.persons.split(",") if p.strip()}
    pick, _ = sample(d, a.data, persons, a.n, a.seed)
    write_json(key, [u["utt_id"] for u in pick])
    book, _ = AS.load_book(d)
    try:
        book_c, _ = AS.load_book(d, "C")
    except SystemExit:
        book_c = None
    FM.form_coding(os.path.join(lab, "4f_요인시험_코딩.xlsx"), pick, book, book_c)
    print(f"요인 시험 표본 {len(pick)}발화 (사람 {len({u['person'] for u in pick})}) → {key}\n"
          f"코딩 양식: {os.path.join(lab, '4f_요인시험_코딩.xlsx')} · 다음: --extract")


if __name__ == "__main__":
    main()
