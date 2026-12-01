#!/usr/bin/env python3
"""질문 유형별 성능 보고서 — "처음 보는 질문에도 본인처럼 답하나"를 유형·새로움으로 나눠 본다.

무엇을 하나
  1) 질문 유형   : experiments/items/question_types.csv (50문항, 사람이 고칠 수 있는 코딩표)를 읽는다.
                  질문 유형 6개 → 세 묶음(추론형 · 습관형 · 기억형)으로 묶는다.
  2) 새로움      : Holdout 질문이 Train(관계도를 만든 자료)과 얼마나 가까운가.
                  - nov_q   : Holdout 질문 ↔ Train 질문 중 가장 가까운 것의 유사도
                  - nov_box : Holdout 질문 ↔ 본인 입장 상자(관계도) 중 가장 가까운 것의 유사도 (borrow.py의 '이미 아는 대상' 판정과 같은 값)
                  50문항을 nov_q 크기로 3등분 → 가까움 / 중간 / 새로움
  3) 성능        : 이미 돌린 두 실험의 결과를 문항 단위로 붙인다 (새로 LLM을 부르지 않음)
                  - A1 (프롬프트 조건 G0 소개만 / G1 프로필 / G2 프로필+원문 발췌): LLM 판정 점수(stance·ground·valence·voice, 0~100)와
                    e5 코사인(sim_emb)·BERTScore(sim_bs). 값은 judge.py가 Mac에서 계산해 둔 것.
                  - 온톨로지 파일럿(B0 소개만 / B1 원문 발췌 / O1 관계도): 같은 추출기로 뽑은 칸끼리 맞댄 값
                    (대상 맞음, 찬반 일치, 가치 겹침, 근거 없는 일화).
  4) 유사도 보정 : 유사도 숫자는 그 자체로는 읽을 수 없다. 같은 잣대로 세 가지를 같이 잰다.
                  - 맞는 짝   : 트윈 답 ↔ 그 질문의 본인 답
                  - 섞은 짝   : 트윈 답 ↔ 다른 질문의 본인 답 (바닥: 화제만 비슷해도 나오는 값)
                  - 천장      : 본인 답 ↔ 같은 질문에 본인이 다른 때 한 답 (Retest)
                  보정 점수 = (맞는 짝 − 섞은 짝) / (천장 − 섞은 짝)  → 0이면 바닥, 1이면 본인끼리만큼
                  찾아내기 정확도 = 트윈 답과 가장 가까운 본인 답이 바로 그 질문의 답인 비율 (50개 중 1등)
  5) 문항끼리 짝지은 차이와 95% 부트스트랩 구간 (G2−G0, O1−B0, O1−B1), 유형·새로움별.

실행 (저장소 루트에서)
  .venv-st/bin/python experiments/scripts/perf_report.py --onto-run pilot4            # e5로 새로움·보정 계산 (권장)
  python3 experiments/scripts/perf_report.py --onto-run pilot4 --backend tfidf        # 모델 없이 (문자 n-gram, 참고용)
출력: experiments/results/perf_report.json, perf_report.md

주의
  - 유형별 문항 수가 3~17개라 구간이 넓다. 이 보고서의 차이는 탐색용이다.
  - question_types.csv의 유형은 Claude가 1차로 단 것이다(검토 전). 고치면 다시 돌리면 된다.
"""
import argparse, csv, json, os, random, statistics as st, sys, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 루트
P = lambda *a: os.path.join(ROOT, *a)                                                 # 루트 기준 경로 만들기
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                        # experiments/scripts 를 import 경로에

# 질문 유형 → 묶음. 추론형 = 원칙·가치로 새 질문에 답할 수 있음 / 기억형 = 특정 기억·사실이 있어야 맞힐 수 있음
TYPES = ["원칙·의견", "조언", "취향·습관", "회상·일화", "사실", "근황·계획"]
GROUP = {"원칙·의견": "추론형", "조언": "추론형", "취향·습관": "습관형",
         "회상·일화": "기억형", "사실": "기억형", "근황·계획": "기억형"}
GROUPS = ["추론형", "습관형", "기억형"]
NOV_BINS = ["가까움", "중간", "새로움"]
A1_CONDS = ["G0", "G1", "G2"]
ONTO_CONDS = ["B0", "B1", "O1"]
A1_KEYS = ["stance", "ground", "valence", "voice", "sim_emb", "sim_bs"]
ONTO_KEYS = ["topic_match", "polarity", "value", "ep_invented"]


# ---------------------------------------------------------------- 작은 도구들
def mean(xs):
    """None을 빼고 평균. 남는 게 없으면 None."""
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def boot_ci(diffs, n=4000, seed=0):
    """문항별 차이 목록 → (평균, 2.5%, 97.5%). 문항을 다시 뽑아(복원 추출) 평균을 n번 내서 구간을 잡는다."""
    d = [x for x in diffs if x is not None]
    if len(d) < 2:
        return (d[0] if d else None, None, None)
    r = random.Random(seed)
    ms = sorted(st.mean(r.choices(d, k=len(d))) for _ in range(n))
    return (st.mean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1])


def rankdata(x):
    """순위(동점은 평균 순위). 스피어만 상관에 씀."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    """스피어만 순위 상관: 한쪽이 높을 때 다른 쪽도 높은 순서인가 (-1 ~ 1)."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    rx, ry = rankdata([a for a, _ in pairs]), rankdata([b for _, b in pairs])
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


# ---------------------------------------------------------------- 유사도 계산기
class Sim:
    """두 글 목록의 유사도 행렬. backend 'st' = e5 문장 임베딩(양쪽 'query: ' 접두어, 대칭), 'tfidf' = 문자 2~4글자 n-gram."""

    def __init__(self, backend):
        if backend == "auto":
            try:
                import sentence_transformers  # noqa: F401  (설치돼 있는지만 확인)
                backend = "st"
            except Exception:
                backend = "tfidf"
        self.backend = backend
        if backend == "st":
            from sentence_transformers import SentenceTransformer
            cfg = json.load(open(P("experiments/config/models.json"), encoding="utf-8"))
            self.name = cfg["roles"]["embedding"]["model"]               # 기본 intfloat/multilingual-e5-small
            self.m = SentenceTransformer(self.name)
        else:
            self.name = "tfidf-char_wb-2_4"

    def matrix(self, A, B):
        import numpy as np
        if self.backend == "st":
            a = self.m.encode(["query: " + t for t in A], normalize_embeddings=True)   # 길이 1로 맞춘 벡터
            b = self.m.encode(["query: " + t for t in B], normalize_embeddings=True)
            return np.asarray(a) @ np.asarray(b).T                                     # 내적 = 코사인
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(list(A) + list(B))
        return (v.transform(A) @ v.transform(B).T).toarray()


# ---------------------------------------------------------------- 데이터 읽기
def load_types():
    rows = list(csv.DictReader(open(P("experiments/items/question_types.csv"), encoding="utf-8-sig")))
    return {r["item_id"]: r for r in rows}


def load_a1():
    """A1 판정 결과 → {(문항, 조건): {지표: 평균}}. analyze.py와 같은 규칙: T>0, rep<5 반복만, 문항 안에서 먼저 평균."""
    out = {}
    for c in A1_CONDS:
        p = P("experiments/runs/A1", f"judge_{c}.jsonl")
        if not os.path.exists(p):
            continue
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for l in open(p, encoding="utf-8"):
            j = json.loads(l)
            if j["temp"] <= 0 or j["rep"] >= 5 or not j.get("scores"):
                continue
            for k in ["stance", "ground", "valence", "voice"]:
                by[j["item_id"]][k].append(j["scores"][k])
            by[j["item_id"]]["sim_emb"].append(j.get("sim_emb"))
            by[j["item_id"]]["sim_bs"].append(j.get("sim_bs"))
        for iid, d in by.items():
            out[(iid, c)] = {k: mean(v) for k, v in d.items()}
    return out


def load_onto(run):
    """온톨로지 파일럿 비교 결과 → {(문항, 조건): {지표: 값}}."""
    out = {}
    p = P("experiments/runs/ontology", run, "compare.jsonl")
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["cond"] in ONTO_CONDS:
            out[(r["item_id"], r["cond"])] = {k: r.get(k) for k in ONTO_KEYS}
    return out


def answers_for_calibration(onto_run):
    """보정용 트윈 답: A1 G2(첫 반복) + 온톨로지 B0/B1/O1. {조건: {문항: 답}}"""
    out = collections.defaultdict(dict)
    p = P("experiments/runs/A1/G2.jsonl")
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["format"] == "F1" and r["temp"] > 0 and r["rep"] == 1 and r.get("response"):
                out["G2"][r["item_id"]] = r["response"]
    p = P("experiments/runs/ontology", onto_run, "answers.jsonl")
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            out[r["cond"]][r["item_id"]] = r["answer"]
    return out


# ---------------------------------------------------------------- 분석
def novelty(sim, items, onto_run):
    """문항별 새로움. nov_q: Train 질문과의 최대 유사도 / nov_box: 본인 입장 상자와의 최대 유사도."""
    train = json.load(open(P("data/anon/Train.json"), encoding="utf-8"))["items"]
    qs = [x["question"] for x in items]
    Mq = sim.matrix(qs, [x["question"] for x in train])
    out = {x["item_id"]: {"nov_q": float(Mq[i].max()),
                          "nearest_train_q": train[int(Mq[i].argmax())]["question"]} for i, x in enumerate(items)}
    g = P("experiments/runs/ontology", onto_run, "graph.json")
    if os.path.exists(g):
        G = json.load(open(g, encoding="utf-8"))
        boxes = [b for b in G["boxes"] if b["type"] == "Stance"]
        texts = [f"{b['hasTopic']} {b['phrases'].get('topic') or ''}" for b in boxes]
        Mb = sim.matrix(qs, texts)
        for i, x in enumerate(items):
            out[x["item_id"]]["nov_box"] = float(Mb[i].max())
            out[x["item_id"]]["nearest_box"] = boxes[int(Mb[i].argmax())]["hasTopic"]
    # 3등분: nov_q 가 큰 1/3 = 가까움, 작은 1/3 = 새로움
    order = sorted(out, key=lambda k: -out[k]["nov_q"])
    n = len(order)
    for r, k in enumerate(order):
        out[k]["bin"] = NOV_BINS[min(2, r * 3 // n)]
    cuts = [out[order[n // 3]]["nov_q"], out[order[2 * n // 3]]["nov_q"]]
    return out, cuts


def calibration(sim, items, answers):
    """같은 잣대로 맞는 짝 · 섞은 짝 · 천장 · 찾아내기 정확도를 잰다."""
    truth = {x["item_id"]: x["answer_truth"] for x in items}
    ids = [x["item_id"] for x in items]
    res = {}
    for cond, ans in answers.items():
        have = [i for i in ids if i in ans]
        if len(have) < 5:
            continue
        M = sim.matrix([ans[i] for i in have], [truth[i] for i in have])   # 행 = 트윈 답, 열 = 본인 답
        n = len(have)
        matched = [float(M[k][k]) for k in range(n)]                        # 대각선 = 맞는 짝
        shuffled = [float(M[k][j]) for k in range(n) for j in range(n) if j != k]   # 대각선 밖 = 섞은 짝
        top1 = sum(int(M[k].argmax()) == k for k in range(n)) / n           # 1등이 자기 답인 비율
        # 자기 답이 몇 퍼센트 위치에 있나 (1 = 항상 1등, 0.5 = 무작위)
        pct = mean([sum(M[k][j] < M[k][k] for j in range(n) if j != k) / (n - 1) for k in range(n)])
        res[cond] = {"n": n, "matched": mean(matched), "shuffled": mean(shuffled), "top1": top1,
                     "rank_pct": pct, "chance_top1": 1 / n,
                     "matched_list": [round(x, 4) for x in matched],
                     "shuffled_sample": [round(x, 4) for x in random.Random(0).sample(shuffled, min(400, len(shuffled)))]}
    # 천장: Retest 답 ↔ 같은 질문의 Train 답 (judge.py가 쓴 짝 그대로)
    cpath = P("experiments/results/A1_retest_ceiling.json")
    if os.path.exists(cpath):
        pairs = json.load(open(cpath, encoding="utf-8"))
        R = {x["id"]: x["answer"] for x in json.load(open(P("data/anon/Retest.json"), encoding="utf-8"))["items"]}
        T = {x["id"]: x["answer"] for x in json.load(open(P("data/anon/Train.json"), encoding="utf-8"))["items"]}
        pr = [(R[p["retest_id"]], T[p["train_id"]]) for p in pairs if p["retest_id"] in R and p["train_id"] in T]
        if pr:
            M = sim.matrix([a for a, _ in pr], [b for _, b in pr])
            res["천장"] = {"n": len(pr), "matched": mean([float(M[k][k]) for k in range(len(pr))]),
                         "matched_list": [round(float(M[k][k]), 4) for k in range(len(pr))]}
    lo = mean([v["shuffled"] for k, v in res.items() if "shuffled" in v])   # 바닥은 조건들 평균
    hi = res.get("천장", {}).get("matched")
    for k, v in res.items():
        if hi is not None and lo is not None and hi > lo:
            v["normalized"] = (v["matched"] - lo) / (hi - lo)               # 0 = 바닥, 1 = 천장
    return res, lo, hi


def breakdown(keyfun, labels, items, a1, onto):
    """keyfun(문항) → 묶음 이름. 묶음마다 조건별 평균과 짝지은 차이."""
    out = {}
    for lab in labels:
        ids = [x["item_id"] for x in items if keyfun(x) == lab]
        row = {"n": len(ids)}
        for c in A1_CONDS:
            for k in A1_KEYS:
                row[f"{c}.{k}"] = mean([a1.get((i, c), {}).get(k) for i in ids])
        for c in ONTO_CONDS:
            for k in ONTO_KEYS:
                row[f"{c}.{k}"] = mean([onto.get((i, c), {}).get(k) for i in ids])
        for (c1, c0, src, keys) in [("G2", "G0", a1, ["stance", "ground"]), ("G1", "G0", a1, ["stance"]),
                                    ("O1", "B0", onto, ["topic_match", "polarity", "value", "ep_invented"]),
                                    ("O1", "B1", onto, ["topic_match", "polarity", "value", "ep_invented"])]:
            for k in keys:
                d = []
                for i in ids:
                    v1, v0 = src.get((i, c1), {}).get(k), src.get((i, c0), {}).get(k)
                    if v1 is not None and v0 is not None:
                        d.append(v1 - v0)
                m, lo_, hi_ = boot_ci(d)
                row[f"{c1}-{c0}.{k}"] = {"mean": m, "lo": lo_, "hi": hi_, "n": len(d)}
        out[lab] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onto-run", default="pilot4", help="온톨로지 파일럿 run (compare.jsonl, answers.jsonl, graph.json)")
    ap.add_argument("--backend", default="auto", choices=["auto", "st", "tfidf"], help="새로움·보정 계산에 쓸 유사도")
    a = ap.parse_args()

    items = json.load(open(P("experiments/items/holdout50.json"), encoding="utf-8"))["items"]
    types = load_types()
    for x in items:                                                     # 문항에 유형·묶음 붙이기
        t = types.get(x["item_id"], {})
        x["qtype"] = t.get("질문 유형", "미분류")
        x["group"] = GROUP.get(x["qtype"], "미분류")
        x["domain"] = t.get("내용 영역", "")
    a1, onto = load_a1(), load_onto(a.onto_run)
    sim = Sim(a.backend)
    print(f"유사도: {sim.backend} ({sim.name})")
    nov, cuts = novelty(sim, items, a.onto_run)
    for x in items:
        x.update(nov[x["item_id"]])
    cal, floor, ceil = calibration(sim, items, answers_for_calibration(a.onto_run))

    # A1의 e5 값(sim_emb, sim_bs)이 판정 점수(stance)를 따라가나 — 문항 평균끼리 순위 상관
    corr = {}
    for c in A1_CONDS:
        ids = [x["item_id"] for x in items if (x["item_id"], c) in a1]
        for k in ["sim_emb", "sim_bs"]:
            corr[f"{c}.{k}~stance"] = spearman([a1[(i, c)][k] for i in ids], [a1[(i, c)]["stance"] for i in ids])
    # 새로움(nov_q)이 클수록 점수가 높나
    for c in A1_CONDS:
        ids = [x["item_id"] for x in items if (x["item_id"], c) in a1]
        corr[f"nov_q~{c}.stance"] = spearman([nov[i]["nov_q"] for i in ids], [a1[(i, c)]["stance"] for i in ids])
    for c in ONTO_CONDS:
        ids = [x["item_id"] for x in items if (x["item_id"], c) in onto]
        corr[f"nov_q~{c}.topic_match"] = spearman([nov[i]["nov_q"] for i in ids], [onto[(i, c)]["topic_match"] for i in ids])

    # A1 e5 값 분포 (판정 파일에 저장된 Mac 계산값) + 천장
    a1_sims = {c: [a1[(x["item_id"], c)].get("sim_emb") for x in items if (x["item_id"], c) in a1] for c in A1_CONDS}
    a1_bs = {c: [a1[(x["item_id"], c)].get("sim_bs") for x in items if (x["item_id"], c) in a1] for c in A1_CONDS}
    ceil_file = json.load(open(P("experiments/results/A1_retest_ceiling.json"), encoding="utf-8"))

    report = {
        "backend": sim.backend, "sim_model": sim.name, "onto_run": a.onto_run, "novelty_cuts": cuts,
        "items": [{k: x.get(k) for k in ["item_id", "question", "qtype", "group", "domain", "stratum", "ground_type_truth",
                                         "nov_q", "nearest_train_q", "nov_box", "nearest_box", "bin"]}
                  | {"a1": {c: a1.get((x["item_id"], c)) for c in A1_CONDS},
                     "onto": {c: onto.get((x["item_id"], c)) for c in ONTO_CONDS}} for x in items],
        "by_type": breakdown(lambda x: x["qtype"], TYPES, items, a1, onto),
        "by_group": breakdown(lambda x: x["group"], GROUPS, items, a1, onto),
        "by_novelty": breakdown(lambda x: x["bin"], NOV_BINS, items, a1, onto),
        "overall": breakdown(lambda x: "전체", ["전체"], items, a1, onto)["전체"],
        "calibration": {"backend": sim.backend, "floor": floor, "ceiling": ceil, "conds": cal},
        "a1_e5": {"sim_emb": a1_sims, "sim_bs": a1_bs,
                  "ceiling_sim_emb": [p["sim_emb"] for p in ceil_file], "ceiling_sim_bs": [p.get("sim_bs") for p in ceil_file],
                  "ceiling_stance": [p["scores"]["stance"] for p in ceil_file]},
        "correlations": corr,
    }
    os.makedirs(P("experiments/results"), exist_ok=True)
    json.dump(report, open(P("experiments/results/perf_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(P("experiments/results/perf_report.md"), "w", encoding="utf-8").write(to_md(report))
    print("→ experiments/results/perf_report.json, perf_report.md")


# ---------------------------------------------------------------- 마크다운 요약
def f(v, d=2):
    return "—" if v is None else f"{v:.{d}f}"


def ci(c):
    if not c or c["mean"] is None:
        return "—"
    star = "*" if c["lo"] is not None and (c["lo"] > 0 or c["hi"] < 0) else ""
    return f"{c['mean']:+.2f} ({f(c['lo'])} ~ {f(c['hi'])}){star} n={c['n']}"


def to_md(R):
    L = [f"# 질문 유형별 성능 (새로움·보정 유사도: {R['backend']} {R['sim_model']})\n"]
    for title, key in [("질문 유형", "by_type"), ("묶음", "by_group"), ("새로움 (Train 질문과의 거리, 3등분)", "by_novelty")]:
        L.append(f"\n## {title}\n\n| 구분 | n | G0 stance | G1 stance | G2 stance | G2−G0 stance | B0 대상 | B1 대상 | O1 대상 | O1−B0 대상 | O1 찬반 | O1 가치 | O1 근거없는 일화 |\n|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|")
        for lab, r in R[key].items():
            L.append(f"| {lab} | {r['n']} | {f(r['G0.stance'],1)} | {f(r['G1.stance'],1)} | {f(r['G2.stance'],1)} | {ci(r['G2-G0.stance'])} | "
                     f"{f(r['B0.topic_match'])} | {f(r['B1.topic_match'])} | {f(r['O1.topic_match'])} | {ci(r['O1-B0.topic_match'])} | "
                     f"{f(r['O1.polarity'])} | {f(r['O1.value'])} | {f(r['O1.ep_invented'])} |")
    c = R["calibration"]
    L.append(f"\n## 유사도 보정 ({c['backend']}) — 바닥(섞은 짝) {f(c['floor'],3)} · 천장(Retest) {f(c['ceiling'],3)}\n\n| 조건 | n | 맞는 짝 | 섞은 짝 | 보정 점수 | 찾아내기 1등 비율 (우연 수준) | 자기 답 위치 |\n|---|---:|---:|---:|---:|---|---:|")
    for k, v in c["conds"].items():
        L.append(f"| {k} | {v['n']} | {f(v['matched'],3)} | {f(v.get('shuffled'),3)} | {f(v.get('normalized'))} | "
                 f"{f(v.get('top1'))} ({f(v.get('chance_top1'))}) | {f(v.get('rank_pct'))} |")
    L.append("\n## 상관 (스피어만, 문항 평균)\n")
    for k, v in R["correlations"].items():
        L.append(f"- {k}: {f(v)}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
