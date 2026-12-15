#!/usr/bin/env python3
"""(12/08) A 코드북 귀납(induce.py 의 ① TnT 단계)을 DeepSeek 대신 Claude 서브에이전트가 하게 한다.

  prep   : 묶음(분야)·후보마다 귀납 일감 파일을 만든다. 꼬리표 순서 · 미니배치 · 지시문은 induce.induce_group 과 같다
           (seed = seed*1000 + 후보 번호, 200개씩, 초기 → 갱신 … → 검토). 지시문의 [지금 범주 목록] 자리는 @@CATS@@ 로 비워 둔다.
  (서브에이전트) 일감 파일의 단계를 차례로 한다: @@CATS@@ 에 지금 범주 목록을 넣어 지시문을 읽고, 범주 목록(JSON)을 낸다.
           단계마다 같은 이름의 .state.json 에 {"history": [단계별 범주 목록]} 을 덧붙여 쓴다 (중간에 멈춰도 이어서 할 수 있게).
  ingest : 모든 일감이 끝났으면 후보마다 induction/trial{k}_A.json 과 induction/steps.jsonl 을 쓴다.
           그다음 induce.py --from-trials 가 후보 평가(검증 꼬리표 배정, Claude 중계)와 선택을 한다.

.venv-st/bin/python experiments/fittwin/claude_induce.py prep --run cc62 --trials 2
.venv-st/bin/python experiments/fittwin/claude_induce.py ingest --run cc62 --trials 2
"""
import argparse, glob, json, os, random
from ftcommon import run_dir, read_jsonl, write_json
import codebook as CB
import induce as IN

CATS = "@@CATS@@"


def jobs_dir(d):
    return os.path.join(d, "induction_claude")


def prep(a):
    d = run_dir(a.run)
    train = read_jsonl(os.path.join(d, "extract.jsonl"))
    groups, small = CB.groups_by_size(CB.collect(train), a.min_tags)
    jd = jobs_dir(d)
    os.makedirs(jd, exist_ok=True)
    made = []
    for k in range(a.trials):
        sd = a.seed * 1000 + k
        for g, tags in groups.items():
            items = sorted(tags.items())
            random.Random(sd).shuffle(items)                          # induce_group 과 같은 순서
            batches = [items[i:i + a.batch] for i in range(0, len(items), a.batch)] or [[]]
            K = len(batches)
            lo, hi = 3, min(15, max(4, len(tags) // 6))
            head = f"도메인: {g}\n"
            steps = [{"step": "초기", "batch": 1, "tags_seen": len(batches[0]),
                      "prompt": CB.USER.format(dom=g, items=IN.lines_tags(batches[0]), lo=lo, hi=hi)}]
            seen = len(batches[0])
            for b in range(1, K):
                seen += len(batches[b])
                steps.append({"step": "갱신", "batch": b + 1, "tags_seen": seen,
                              "prompt": IN.UPDATE.format(head=head, cats=CATS, k=b + 1, K=K, items=IN.lines_tags(batches[b]), lo=lo, hi=hi,
                                                         rules=IN.RULES["A"], from_rule=IN.FROM_RULE, fmt=IN.FMT)})
            steps.append({"step": "검토", "batch": K, "tags_seen": seen,
                          "prompt": IN.REVIEW.format(head=head, cats=CATS, lo=lo, hi=hi, rules=IN.RULES["A"], extra="", nlen="2–6자",
                                                     from_rule=IN.FROM_RULE, fmt=IN.FMT)})
            job = {"group": g, "trial": k + 1, "seed": sd, "n_tags": len(tags), "lo": lo, "hi": hi, "system": CB.SYSTEM,
                   "cats_line": "- {name} · {definition} · + {plus} / − {minus}", "small_domains": small, "steps": steps}
            name = f"t{k + 1}_{g}.json"
            write_json(os.path.join(jd, name), job)
            made.append((name, len(steps)))
    print(f"일감 {len(made)}개 → {jd}")
    for n, s in made:
        print(f"  {n}: {s}단계")


def ingest(a):
    d = run_dir(a.run)
    jd = jobs_dir(d)
    os.makedirs(os.path.join(d, "induction"), exist_ok=True)
    steps_out, problems = [], []
    for k in range(a.trials):
        gc, small, sd = {}, [], None
        for f in sorted(glob.glob(os.path.join(jd, f"t{k + 1}_*.json"))):
            if f.endswith(".state.json"):
                continue
            job = json.load(open(f, encoding="utf-8"))
            sp = f[:-5] + ".state.json"
            hist = json.load(open(sp, encoding="utf-8"))["history"] if os.path.exists(sp) else []
            if len(hist) != len(job["steps"]):
                problems.append(f"{os.path.basename(f)}: {len(hist)}/{len(job['steps'])}단계")
                continue
            small, sd = job["small_domains"], job["seed"]
            prev = []
            for st, cats in zip(job["steps"], hist):
                steps_out.append({"trial": k + 1, "seed": sd, "slot": "A", "group": job["group"], "step": st["step"],
                                  "batch": st["batch"], "tags_seen": st["tags_seen"], **IN.step_counts(prev, cats), "by": "claude-subagent"})
                prev = cats
            gc[job["group"]] = [{x: c[x] for x in ("name", "definition", "plus", "minus", "kind", "examples") if x in c} for c in hist[-1]]
        if problems:
            continue
        book = IN.make_book("A", gc, small)
        book["trial"], book["seed"], book["induced_by"] = k + 1, sd, "claude-subagent"
        write_json(os.path.join(d, "induction", f"trial{k + 1}_A.json"), book)
        print(f"후보 {k + 1}: 묶음 {len(gc)}개 · 범주 {sum(len(v) for v in book['domains'].values())}개")
    if problems:
        raise SystemExit("끝나지 않은 일감이 있어 아무것도 쓰지 않았습니다:\n  " + "\n  ".join(problems))
    with open(os.path.join(d, "induction", "steps.jsonl"), "w", encoding="utf-8") as fo:
        for x in steps_out:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"→ {os.path.join(d, 'induction')}/trial*_A.json · steps.jsonl ({len(steps_out)}단계)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "ingest"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-tags", type=int, default=12)
    a = ap.parse_args()
    {"prep": prep, "ingest": ingest}[a.cmd](a)
