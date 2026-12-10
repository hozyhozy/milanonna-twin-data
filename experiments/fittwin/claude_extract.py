#!/usr/bin/env python3
"""DeepSeek 대신 Claude Code 세션(서브에이전트)으로 추출하기 (12/07). API 를 부르지 않는다.

extract_stances.py 와 같은 지시문(SYSTEM + prompt_joint)과 같은 정리(clean_asqp · grounded)를 쓴다. 바뀌는 것은 'LLM 호출' 뿐이다.
  1) prep   : 아직 안 뽑은 발화를 묶음 파일(JSON)로 쓴다. 지시문은 묶음마다 한 번, 발화마다 [질문]·[답] 머리만.
              꼬리표 목록(상위 60개)은 묶음을 만들 때의 목록으로 고정한다 (DeepSeek 는 한 발화마다 자람 → 이 점이 다르다).
  2) (Claude 서브에이전트가 묶음 파일을 읽고 <묶음>.out.jsonl 에 발화마다 {"utt_id", "json"} 한 줄씩 쓴다)
  3) ingest : 답을 정리해 extract*.jsonl 에 붙이고 tags.json 을 갱신한다. model = "claude-code:<모델>".

.venv-st/bin/python experiments/fittwin/claude_extract.py prep   --run R [--data D] [--persons P01] [--limit 40] --batch 40
.venv-st/bin/python experiments/fittwin/claude_extract.py ingest --run R [--data D] --model opus-5.5
"""
import argparse, glob, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_stances as ES  # noqa: E402
from ftcommon import data_dir, load_corpus, split_for, run_dir, read_jsonl, write_json, read_json, parse_json  # noqa: E402
from common import TagBook  # noqa: E402

MARK = "<<이 발화의 [질문]·[답]>>\n"
OUTF = {"Train": "extract.jsonl", "Dev": "extract_dev.jsonl", "Holdout": "extract_holdout.jsonl"}


def targets(a):
    """extract_stances.main 과 같은 규칙(협찬 · 구간 · 사람 · 순서 · limit)으로 뽑을 발화 목록."""
    persons, utts, _, _ = load_corpus(data_dir(a.run, a.data))
    only = {p.strip() for p in a.persons.split(",") if p.strip()}
    keep = [u for u in utts if (not only or u["person"] in only) and not u.get("sponsored") and split_for(u) == a.split]
    keep.sort(key=lambda u: (u["person"], u["date"], u["utt_id"]))
    return keep[:a.limit] if a.limit else keep


def tagbook(d, split, done):
    tb = TagBook()
    if split != "Train" and os.path.exists(os.path.join(d, "tags.json")):
        tb.tags = {k: dict(v) for k, v in read_json(os.path.join(d, "tags.json")).items()}
    for r in done:
        ES.grow_asqp(tb, r["ext"])
    return tb


def prep(a):
    d = run_dir(a.run)
    bd = os.path.join(d, "claude_batches")
    os.makedirs(bd, exist_ok=True)
    out_p = os.path.join(d, OUTF[a.split])
    done = read_jsonl(out_p)
    have = {r["utt_id"] for r in done}
    pending = set()
    for f in glob.glob(os.path.join(bd, f"{a.split}_*.json")):
        if not os.path.exists(f + ".ingested"):
            pending |= {it["utt_id"] for it in json.load(open(f, encoding="utf-8"))["items"]}
    todo = [u for u in targets(a) if u["utt_id"] not in have and u["utt_id"] not in pending]
    random.Random(a.seed).shuffle(todo)                            # 같은 영상 발화가 한 묶음에 몰리지 않게 (다른 발화를 맥락으로 쓰지 않도록)
    if a.max:
        todo = todo[:a.max]
    if not todo:
        print("뽑을 발화 없음 (모두 끝났거나 아직 ingest 안 한 묶음에 들어 있음)"); return
    tb = tagbook(d, a.split, done)
    lists = ES.LISTS.format(domains=" | ".join(ES.DOMAINS), tags=tb.prompt_block()) + \
        ES.LIST_V.format(schwartz="\n".join(f"- {k}: {v}" for k, v in ES.SCHWARTZ19.items()))
    tmpl = ES.prompt_joint(MARK, lists)
    n0 = len(glob.glob(os.path.join(bd, f"{a.split}_*.json")))
    made = []
    for i in range(0, len(todo), a.batch):
        name = f"{a.split}_{n0 + len(made) + 1:03d}"
        items = [{"utt_id": u["utt_id"], "head": ES._head(u, False, "", "")} for u in todo[i:i + a.batch]]
        p = os.path.join(bd, name + ".json")
        json.dump({"batch": name, "run": a.run, "split": a.split, "system": ES.SYSTEM, "user_template": tmpl,
                   "how": "발화마다 user_template 의 표시 자리에 head 를 넣은 것이 user 메시지다. system 지시를 따라 JSON 하나로 답한다. "
                          "발화마다 따로 판단한다: 같은 묶음의 다른 발화(같은 영상이어도)를 맥락으로 쓰지 않는다. 대상 이름이 그 [답]에 없으면 그 [답] 안의 말로만 topic 을 정하거나 입장을 비운다.",
                   "items": items}, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        made.append((p, len(items)))
    for p, n in made:
        print(p, n, "발화")


def ingest(a):
    d = run_dir(a.run)
    bd = os.path.join(d, "claude_batches")
    out_p = os.path.join(d, OUTF[a.split])
    done = read_jsonl(out_p)
    have = {r["utt_id"] for r in done}
    U = {u["utt_id"]: u for u in targets(argparse.Namespace(**{**vars(a), "limit": 0}))}
    tb = tagbook(d, a.split, done)
    tot = 0
    for f in sorted(glob.glob(os.path.join(bd, f"{a.split}_*.json"))):
        if os.path.exists(f + ".ingested"):
            continue
        o = f[:-5] + ".out.jsonl"
        if not os.path.exists(o):
            print("답 없음:", os.path.basename(o)); continue
        B = json.load(open(f, encoding="utf-8"))
        want = [it["utt_id"] for it in B["items"]]
        got = {}
        for l in open(o, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                continue
            raw = x.get("json")
            got[x.get("utt_id")] = raw if isinstance(raw, dict) else parse_json(raw or "")
        miss = [w for w in want if w not in got]
        if miss and not a.allow_missing:
            print(f"{os.path.basename(f)}: 답이 빠진 발화 {len(miss)}개 → 넣지 않음 (--allow-missing 으로 빠진 것만 두고 넣기)"); continue
        with open(out_p, "a", encoding="utf-8") as fo:
            for w in want:
                if w in have or w not in got:
                    continue
                u = U[w]
                ext = ES.clean_asqp(got[w] or {}, u["text"], "")
                ES.grow_asqp(tb, ext)
                rec = {"utt_id": w, "person": u["person"], "video_id": u["video_id"], "date": u["date"], "split": a.split,
                       "question": u.get("question"), "text": u["text"], "ext": ext, "model": f"claude-code:{a.model}",
                       "setting": {"context": 0, "layers": "joint", "extractor": "claude-code-subagent", "batch": B["batch"],
                                   "tagbook": "묶음 시작 때 고정"},
                       "usage": {"calls": 1, "tokens_in": None, "tokens_out": None, "cached": 0}}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); have.add(w); tot += 1
        open(f + ".ingested", "w").write(str(len(want) - len(miss)))
        print(f"{os.path.basename(f)}: {len(want) - len(miss)}/{len(want)} 넣음")
    if a.split == "Train":
        write_json(os.path.join(d, "tags.json"), tb.dump())
    print("이번에 넣은 발화", tot, "→", out_p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "ingest"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--split", default="Train", choices=["Train", "Dev", "Holdout"])
    ap.add_argument("--persons", default="")
    ap.add_argument("--limit", type=int, default=0, help="사람 · 순서 규칙을 적용한 뒤 앞에서 N발화 (DeepSeek 의 --limit 과 같음)")
    ap.add_argument("--max", type=int, default=0, help="이번 prep 에서 만들 최대 발화 수")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0, help="prep 에서 발화 순서를 섞는 seed")
    ap.add_argument("--model", default="opus-5.5")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    prep(a) if a.cmd == "prep" else ingest(a)


if __name__ == "__main__":
    main()
