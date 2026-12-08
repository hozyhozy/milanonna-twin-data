#!/usr/bin/env python3
"""(12/08) Claude 중계 — DeepSeek 대신 이 채팅의 Claude 서브에이전트가 LLM 질문에 답하게 한다.

흐름 (예: A 배정)
  1. CLAUDE_RELAY=<폴더> .venv-st/bin/python experiments/fittwin/assign.py --run cc62
     → llm.py 가 API 를 부르지 않고 질문을 <폴더>/pending/ 에 남긴다 (이번 실행 결과는 빈 답이라 쓰지 않는다).
  2. claude_relay.py pack --dir <폴더> --per 40   → <폴더>/batches/R_001.json … (질문 묶음)
  3. 서브에이전트가 묶음마다 R_NNN.out.jsonl 에 {"h": 질문 ID, "answer": 답(JSON 객체 또는 글)} 을 한 줄씩 쓴다.
  4. claude_relay.py unpack --dir <폴더>          → <폴더>/answers/<h>.json
  5. 1 의 명령을 같은 CLAUDE_RELAY 로 다시 실행 → 이번에는 모든 답을 읽어 진짜 결과를 쓴다.
같은 질문(시스템·사용자 글·seed 가 같음)은 같은 답을 쓴다 (llm.py 캐시와 같은 뜻).
"""
import argparse, glob, json, os


def pack(a):
    pend = sorted(glob.glob(os.path.join(a.dir, "pending", "*.json")))
    bdir = os.path.join(a.dir, "batches")
    os.makedirs(bdir, exist_ok=True)
    done = set()
    for f in glob.glob(os.path.join(bdir, "R_*.json")):
        done |= {x["h"] for x in json.load(open(f, encoding="utf-8"))["items"]}
    todo = []
    for f in pend:
        x = json.load(open(f, encoding="utf-8"))
        if x["h"] in done or os.path.exists(os.path.join(a.dir, "answers", x["h"] + ".json")):
            continue
        todo.append(x)
    todo.sort(key=lambda x: (len(x["system"]) + len(x["user"]) > 1000, x["h"]))   # 짧은 질문끼리·긴 질문끼리 묶음
    n0 = len(glob.glob(os.path.join(bdir, "R_*.json")))
    made = []
    i = 0
    while i < len(todo):
        chunk, size = [], 0
        while i < len(todo) and len(chunk) < a.per and (size + len(todo[i]["system"]) + len(todo[i]["user"]) <= a.max_chars or not chunk):
            chunk.append(todo[i]); size += len(todo[i]["system"]) + len(todo[i]["user"]); i += 1
        systems = {x["system"] for x in chunk}
        common = systems.pop() if len(systems) == 1 else None
        items = [{"h": x["h"], **({} if common else {"system": x["system"]}), "user": x["user"]} for x in chunk]
        name = f"R_{n0 + len(made) + 1:03d}.json"
        json.dump({"system": common, "items": items}, open(os.path.join(bdir, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        made.append((name, len(items)))
    print(f"질문 {len(todo)}개 → 묶음 {len(made)}개: " + ", ".join(f"{n}({k})" for n, k in made))


def unpack(a):
    bdir = os.path.join(a.dir, "batches")
    n_new, bad = 0, []
    for f in sorted(glob.glob(os.path.join(bdir, "R_*.json"))):
        want = [x["h"] for x in json.load(open(f, encoding="utf-8"))["items"]]
        outp = f[:-5] + ".out.jsonl"
        if not os.path.exists(outp):
            continue
        got = {}
        for line in open(outp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                bad.append(os.path.basename(outp)); continue
            ans = x.get("answer")
            got[x.get("h")] = ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)
        for h in want:
            if h in got:
                ap = os.path.join(a.dir, "answers", h + ".json")
                if not os.path.exists(ap):
                    json.dump({"text": got[h], "by": "claude-subagent", "batch": os.path.basename(f)}, open(ap, "w", encoding="utf-8"),
                              ensure_ascii=False)
                    n_new += 1
                pp = os.path.join(a.dir, "pending", h + ".json")
                if os.path.exists(pp):
                    os.remove(pp)
        miss = [h for h in want if h not in got]
        if miss:
            print(f"{os.path.basename(f)}: 답 {len(want) - len(miss)}/{len(want)} (빠짐 {len(miss)})")
    print(f"새 답 {n_new}개 넣음" + (f" · 읽지 못한 줄 있는 파일 {sorted(set(bad))}" if bad else ""))


def status(a):
    bdir = os.path.join(a.dir, "batches")
    n_ans = len(glob.glob(os.path.join(a.dir, "answers", "*.json")))
    n_pen = len(glob.glob(os.path.join(a.dir, "pending", "*.json")))
    rows = []
    for f in sorted(glob.glob(os.path.join(bdir, "R_*.json"))):
        k = len(json.load(open(f, encoding="utf-8"))["items"])
        o = f[:-5] + ".out.jsonl"
        m = sum(1 for _ in open(o, encoding="utf-8")) if os.path.exists(o) else 0
        rows.append(f"{os.path.basename(f)} {m}/{k}")
    print(f"답 {n_ans} · 남은 질문 {n_pen}\n" + "\n".join(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pack", "unpack", "status"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--per", type=int, default=40, help="묶음 하나의 질문 수 상한")
    ap.add_argument("--max-chars", type=int, default=120000, help="묶음 하나의 질문 글자 수 상한")
    a = ap.parse_args()
    {"pack": pack, "unpack": unpack, "status": status}[a.cmd](a)
