#!/usr/bin/env python3
"""파일럿 퍼포먼스 대시보드 (HTML 한 장) — 한 문항을 따라가는 이야기 + 계산 과정 + 문항별 정답 대조.

.venv-st/bin/python experiments/fittwin/pilot_dashboard.py --run pilot_p01p02 --data data/influencers/pilot_p01p02
    [--story M163]   # 이야기로 따라갈 문항 (기본: O1이 맞힌 '지지 아닌' 문항 중 P02에게서 빌린 비중이 큰 것)

자막 원문·실명 브랜드가 들어가므로 로컬 전용입니다 (runs/ 폴더는 .gitignore). 공유하지 마세요.

구성
  1. 한눈에 — 다섯 방법(최다범주·G3·B0·B1·O1)이 90문항 중 몇 개를 맞혔나, 정확도는 어떻게 쟀나
  2. 한 문항으로 따라가기 — 실제 LLM 호출 ①~⑥을 같은 문항 하나로 이어서 (캐시에서 그대로 꺼냄)
  3. 90문항에서 계산은 어떻게 됐나 — 문구 겹침(관련성)·본인 점수·U 분포와 문턱
  4. 코딩 사례 — 자막 원문에서 찬반·A·C·V가 어떤 구절로 잡혔나
  5. 공유 클래스 — 범주별로 나눠 보기
  6. 문항별 정답 대조 — P01이 Holdout에서 실제로 한 말 ↔ 각 방법의 답
  7. 한계
"""
import argparse, csv, glob, html, json, os, re, sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, load_corpus, load_params, STANCES, CATEGORIES   # noqa: E402
from infer import Twin, relevance, query_text                                                    # noqa: E402

E = html.escape
POL = {"찬성": "지지", "조건부": "조건부", "반대": "거절"}
SHOW = ["최다범주", "G3", "B0", "B1", "O1"]
DESC = {"최다범주": "항상 '지지'라고 답함 (바닥선)", "G3": "LLM에게 실명만 주고 물음", "B0": "LLM에게 가명 + 한 줄 소개만 주고 물음",
        "B1": "LLM에게 P01의 과거 자막 발췌 8개를 주고 물음", "O1": "FitTwin 트윈 (온톨로지로 계산)"}
SCOL = {"지지": "#2a78d6", "조건부": "#a9a8a1", "거절": "#e34948"}


# ---------------- 캐시: 실제로 보낸 글과 받은 답 ----------------
def load_cache():
    out = []
    for f in glob.glob(os.path.join(ROOT, "experiments/.cache/*.json")):
        try:
            c = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        msgs = (c.get("body") or {}).get("messages") or []
        if len(msgs) == 2:
            out.append({"system": msgs[0]["content"], "user": msgs[1]["content"], "text": c.get("text", ""), "meta": c.get("meta", {})})
    return out


def find_call(cache, sys_start, *needles):
    for c in cache:
        if c["system"].startswith(sys_start) and all(n in c["user"] for n in needles):
            return c
    return None


def pj(s):
    try:
        return json.dumps(json.loads(s) if isinstance(s, str) else s, ensure_ascii=False, indent=1)
    except Exception:
        return s


def clip_around(text, needle, width=700):
    i = text.find(needle) if needle else -1
    if i < 0:
        return text[:width * 2] + ("\n…" if len(text) > width * 2 else "")
    a, b = max(0, i - width), min(len(text), i + len(needle) + width // 2)
    return ("…\n" if a else "") + text[a:b] + ("\n…" if b < len(text) else "")


def call_html(c, user_view=None, resp_view=None):
    if not c:
        return "<p class='muted'>이 호출 기록을 찾지 못했습니다.</p>"
    u = user_view if user_view is not None else c["user"]
    r = resp_view if resp_view is not None else pj(c["text"])
    full = "" if user_view is None else f"<details><summary>보낸 글 전체 ({len(c['user']):,}자)</summary><pre class='prompt'>{E(c['user'])}</pre></details>"
    return f"""<div class='grid2'><div><div class='lab'>보낸 글 (system)</div><pre class='prompt sm'>{E(c['system'])}</pre>
<div class='lab'>보낸 글 (user){' — 필요한 부분만' if user_view is not None else ''}</div><pre class='prompt'>{E(u)}</pre>{full}</div>
<div><div class='lab'>받은 답 ({E(str(c['meta'].get('model', '')))} · 온도 0)</div><pre class='resp'>{E(r)}</pre></div></div>"""


# ---------------- 작은 도구 ----------------
def mark(text, spans):
    found = []
    for ph, cls in spans:
        if not ph:
            continue
        i = text.find(ph)
        if i < 0:
            continue
        j = i + len(ph)
        if any(not (j <= a or i >= b) for a, b, _ in found):
            continue
        found.append((i, j, cls))
    found.sort()
    out, k = [], 0
    for a, b, cls in found:
        out += [E(text[k:a]), f"<mark class='{cls}'>{E(text[a:b])}</mark>"]
        k = b
    out.append(E(text[k:]))
    return "".join(out)


def chip(s, ok=None):
    mark_ = "" if ok is None else (" <b class='okm'>✓</b>" if ok else " <b class='ngm'>✗</b>")
    return f"<span class='chip' style='--c:{SCOL.get(s, '#ccc')}'>{E(s)}</span>{mark_}"


def tsec(t):
    try:
        p = [int(x) for x in str(t).split(":")]
        return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]
    except Exception:
        return 0


def ytlink(u):
    if not u:
        return ""
    t = int(u.get("t_start") or 0)
    return f"<a href='https://www.youtube.com/watch?v={E(u.get('video_id', ''))}&t={t}s' target='_blank'>영상 {t // 60}:{t % 60:02d}</a>"


# ---------------- 본문 ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--story", default="", help="이야기로 따라갈 문항 mention_id (예: M163)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = run_dir(a.run)
    ddir = os.path.abspath(a.data)
    persons, utts, brands, mentions = load_corpus(ddir)
    U = {u["utt_id"]: u for u in utts}
    items = {x["item_id"]: x for x in read_jsonl(os.path.join(ddir, "holdout_items.jsonl"))}
    n_all = len(read_jsonl(os.path.join(ddir, "holdout_items_all.jsonl")))
    ext = read_jsonl(os.path.join(d, "extract.jsonl"))
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    bmap = read_json(os.path.join(d, "brand_map.json"))
    P = load_params(a.run)
    lab = {c["id"]: c["label"] for k in ("A", "C") for c in classes[k]}
    cls_by_id = {c["id"]: c for k in ("A", "C") for c in classes[k]}
    gold = {m["mention_id"]: m["polarity"] for m in mentions}
    m2b = {m["mention_id"]: m["brand_id"] for m in mentions}
    preds = {}
    for c in SHOW:
        p = os.path.join(d, f"predictions_{c}.jsonl")
        if os.path.exists(p):
            preds[c] = {r["mention_id"]: r for r in read_jsonl(p)}
    conds = [c for c in SHOW if c in preds]

    twin = Twin(graph, classes, P)
    ids = list(bmap)
    R = relevance(twin, [bmap[i] for i in ids])
    rel = {bid: R[i] for i, bid in enumerate(ids)}
    bh = twin.bh("P01")
    p01_boxes = defaultdict(list)
    for b in twin.bp.get("P01", []):
        if b["A"]:
            p01_boxes[b["A"]].append(b)

    def o1_detail(mid):
        """O1 계산 과정을 숫자로: 비슷한 과거 발언(투표) → 특징 분포 π → 본인 점수 β̂ → U → 답."""
        bid = m2b[mid]
        vl = [v for v in twin.vote_list("P01", rel[bid], P["k"]) if v[3] > 0]
        tot = sum(v[3] for v in vl) or 1
        acc = defaultdict(float)
        for b, _, _, w in vl:
            acc[b["A"]] += w
        pi = {k: v / tot for k, v in acc.items()}
        terms = [(k, pi[k], bh[k]) for k in sorted(pi, key=lambda k: -pi[k]) if k in bh]
        Uv = sum(p_ * b_ for _, p_, b_ in terms)
        c = sum(p_ for _, p_, _ in terms)
        other = sum(w for b, _, _, w in vl if b["holder"] != "P01") / tot
        return {"votes": vl, "pi": pi, "terms": terms, "U": Uv, "c": c, "other": other, "query": query_text(bmap[bid])}

    det = {m: o1_detail(m) for m in gold}
    cache = load_cache()

    # ===== 1. 한눈에 =====
    n = len(gold)
    right = {c: sum(preds[c][m]["pred"] == gold[m] for m in gold) for c in conds}
    dist = {c: Counter(preds[c][m]["pred"] for m in gold) for c in conds}
    gdist = Counter(gold.values())
    bars = ""
    for c in conds:
        w = right[c] / n * 100
        segs = "".join(f"<span class='seg' style='width:{dist[c][s] / n * 100:.1f}%;background:{SCOL[s]}' title='{s} {dist[c][s]}'></span>" for s in STANCES)
        bars += (f"<div class='brow{' o1' if c == 'O1' else ''}'><div class='bname'><b>{E(c)}</b><div class='muted'>{E(DESC[c])}</div></div>"
                 f"<div class='btrack'><span class='bfill' style='width:{w:.1f}%'></span><span class='chance'></span></div>"
                 f"<div class='bval'><b>{right[c]}</b> / {n} <span class='muted'>({w:.0f}%)</span></div>"
                 f"<div class='dist'>{segs}</div><div class='dtxt muted'>" + " · ".join(f"{s} {dist[c][s]}" for s in STANCES) + "</div></div>")

    # ===== 2. 이야기 =====
    sid = a.story
    if not sid:
        cand = [m for m in gold if preds["O1"][m]["pred"] == gold[m] and gold[m] != "지지" and 0.3 < det[m]["other"] < 0.9]
        sid = sorted(cand)[0] if cand else sorted(gold)[0]
    sb = m2b[sid]
    it = items[sb]
    dt = det[sid]
    vl = dt["votes"]
    p01v = next((v for v in vl if v[0]["holder"] == "P01" and v[0]["A"] in bh), None)
    p02v = next((v for v in vl if v[0]["holder"] != "P01"), None)
    box1 = p01v[0] if p01v else None
    box2 = p02v[0] if p02v else None
    u1 = U.get(box1["evidence"][0]) if box1 else None
    u2 = U.get(box2["evidence"][0]) if box2 else None
    c_ext1 = find_call(cache, "너는 인터뷰 발화를 인물 온톨로지의 칸으로 분해하는 코더다", u1["text"][:60]) if u1 else None
    c_ext2 = find_call(cache, "너는 인터뷰 발화를 인물 온톨로지의 칸으로 분해하는 코더다", u2["text"][:60]) if u2 else None
    JUDGE = "너는 질적 연구의 코드북을 정리하는 연구자다"
    n_judge = sum(c["system"].startswith(JUDGE) for c in cache)
    c_judge, judge_tag = None, None
    for b, _, _, _ in vl:                                   # 이 문항의 근거 상자 꼬리표가 들어간 판정 호출
        c_judge = find_call(cache, JUDGE, f"- {b['A_tag']} ·")
        if c_judge:
            judge_tag = b["A_tag"]
            break
    c_hold = find_call(cache, "너는 유튜브 자막에서 진행자 본인이 특정 제품에 대해 밝힌 입장을 찾는 코더다", it["title"])
    c_brand = find_call(cache, "너는 브랜드 소개 문구를 인물 온톨로지와 같은 칸으로 분해하는 코더다", brands[sb]["text"])
    ftags = [f["tag"] for f in bmap[sb]["features"]]
    c_link = None
    for t in ftags:
        c_link = find_call(cache, "너는 꼬리표가 기존 개념 클래스와 같은 뜻인지", f'브랜드 꼬리표: "{t}"')
        if c_link:
            break
    c_b1 = find_call(cache, "너는 주어진 인물이 처음 보는 브랜드 제품에 어떤 입장을 보일지", brands[sb]["text"], "과거 영상에서 한 말")

    def ext_resp(c, box):
        if not c:
            return None
        try:
            j = json.loads(c["text"])
            st = [s for s in j.get("stances", []) if s.get("topic") == box["topic"]] or j.get("stances", [])[:1]
            return json.dumps({"stances": st, "(나머지 입장 수)": max(0, len(j.get('stances', [])) - len(st))}, ensure_ascii=False, indent=1)
        except Exception:
            return None

    def hold_resp(c):
        try:
            j = json.loads(c["text"])
            mine = [x for x in j.get("items", []) if x.get("product") == it["product"] or x.get("phrase") == it["phrase"]]
            return json.dumps({"items(이 제품만)": mine, "(같은 영상에서 찾은 다른 제품 수)": len(j.get("items", [])) - len(mine)}, ensure_ascii=False, indent=1)
        except Exception:
            return None

    def box_line(b, u):
        return (f"<div class='utt'>{mark(u['text'], [(b['phrases'].get('topic'), 'mt'), (b['phrases'].get('A'), 'ma'), (b['phrases'].get('C'), 'mc'), (b['phrases'].get('V'), 'mv')])}</div>"
                f"<div class='muted'>{E(b['holder'])} · {E(b['date'])} · {ytlink(u)}</div>") if b and u else ""

    # ⑥ 계산 표
    vote_rows = "".join(
        f"<tr><td>{i}</td><td>{E(b['holder'])}</td><td>{E(b['topic'])}</td><td><b>{E(lab.get(b['A'], ''))}</b><div class='muted'>꼬리표 “{E(b['A_tag'])}”</div></td>"
        f"<td>{chip(POL[b['polarity']])}</td><td class='num'>{r:.3f}</td><td class='num'>{s:.2f}</td><td class='num'>{w:.3f}</td></tr>"
        for i, (b, r, s, w) in enumerate(vl[:10], 1))
    term_rows = ""
    for k, p_, b_ in dt["terms"]:
        ex = p01_boxes.get(k, [])[:2]
        exs = "<br>".join(f"{chip(POL[x['polarity']])} {E(x['topic'])} — “{E((x['phrases'].get('A') or x['phrases'].get('topic') or '')[:60])}”" for x in ex)
        term_rows += (f"<tr><td><b>{E(lab.get(k, k))}</b></td><td class='num'>{p_:.3f}</td><td class='num'>{b_:+.2f}<div class='muted'>상자 {len(p01_boxes.get(k, []))}개</div></td>"
                      f"<td class='num'>{p_ * b_:+.3f}</td><td class='small'>{exs}</td></tr>")
    nocover = [k for k in sorted(dt["pi"], key=lambda k: -dt["pi"][k]) if k not in bh]
    th = P["theta"]
    o1p = preds["O1"][sid]["pred"]
    story_ans = "".join(f"<tr><td><b>{E(c)}</b> <span class='muted'>{E(DESC[c])}</span></td><td>{chip(preds[c][sid]['pred'], preds[c][sid]['pred'] == gold[sid])}</td>"
                        f"<td class='small'>{E(preds[c][sid].get('reason') or '')}</td></tr>" for c in conds)
    rel_all = [v[1] for m in det for v in det[m]["votes"]]

    story = f"""
<div class='storyhead'><div><div class='lab'>따라갈 문항</div><div class='big'>{E(it['brand'])} {E(it['product'])}</div>
<div class='muted'>P01 Holdout 영상 “{E(it['title'])}” ({E(it['date'])}) · <a href='{E(it['url'])}&t={tsec(it.get('t'))}s' target='_blank'>{E(it.get('t') or '')}</a></div></div>
<div><div class='lab'>P01이 실제로 한 말 → 정답</div><div class='utt'><mark class='mt'>{E(it['phrase'])}</mark></div><div>정답 {chip(gold[sid])}</div></div></div>

<div class='step'><div class='sn'>①</div><div class='sb'><h3>과거 자막에서 입장 뽑기 (T1·T2) — Train 기간, 구간마다 한 번</h3>
<p>트윈을 만드는 재료입니다. 이 문항을 풀 때 근거로 쓰인 과거 발언 두 개를 예로 듭니다. 위는 <b>P01 본인</b>의 말, 아래는 <b>P02</b>의 말입니다.</p>
{box_line(box1, u1)}{call_html(c_ext1, user_view=clip_around(c_ext1['user'], '[답]', 50).split('[질문 상황 목록]')[0] + '[질문 상황 목록] … (Schwartz 10칸 · 지금까지의 꼬리표 목록 · 칸의 뜻 · 규칙 · JSON 형식 — 전체 보기)', resp_view=ext_resp(c_ext1, box1)) if c_ext1 else ''}
<div class='lab'>P02의 과거 발언에서 뽑힌 입장 (같은 프롬프트)</div>{box_line(box2, u2)}
<pre class='resp sm'>{E(ext_resp(c_ext2, box2) or '')}</pre>
<div class='next'>→ 입장 상자: P01 “{E(box1['topic'] if box1 else '')}” = A “{E(box1['A_tag'] if box1 else '')}” {E(box1['polarity'] if box1 else '')} · P02 “{E(box2['topic'] if box2 else '')}” = A “{E(box2['A_tag'] if box2 else '')}” {E(box2['polarity'] if box2 else '')}</div></div></div>

<div class='step'><div class='sn'>②</div><div class='sb'><h3>같은 뜻의 꼬리표 묶기 (T3·T4)</h3>
<p>사람마다 같은 뜻을 다른 말로 적으므로, 임베딩으로 가까운 꼬리표 후보를 모은 뒤 LLM이 같은 뜻만 묶습니다. 두 사람이 모두 쓴 묶음만 <b>공유 클래스</b>가 되어 서로 빌릴 수 있습니다.
<b>이번 실행에서 이 판정은 {n_judge}번만 불렸습니다</b> — 임베딩 유사도가 문턱(τ)을 넘는 후보 묶음이 거의 만들어지지 않아, 꼬리표 대부분이 판정도 받지 못하고 혼자 남았습니다. 아래는 이 문항의 근거 상자 꼬리표 “{E(judge_tag or '')}”가 들어간 판정입니다.</p>
{call_html(c_judge)}
<div class='next'>→ “{E(box2['A_tag'] if box2 else '')}”는 클래스 <b>{E(lab.get(box2['A'], '') if box2 else '')}</b> ({'공유' if box2 and cls_by_id.get(box2['A'], {}).get('status') == '클래스' else '한 사람만 씀'}) · “{E(box1['A_tag'] if box1 else '')}”는 <b>{E(lab.get(box1['A'], '') if box1 else '')}</b> ({'공유' if box1 and cls_by_id.get(box1['A'], {}).get('status') == '클래스' else '한 사람만 씀'})</div></div></div>

<div class='step'><div class='sn'>③</div><div class='sb'><h3>Holdout 문항 만들기 (이번 파일럿용) — 정답과 '찬반을 지운 특징'</h3>
<p>P01의 2025년 이후 비협찬 영상 자막 전체를 넣고, 제품마다 P01의 입장(=정답)과 그 제품이 어떤 제품인지(평가 말을 뺀 특징)를 받습니다. 트윈에게는 정답과 구절은 주지 않고 특징만 줍니다.</p>
{call_html(c_hold, user_view=clip_around(c_hold['user'], it['phrase'][:20], 600) if c_hold else None, resp_view=hold_resp(c_hold) if c_hold else None)}
<div class='next'>→ 정답 {chip(gold[sid])} · 트윈에게 줄 설명: <code>{E(brands[sb]['text'])}</code> (브랜드 이름은 “제품 {E(sb)}”로 가림)</div></div></div>

<div class='step'><div class='sn'>④</div><div class='sb'><h3>제품 설명을 같은 칸(A·C·V)으로 분해 (T7 브랜드 지도)</h3>
<p>본 평가에서는 브랜드 공식 문구가 들어갈 자리에 ③의 중립 설명을 넣었습니다.</p>{call_html(c_brand)}
<div class='next'>→ 특징 꼬리표: {E(' · '.join(ftags))} → Layer 2 질의 글 <code>{E(dt['query'])}</code></div></div></div>

<div class='step'><div class='sn'>⑤</div><div class='sb'><h3>특징 꼬리표 ↔ 클래스 연결 판정</h3>
<p>제품의 특징이 트윈이 아는 어느 클래스와 같은 뜻인지(같음/반대/무관) LLM이 판정합니다. '반대'면 그 특징에 대한 본인 점수의 부호를 뒤집습니다.</p>{call_html(c_link)}
<div class='next'>→ 연결: {E(', '.join(f"{t} → {lab.get(c, '무관')}" + (' (반대)' if s < 0 else '') for t, c, s in zip(ftags, bmap[sb]['feature_classes'], bmap[sb].get('feature_signs', []))))}</div></div></div>

<div class='step'><div class='sn'>⑥</div><div class='sb'><h3>트윈의 계산 — 문구가 얼마나 겹쳤고, 어떤 수치가 나왔나</h3>
<p><b>(가) 비슷한 과거 발언 찾기 (Layer 2).</b> 질의 글 <code>{E(dt['query'])}</code>와 두 사람의 과거 입장 상자 {len(twin.boxes)}개 각각(“범주 + 대상 + 특징 꼬리표”)의 문장 임베딩 코사인 유사도(관련성)를 계산해 상위 {P['k']}개를 고릅니다.
표 무게 = 관련성 × 사람 유사도(P01 본인 1.00, P02 {twin.sim('P01', 'P02'):.2f}). 상위 10개:</p>
<table><tr><th>#</th><th>누구</th><th>과거 대상</th><th>그 상자의 특징 클래스</th><th>그때 찬반<br><span class='muted'>(O1은 안 씀)</span></th><th>관련성<br>(코사인)</th><th>사람 유사도</th><th>표 무게</th></tr>{vote_rows}</table>
<p class='muted'>관련성이 0.856~0.867로 거의 같습니다. 이 문항만이 아니라 90문항 전체에서도 상위 20개의 관련성은 {min(rel_all):.2f}~{max(rel_all):.2f} 범위라, 어떤 과거 발언이 '더 비슷한지'를 임베딩이 잘 가르지 못하고 있습니다. P02 상자의 표 비중은 {dt['other']:.0%}입니다.</p>
<p><b>(나) 특징 분포 π → P01 본인 점수 β̂ (Layer 3).</b> 상위 상자들의 특징 클래스별로 표 무게를 모아 비율(π)로 만들고, 그 특징을 <b>P01이 과거에 어떻게 말했는지</b>(β̂, −1 거절 ~ +1 지지)를 곱해 더합니다. P01이 말한 적 없는 특징({len(nocover)}개: {E(', '.join(lab.get(k, k) for k in nocover[:6]))}{'…' if len(nocover) > 6 else ''})은 빠집니다.</p>
<table><tr><th>특징 클래스</th><th>π (표 비율)</th><th>P01 β̂</th><th>π × β̂</th><th>P01이 과거에 한 말 (β̂의 근거)</th></tr>{term_rows}
<tr class='sum'><td>합</td><td class='num'>c = {dt['c']:.3f}</td><td></td><td class='num'><b>U = {dt['U']:+.3f}</b></td><td></td></tr></table>
<p><b>(다) 답 정하기.</b> U ≥ {th} 이면 지지, U ≤ −{th} 이면 거절, 그 사이면 조건부 → U = {dt['U']:+.3f} → <b>{E(o1p)}</b>. (c = {dt['c']:.2f}는 'P01 본인 점수로 덮은 비율' — 확신 표시에만 씀)</p>
<p><b>(라) 같은 문항, LLM 기준선 B1에게 보낸 글과 답</b> — 구조 없이 P01의 과거 자막 발췌 8개를 주고 바로 묻습니다.</p>{call_html(c_b1, user_view=c_b1['user'][:1600] + ('…' if len(c_b1['user']) > 1600 else '') if c_b1 else None)}
<div class='lab'>채점 — 정답 {chip(gold[sid])}</div><table>{story_ans}</table></div></div>
"""

    # ===== 3. 90문항 계산 =====
    links = list(csv.DictReader(open(os.path.join(d, "brand_links.csv"), encoding="utf-8-sig")))
    rel_c = Counter(r.get("relation") or r.get("관계") or "" for r in links)
    Us = [(m, det[m]["U"], gold[m], preds["O1"][m]["pred"]) for m in gold]
    W, H = 900, 230
    xs = lambda v: 100 + (max(-1, min(1, v)) + 1) / 2 * (W - 130)
    rows_y = {"지지": 50, "조건부": 110, "거절": 170}
    dots = ""
    rng = np.random.default_rng(0)
    for m, u_, g, p_ in Us:
        it_ = items[m2b[m]]
        y = rows_y[g] + rng.uniform(-16, 16)
        dots += (f"<circle cx='{xs(u_):.1f}' cy='{y:.1f}' r='5' fill='{SCOL[g]}' stroke='#fff' stroke-width='1.5' class='dot'>"
                 f"<title>{E(it_['brand'])} {E(it_['product'])} · 정답 {g} · O1 {p_} · U {u_:+.2f}\n“{E(it_['phrase'][:60])}”</title></circle>")
    ticks = "".join(f"<line x1='{xs(v)}' x2='{xs(v)}' y1='20' y2='{H - 20}' stroke='{'#888' if abs(v) == th else '#e4e3de'}' stroke-dasharray='{'4 3' if abs(v) == th else ''}'/>"
                    f"<text x='{xs(v)}' y='{H - 4}' text-anchor='middle' class='tk'>{v:+.2f}</text>" for v in [-1, -0.5, -th, 0, th, 0.5, 1])
    zones = (f"<text x='{xs(-0.62)}' y='16' text-anchor='middle' class='zl'>트윈 답: 거절</text><text x='{xs(0)}' y='16' text-anchor='middle' class='zl'>조건부</text>"
             f"<text x='{xs(0.62)}' y='16' text-anchor='middle' class='zl'>지지</text>")
    rlabels = "".join(f"<text x='92' y='{y + 4}' text-anchor='end' class='rl'>정답 {g}</text>" for g, y in rows_y.items())
    ustrip = f"<svg viewBox='0 0 {W} {H}' class='ustrip' role='img' aria-label='문항별 U 값과 정답'>{zones}{ticks}{rlabels}{dots}</svg>"
    pos_share = {g: np.mean([u_ > th for _, u_, gg, _ in Us if gg == g]) for g in STANCES}
    covered = np.mean([det[m]["c"] > 0 for m in gold])
    calc = f"""
<div class='kpis'>
<div class='kpi'><div class='kv'>{rel_c.get('같음', 0)} / {rel_c.get('반대', 0)} / {rel_c.get('무관', 0)}</div><div class='kl'>문항 특징 꼬리표 → 클래스 연결<br>같음 / 반대 / 무관</div></div>
<div class='kpi'><div class='kv'>{min(rel_all):.2f}~{max(rel_all):.2f}</div><div class='kl'>비슷한 과거 발언 상위 {P['k']}개의 관련성(코사인) 범위</div></div>
<div class='kpi'><div class='kv'>{np.median([det[m]['other'] for m in gold]):.0%}</div><div class='kl'>표 중 P02 상자 몫 (중앙값)</div></div>
<div class='kpi'><div class='kv'>{covered:.0%}</div><div class='kl'>P01 본인 점수로 계산할 수 있었던 문항</div></div></div>
<h3>문항마다 계산된 U와 정답</h3>
<p class='note'>점 하나가 문항 하나입니다. 가로 위치는 트윈이 계산한 U, 세로 줄은 정답입니다. 점선(±{th}) 밖으로 나가야 지지·거절로 답합니다. 점에 마우스를 올리면 제품과 P01의 말이 나옵니다.</p>
{ustrip}
<ul class='why'>
<li><b>정답이 '거절'인 문항도 U가 대부분 + 쪽입니다</b> (거절 문항의 {pos_share['거절']:.0%}가 U > {th}). 그래서 트윈은 거절을 한 번도 내지 못했습니다.</li>
<li>이유: 트윈에게는 찬반을 지운 <b>특징</b>(“크림 제형”, “커버력”)만 주는데, P01은 과거에 이런 특징을 대체로 좋게 말했습니다(P01 상자 찬성 {sum(b['polarity'] == '찬성' for b in twin.bp['P01'])} · 반대 {sum(b['polarity'] == '반대' for b in twin.bp['P01'])}).
P01의 Holdout '거절'은 그 특징이 싫어서가 아니라 <b>제품이 특징을 못 지켜서</b>(“건조해”, “발색이 사진과 달라”) 나온 경우가 많아, 특징 선호만으로는 가려낼 수 없습니다.</li>
<li>또 하나: 관련성이 {min(rel_all):.2f}~{max(rel_all):.2f}로 거의 같아 '비슷한 과거 발언' 고르기가 거의 무작위에 가깝습니다. 임베딩 대신 클래스 일치(⑤의 연결)로 고르는 방법을 검토할 필요가 있습니다.</li></ul>"""

    # ===== 4. 코딩 사례 =====
    def case(b):
        u = U.get(b["evidence"][0], {})
        ph = b["phrases"]
        vv = ", ".join(b.get("V") or []) or "—"
        return f"""<div class='case'><div class='case-h'>{chip(POL[b['polarity']])} <b>{E(b['holder'])}</b> · {E(b['date'])} · 대상 <b>{E(b['topic'])}</b> · 범주 {E(b['category'])} · 자막 {E(u.get('subtitle_kind', '?'))} · {ytlink(u)}</div>
<div class='utt'>{mark(u.get('text', ''), [(ph.get('topic'), 'mt'), (ph.get('A'), 'ma'), (ph.get('C'), 'mc'), (ph.get('V'), 'mv')])}</div>
<table class='slots'><tr><th>칸</th><th>꼬리표</th><th>클래스</th><th>원문 구절</th></tr>
<tr><td><mark class='mt'>대상</mark></td><td>{E(b['topic'])}</td><td>—</td><td>{E(ph.get('topic') or '—')}</td></tr>
<tr><td><mark class='ma'>A 특징</mark></td><td>{E(b.get('A_tag') or '—')}</td><td>{E(lab.get(b.get('A'), '') or '—')}</td><td>{E(ph.get('A') or '—')}</td></tr>
<tr><td><mark class='mc'>C 결과</mark></td><td>{E(b.get('C_tag') or '—')}</td><td>{E(lab.get(b.get('C'), '') or '—')}</td><td>{E(ph.get('C') or '—')}</td></tr>
<tr><td><mark class='mv'>V 가치</mark></td><td>{E(b.get('V_words') or '—')}</td><td>{E(vv)} · {E(b.get('V_effect') or '')} · 근거 {E(b.get('V_evidence') or '—')}</td><td>{E(ph.get('V') or '—')}</td></tr></table></div>"""

    def pick(pv, person, k=2):
        cand = [b for b in graph["boxes"] if b["polarity"] == pv and b["holder"] == person and b.get("A") and b["evidence"]]
        cand.sort(key=lambda b: (-(bool(b.get("C")) + bool(b.get("V"))), b["id"]))
        return cand[:k]
    cases = "".join(f"<h3>{pv} → {POL[pv]} 사례</h3>" + "".join(case(b) for b in pick(pv, "P01") + pick(pv, "P02")) for pv in ["찬성", "조건부", "반대"])
    sub_kind = {u: U[u]["subtitle_kind"] for u in U}
    none_by = Counter((sub_kind.get(r["utt_id"], "?"), bool(r["ext"]["stances"])) for r in ext)
    nb = len(graph["boxes"]) or 1
    fill = Counter(k for b in graph["boxes"] for k in ("A", "C", "V") if b["phrases"].get(k))
    grd = Counter(k for b in graph["boxes"] for k in ("A", "C", "V") if b["phrases"].get(k) and b["grounded"].get(k))
    cstat = (f"<p class='note'>상자 {nb}개 · A가 채워진 비율 {fill['A'] / nb:.0%}, C {fill['C'] / nb:.0%}, V {fill['V'] / nb:.0%} · "
             f"뽑은 구절이 자막 원문에 그대로 있는 비율 A {grd['A'] / max(1, fill['A']):.0%}, C {grd['C'] / max(1, fill['C']):.0%}, V {grd['V'] / max(1, fill['V']):.0%} · "
             + " · ".join(f"{k} 자막 구간 중 입장 없음 {none_by[(k, False)] / max(1, none_by[(k, True)] + none_by[(k, False)]):.0%}" for k in sorted({k for k, _ in none_by})) + "</p>")

    # ===== 5. 클래스 (범주별) =====
    cat_of = defaultdict(Counter)
    for b in graph["boxes"]:
        for k in ("A", "C"):
            if b.get(k):
                cat_of[b[k]][b["category"]] += 1
    shared = sorted([c for k in ("A", "C") for c in classes[k] if c["status"] == "클래스"], key=lambda c: -c["n"])
    cats = [c for c in CATEGORIES if any(cat_of[x["id"]][c] for x in shared)]
    cls_rows = ""
    for c in shared:
        cc = cat_of[c["id"]]
        main_cat = cc.most_common(1)[0][0] if cc else "기타"
        cells = "".join(f"<td class='num'>{cc[k] or ''}</td>" for k in cats)
        cls_rows += (f"<tr class='cl' data-cats='{E(' '.join(k for k in cats if cc[k]))}'><td>{E(c['id'][0])}</td><td><b>{E(c['label'])}</b></td>{cells}"
                     f"<td class='small'>{E(' · '.join(c['members'][:10]))}</td></tr>")
    cat_btn = "<button class='on' onclick=\"fcat('all',this)\">전체</button>" + "".join(f"<button onclick=\"fcat('{E(k)}',this)\">{E(k)}</button>" for k in cats)
    box_cat = Counter(b["category"] for b in graph["boxes"])
    multi = sum(1 for c in shared if len([k for k in cats if cat_of[c['id']][k]]) > 1)

    # ===== 6. 문항별 =====
    rows = []
    for m in sorted(gold, key=lambda m: (STANCES.index(gold[m]), m)):
        it_ = items[m2b[m]]
        dd_ = det[m]
        cells = "".join(f"<td>{chip(preds[c][m]['pred'], preds[c][m]['pred'] == gold[m])}</td>" for c in conds)
        o1ok = preds["O1"][m]["pred"] == gold[m]
        terms = "".join(f"<li>{E(lab.get(k, k))}: π {p_:.2f} × β̂ {b_:+.2f} = {p_ * b_:+.3f}</li>" for k, p_, b_ in dd_["terms"][:6])
        near = "".join(f"<li>{E(b['holder'])} “{E(b['topic'])}” → {E(lab.get(b['A'], ''))} <span class='muted'>(관련성 {r:.3f})</span></li>" for b, r, s, w in dd_["votes"][:5])
        b1r = preds.get("B1", {}).get(m, {}).get("reason", "")
        rows.append(f"""<tr class='it g-{E(gold[m])} {'ok' if o1ok else 'ng'}' onclick="tog('d-{E(m)}')"><td class='muted'>{E(m2b[m])}</td>
<td><b>{E(it_['brand'])}</b> {E(it_['product'])}</td>
<td class='small'>“{E(it_['phrase'])}”<div class='muted'>{E(it_['date'])} · <a href='{E(it_['url'])}&t={tsec(it_.get('t'))}s' target='_blank' onclick='event.stopPropagation()'>영상 {E(it_.get('t') or '')}</a></div></td>
<td>{chip(gold[m])}</td>{cells}<td>▸</td></tr>
<tr class='det' id='d-{E(m)}'><td colspan='{5 + len(conds)}'><div class='grid2'>
<div><div class='lab'>트윈(O1)에게 준 것 — 찬반을 지운 특징</div><pre class='prompt sm'>{E(brands[m2b[m]]['text'])}</pre>
<div class='lab'>비슷하다고 고른 과거 발언 (상위 5개 / {len(dd_['votes'])}개, P02 몫 {dd_['other']:.0%})</div><ul>{near}</ul></div>
<div><div class='lab'>P01 본인 점수로 계산</div><ul>{terms or '<li>P01이 말한 적 있는 특징이 없음 → U = 0</li>'}</ul>
<div>U = <b>{dd_['U']:+.3f}</b> → {('지지 (U ≥ ' + str(th) + ')') if dd_['U'] >= th else ('거절' if dd_['U'] <= -th else '조건부 (−' + str(th) + ' < U < ' + str(th) + ')')} · 정답 {chip(gold[m])}</div>
<div class='lab'>B1(LLM + 발췌)의 이유</div><div class='small'>{E(b1r)}</div></div></div></td></tr>""")
    head = "".join(f"<th>{E(c)}</th>" for c in conds)
    item_table = (f"<table class='items'><tr><th></th><th>제품 (실명 · 로컬 전용)</th><th>P01이 Holdout 영상에서 한 말</th><th>정답</th>{head}<th></th></tr>"
                  + "".join(rows) + "</table>")

    html_doc = TEMPLATE.format(
        css=CSS, js=JS, n=n, n_all=n_all, legend=" ".join(chip(s) for s in STANCES), gdist=" · ".join(f"{s} {gdist[s]}" for s in STANCES), bars=bars,
        o1=right.get("O1", 0), b1=right.get("B1", 0), story=story, calc=calc, cases=cases, cstat=cstat,
        cls_rows=cls_rows, cat_heads="".join(f"<th>{E(k)}</th>" for k in cats), cat_btn=cat_btn, n_shared=len(shared),
        box_cat=" · ".join(f"{k} {v}" for k, v in box_cat.most_common()), multi=multi, item_table=item_table, theta=th,
        story_name=E(f"{it['brand']} {it['product']}"))
    out = a.out or os.path.join(d, "dashboard.html")
    open(out, "w", encoding="utf-8").write(html_doc)
    print(f"→ {out} (이야기 문항 {sid})")


CSS = """
body{font-family:-apple-system,'Apple SD Gothic Neo','Pretendard',sans-serif;margin:0;background:#f3f3f0;color:#0b0b0b;font-size:14px;line-height:1.6}
header{background:#14181f;color:#fff;padding:22px 32px}header h1{margin:0 0 6px;font-size:21px}header p{margin:2px 0;color:#c9ced6}
.warn{background:#fff3e6;color:#7a3b00;padding:7px 32px;font-size:12.5px}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #e4e3de;padding:8px 32px;z-index:5}nav a{margin-right:16px;color:#1c5cab;text-decoration:none;font-weight:600}
section{padding:18px 32px;background:#fcfcfb;margin:12px 20px;border-radius:12px;border:1px solid #e4e3de}h2{margin:2px 0 10px;font-size:19px}h3{margin:16px 0 6px;font-size:15px}
.muted{color:#7a7974;font-size:12px}.small{font-size:12.5px}.note{color:#52514e;font-size:13px}.num{text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;margin:6px 0 12px}th,td{border-bottom:1px solid #eceae4;padding:5px 8px;text-align:left;vertical-align:top}th{background:#f6f6f3;font-weight:600;white-space:nowrap}
tr.sum td{border-top:2px solid #52514e;font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
pre{white-space:pre-wrap;word-break:break-word;font-size:12px;border-radius:8px;padding:10px;margin:4px 0 8px;max-height:380px;overflow:auto}
pre.sm{max-height:180px}pre.prompt{background:#f5f5f2;border:1px solid #e7e5dc}pre.resp{background:#eef6ef;border:1px solid #d6e9d8}
code{background:#f0efec;padding:1px 5px;border-radius:4px;font-size:12.5px}
.lab{font-weight:600;font-size:12px;color:#52514e;margin-top:8px}
.utt{background:#fbfbfa;border-left:3px solid #c7c5bd;padding:6px 10px;font-size:13px;margin:4px 0}
mark{padding:0 2px;border-radius:3px}.mt{background:#ffe58a}.ma{background:#bfe0ff}.mc{background:#c9f2cf}.mv{background:#f6cdf2}
.chip{display:inline-block;border-radius:10px;padding:0 8px 0 6px;font-size:12px;font-weight:600;border:1px solid #e4e3de;background:#fff;white-space:nowrap}
.chip::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--c);margin-right:5px;vertical-align:0}
.okm{color:#0c7a0c}.ngm{color:#c02b2b}
.answer{background:#eef3ff;border-radius:10px;padding:12px 16px;margin:8px 0;font-size:14.5px}
.brow{display:grid;grid-template-columns:260px 1fr 170px;grid-template-rows:auto auto;column-gap:14px;padding:8px 0;border-bottom:1px solid #eceae4;align-items:center}
.brow.o1{background:#f4f7ff}.bname{grid-row:span 2}.btrack{position:relative;height:16px;background:#f0efec;border-radius:4px}
.bfill{position:absolute;left:0;top:0;bottom:0;background:#2a78d6;border-radius:4px}
.chance{position:absolute;left:33.33%;top:-4px;bottom:-4px;border-left:2px dashed #52514e}
.bval{text-align:right}.dist{display:flex;height:7px;gap:2px;margin-top:4px}.seg{display:block;height:7px;border-radius:2px}.dtxt{text-align:right}
.legend{display:flex;gap:14px;font-size:12px;color:#52514e;margin:4px 0 8px}
.faq{display:grid;grid-template-columns:1fr 1fr;gap:12px}.faq div{background:#f6f6f3;border-radius:10px;padding:10px 14px;font-size:13px}
.storyhead{display:grid;grid-template-columns:1fr 1.3fr;gap:16px;background:#fff7d6;border-radius:10px;padding:12px 16px}.big{font-size:18px;font-weight:700}
.step{display:grid;grid-template-columns:42px 1fr;gap:10px;margin:14px 0;border-bottom:1px dashed #d8d6cf;padding-bottom:8px}
.sn{font-size:24px;font-weight:700;color:#2a78d6}.sb h3{margin-top:2px}
.next{background:#eef3ff;border-radius:8px;padding:6px 10px;font-size:13px;margin:6px 0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.kpi{background:#f3f5fb;border-radius:10px;padding:10px 12px}.kv{font-size:20px;font-weight:700}.kl{font-size:12px;color:#52514e}
svg.ustrip{width:100%;max-width:980px;height:auto;background:#fff;border:1px solid #eceae4;border-radius:8px}svg .tk{font-size:11px;fill:#7a7974}svg .zl{font-size:12px;fill:#52514e;font-weight:600}svg .rl{font-size:12px;fill:#0b0b0b}
svg .dot:hover{stroke:#0b0b0b}
ul.why li{margin:4px 0}
.case{border:1px solid #e4e3de;border-radius:10px;padding:10px 12px;margin:8px 0;background:#fff}.case-h{font-size:13px;margin-bottom:6px}
.filters button{margin:0 6px 8px 0;padding:4px 12px;border:1px solid #cfcdc6;background:#fff;border-radius:14px;cursor:pointer}.filters button.on{background:#14181f;color:#fff}
table.items tr.it{cursor:pointer}table.items tr.it:hover td{background:#f7f9ff}tr.det{display:none}tr.det.open{display:table-row}tr.det>td{background:#fafaf8}
"""

JS = """
function tog(id){var e=document.getElementById(id);if(e)e.classList.toggle('open');}
function fit(c,btn){document.querySelectorAll('#itm .filters button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
 document.querySelectorAll('tr.it').forEach(r=>{var s=c==='all'||r.classList.contains(c);r.style.display=s?'':'none';var d=r.nextElementSibling;if(!s&&d)d.classList.remove('open');});}
function fcat(c,btn){document.querySelectorAll('#cls .filters button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
 document.querySelectorAll('tr.cl').forEach(r=>{r.style.display=(c==='all'||r.dataset.cats.split(' ').includes(c))?'':'none'});}
"""

TEMPLATE = """<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>FitTwin 파일럿 대시보드 — P01·P02</title><style>{css}</style></head><body>
<header><h1>FitTwin 파일럿 — P01 트윈이 P02의 판단 근거를 빌려 P01의 실제 입장을 맞히는가</h1>
<p>트윈 재료: P01·P02의 2024년 6월까지 자막에서 사람마다 300구간 · 시험 문제: P01의 2025년 이후 비협찬 영상에서 뽑은 제품 입장 {n}문항</p></header>
<div class='warn'>로컬 전용 — 자막 원문·실명 브랜드가 들어 있습니다. 공유·업로드하지 마세요. 정답은 LLM이 만든 초안이며 사람이 확인하지 않았습니다.</div>
<nav><a href='#sum'>1. 한눈에</a><a href='#story'>2. 한 문항으로 따라가기</a><a href='#calc'>3. 계산 과정</a><a href='#cod'>4. 코딩 사례</a><a href='#cls'>5. 공유 클래스</a><a href='#itm'>6. 문항별 정답 대조</a><a href='#lim'>7. 한계</a></nav>

<section id='sum'><h2>1. 한눈에 — 90문항 중 몇 개를 맞혔나</h2>
<div class='answer'><b>아직 잘 맞히지 못합니다.</b> 트윈(O1)은 {n}문항 중 <b>{o1}개</b>를 맞혀, 아무렇게나 찍었을 때(⅓)와 비슷합니다. 자막 발췌를 준 LLM(B1)이 {b1}개로 가장 많이 맞혔지만, 대부분을 '조건부'라고 답한 결과입니다.</div>
<div class='legend'><span>막대 = 맞힌 문항 비율</span><span>┆ 점선 = 찍어서 맞힐 확률 33%</span><span>아래 얇은 띠 = 그 방법이 낸 답의 분포:</span>{legend}</div>
{bars}
<div class='faq'>
<div><b>정확도는 어떻게 쟀나요?</b><br>문항마다 정답은 <b>P01이 Holdout 영상에서 실제로 한 말</b>의 입장(지지·조건부·거절)입니다. 각 방법이 낸 답이 정답과 같으면 맞음, 다르면 틀림으로 세어 맞힌 개수 ÷ {n}입니다. 정답을 {gdist}로 맞춰 뽑았기 때문에, 한 가지 답만 계속 내도 33%가 나옵니다.</div>
<div><b>A·C·V 문구가 달라서 틀린 건가요?</b><br>아닙니다. 채점은 <b>입장(찬반)이 같은지만</b> 봅니다. A·C·V 문구는 그보다 앞 단계에서, 트윈이 P01·P02의 과거 발언 중 <b>어떤 것을 근거로 삼을지</b> 고르는 데 쓰입니다(2·3절). 근거를 고른 다음, 그 특징을 P01이 과거에 좋아했는지 싫어했는지로 답을 계산합니다.</div></div></section>

<section id='story'><h2>2. 한 문항으로 따라가기 — {story_name}</h2>
<p class='note'>①~⑥은 이번 실행에서 LLM에 실제로 보낸 글과 받은 답입니다(캐시에서 그대로 꺼냄). 같은 문항 하나가 어떻게 만들어지고 어떻게 풀리는지 순서대로 이어집니다. 색 표시: <mark class='mt'>대상·찬반</mark> <mark class='ma'>A 특징</mark> <mark class='mc'>C 결과</mark> <mark class='mv'>V 가치</mark></p>
{story}</section>

<section id='calc'><h2>3. 90문항 전체에서 계산은 어떻게 됐나</h2>{calc}</section>

<section id='cod'><h2>4. 코딩 사례 — 자막 원문에서 찬반·A·C·V가 어떻게 잡혔나</h2>{cstat}
<p>색 표시: <mark class='mt'>대상·찬반 구절</mark> <mark class='ma'>A 특징</mark> <mark class='mc'>C 결과</mark> <mark class='mv'>V 가치</mark></p>{cases}</section>

<section id='cls'><h2>5. 공유 클래스 — 두 사람이 모두 쓴 꼬리표 묶음 {n_shared}개, 범주별</h2>
<p class='note'>칸의 숫자 = 그 클래스를 쓴 입장 상자가 어느 범주(대상의 종류)에서 나왔나. 전체 상자: {box_cat}.
<b>범주를 나눠야 하나?</b> 지금은 범주와 상관없이 같은 뜻이면 한 클래스로 묶습니다. '가격 대비 좋다'·'유행을 탄다'처럼 범주를 넘나드는 인식을 빌리는 것이 설계의 의도라 클래스는 나누지 않는 쪽이 맞습니다. 대신 비슷한 과거 발언을 찾을 때 질의와 상자 글 맨 앞에 범주가 붙어 같은 범주가 조금 더 가깝게 잡힙니다.
이번 파일럿은 두 사람 다 뷰티 유튜버라 상자의 대부분이 뷰티이고, 여러 범주에 걸친 공유 클래스는 {multi}개입니다. 패션·리빙·테크 유튜버가 들어오면 범주별로 따로 볼 필요가 생깁니다.</p>
<div class='filters'>{cat_btn}</div>
<table><tr><th>칸</th><th>클래스</th>{cat_heads}<th>묶인 표현</th></tr>{cls_rows}</table></section>

<section id='itm'><h2>6. 문항별 정답 대조 — P01이 실제로 한 말 ↔ 각 방법의 답</h2>
<p class='note'>✓ = 정답과 같음. 줄을 누르면 트윈이 그렇게 답한 이유(고른 과거 발언 → P01 본인 점수 → U)가 열립니다.</p>
<div class='filters'><button class='on' onclick="fit('all',this)">전체</button><button onclick="fit('g-지지',this)">정답 지지</button><button onclick="fit('g-조건부',this)">정답 조건부</button><button onclick="fit('g-거절',this)">정답 거절</button><button onclick="fit('ok',this)">O1 맞음</button><button onclick="fit('ng',this)">O1 틀림</button></div>
{item_table}</section>

<section id='lim'><h2>7. 한계</h2><ul>
<li><b>정답이 LLM 초안</b>입니다. 일부 문항은 입장이 약하거나 화장품이 아닌 대상(의약품 성분 등)이 섞여 있습니다. 6절의 'P01이 한 말'로 바로 확인할 수 있습니다.</li>
<li><b>문항의 특징을 P01의 Holdout 발화에서 뽑았습니다.</b> 찬반 말은 지웠지만 어떤 특징을 골랐는지에 P01의 관점이 묻어 있습니다.</li>
<li><b>사람이 두 명</b>이라 빌려 줄 사람이 P02뿐이고, 공유 클래스 규칙과 사람 유사도가 제 역할을 하기 어렵습니다.</li>
<li><b>표본</b>: Train은 사람당 300구간, 문항은 입장별 30개입니다. 파라미터는 개발 구간 정답이 없어 기본값(θ = {theta})을 썼습니다.</li>
<li><b>자동 자막</b> 인식 오류가 큰 구간(2022년 게임·잡담 영상)은 입장이 안 나오거나 엉뚱한 꼬리표가 붙었습니다.</li></ul></section>
<script>{js}</script></body></html>"""


if __name__ == "__main__":
    main()
