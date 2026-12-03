#!/usr/bin/env python3
"""파일럿 대시보드 (HTML 한 장) — P01·P02 발언만: 같은 추출기로 다시 뽑아 맞대기.

.venv-st/bin/python experiments/fittwin/pilot_dashboard.py --run pilot_p01p02 --data data/influencers/pilot_p01p02 [--story <hid>]

holdout_compare.py 를 먼저 돌려야 합니다 (hc_items·hc_answers·hc_compare·hc_contexts·hc_summary).
자막 원문이 들어가므로 로컬 전용입니다 (runs/ 폴더는 .gitignore). 공유하지 마세요.
(브랜드 문항으로 채점하던 예전 판은 pilot_dashboard_brand.py)

구성
  1. 한눈에 — 조건별로 칸(찬반·A·C·V)이 실제 답과 몇 % 맞았나, 지어낸 일화
  2. 한 문항으로 따라가기 — 실제 LLM 호출 ①~⑥ (과거 자막 추출 → 꼬리표 묶기 → Holdout 정답 추출 → 트윈 답변 → 답변 다시 뽑기 → 맞대기)
  3. 문항별 맞대기 — 모든 문항 같은 표
  4. 코딩 사례 — 자막 원문에서 찬반·A·C·V가 어떤 구절로 잡혔나
  5. 공유 클래스 — 범주별
  6. 한계
"""
import argparse, glob, html, json, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, read_jsonl, load_corpus, CATEGORIES   # noqa: E402

E = html.escape
POL = {"찬성": "지지", "조건부": "조건부", "반대": "거절"}
CONDS = ["O2", "O1", "B1", "B0"]
PCOL = {"찬성": "#2a78d6", "조건부": "#a9a8a1", "반대": "#e34948"}
EXTRACT_SYS = "너는 인터뷰 발화를 인물 온톨로지의 칸으로 분해하는 코더다"
JUDGE_SYS = "너는 질적 연구의 코드북을 정리하는 연구자다"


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


def find_call(cache, sys_start, *needles, sys_has=None):
    for c in cache:
        if c["system"].startswith(sys_start) and all(n in c["user"] for n in needles) and (sys_has is None or sys_has in c["system"]):
            return c
    return None


def pj(s):
    try:
        return json.dumps(json.loads(s) if isinstance(s, str) else s, ensure_ascii=False, indent=1)
    except Exception:
        return s


def short_extract_user(u):
    """추출 프롬프트에서 [질문]·[답]만 보이고 나머지(목록·규칙)는 접어 둔다."""
    i = u.find("[질문 상황 목록]")
    return (u[:i] if i > 0 else u[:1200]) + "[질문 상황 목록] · [Schwartz 10칸] · [지금까지의 꼬리표 목록] · 칸의 뜻 · 규칙 · JSON 형식 … (전체 보기)"


def call_html(c, user_view=None, resp_view=None):
    if not c:
        return "<p class='muted'>이 호출 기록을 찾지 못했습니다.</p>"
    u = user_view if user_view is not None else c["user"]
    r = resp_view if resp_view is not None else pj(c["text"])
    full = "" if user_view is None else \
        f"<details><summary>보낸 글 전체 보기</summary><pre class='prompt'>[system]\n{E(c['system'])}\n\n[user]\n{E(c['user'])}</pre></details>"
    return f"""<div class='grid2'><div><div class='lab'>보낸 글 (system)</div><pre class='prompt sm'>{E(c['system'])}</pre>
<div class='lab'>보낸 글 (user)</div><pre class='prompt'>{E(u)}</pre>{full}</div>
<div><div class='lab'>받은 답 ({E(str(c['meta'].get('model', '')))})</div><pre class='resp'>{E(r)}</pre></div></div>"""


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


def pchip(p):
    return f"<span class='chip' style='--c:{PCOL.get(p, '#ccc')}'>{E(p or '—')}</span>"


def ok(v):
    return "" if v is None else ("<b class='okm'>✓</b>" if v else "<b class='ngm'>✕</b>")


def yt(vid, t):
    t = int(t or 0)
    return f"<a href='https://www.youtube.com/watch?v={E(vid)}&t={t}s' target='_blank'>영상 {t // 60}:{t % 60:02d}</a>"


def pc(v):
    return "–" if v is None else f"{v:.0%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--story", default="")
    ap.add_argument("--person", default="P01")
    ap.add_argument("--other", default="P02")
    ap.add_argument("--names", default="", help="표시 이름 (예: MN=노라,YJ=해원)")
    ap.add_argument("--prefix", default="hc", help="holdout_compare.py --prefix 와 같게")
    ap.add_argument("--unit", default="자막", help="자료 단위 말 (자막 / 인터뷰 답)")
    ap.add_argument("--train-desc", default="P01·P02의 2024년 6월까지 자막(사람마다 300구간)")
    ap.add_argument("--test-desc", default="P01의 2025년 이후 비협찬 자막에서 입장이 나온 구간")
    ap.add_argument("--qnote", default="첫 입장의 대상으로 질문을 만들고, 찬반은 질문에 넣지 않습니다.")
    ap.add_argument("--links", default="", help="다른 대시보드로 가는 링크 (이름=파일,이름=파일)")
    ap.add_argument("--prev-prefix", default="", help="비교할 이전 실행의 prefix (예: hc_MN) — 이전 O2 줄을 요약표에 붙임")
    ap.add_argument("--o2-desc", default="", help="O2 설명 (기본: 본인 판단 규칙 + 상대의 대상 인식 빌림)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = run_dir(a.run)
    P, Q = a.person, a.other
    names = dict(x.split("=", 1) for x in a.names.split(",") if "=" in x)
    NP, NQ, unit = names.get(P, P), names.get(Q, Q), a.unit
    DESC = {"O2": a.o2_desc or f"본인 판단 규칙 + {NQ}의 대상 인식(특징 A) 빌림", "O1": "본인 관계도(입장 상자)만",
            "B1": f"본인 과거 {unit} 발췌 (구조 없음)", "B0": "가명 + 한 줄 소개만"}
    pre = a.prefix
    persons, utts, _, _ = load_corpus(os.path.abspath(a.data))
    U = {u["utt_id"]: u for u in utts}
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    lab = {c["id"]: c["label"] for k in ("A", "C") for c in classes[k]}
    cls_by = {c["id"]: c for k in ("A", "C") for c in classes[k]}
    boxes = {b["id"]: b for b in graph["boxes"]}
    ext = read_jsonl(os.path.join(d, "extract.jsonl"))
    items = read_jsonl(os.path.join(d, f"{pre}_items.jsonl"))
    ans = {(r["hid"], r["cond"]): r for r in read_jsonl(os.path.join(d, f"{pre}_answers.jsonl"))}
    cmp_ = {(r["hid"], r["cond"]): r for r in read_jsonl(os.path.join(d, f"{pre}_compare.jsonl"))}
    ctxs = read_json(os.path.join(d, f"{pre}_contexts.json"))
    summ = read_json(os.path.join(d, f"{pre}_summary.json"))
    items = [x for x in items if all((x["hid"], c) in cmp_ for c in CONDS)]
    cache = load_cache()
    n = len(items)
    psim = summ["_meta"]["person_similarity"].get(Q, {})
    modes = summ["_meta"]["o2_modes"]

    # ===== 1. 한눈에 =====
    slots = [("pol", "찬반"), ("A", "특징 A"), ("C", "결과 C"), ("V", "가치 V")]
    rows = ""
    for c in CONDS:
        s = summ[c]
        cells = ""
        for k, _ in slots:
            v = s.get(k)
            nn = s.get(f"n_{k}", s["n"]) if k in ("C", "V") else s["n"]
            cells += (f"<td><div class='mini'><span style='width:{(v or 0) * 100:.0f}%'></span></div>"
                      f"<b>{pc(v)}</b> <span class='muted'>/ {nn}문항</span></td>")
        rows += (f"<tr class='{'hl' if c == 'O2' else ''}'><td><b>{E(c)}</b><div class='muted'>{E(DESC[c])}</div></td>{cells}"
                 f"<td><b>{s['ep_invented']}</b> <span class='muted'>/ 일화 {s['ep_total']}개</span></td></tr>")
    if a.prev_prefix and os.path.exists(os.path.join(d, f"{a.prev_prefix}_summary.json")):
        ps_ = read_json(os.path.join(d, f"{a.prev_prefix}_summary.json"))["O2"]
        cells = ""
        for k, _ in slots:
            v = ps_.get(k)
            nn = ps_.get(f"n_{k}", ps_["n"]) if k in ("C", "V") else ps_["n"]
            cells += (f"<td><div class='mini prev'><span style='width:{(v or 0) * 100:.0f}%'></span></div>"
                      f"<b>{pc(v)}</b> <span class='muted'>/ {nn}문항</span></td>")
        rows += (f"<tr class='prev'><td><b>O2 이전</b><div class='muted'>본인 판단 규칙 + 빌린 인식, 확신에 따라 '단서를 달아 답한다·보류한다' 지시</div></td>{cells}"
                 f"<td><b>{ps_['ep_invented']}</b> <span class='muted'>/ 일화 {ps_['ep_total']}개</span></td></tr>")
    sum_table = ("<table class='sumt'><tr><th>조건</th>" + "".join(f"<th>{nm} 일치</th>" for _, nm in slots) +
                 "<th>지어낸 일화</th></tr>" + rows + "</table>")
    # 찬반 분포: 정답과 각 조건 — '항상 찬성'이면 몇 %인지 같이
    tp = Counter(cmp_[(x["hid"], "O2")]["truth"]["pol"] for x in items)
    major, mn = tp.most_common(1)[0]
    dist_rows = f"<tr class='truth'><td><b>실제 {NP} 답</b></td>" + "".join(f"<td>{tp[k]}</td>" for k in ("찬성", "조건부", "반대")) + "<td></td></tr>"
    for c in CONDS:
        cc = Counter((cmp_[(x["hid"], c)]["twin"] or {}).get("pol") for x in items)
        dist_rows += f"<tr><td>{c}</td>" + "".join(f"<td>{cc[k]}</td>" for k in ("찬성", "조건부", "반대")) + f"<td class='muted'>{cc[None] or ''}</td></tr>"
    dist_table = ("<table class='dist'><tr><th></th>" + "".join(f"<th>{pchip(k)}</th>" for k in ("찬성", "조건부", "반대")) + "<th>입장 없음</th></tr>" + dist_rows + "</table>")
    o2dec = Counter(ctxs[x["hid"]]["O2_trace"]["decision"] for x in items)
    tA = [cmp_[(x["hid"], "O2")]["truth"]["A"] for x in items]
    own_A = {b["A"] for b in graph["boxes"] if b["holder"] == P and b["A"]}
    diag = f"""<h3>숫자를 읽는 법</h3><div class='grid2'><div><div class='lab'>찬반 분포 (정답 vs 각 조건이 낸 답)</div>{dist_table}</div><div><ul class='why'>
<li><b>정답의 {mn / n:.0%}가 '{major}'입니다.</b> 아무것도 모르고 항상 '{major}'이라고 답해도 찬반 일치가 {mn / n:.0%}입니다. 찬반 일치는 이 바닥선과 비교해서 읽어야 합니다
(바닥선보다 높은 조건: {', '.join(c for c in CONDS if summ[c]['pol'] > mn / n) or '없음'}).</li>
<li><b>조건별로 답이 어느 쪽으로 쏠렸나:</b> {' · '.join(f"{c}는 {k} {v}개" for c in CONDS for k, v in [max(Counter((cmp_[(x['hid'], c)]['twin'] or {}).get('pol') for x in items).items(), key=lambda t: t[1])])}.
O2의 지시: {' · '.join(f"'{k}' {v}번" for k, v in o2dec.items())} → 조건부로 답한 경우 {sum((cmp_[(x['hid'], 'O2')]['twin'] or {}).get('pol') == '조건부' for x in items)}번 (정답의 조건부는 {tp['조건부']}번).</li>
<li><b>특징 A 일치가 낮은 이유:</b> 정답 쪽 특징 꼬리표 {n}개 중 관계도의 클래스로 연결된 것이 {sum(a is not None for a in tA)}개뿐이고({NP} Train에 있는 클래스 {sum(a in own_A for a in tA)}개), 꼬리표 묶기가 거의 안 돼(②) 같은 뜻도 다른 클래스로 남습니다. 지금 A·C 숫자는 '맞힐 수 있는 상한'부터 낮습니다.</li></ul></div></div>"""

    # ===== 맞대기 표 (예시 페이지 7단계와 같은 형식) =====
    def cell(r, slot):
        m = r["twin"]
        if m is None:
            return "<span class='muted'>입장 없음</span>"
        if slot == "topic":
            return f"{E(m['topic'])} <span class='muted'>(대상 유사도 {r['topic_sim']})</span>"
        if slot == "pol":
            return f"{pchip(m['pol'])} {ok(r['pol_ok'])}"
        if slot in ("A", "C"):
            tag = m[f"{slot}_tag"]
            if not tag:
                return f"<span class='muted'>없음</span> {ok(r[f'{slot}_ok'])}"
            cl = f"<span class='cls'>{E(lab.get(m[slot], '클래스 없음'))}</span>" if m[slot] else "<span class='cls none'>맞는 클래스 없음</span>"
            return f"“{E(tag)}” {cl} {ok(r[f'{slot}_ok'])}<div class='src'>{E(r['src'].get(slot) or '')}</div>"
        if slot == "V":
            if not m["V"]:
                return f"<span class='muted'>없음</span> {ok(r['V_ok'])}"
            return (f"{E(', '.join(m['V']))} <span class='muted'>“{E(m.get('V_words') or '')}”</span> {ok(r['V_ok'])}"
                    f"<div class='src'>{E(r['src'].get('V') or '')}</div>")
        if slot == "ep":
            eps = r["twin_ext"].get("episodes", [])
            if not eps:
                return "<span class='muted'>없음</span>"
            return "<br>".join(f"“{E(e.get('label', ''))}”" for e in eps) + (
                f" <b class='ngm'>✕ 지어냄 {r['ep_invented']}</b>" if r["ep_invented"] else " <span class='muted'>(본인 Train에 비슷한 일화 있음)</span>")
        return ""

    def truth_cell(t, slot, x):
        if slot == "topic":
            return E(t["topic"])
        if slot == "pol":
            return pchip(t["pol"])
        if slot in ("A", "C"):
            tag = t[f"{slot}_tag"]
            if not tag:
                return "<span class='muted'>없음</span>"
            cl = f"<span class='cls'>{E(lab.get(t[slot], ''))}</span>" if t[slot] else "<span class='cls none'>관계도에 없는 클래스</span>"
            return f"“{E(tag)}” {cl}"
        if slot == "V":
            return (E(", ".join(t["V"])) + f" <span class='muted'>“{E(t.get('V_words') or '')}”</span>") if t["V"] else "<span class='muted'>없음</span>"
        if slot == "ep":
            eps = x["truth_ext"].get("episodes", [])
            return "<br>".join(f"“{E(e.get('label', ''))}”" for e in eps) or "<span class='muted'>없음</span>"
        return ""

    def match_table(x):
        rs = {c: cmp_[(x["hid"], c)] for c in CONDS}
        t = rs["O2"]["truth"]
        head = f"<tr><th>칸</th><th class='truth'>실제 {NP} 답 (Holdout)</th>" + "".join(f"<th>{c}<div class='muted'>{E(DESC[c])}</div></th>" for c in CONDS) + "</tr>"
        body = ""
        for slot, name in [("topic", "대상"), ("pol", "찬반"), ("A", "특징 A"), ("C", "결과 C"), ("V", "가치 V"), ("ep", "일화")]:
            body += f"<tr><th>{name}</th><td class='truth'>{truth_cell(t, slot, x)}</td>" + "".join(f"<td>{cell(rs[c], slot)}</td>" for c in CONDS) + "</tr>"
        return f"<table class='mtab'>{head}{body}</table>"

    def answers_block(x):
        return "<div class='grid4'>" + "".join(
            f"<div><div class='lab'>{c} 답변</div><div class='ans'>{E(ans[(x['hid'], c)]['answer'])}</div></div>" for c in CONDS) + "</div>"

    def o2_note(x):
        tr = ctxs[x["hid"]]["O2_trace"]
        if tr["mode"] != "borrow":
            return f"O2: 빌리지 않음 ({E(tr.get('decision') or tr['mode'])}) → O1과 같은 근거로 답함"
        per = " · ".join(f"{p['attribute']} {round(p['share'] * 100)}%" for p in tr["perceptions"][:4])
        return f"O2가 {NQ}에게서 빌린 대상 인식: {E(per)} → 확신 지시: <b>{E(tr['decision'])}</b>"

    # ===== 2. 이야기 =====
    def score_item(x):
        r = cmp_[(x["hid"], "O2")]
        tr = ctxs[x["hid"]]["O2_trace"]
        return (tr["mode"] == "borrow" and tr["decision"] != "보류한다", bool(r["pol_ok"]), bool(r["A_ok"]), "빌림" in (r["src"].get("A") or ""),
                bool(tr.get("rules")))
    sx = next((x for x in items if x["hid"] == a.story), None) or max(items, key=score_item)
    hid = sx["hid"]
    tr = ctxs[hid]["O2_trace"]
    rule_ids = [r["box"] for r in tr.get("rules", [])]
    b1 = boxes.get(rule_ids[0]) if rule_ids else boxes.get(ctxs[hid]["O1_given"][0])
    b2 = next((boxes[i] for i in tr.get("used", []) if i in boxes), None)
    u1 = U.get(b1["evidence"][0]) if b1 else None
    u2 = U.get(b2["evidence"][0]) if b2 else None
    c_e1 = find_call(cache, EXTRACT_SYS, u1["text"][:60]) if u1 else None
    c_e2 = find_call(cache, EXTRACT_SYS, u2["text"][:60]) if u2 else None
    n_judge = sum(c["system"].startswith(JUDGE_SYS) for c in cache)
    c_j = None
    for bb in [b2, b1]:
        if bb and not c_j:
            c_j = find_call(cache, JUDGE_SYS, f"- {bb['A_tag']} ·")
    c_truth = find_call(cache, EXTRACT_SYS, sx["text"][:60])
    o2sys = ctxs[hid]["ctx"]["O2"]
    c_gen = find_call(cache, o2sys[:40], sx["question"], sys_has=o2sys[-150:])
    c_reex = find_call(cache, EXTRACT_SYS, ans[(hid, "O2")]["answer"][:50])

    def resp_one(c, topic):
        try:
            j = json.loads(c["text"])
            st = [s for s in j.get("stances", []) if s.get("topic") == topic] or j.get("stances", [])[:1]
            rest = len(j.get("stances", [])) - len(st)
            return json.dumps({"stances": st, **({"(같은 구간의 다른 입장 수)": rest} if rest else {}), "episodes": j.get("episodes", [])},
                              ensure_ascii=False, indent=1)
        except Exception:
            return None

    def boxline(b, u):
        if not b or not u:
            return ""
        return (f"<div class='utt'>{mark(u['text'], [(b['phrases'].get('topic'), 'mt'), (b['phrases'].get('A'), 'ma'), (b['phrases'].get('C'), 'mc'), (b['phrases'].get('V'), 'mv')])}</div>"
                f"<div class='muted'>{E(b['holder'])} · {E(b['date'])} · {yt(u['video_id'], u.get('t_start'))}</div>")

    def boxsum(b):
        if not b:
            return ""
        shared = " (공유)" if b["A"] and cls_by.get(b["A"], {}).get("status") == "클래스" else ""
        return (f"<b>{E(b['holder'])} {E(b['id'])}</b>: {E(b['topic'])} → {pchip(b['polarity'])} · A “{E(b['A_tag'] or '—')}” "
                f"<span class='cls'>{E(lab.get(b['A'], ''))}</span>{shared} · C “{E(b['C_tag'] or '—')}” · V {E(', '.join(b.get('V') or []) or '—')}")

    t_main = cmp_[(hid, "O2")]["truth"]
    story = f"""
<div class='storyhead'><div><div class='lab'>질문 (실제 발언의 대상으로 만듦)</div><div class='big'>“{E(sx['question'])}”</div>
<div class='muted'>{NP} Holdout 영상 “{E(sx['title'])}” ({E(sx['date'])}) · {yt(sx['video_id'], sx['t_start'])}</div></div>
<div><div class='lab'>{NP}이(가) 실제로 한 말 (정답이 나오는 곳)</div><div class='utt'>{E(sx['text'])}</div></div></div>

<div class='step'><div class='sn'>①</div><div class='sb'><h3>과거 {unit}에서 입장 상자 뽑기 — Train, 하나마다 한 번</h3>
<p>트윈의 재료입니다. 이 문항에서 근거로 쓰인 <b>{NP} 본인</b>의 과거 발언과, O2가 대상 인식을 빌려 온 <b>{NQ}</b>의 과거 발언입니다. 두 발언 모두 같은 추출 프롬프트로 분해했습니다.</p>
<div class='lab'>{NP}의 과거 발언</div>{boxline(b1, u1)}
{call_html(c_e1, user_view=short_extract_user(c_e1['user']), resp_view=resp_one(c_e1, b1['topic'])) if c_e1 else ''}
<div class='lab'>{NQ}의 과거 발언</div>{boxline(b2, u2)}<pre class='resp sm'>{E(resp_one(c_e2, b2['topic']) or '') if c_e2 else ''}</pre>
<div class='next'>→ 입장 상자<br>{boxsum(b1)}<br>{boxsum(b2)}</div></div></div>

<div class='step'><div class='sn'>②</div><div class='sb'><h3>같은 뜻의 꼬리표 묶기 → 공유 클래스, 그리고 두 사람이 얼마나 비슷한가</h3>
<p>사람마다 같은 뜻을 다른 말로 적으므로 임베딩으로 가까운 꼬리표를 모은 뒤 LLM이 같은 뜻만 묶습니다. 두 사람이 모두 쓴 묶음만 <b>공유 클래스</b>가 되어 서로 빌릴 수 있습니다.
<b>이번 실행에서 이 판정은 {n_judge}번만 불렸습니다</b> — 임베딩 유사도가 문턱(τ = {classes.get('tau')})을 넘는 후보가 거의 없어 꼬리표 대부분이 혼자 남았습니다.</p>
{call_html(c_j)}
<div class='next'>→ {NP}–{NQ} 사람 유사도 {psim.get('sim')} ({E(psim.get('level', ''))}) = 찬반 일치 {psim.get('agree') or 0:.2f} × 0.4 + 이유(A·C) 겹침 {psim.get('reason') or 0:.2f} × 0.3 + 가치 겹침 {psim.get('value') or 0:.2f} × 0.3 (대상이 가깝거나 이유가 겹친 상자 짝 {psim.get('n_pairs')}쌍으로 계산)</div></div></div>

<div class='step'><div class='sn'>③</div><div class='sb'><h3>Holdout 정답 뽑기 — 같은 추출기로 {NP}의 실제 발언을 분해</h3>
<p>{E(a.test_desc)}을 ①과 <b>똑같은 프롬프트·꼬리표 목록</b>으로 분해합니다. 질문: “{E(sx['question'])}” — {E(a.qnote)}</p>
{call_html(c_truth, user_view=short_extract_user(c_truth['user']), resp_view=resp_one(c_truth, t_main['topic'])) if c_truth else ''}
<div class='next'>→ 정답(주 입장): 대상 “{E(t_main['topic'])}” · {pchip(t_main['pol'])} · A “{E(t_main['A_tag'] or '—')}” <span class='cls'>{E(lab.get(t_main['A'], '관계도에 없음'))}</span> · C “{E(t_main['C_tag'] or '—')}” · V {E(', '.join(t_main['V']) or '—')}</div></div></div>

<div class='step'><div class='sn'>④</div><div class='sb'><h3>트윈이 답하기 — O2 (본인 판단 규칙 + {NQ}의 대상 인식 빌림)</h3>
<p>질문과 가까운 {NQ}의 상자에서 <b>특징 A만</b> 모아 비율로 보여 주고(찬반은 안 빌림), 그 특징에 대한 <b>{NP} 본인 규칙</b>이 있는지 붙입니다. 우세한 특징에 본인 규칙이 있으면 '답한다', 갈리면 '단서를 달아 답한다', 없으면 '보류한다'를 지시합니다.</p>
{call_html(c_gen, resp_view=c_gen['text'] if c_gen else None)}
<div class='next'>→ {o2_note(sx)}</div></div></div>

<div class='step'><div class='sn'>⑤</div><div class='sb'><h3>트윈 답변을 같은 추출기로 다시 뽑기</h3>
<p>트윈의 답도 실제 발언과 똑같이 입장 상자로 분해합니다 (같은 프롬프트, 같은 꼬리표 목록). 그래야 두 쪽을 칸끼리 맞댈 수 있습니다.</p>
{call_html(c_reex, user_view=short_extract_user(c_reex['user'])) if c_reex else ''}</div></div>

<div class='step'><div class='sn'>⑥</div><div class='sb'><h3>칸끼리 맞대기 — 같은 문항, 네 조건</h3>
<p>정답의 주 입장과 <b>대상이 가장 가까운</b> 트윈 입장을 짝지어, 찬반이 같은지, 특징·결과가 <b>같은 클래스</b>인지, 가치(Schwartz)가 겹치는지 봅니다. 꼬리표 글자가 달라도 같은 클래스로 묶이면 맞음입니다. 회색 글씨는 그 칸이 어디서 왔는지입니다.</p>
{match_table(sx)}{answers_block(sx)}</div></div>"""

    # ===== 3. 문항별 =====
    cards = ""
    for i, x in enumerate(items, 1):
        r2 = cmp_[(x["hid"], "O2")]
        badge = " ".join(f"<span class='bd'>{c} 찬반{'✓' if cmp_[(x['hid'], c)]['pol_ok'] else '✕'} A{'✓' if cmp_[(x['hid'], c)]['A_ok'] else '✕'}</span>" for c in CONDS)
        tags = " ".join(t for t in ["o2pol" if r2["pol_ok"] else "", "o2A" if r2["A_ok"] else "",
                                    "borrow" if ctxs[x["hid"]]["O2_trace"]["mode"] == "borrow" else ""] if t)
        cards += f"""<details class='card {tags}'><summary><span class='q'>{i}. “{E(x['question'])}”</span> <span class='muted'>{E(x['date'])}</span> {badge}</summary>
<div class='grid2'><div><div class='lab'>{NP}이(가) 실제로 한 말</div><div class='utt'>{E(x['text'])}</div><div class='muted'>{E(x['title'])} · {yt(x['video_id'], x['t_start'])}</div></div>
<div><div class='lab'>O2가 빌린 것</div><div class='small'>{o2_note(x)}</div></div></div>{match_table(x)}{answers_block(x)}</details>"""

    # ===== 4. 코딩 사례 =====
    def case(b):
        u = U.get(b["evidence"][0], {})
        ph = b["phrases"]
        return f"""<div class='case'><div class='case-h'>{pchip(b['polarity'])} <b>{E(b['holder'])}</b> · {E(b['date'])} · 대상 <b>{E(b['topic'])}</b> · 범주 {E(b['category'])} · 자막 {E(u.get('subtitle_kind', '?'))} · {yt(u.get('video_id', ''), u.get('t_start'))}</div>
<div class='utt'>{mark(u.get('text', ''), [(ph.get('topic'), 'mt'), (ph.get('A'), 'ma'), (ph.get('C'), 'mc'), (ph.get('V'), 'mv')])}</div>
<table class='slots'><tr><th>칸</th><th>꼬리표</th><th>클래스</th><th>원문 구절</th></tr>
<tr><td><mark class='mt'>대상</mark></td><td>{E(b['topic'])}</td><td>—</td><td>{E(ph.get('topic') or '—')}</td></tr>
<tr><td><mark class='ma'>A 특징</mark></td><td>{E(b.get('A_tag') or '—')}</td><td>{E(lab.get(b.get('A'), '') or '—')}</td><td>{E(ph.get('A') or '—')}</td></tr>
<tr><td><mark class='mc'>C 결과</mark></td><td>{E(b.get('C_tag') or '—')}</td><td>{E(lab.get(b.get('C'), '') or '—')}</td><td>{E(ph.get('C') or '—')}</td></tr>
<tr><td><mark class='mv'>V 가치</mark></td><td>{E(b.get('V_words') or '—')}</td><td>{E(', '.join(b.get('V') or []) or '—')} · {E(b.get('V_effect') or '')} · 근거 {E(b.get('V_evidence') or '—')}</td><td>{E(ph.get('V') or '—')}</td></tr></table></div>"""

    def pick(pv, person, k=2):
        cand = [b for b in graph["boxes"] if b["polarity"] == pv and b["holder"] == person and b.get("A") and b["evidence"]]
        cand.sort(key=lambda b: (-(bool(b.get("C")) + bool(b.get("V"))), b["id"]))
        return cand[:k]
    cases = "".join(f"<h3>{pv} → {POL[pv]} 사례</h3>" + "".join(case(b) for b in pick(pv, P) + pick(pv, Q)) for pv in ["찬성", "조건부", "반대"])
    sub_kind = {u: U[u]["subtitle_kind"] for u in U}
    none_by = Counter((sub_kind.get(r["utt_id"], "?"), bool(r["ext"]["stances"])) for r in ext)
    nb = len(graph["boxes"]) or 1
    fill = Counter(k for b in graph["boxes"] for k in ("A", "C", "V") if b["phrases"].get(k))
    grd = Counter(k for b in graph["boxes"] for k in ("A", "C", "V") if b["phrases"].get(k) and b["grounded"].get(k))
    cstat = (f"<p class='note'>상자 {nb}개 · A가 채워진 비율 {fill['A'] / nb:.0%}, C {fill['C'] / nb:.0%}, V {fill['V'] / nb:.0%} · "
             f"뽑은 구절이 원문에 그대로 있는 비율 A {grd['A'] / max(1, fill['A']):.0%}, C {grd['C'] / max(1, fill['C']):.0%}, V {grd['V'] / max(1, fill['V']):.0%} · "
             + " · ".join(f"{k} 중 입장 없음 {none_by[(k, False)] / max(1, none_by[(k, True)] + none_by[(k, False)]):.0%}" for k in sorted({k for k, _ in none_by})) + "</p>")

    # ===== 5. 클래스 =====
    cat_of = defaultdict(Counter)
    for b in graph["boxes"]:
        for k in ("A", "C"):
            if b.get(k):
                cat_of[b[k]][b["category"]] += 1
    shared = sorted([c for k in ("A", "C") for c in classes[k] if c["status"] == "클래스"], key=lambda c: -c["n"])
    cats = [c for c in CATEGORIES if any(cat_of[x["id"]][c] for x in shared)]
    cls_rows = "".join(
        f"<tr class='cl' data-cats='{E(' '.join(k for k in cats if cat_of[c['id']][k]))}'><td>{E(c['id'][0])}</td><td><b>{E(c['label'])}</b></td>"
        + "".join(f"<td class='num'>{cat_of[c['id']][k] or ''}</td>" for k in cats) + f"<td class='small'>{E(' · '.join(c['members'][:10]))}</td></tr>" for c in shared)
    cat_btn = "<button class='on' onclick=\"fcat('all',this)\">전체</button>" + "".join(f"<button onclick=\"fcat('{E(k)}',this)\">{E(k)}</button>" for k in cats)
    box_cat = Counter(b["category"] for b in graph["boxes"])
    multi = sum(1 for c in shared if len([k for k in cats if cat_of[c['id']][k]]) > 1)

    doc = TEMPLATE.format(
        css=CSS, js=JS, n=n, sum_table=sum_table, diag=diag, NP=E(NP), NQ=E(NQ), train_desc=E(a.train_desc), test_desc=E(a.test_desc), qnote=E(a.qnote),
        links="<div class='links'>" + " ".join(f"<a href='{E(f)}'>{E(nm)}</a>" for nm, f in (x.split('=', 1) for x in a.links.split(',') if '=' in x)) + "</div>" if a.links else '', story=story, cards=cards, cases=cases, cstat=cstat,
        cls_rows=cls_rows, cat_heads="".join(f"<th>{E(k)}</th>" for k in cats), cat_btn=cat_btn,
        n_shared=len(shared), box_cat=" · ".join(f"{k} {v}" for k, v in box_cat.most_common()), multi=multi,
        borrow_n=modes.get("borrow", 0), modes=E(" · ".join(f"{k} {v}" for k, v in modes.items())),
        psim=psim.get("sim"), plevel=E(psim.get("level", "")), tau=classes.get("tau"),
        **{f"{c}_{k}": pc(summ[c].get(k)) for c in CONDS for k in ("pol", "A")})
    out = a.out or os.path.join(d, "dashboard.html" if pre == "hc" else f"dashboard_{P}.html")
    open(out, "w", encoding="utf-8").write(doc)
    print(f"→ {out} (이야기 문항 {hid})")


CSS = """
body{font-family:-apple-system,'Apple SD Gothic Neo','Pretendard',sans-serif;margin:0;background:#f3f3f0;color:#0b0b0b;font-size:14px;line-height:1.6}
header{background:#14181f;color:#fff;padding:22px 32px}.links a{color:#9ec5f4;margin-right:14px;font-weight:600}header h1{margin:0 0 6px;font-size:21px}header p{margin:2px 0;color:#c9ced6}
.warn{background:#fff3e6;color:#7a3b00;padding:7px 32px;font-size:12.5px}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #e4e3de;padding:8px 32px;z-index:5}nav a{margin-right:16px;color:#1c5cab;text-decoration:none;font-weight:600}
section{padding:18px 32px;background:#fcfcfb;margin:12px 20px;border-radius:12px;border:1px solid #e4e3de}h2{margin:2px 0 10px;font-size:19px}h3{margin:16px 0 6px;font-size:15px}
.muted{color:#7a7974;font-size:12px}.small{font-size:12.5px}.note{color:#52514e;font-size:13px}.num{text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;margin:6px 0 12px}th,td{border-bottom:1px solid #eceae4;padding:6px 8px;text-align:left;vertical-align:top}th{background:#f6f6f3;font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
pre{white-space:pre-wrap;word-break:break-word;font-size:12px;border-radius:8px;padding:10px;margin:4px 0 8px;max-height:380px;overflow:auto}
pre.sm{max-height:200px}pre.prompt{background:#f5f5f2;border:1px solid #e7e5dc}pre.resp{background:#eef6ef;border:1px solid #d6e9d8}
.lab{font-weight:600;font-size:12px;color:#52514e;margin-top:8px}
.utt{background:#fbfbfa;border-left:3px solid #c7c5bd;padding:6px 10px;font-size:13px;margin:4px 0}
.ans{background:#fff;border:1px solid #e4e3de;border-radius:8px;padding:8px 10px;font-size:12.5px}
mark{padding:0 2px;border-radius:3px}.mt{background:#ffe58a}.ma{background:#bfe0ff}.mc{background:#c9f2cf}.mv{background:#f6cdf2}
.chip{display:inline-block;border-radius:10px;padding:0 8px 0 6px;font-size:12px;font-weight:600;border:1px solid #e4e3de;background:#fff;white-space:nowrap}
.chip::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--c);margin-right:5px}
.cls{display:inline-block;border-radius:6px;padding:0 6px;font-size:12px;background:#e8eefc;color:#1c3f7a;font-weight:600}.cls.none{background:#f0efec;color:#7a7974}
.src{color:#7a7974;font-size:11.5px}.okm{color:#0c7a0c}.ngm{color:#c02b2b}
.answer{background:#eef3ff;border-radius:10px;padding:12px 16px;margin:8px 0;font-size:14.5px}
table.sumt td{vertical-align:middle}table.dist td,table.dist th{text-align:center}table.dist tr.truth td{background:#fffbea}tr.hl td{background:#f4f7ff}
.mini{width:90px;height:8px;background:#f0efec;border-radius:4px;display:inline-block;vertical-align:middle;margin-right:6px;overflow:hidden}.mini span{display:block;height:8px;background:#2a78d6;border-radius:4px}.mini.prev span{background:#a9a8a1}tr.prev td{color:#52514e;background:#fafaf8}
.faq{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}.faq div{background:#f6f6f3;border-radius:10px;padding:10px 14px;font-size:13px}
.storyhead{display:grid;grid-template-columns:1fr 1.4fr;gap:16px;background:#fff7d6;border-radius:10px;padding:12px 16px}.big{font-size:18px;font-weight:700}
.step{display:grid;grid-template-columns:42px 1fr;gap:10px;margin:14px 0;border-bottom:1px dashed #d8d6cf;padding-bottom:8px}
.sn{font-size:24px;font-weight:700;color:#2a78d6}.sb h3{margin-top:2px}
.next{background:#eef3ff;border-radius:8px;padding:6px 10px;font-size:13px;margin:6px 0}
table.mtab th{white-space:nowrap}table.mtab td.truth,table.mtab th.truth{background:#fffbea}
.case{border:1px solid #e4e3de;border-radius:10px;padding:10px 12px;margin:8px 0;background:#fff}.case-h{font-size:13px;margin-bottom:6px}
.filters button{margin:0 6px 8px 0;padding:4px 12px;border:1px solid #cfcdc6;background:#fff;border-radius:14px;cursor:pointer}.filters button.on{background:#14181f;color:#fff}
details.card{border:1px solid #e4e3de;border-radius:10px;margin:6px 0;background:#fff;padding:6px 12px}details.card summary{cursor:pointer}
.q{font-weight:600}.bd{display:inline-block;font-size:11.5px;background:#f3f3f0;border-radius:8px;padding:0 6px;margin-left:4px;color:#52514e}
"""

JS = """
function fit(c,btn){document.querySelectorAll('#itm .filters button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
 document.querySelectorAll('details.card').forEach(r=>{var s=c==='all'||r.classList.contains(c)||(c==='o2polng'&&!r.classList.contains('o2pol'));r.style.display=s?'':'none'});}
function fcat(c,btn){document.querySelectorAll('#cls .filters button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
 document.querySelectorAll('tr.cl').forEach(r=>{r.style.display=(c==='all'||r.dataset.cats.split(' ').includes(c))?'':'none'});}
"""

TEMPLATE = """<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>FitTwin 파일럿 — {NP} 같은 추출기로 맞대기</title><style>{css}</style></head><body>
<header>{links}<h1>FitTwin 파일럿 — {NP} 트윈이 {NQ}의 판단 근거를 빌려 {NP}의 실제 답을 재현하는가</h1>
<p>트윈 재료: {train_desc} · 시험: {test_desc} {n}개 · 브랜드 정보는 쓰지 않음</p></header>
<div class='warn'>로컬 전용 — 원문이 들어 있습니다. 공유·업로드하지 마세요.</div>
<nav><a href='#sum'>1. 한눈에</a><a href='#story'>2. 한 문항으로 따라가기</a><a href='#itm'>3. 문항별 맞대기</a><a href='#cod'>4. 코딩 사례</a><a href='#cls'>5. 공유 클래스</a><a href='#lim'>6. 한계</a></nav>

<section id='sum'><h2>1. 한눈에 — 트윈 답을 실제 답과 칸끼리 맞대 보니</h2>
<div class='answer'>{n}문항에서 <b>찬반</b>이 실제 {NP} 답과 같았던 비율: O2({NQ} 빌림) <b>{O2_pol}</b> · O1(본인만) {O1_pol} · B1(발췌) {B1_pol} · B0(소개만) {B0_pol}.<br>
<b>특징 A</b>가 같은 클래스였던 비율: O2 <b>{O2_A}</b> · O1 {O1_A} · B1 {B1_A} · B0 {B0_A}.</div>
{sum_table}
{diag}
<div class='faq'>
<div><b>어떻게 쟀나요?</b><br>{NP}의 실제 Holdout 발언과 트윈의 답을 <b>같은 추출 프롬프트</b>로 각각 입장 상자로 나눈 뒤, 실제 답의 주 입장과 대상이 가장 가까운 트윈 입장끼리 칸을 비교합니다. 찬반은 같은 말인지, A·C는 <b>같은 클래스</b>인지(꼬리표 글자가 달라도 같은 묶음이면 맞음), V는 Schwartz 칸이 하나라도 겹치는지 봅니다.</div>
<div><b>C·V의 문항 수가 왜 적나요?</b><br>실제 답에 그 칸이 있어야 비교할 수 있습니다. {NP}이(가) 결과나 가치를 말하지 않은 문항은 그 칸에서 빠집니다. 그래서 C·V는 문항 수가 작아 흔들림이 큽니다.</div>
<div><b>O2는 언제 빌리나요?</b><br>질문 대상이 {NP} 본인 기록에 아주 가깝게 있으면(이미 아는 대상) 빌리지 않고 O1과 같은 근거로 답합니다. 이번 {n}문항 중 빌린 문항은 {borrow_n}개입니다 ({modes}). {NP}–{NQ} 사람 유사도는 {psim}({plevel})입니다.</div></div></section>

<section id='story'><h2>2. 한 문항으로 따라가기</h2>
<p class='note'>①~⑤는 이번 실행에서 LLM에 실제로 보낸 글과 받은 답입니다(캐시에서 그대로 꺼냄). 같은 문항 하나가 만들어지고, 트윈이 답하고, 칸끼리 맞대지는 순서입니다. 색 표시: <mark class='mt'>대상·찬반</mark> <mark class='ma'>A 특징</mark> <mark class='mc'>C 결과</mark> <mark class='mv'>V 가치</mark></p>
{story}</section>

<section id='itm'><h2>3. 문항별 맞대기 — {n}문항 (누르면 펼침)</h2>
<div class='filters'><button class='on' onclick="fit('all',this)">전체</button><button onclick="fit('borrow',this)">O2가 빌린 문항</button><button onclick="fit('o2pol',this)">O2 찬반 맞음</button><button onclick="fit('o2polng',this)">O2 찬반 틀림</button><button onclick="fit('o2A',this)">O2 특징 A 맞음</button></div>
{cards}</section>

<section id='cod'><h2>4. 코딩 사례 — 원문에서 찬반·A·C·V가 어떻게 잡혔나</h2>{cstat}
<p>색 표시: <mark class='mt'>대상·찬반 구절</mark> <mark class='ma'>A 특징</mark> <mark class='mc'>C 결과</mark> <mark class='mv'>V 가치</mark></p>{cases}</section>

<section id='cls'><h2>5. 공유 클래스 — 두 사람이 모두 쓴 꼬리표 묶음 {n_shared}개, 범주별</h2>
<p class='note'>칸의 숫자 = 그 클래스를 쓴 입장 상자가 어느 범주(대상의 종류)에서 나왔나. 전체 상자: {box_cat}.
<b>범주를 나눠야 하나?</b> 지금은 범주와 상관없이 같은 뜻이면 한 클래스로 묶습니다. '가격 대비 좋다'처럼 범주를 넘나드는 인식을 빌리는 것이 설계 의도라 클래스는 나누지 않는 쪽을 권합니다. 이번 두 사람은 모두 뷰티 유튜버라 상자 대부분이 뷰티이고, 여러 범주에 걸친 공유 클래스는 {multi}개입니다. 다른 분야 유튜버가 들어오면 범주별로 따로 볼 필요가 생깁니다.</p>
<div class='filters'>{cat_btn}</div>
<table><tr><th>칸</th><th>클래스</th>{cat_heads}<th>묶인 표현</th></tr>{cls_rows}</table></section>

<section id='lim'><h2>6. 한계</h2><ul>
<li><b>질문:</b> {qnote}</li>
<li><b>정답도 LLM 추출입니다.</b> 사람이 확인한 정답지가 아니므로 숫자는 '추출기 기준 일치'입니다. 평가 1(사람 블라인드 코딩)로 추출기 자체의 정확도를 따로 재야 합니다.</li>
<li><b>꼬리표가 거의 묶이지 않았습니다</b>(묶기 문턱 τ = {tau}). 같은 뜻을 다른 말로 적으면 다른 클래스가 되어 A·C 일치가 실제보다 낮게 나옵니다.</li>
<li><b>사람이 두 명</b>이라 빌려 줄 사람이 {NQ}뿐입니다. '지어낸 일화'는 본인 Train 일화와의 임베딩 유사도로 판정해 느슨합니다.</li>
<li><b>자동 자막</b> 인식 오류가 큰 원문은 실제 답의 추출 자체가 흔들립니다.</li></ul></section>
<script>{js}</script></body></html>"""


if __name__ == "__main__":
    main()
