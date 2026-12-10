#!/usr/bin/env python3
"""흐름 HTML(docs/FitTwin_흐름_인터랙티브.html)에 '실제 출력 예시'를 붙인 로컬 전용 판을 만든다 (12/07).

.venv-st/bin/python experiments/fittwin/flow_examples.py --run as5

- 발화 하나(기본: P08 의 hqWWu8nfi9E_020, A·C·V 사슬이 모두 붙은 의견)를 1–9 단계에서 따라간다.
- LLM 단계(추출 · A 귀납 · A 배정 · 검증)는 캐시(experiments/.cache)에 남은 실제 호출의 프롬프트와 응답 원문을 보여 준다.
- 결과 파일에는 자막 원문이 들어 있다 → run 폴더(.gitignore)에만 쓴다. docs 원본은 고치지 않는다.
- 실명 목록(data/influencers/real_names.json)에 있는 이름은 '[실명 가림]'으로 바꾼다. API 를 부르지 않는다.
출력: runs/fittwin/<run>/FitTwin_흐름_실제예시.html (있으면 멈춤, --force)
"""
import argparse, csv, html, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ftcommon import run_dir  # noqa: E402

CACHE = os.path.join(ROOT, "experiments", ".cache")
SRC = os.path.join(ROOT, "docs", "FitTwin_흐름_인터랙티브.html")
CLIP = 9000                                                                         # 블록 하나의 최대 글자 수


def J(x):
    return json.dumps(x, ensure_ascii=False, indent=1)


def clip(s, n=CLIP):
    """앞 · 뒤를 남기고 가운데를 줄인다 (프롬프트 끝의 실제 발화가 보이도록)."""
    if len(s) <= n:
        return s
    h = n * 2 // 3
    return s[:h] + f"\n\n… (가운데 {len(s) - n:,}자 줄임) …\n\n" + s[-(n - h):]


def find_cache(sys_prefix, needle, day=None, last=False):
    """시스템 프롬프트 앞부분과 사용자 내용 속 낱말로 캐시 호출 하나를 찾는다 (가장 이른 것, last=True 면 가장 늦은 것)."""
    hits = []
    for f in os.listdir(CACHE):
        try:
            x = json.load(open(os.path.join(CACHE, f), encoding="utf-8"))
        except Exception:
            continue
        ms = (x.get("body") or {}).get("messages") or []
        s = next((m["content"] for m in ms if m["role"] == "system"), "") or ""
        u = "\n".join(m["content"] for m in ms if m["role"] == "user")
        ts = (x.get("meta") or {}).get("ts", "")
        if s.startswith(sys_prefix) and needle in u and (not day or ts.startswith(day)):
            hits.append((ts, x))
    if not hits:
        return None
    hits.sort(key=lambda h: h[0])
    return hits[-1 if last else 0][1]


def call_blocks(x, what):
    """캐시 호출 하나 → 프롬프트(system · user) · 응답 블록."""
    if not x:
        return [dict(t=f"{what}: 캐시에서 호출을 찾지 못함", k="note", c="")]
    ms = x["body"]["messages"]
    m = x.get("meta") or {}
    info = f"모델 {m.get('model')} · 입력 {m.get('tokens_in')} 토큰 · 출력 {m.get('tokens_out')} 토큰 · {m.get('ts', '')[:16]} · 온도 {x['body'].get('temperature', '기본')}"
    out = [dict(t=f"{what} — 프롬프트 (system)", k="prompt", c=next((mm["content"] for mm in ms if mm["role"] == "system"), ""), n=info)]
    out.append(dict(t=f"{what} — 프롬프트 (user)", k="prompt", c="\n\n".join(mm["content"] for mm in ms if mm["role"] == "user")))
    out.append(dict(t=f"{what} — LLM 응답 원문", k="resp", c=x.get("text", "")))
    return out


def md_excerpt(path, n=45, grep=None):
    if not os.path.exists(path):
        return "(파일 없음)"
    L = open(path, encoding="utf-8").read().splitlines()
    if grep:
        keep = [i for i, l in enumerate(L) if any(g in l for g in grep)]
        L = L[:8] + ["…"] + [L[i] for i in keep[:n]]
    return "\n".join(L[:n + 10])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="as5")
    ap.add_argument("--utt", default="hqWWu8nfi9E_020")
    ap.add_argument("--box", default="ST-02463")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = run_dir(a.run)
    out = os.path.join(d, "FitTwin_흐름_실제예시.html")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"이미 있음 (덮어쓰지 않음, --force): {out}")
    vid = a.utt.rsplit("_", 1)[0]
    g = json.load(open(os.path.join(d, "graph.json"), encoding="utf-8"))
    box = next(b for b in g["boxes"] if b["id"] == a.box)
    op = next(o for o in box["opinions"] if o.get("C_cat") and o.get("V"))
    TAG, CTAG, ACAT, CCAT, DOM = op["tag"], op["C_tag"], op["cat"], op["C_cat"], box["domain"]
    EX = {}

    # 1 자료 수집
    v = json.load(open(os.path.join(ROOT, "data", "influencers_raw", "videos", f"{vid}.json"), encoding="utf-8"))
    keep = {k: v[k] for k in ["video_id", "person", "sheet", "upload_date", "title", "duration_sec", "view_count", "like_count",
                              "comment_count", "sponsor_check", "subtitle"] if k in v}
    keep["segments (앞 4개 · [시작초, 끝초, 글])"] = v.get("segments", [])[:4]
    keep["description"] = "(설명란 전문: 연락처 · 링크가 있어 여기서는 뺌)"
    EX["1"] = [dict(t=f"data/influencers_raw/videos/{vid}.json (영상 한 편)", k="json", c=J(keep),
                    n="영상마다 이 파일 하나. 채널명 · 채널 ID 는 여기서 뺐다.")]

    # 2 말뭉치
    utt = next(json.loads(l) for l in open(os.path.join(ROOT, "data", "influencers", "utterances.jsonl"), encoding="utf-8") if a.utt in l)
    EX["2"] = [dict(t="data/influencers/utterances.jsonl (발화 한 줄)", k="json", c=J(utt),
                    n="자막 구간을 20–60초 덩어리로 묶은 것 (chunk). 자동 자막이라 '컬라' 처럼 틀린 말이 섞여 있다.")]

    # 3 표본
    sp = os.path.join(ROOT, "data", "influencers", "as5", "utterances.jsonl")
    cnt = {}
    for l in open(sp, encoding="utf-8"):
        u = json.loads(l)
        cnt.setdefault(u["person"], {}).setdefault(u.get("split", "?"), 0)
        cnt[u["person"]][u.get("split", "?")] += 1
    EX["3"] = [dict(t="data/influencers/as5/utterances.jsonl — 사람 · 구간별 발화 수", k="json", c=J(cnt)),
               dict(t="같은 발화 (표본에 들어간 모습)", k="json", c=J(next(json.loads(l) for l in open(sp, encoding="utf-8") if a.utt in l)))]

    # 4 추출
    ext = next(json.loads(l) for l in open(os.path.join(d, "extract.jsonl"), encoding="utf-8") if a.utt in l)
    x = find_cache("너는 소비자 발화에서 수단", utt["text"][:25])
    tags = json.load(open(os.path.join(d, "tags.json"), encoding="utf-8"))
    EX["4"] = call_blocks(x, "추출 호출") + [
        dict(t="extract.jsonl 에 저장된 레코드 (응답을 고치고 원문 복사 검사한 뒤)", k="json", c=J(ext),
             n="phrase 가 원문에 없으면 가장 가까운 조각으로 고치고 grounded 를 붙인다. setting = 맥락 없음 · 한 번에 묻기."),
        dict(t="tags.json — 이 사슬의 꼬리표 (값 = 전체 말뭉치 등장 횟수)", k="json",
             c=J({"A": {TAG: tags["A"].get(TAG)}, "C": {CTAG: tags["C"].get(CTAG)}, "V 목록": list(tags["V"])}))]

    # 5a A 코드북 귀납
    cb = json.load(open(os.path.join(d, "codebook.json"), encoding="utf-8"))
    dd = cb["domains"][DOM]
    cats = dd["categories"] if isinstance(dd, dict) else dd
    ini = find_cache("너는 소비자 연구의 코드북을 만드는 연구자다. 수단–목적 사슬에서 특징", "아래는 여러 사람의 발화에서 뽑은 특징(A) 꼬리표다", day="2026-12-06", last=True)
    upd = find_cache("너는 소비자 연구의 코드북을 만드는 연구자다. 수단–목적 사슬에서 특징", f"도메인: {DOM}\n[지금 범주 목록]", day="2026-12-06", last=True)
    rev = find_cache("너는 소비자 연구의 코드북을 만드는 연구자다. 수단–목적 사슬에서 특징", f"도메인: {DOM}\n[최종 후보 범주 목록]", day="2026-12-06", last=True)
    EX["5a"] = [dict(t=f"codebook.json — {DOM} 범주 목록 (최종, 후보 {cb.get('trial')} 선택)", k="json",
                     c=J([{k: c[k] for k in ("id", "name", "plus", "minus")} for c in cats])),
                dict(t=f"이 발화의 범주 {ACAT}", k="json", c=J(next(c for c in cats if c["id"] == ACAT)))]
    EX["5a"] += call_blocks(ini, "① 초기 (첫 200개 꼬리표로 범주 만들기)") + call_blocks(upd, "② 갱신 (다음 200개로 합치기 · 고치기 · 새로)") + \
        call_blocks(rev, "③ 검토 (최종 후보 점검)")
    EX["5a"].append(dict(t="induction.md (귀납 보고서 앞부분)", k="text", c=md_excerpt(os.path.join(d, "induction.md"), 60)))

    # 5b C 코드북
    cc = json.load(open(os.path.join(d, "codebook_c.json"), encoding="utf-8"))
    cdd = cc["domains"]["결과"]
    ccats = cdd["categories"] if isinstance(cdd, dict) else cdd
    EX["5b"] = [dict(t="프롬프트 없음", k="note", c="C 코드북은 Claude 가 대화 안에서 결과 꼬리표를 읽고 직접 만들었다. 고정 프롬프트 · API 호출이 없다 (DeepSeek 는 C 를 만들지 않는다)."),
                dict(t="codebook_c.json — 머리 칸", k="json", c=J({k: cc[k] for k in ("version", "method", "slot", "note") if k in cc})),
                dict(t=f"이 발화의 결과 범주 {CCAT}", k="json", c=J(next(c for c in ccats if c["id"] == CCAT))),
                dict(t="결과 범주 전체 (ID · 이름 · 유형)", k="json", c=J([{k: c.get(k) for k in ("id", "name", "type")} for c in ccats]))]

    # 6a A 배정
    asg = json.load(open(os.path.join(d, "assign.json"), encoding="utf-8"))
    ax = find_cache("너는 코드북에 따라 꼬리표를 분류하는", TAG, day="2026-12-06", last=True)
    EX["6a"] = call_blocks(ax, "배정 호출 (꼬리표 25개씩)") + [
        dict(t=f"assign.json — map['{DOM}']['{TAG}']", k="json", c=J(asg["map"].get(DOM, {}).get(TAG))),
        dict(t="assign.json — 머리 칸", k="json", c=J({k: asg[k] for k in asg if k != "map"}))]

    # 6b C 배정
    mc = json.load(open(os.path.join(d, "manual_c.json"), encoding="utf-8"))
    mmap = mc.get("map", {})
    ent = mmap.get(CTAG) if CTAG in mmap else next((v2.get(CTAG) for v2 in mmap.values() if isinstance(v2, dict) and CTAG in v2), None)
    EX["6b"] = [dict(t="프롬프트 없음", k="note", c="C 배정도 Claude 가 직접 적었다 (꼬리표마다 C-xx+ · C-xx− · 없음). assign.py --slot C --manual 은 그 표를 읽어 assign_c.json 으로 바꾸기만 한다."),
                dict(t=f"manual_c.json — '{CTAG}'", k="json", c=J({"assigned_by": mc.get("assigned_by"), CTAG: ent}))]

    # 7 검증
    lx = find_cache("너는 소비자 연구의 코딩 검토자다", "컬러배색")
    EX["7"] = call_blocks(lx, "판정 호출 (문항 = 배정 범주 vs 같은 묶음의 다른 범주)") + [
        dict(t="label_acc.md (결과)", k="text", c=md_excerpt(os.path.join(d, "label_acc.md"), 40))]

    # 8 관계도
    EX["8"] = [dict(t=f"graph.json — 입장 상자 {a.box}", k="json", c=J(box),
                    n="한 발화의 입장 하나 = 상자 하나. 의견 안에 A 범주(cat · dir) · 결과(C_tag · C_cat) · 가치 V 가 사슬로 붙는다."),
               dict(t="check.md (공리 검사)", k="text", c=md_excerpt(os.path.join(d, "check.md"), 50))]

    # 9 HVM
    hv = os.path.join(d, "hvm", f"hvm_{box['holder']}.md")
    EX["9"] = [dict(t=f"hvm/hvm_{box['holder']}.md — {CCAT} 가 나오는 줄", k="text", c=md_excerpt(hv, 30, grep=[CCAT, ACAT])),
               dict(t="hvm/hvm.md (전체 지도 앞부분)", k="text", c=md_excerpt(os.path.join(d, "hvm", "hvm.md"), 50))]

    # 10 · 11 Layer: 실제 값
    sim = list(csv.DictReader(open(os.path.join(d, "sim_t6.csv"), encoding="utf-8-sig")))
    EX["10"] = [dict(t="params_t6.json (Dev 로 고른 값)", k="json", c=open(os.path.join(d, "params_t6.json"), encoding="utf-8").read())]
    EX["11"] = [dict(t="sim_t6.csv — Layer 1 실제 값 (S_C · S_V · Sim)", k="text",
                     c="\n".join(f"{r['P']}–{r['Q']}  S_C {r.get('S_C (v3)')}  S_V {r['S_V']}  Sim {r['Sim']}" for r in sim if r.get("S_C (v3)")),
                     n="S_C = 두 사람의 결과(C) 범주 언급 횟수 벡터의 코사인 (방향 · 감성 무시, 분야 무관). S_V = 가치 언급 분포의 코사인. "
                       "Sim = max(λ, √(max(ε,S_C)·max(ε,S_V))). 계산기의 Q1 · Q2 값은 예시이고 이것이 실제 값이다.")]

    # 실명 가림
    names = set()
    rp = os.path.join(ROOT, "data", "influencers", "real_names.json")
    if os.path.exists(rp):
        def walk(z):
            if isinstance(z, str) and len(z) >= 2:
                names.add(z)
            elif isinstance(z, dict):
                [walk(w) for w in list(z) + list(z.values())]
            elif isinstance(z, list):
                [walk(w) for w in z]
        walk(json.load(open(rp, encoding="utf-8")))
    for blocks in EX.values():
        for b in blocks:
            for nm in sorted(names, key=len, reverse=True):
                b["c"] = b["c"].replace(nm, "[실명 가림]")
            b["c"] = clip(b["c"])

    src = open(SRC, encoding="utf-8").read()
    css = """<style>
.ex{margin-top:18px;border-top:2px solid var(--rule,#ddd);padding-top:12px}
.ex h4{margin:0 0 6px;font-size:16px}
.ex details{margin:6px 0;border:1px solid var(--rule,#ddd);border-radius:6px;padding:4px 8px;background:rgba(127,127,127,.04)}
.ex summary{cursor:pointer;font-weight:600;font-size:14px}
.ex details.prompt summary::before{content:"프롬프트 ";color:#8a4b00}
.ex details.resp summary::before{content:"응답 ";color:#005f8a}
.ex pre{white-space:pre-wrap;word-break:break-word;max-height:420px;overflow:auto;font-size:12px;line-height:1.45;margin:6px 0}
.ex .nt{font-size:12.5px;opacity:.8;margin:4px 0}
.localwarn{background:#fff3cd;color:#5c4400;padding:8px 12px;font-size:14px;text-align:center}
</style>"""
    js = """<script>
const EX=__EX__;
const _esc=s=>String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function addEx(){const p=document.querySelector("#panel");if(!p||p.querySelector(".ex"))return;
  const h=p.querySelector("h3");const id=h?h.textContent.split(".")[0].trim():"";const L=EX[id];if(!L)return;
  const x=`<section class="ex"><h4>실제 출력 예시 (run __RUN__ · 발화 __UTT__)</h4>`+L.map((b,i)=>`<details class="${b.k}"${i===0?" open":""}><summary>${_esc(b.t)}</summary>${b.n?`<p class="nt">${_esc(b.n)}</p>`:""}${b.c?`<pre>${_esc(b.c)}</pre>`:""}</details>`).join("")+`</section>`;
  const m=p.querySelector(".modes");m?m.insertAdjacentHTML("beforebegin",x):p.insertAdjacentHTML("beforeend",x)}
new MutationObserver(addEx).observe(document.querySelector("#panel"),{childList:true});
addEx();
</script>"""
    js = js.replace("__EX__", json.dumps(EX, ensure_ascii=False).replace("</", "<\\/")).replace("__RUN__", a.run).replace("__UTT__", a.utt)
    warn = '<div class="localwarn">로컬 전용 판: 실제 자막 발화와 LLM 프롬프트 원문이 들어 있다. 공유 · 커밋하지 않는다.</div>'
    src = src.replace("</head>", css + "</head>", 1).replace("<body>", "<body>" + warn, 1)
    i = src.rfind("</body>")
    src = src[:i] + js + src[i:]
    open(out, "w", encoding="utf-8").write(src)
    print("→", out, "· 단계", sorted(EX))


if __name__ == "__main__":
    main()
