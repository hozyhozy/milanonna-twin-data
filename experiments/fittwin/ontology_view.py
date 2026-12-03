#!/usr/bin/env python3
"""사람별 판단 근거 온톨로지를 HTML 한 장으로 그린다 (로컬 전용 — 자막 구절이 들어감).

.venv-st/bin/python experiments/fittwin/ontology_view.py --run pilot_p01p02 --data data/influencers/pilot_p01p02

  1. 수단-목적 사슬: A 특징 → C 결과 → V 가치(Schwartz). 띠 굵기 = 상자 수, 띠 색 = 평균 찬반(파랑 지지 · 회색 조건부 · 빨강 거절)
     특징을 누르면 그 특징의 실제 상자(대상·찬반·꼬리표·원문 구절·영상 링크)가 열린다.
  2. 두 사람 비교: 공유 특징 클래스마다 두 사람의 본인 점수 β̂ — 같은 인식(클래스)을 두고 찬반이 같은지 다른지
  3. 가치 프로필: Schwartz 10칸에 대한 (찬반 × 지킴/해침) 합
  4. 표: 그림과 같은 내용을 숫자로
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ftcommon import run_dir, read_json, load_corpus, load_params      # noqa: E402
from profiles import by_person, value_profile, beta_hat, VALUES         # noqa: E402

POL = {"찬성": "지지", "조건부": "조건부", "반대": "거절"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--top-a", type=int, default=16, help="사람마다 그릴 A 특징 수 (상자 많은 순)")
    ap.add_argument("--top-c", type=int, default=12, help="사람마다 그릴 C 결과 수")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = run_dir(a.run)
    persons, utts, _, _ = load_corpus(os.path.abspath(a.data))
    U = {u["utt_id"]: u for u in utts}
    graph, classes = read_json(os.path.join(d, "graph.json")), read_json(os.path.join(d, "classes.json"))
    P = load_params(a.run)
    cls = {c["id"]: c for k in ("A", "C") for c in classes[k]}
    bp = by_person(graph["boxes"])

    def box_view(b):
        u = U.get(b["evidence"][0], {}) if b["evidence"] else {}
        return {"topic": b["topic"], "pol": POL.get(b["polarity"], b["polarity"]), "score": b["score"], "date": b["date"],
                "A": b.get("A_tag"), "C": b.get("C_tag"), "V": ", ".join(b.get("V") or []), "Vw": b.get("V_words"),
                "eff": b.get("V_effect"), "ph": b["phrases"].get("topic") or b["phrases"].get("A") or "",
                "url": f"https://www.youtube.com/watch?v={u.get('video_id', '')}&t={int(u.get('t_start') or 0)}s" if u else ""}

    people = {}
    for p in sorted(bp):
        bs = bp[p]
        na = Counter(b["A"] for b in bs if b["A"])
        nc = Counter(b["C"] for b in bs if b["C"])
        topA = [x for x, _ in na.most_common(a.top_a)]
        topC = [x for x, _ in nc.most_common(a.top_c)]
        vals = [v for v in VALUES if any(v in (b.get("V") or []) for b in bs)]

        def node(cid, col):
            sc = [b["score"] for b in bs if b[col] == cid and b["score"] is not None]
            c = cls[cid]
            return {"id": cid, "label": c["label"], "col": col, "n": len(sc), "mean": float(np.mean(sc)) if sc else 0.0,
                    "shared": c["status"] == "클래스", "members": c["members"][:10],
                    "boxes": [box_view(b) for b in bs if b[col] == cid][:40]}
        nodes = [node(x, "A") for x in topA] + [node(x, "C") for x in topC]
        for v in vals:
            sc = [b["score"] for b in bs if v in (b.get("V") or []) and b["score"] is not None]
            nodes.append({"id": "V:" + v, "label": v, "col": "V", "n": len(sc), "mean": float(np.mean(sc)) if sc else 0.0,
                          "shared": False, "members": [], "boxes": [box_view(b) for b in bs if v in (b.get("V") or [])][:40]})
        shown = {n["id"] for n in nodes}
        link = defaultdict(list)
        for b in bs:
            A, C, Vs, s = b["A"], b["C"], b.get("V") or [], b["score"]
            if s is None:
                continue
            if A in shown and C in shown:
                link[(A, C)].append(s)
            for v in Vs:
                vv = "V:" + v
                if vv not in shown:
                    continue
                if C in shown:
                    link[(C, vv)].append(s / len(Vs))  # 무게 나눔은 아래 n에서 처리
                elif A in shown and not C:
                    link[(A, vv)].append(s / len(Vs))
        links = [{"s": k[0], "t": k[1], "n": len(v), "mean": float(np.mean([x * 1 for x in v]))} for k, v in link.items()]
        cover = sum(na[x] for x in topA) / max(1, sum(na.values()))
        pol = Counter(POL.get(b["polarity"], b["polarity"]) for b in bs)
        vp = value_profile(bs, P["infer_v_weight"])
        people[p] = {"name": persons[p]["pseudonym"], "intro": persons[p]["intro"], "n_box": len(bs), "n_A": len(na), "n_C": len(nc),
                     "cover": cover, "pol": pol, "nodes": nodes, "links": links,
                     "vp": [{"v": v, "x": float(x)} for v, x in zip(VALUES, vp)]}

    # 두 사람 비교: 둘 다 상자가 있는 공유 A 클래스
    ps = sorted(bp)
    bh = {p: beta_hat(bp[p], P["kappa"])[0] for p in ps}
    nA = {p: Counter(b["A"] for b in bp[p] if b["A"]) for p in ps}
    comp = []
    for c in classes["A"]:
        if c["status"] == "클래스" and all(c["id"] in bh[p] for p in ps):
            comp.append({"id": c["id"], "label": c["label"], "members": c["members"][:8],
                         **{f"b_{p}": round(bh[p][c["id"]], 3) for p in ps}, **{f"n_{p}": nA[p][c["id"]] for p in ps}})
    comp.sort(key=lambda r: -sum(r[f"n_{p}"] for p in ps))

    data = {"people": people, "comp": comp, "persons": ps, "kappa": P["kappa"]}
    out = a.out or os.path.join(d, "ontology.html")
    open(out, "w", encoding="utf-8").write(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    print(f"→ {out}")


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>FitTwin 온톨로지 — P01·P02</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--page:#f3f3f0;--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7a7974;
 --grid:#e4e3de;--pos:#2a78d6;--neg:#e34948;--mid:#a9a8a1;--node:#52514e;--series-1:#2a78d6;--series-2:#eb6834}
body{margin:0;font-family:-apple-system,'Apple SD Gothic Neo','Pretendard',sans-serif;font-size:14px;line-height:1.5}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh}
header{padding:20px 28px 8px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--text-secondary);font-size:13px}
.warn{margin:8px 28px;padding:6px 12px;background:#fff3e6;border-radius:8px;color:#7a3b00;font-size:12px}
section{background:var(--surface-1);margin:12px 28px;border-radius:12px;padding:16px 20px;border:1px solid var(--grid)}
h2{font-size:16px;margin:0 0 4px}.note{color:var(--text-secondary);font-size:12.5px;margin:0 0 10px}
.controls{display:flex;gap:8px;align-items:center;margin:6px 0 10px;flex-wrap:wrap}
.controls button{border:1px solid #cfcdc6;background:#fff;border-radius:16px;padding:4px 14px;cursor:pointer;font-size:13px;color:var(--text-primary)}
.controls button.on{background:var(--text-primary);color:#fff;border-color:var(--text-primary)}
.legend{display:flex;gap:14px;align-items:center;font-size:12px;color:var(--text-secondary);flex-wrap:wrap}
.sw{display:inline-block;width:22px;height:8px;border-radius:4px;vertical-align:middle;margin-right:4px}
.grad{width:120px;height:8px;border-radius:4px;background:linear-gradient(90deg,var(--neg),var(--mid),var(--pos));display:inline-block;vertical-align:middle;margin:0 4px}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px}
@media (max-width:1150px){.wrap{grid-template-columns:1fr}#panel{border-left:0;border-top:1px solid var(--grid);padding:10px 0 0;max-height:420px}}
#panel{border-left:1px solid var(--grid);padding-left:14px;max-height:760px;overflow:auto;font-size:12.5px}
#panel h3{font-size:14px;margin:0 0 4px}.bx{border-bottom:1px solid var(--grid);padding:6px 0}.bx .t{font-weight:600}
.pill{display:inline-block;border-radius:9px;padding:0 7px;font-size:11px;font-weight:600;color:var(--text-primary);border:1px solid var(--grid)}
.pill::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px;vertical-align:1px;background:var(--c)}
.q{color:var(--text-secondary)}a{color:#1c5cab}
svg text{fill:var(--text-primary);font-size:12px;paint-order:stroke;stroke:var(--surface-1);stroke-width:3px;stroke-linejoin:round}svg .lbl2{fill:var(--text-muted);font-size:10.5px}
.tip{position:fixed;pointer-events:none;background:#1f1f1d;color:#f0efec;font-size:12px;padding:6px 9px;border-radius:6px;max-width:320px;display:none;z-index:9}
.stats{display:flex;gap:18px;font-size:12.5px;color:var(--text-secondary);margin-bottom:6px;flex-wrap:wrap}.stats b{color:var(--text-primary);font-size:15px}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{border-bottom:1px solid var(--grid);padding:4px 6px;text-align:left;vertical-align:top}th{color:var(--text-secondary);font-weight:600;white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
details summary{cursor:pointer;color:var(--text-secondary);font-size:12.5px}
</style></head><body><div class="viz-root">
<header><h1>FitTwin 판단 근거 온톨로지 — P01 · P02 (파일럿, 사람당 Train 자막 300구간)</h1>
<div class="sub">입장 상자 하나 = 자막에서 뽑은 "무엇을(대상) 어떤 것이라 보고(A) 그래서 무엇이 생기며(C) 왜 중요한지(V)에 대한 찬반". 같은 뜻의 꼬리표를 묶은 것이 클래스, 두 사람이 모두 쓴 클래스가 공유 클래스(◆)입니다.</div></header>
<div class="warn">로컬 전용 — 자막 구절이 들어 있습니다. 공유하지 마세요.</div>

<section><h2>1. 수단-목적 사슬 (A 특징 → C 결과 → V 가치)</h2>
<p class="note">띠 굵기 = 그 연결을 가진 입장 상자 수, 띠 색 = 그 상자들의 평균 찬반. 특징·결과·가치를 누르면 오른쪽에 실제 상자와 자막 구절이 열립니다. 상자 많은 순 상위 특징·결과만 그립니다.</p>
<div class="controls" id="pbtn"></div>
<div class="legend"><span>평균 찬반</span><span>거절 −1</span><span class="grad"></span><span>+1 지지</span><span>· 회색 = 조건부(0)</span><span>◆ 공유 클래스(두 사람 모두 씀)</span></div>
<div class="stats" id="stats"></div>
<div class="wrap"><div id="sankey"></div><div id="panel"><p class="q">특징·결과·가치를 누르면 여기에 실제 입장 상자가 나옵니다.</p></div></div>
</section>

<section><h2>2. 같은 특징을 두 사람은 어떻게 보나 — 공유 특징 클래스별 본인 점수 β̂</h2>
<p class="note">FitTwin은 다른 사람에게서 '어떤 특징의 물건인가'라는 인식(클래스)만 빌리고 찬반은 본인 점수 β̂로 정합니다. 점이 멀수록 같은 특징을 두고 두 사람의 찬반이 다릅니다. β̂ = (n·평균 + κ·본인 평균)/(n + κ), κ = <span id="kap"></span>. 점 크기 = 상자 수.</p>
<div class="legend" id="clegend"></div><div id="comp"></div>
<details><summary>표로 보기</summary><table id="ctable"></table></details></section>

<section><h2>3. 가치 프로필 (Schwartz 10칸)</h2>
<p class="note">상자마다 (찬반 × 그 대상이 가치를 지키나(+)/해치나(−))를 더한 값. 오른쪽(+)이면 그 가치를 지키는 것을 좋아하거나 해치는 것을 싫어한다는 뜻입니다. 추론된 가치는 0.5배로 셉니다.</p>
<div class="grid2" id="vp"></div></section>

<section><h2>4. 표로 보기 — 사람별 상위 특징</h2><div class="grid2" id="tables"></div></section>
<div class="tip" id="tip"></div>
<script>
const D=__DATA__;
const css=k=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(k).trim();
function lerp(a,b,t){const pa=[1,3,5].map(i=>parseInt(a.substr(i,2),16)),pb=[1,3,5].map(i=>parseInt(b.substr(i,2),16));return'#'+pa.map((x,i)=>Math.round(x+(pb[i]-x)*t).toString(16).padStart(2,'0')).join('')}
function polColor(m){const neg=css('--neg'),mid=css('--mid'),pos=css('--pos');m=Math.max(-1,Math.min(1,m));return m<0?lerp(mid,neg,-m):lerp(mid,pos,m)}
const polWord=m=>m>=0.25?'지지 쪽':m<=-0.25?'거절 쪽':'조건부·섞임';
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const tip=document.getElementById('tip');
function showTip(e,h){tip.innerHTML=h;tip.style.display='block';tip.style.left=Math.min(e.clientX+14,innerWidth-330)+'px';tip.style.top=(e.clientY+12)+'px'}
function hideTip(){tip.style.display='none'}
const NS='http://www.w3.org/2000/svg';
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}

let cur=D.persons[0];
const pb=document.getElementById('pbtn');
D.persons.forEach(p=>{const b=document.createElement('button');b.textContent=p+' · '+D.people[p].name;b.onclick=()=>{cur=p;draw()};b.dataset.p=p;pb.appendChild(b)});

function draw(){
 document.querySelectorAll('#pbtn button').forEach(b=>b.classList.toggle('on',b.dataset.p===cur));
 const P=D.people[cur];
 document.getElementById('stats').innerHTML=`<span>입장 상자 <b>${P.n_box}</b></span><span>특징 묶음 <b>${P.n_A}</b> · 결과 묶음 <b>${P.n_C}</b></span><span>그린 상위 특징이 덮는 상자 <b>${Math.round(P.cover*100)}%</b></span><span>찬반: 지지 <b>${P.pol['지지']||0}</b> · 조건부 <b>${P.pol['조건부']||0}</b> · 거절 <b>${P.pol['거절']||0}</b></span>`;
 const W=Math.max(620,document.getElementById('sankey').clientWidth),H=720,pad=8,cols={A:0,C:1,V:2},colX=[200,W*0.52,W-150],nw=12;
 const host=document.getElementById('sankey');host.innerHTML='';
 const svg=el('svg',{width:W,height:H,viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':cur+' 수단-목적 사슬'},host);
 ['A 특징 — 어떤 것이라 보나','C 결과 — 나에게 무엇이 생기나','V 가치 — 왜 중요한가'].forEach((t,i)=>{const x=el('text',{x:colX[i]+(i==2?0:(i==0?nw:0)),y:14,'text-anchor':i==0?'end':i==1?'middle':'start','font-weight':600},svg);x.textContent=t;if(i==0)x.setAttribute('x',colX[0]+nw)});
 const byCol={A:[],C:[],V:[]};P.nodes.forEach(n=>byCol[n.col].push(n));
 const pos={};const top=28,avail=H-top-10;
 for(const c of ['A','C','V']){const ns=byCol[c].sort((a,b)=>b.n-a.n);const tot=ns.reduce((s,n)=>s+n.n,0)||1;const gap=6;const scale=(avail-gap*(ns.length-1))/tot;let y=top;
  ns.forEach(n=>{const h=Math.max(3,n.n*scale);pos[n.id]={x:colX[cols[c]],y,h,n,outY:y,inY:y,scale};y+=h+gap})}
 // links
 const lg=el('g',{},svg);
 const L=P.links.filter(l=>pos[l.s]&&pos[l.t]).sort((a,b)=>b.n-a.n);
 L.forEach(l=>{const s=pos[l.s],t=pos[l.t];const ws=l.n*s.scale,wt=l.n*t.scale,w=Math.max(1,Math.min(ws,wt));
  const x0=s.x+nw,x1=t.x,y0=s.outY+w/2,y1=t.inY+w/2;s.outY+=w;t.inY+=w;const mx=(x0+x1)/2;
  const p=el('path',{d:`M${x0},${y0}C${mx},${y0} ${mx},${y1} ${x1},${y1}`,fill:'none',stroke:polColor(l.mean),'stroke-width':w,'stroke-opacity':0.5},lg);
  p.dataset.s=l.s;p.dataset.t=l.t;
  p.addEventListener('mousemove',e=>showTip(e,`<b>${esc(s.n.label)} → ${esc(t.n.label)}</b><br>상자 ${l.n}개 · 평균 찬반 ${l.mean.toFixed(2)} (${polWord(l.mean)})`));
  p.addEventListener('mouseleave',hideTip)});
 // nodes
 Object.values(pos).forEach(q=>{const n=q.n;const g=el('g',{style:'cursor:pointer'},svg);
  el('rect',{x:q.x,y:q.y,width:nw,height:q.h,rx:3,fill:polColor(n.mean),stroke:'#fcfcfb','stroke-width':1},g);
  const right=n.col==='A'?false:true;const tx=el('text',{x:n.col==='A'?q.x-6:q.x+nw+6,y:q.y+q.h/2+4,'text-anchor':n.col==='A'?'end':'start'},g);
  tx.textContent=(n.shared?'◆ ':'')+n.label+'  '+n.n;
  // hit target bigger than mark
  el('rect',{x:n.col==='A'?q.x-180:q.x-4,y:q.y-2,width:n.col==='A'?180+nw+4:nw+170,height:Math.max(q.h+4,14),fill:'transparent'},g);
  g.addEventListener('mousemove',e=>showTip(e,`<b>${n.shared?'◆ ':''}${esc(n.label)}</b> (${n.col})<br>상자 ${n.n}개 · 평균 찬반 ${n.mean.toFixed(2)} (${polWord(n.mean)})${n.members.length?'<br>묶인 표현: '+esc(n.members.slice(0,6).join(' · ')):''}`));
  g.addEventListener('mouseleave',hideTip);
  g.addEventListener('click',()=>{lg.querySelectorAll('path').forEach(p=>p.setAttribute('stroke-opacity',(p.dataset.s===n.id||p.dataset.t===n.id)?0.85:0.08));panel(n)})});
 svg.addEventListener('dblclick',()=>lg.querySelectorAll('path').forEach(p=>p.setAttribute('stroke-opacity',0.5)));
}
function panel(n){
 const h=[`<h3>${n.shared?'◆ ':''}${esc(n.label)} <span class="q">(${n.col} · 상자 ${n.n} · 평균 ${n.mean.toFixed(2)})</span></h3>`];
 if(n.members.length)h.push(`<div class="q">묶인 표현: ${esc(n.members.join(' · '))}</div>`);
 h.push('<div class="q" style="margin:4px 0">빈 곳을 두 번 누르면 띠 강조가 풀립니다.</div>');
 n.boxes.forEach(b=>h.push(`<div class="bx"><span class="pill" style="--c:${polColor(b.score??0)}">${esc(b.pol)}</span> <span class="t">${esc(b.topic)}</span> <span class="q">${esc(b.date)}</span>
 <div>A: ${esc(b.A||'—')} · C: ${esc(b.C||'—')} · V: ${esc(b.V||'—')}${b.eff?' ('+esc(b.eff)+')':''}</div>
 <div class="q">“${esc(b.ph)}” ${b.url?`<a href="${esc(b.url)}" target="_blank">영상</a>`:''}</div></div>`));
 document.getElementById('panel').innerHTML=h.join('');
}

// 2. comparison dumbbell
function drawComp(){
 const ps=D.persons,c1=css('--series-1'),c2=css('--series-2');document.getElementById('kap').textContent=D.kappa;
 document.getElementById('clegend').innerHTML=ps.map((p,i)=>`<span><span class="sw" style="background:${i?c2:c1};width:10px;height:10px;border-radius:50%"></span>${p} · ${esc(D.people[p].name)}</span>`).join('');
 const R=D.comp,rowH=22,W=Math.max(700,document.getElementById('comp').clientWidth),L=230,Rm=60,H=R.length*rowH+40;
 const x=v=>L+(v+1)/2*(W-L-Rm);const host=document.getElementById('comp');host.innerHTML='';
 const svg=el('svg',{width:W,height:H,role:'img','aria-label':'공유 특징별 두 사람의 β̂'},host);
 [-1,-0.5,0,0.5,1].forEach(v=>{el('line',{x1:x(v),x2:x(v),y1:18,y2:H-14,stroke:v===0?'#b9b8b2':'#e4e3de','stroke-width':v===0?1.5:1},svg);const t=el('text',{x:x(v),y:12,'text-anchor':'middle',class:'lbl2'},svg);t.textContent=v===-1?'−1 거절':v===1?'+1 지지':v});
 const mx=Math.max(...R.flatMap(r=>ps.map(p=>r['n_'+p])),1);
 R.forEach((r,i)=>{const y=30+i*rowH;const t=el('text',{x:L-10,y:y+4,'text-anchor':'end'},svg);t.textContent=r.label;
  const a=r['b_'+ps[0]],b=r['b_'+ps[1]];el('line',{x1:x(a),x2:x(b),y1:y,y2:y,stroke:'#b9b8b2','stroke-width':2},svg);
  ps.forEach((p,j)=>{const v=r['b_'+p],n=r['n_'+p];const cc=el('circle',{cx:x(v),cy:y,r:4+5*Math.sqrt(n/mx),fill:j?c2:c1,stroke:'#fcfcfb','stroke-width':2},svg);
   cc.addEventListener('mousemove',e=>showTip(e,`<b>${esc(r.label)}</b> · ${p}<br>β̂ ${v.toFixed(2)} · 상자 ${n}개<br>묶인 표현: ${esc(r.members.join(' · '))}`));cc.addEventListener('mouseleave',hideTip)});
  if(i===0){ps.forEach((p,j)=>{const v=r['b_'+p];const lt=el('text',{x:x(v),y:y-9,'text-anchor':'middle',class:'lbl2'},svg);lt.textContent=p})}
  const dd=el('text',{x:W-Rm+8,y:y+4,class:'lbl2'},svg);dd.textContent='차 '+Math.abs(a-b).toFixed(2)});
 document.getElementById('ctable').innerHTML='<tr><th>공유 특징</th>'+ps.map(p=>`<th>${p} β̂</th><th>${p} 상자</th>`).join('')+'<th>묶인 표현</th></tr>'+R.map(r=>`<tr><td>${esc(r.label)}</td>${ps.map(p=>`<td class="num">${r['b_'+p].toFixed(2)}</td><td class="num">${r['n_'+p]}</td>`).join('')}<td>${esc(r.members.join(' · '))}</td></tr>`).join('');
}

// 3. value profile
function drawVP(){
 const host=document.getElementById('vp');host.innerHTML='';
 const mx=Math.max(...D.persons.flatMap(p=>D.people[p].vp.map(d=>Math.abs(d.x))),1e-6);
 D.persons.forEach(p=>{const div=document.createElement('div');div.innerHTML=`<div style="font-weight:600;margin-bottom:4px">${p} · ${esc(D.people[p].name)}</div>`;host.appendChild(div);
  const W=Math.max(320,div.clientWidth||420),rowH=22,L=90,H=D.people[p].vp.length*rowH+20,c=L+(W-L)/2,half=(W-L)/2-30;
  const svg=el('svg',{width:W,height:H,role:'img','aria-label':p+' 가치 프로필'},div);
  el('line',{x1:c,x2:c,y1:4,y2:H-4,stroke:'#b9b8b2','stroke-width':1.5},svg);
  D.people[p].vp.forEach((d,i)=>{const y=10+i*rowH;const t=el('text',{x:L-8,y:y+10,'text-anchor':'end'},svg);t.textContent=d.v;
   const w=Math.abs(d.x)/mx*half;const r=el('rect',{x:d.x>=0?c:c-w,y:y+2,width:Math.max(w,1),height:12,rx:3,fill:d.x>=0?css('--pos'):css('--neg')},svg);
   r.addEventListener('mousemove',e=>showTip(e,`<b>${p} · ${esc(d.v)}</b><br>${d.x.toFixed(2)}`));r.addEventListener('mouseleave',hideTip);
   const vt=el('text',{x:d.x>=0?c+w+4:c-w-4,y:y+12,'text-anchor':d.x>=0?'start':'end',class:'lbl2'},svg);vt.textContent=d.x.toFixed(1)})});
}

// 4. tables
function drawTables(){
 document.getElementById('tables').innerHTML=D.persons.map(p=>{const P=D.people[p];const rows=P.nodes.filter(n=>n.col==='A').sort((a,b)=>b.n-a.n);
  return `<div><div style="font-weight:600">${p} · ${esc(P.name)} — 상위 특징 ${rows.length}개</div><table><tr><th>특징 (A 클래스)</th><th>상자</th><th>평균 찬반</th><th>공유</th><th>대상 예</th></tr>${rows.map(n=>`<tr><td>${esc(n.label)}</td><td class="num">${n.n}</td><td class="num">${n.mean.toFixed(2)}</td><td>${n.shared?'◆':''}</td><td>${esc([...new Set(n.boxes.map(b=>b.topic))].slice(0,3).join(' · '))}</td></tr>`).join('')}</table></div>`}).join('');
}
draw();drawComp();drawVP();drawTables();
addEventListener('resize',()=>{draw();drawComp();drawVP()});
</script></div></body></html>"""


if __name__ == "__main__":
    main()
