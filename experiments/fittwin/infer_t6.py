"""T6 처음 보는 대상 추론. eval_t6.py · tune_t6.py 가 불러 쓴다.

질의 = 한 사람(P) × 대상 하나 (대상 이름 · 종류 · 분야). 인터뷰 자료라 브랜드 대신 Holdout 답에 나온 대상을 질의로 쓴다.
용어 (12/04 고정): 분야(뷰티 같은 큰 영역) > 종류(섀도우) > 대상(파스텔 섀도우). 속성 범주(발색·지속력)는 다른 축.

================ v3 설계 (12/04, 조건 O3) — 수단–목적 사슬의 세 칸을 층마다 하나씩 ================
Stage 0  질의 대상을 계층에 놓기: 대상 → 종류 → 분야. 이름 비교에만 임베딩(e5)을 쓴다 (대상 ≥ 0.92, 종류 ≥ 0.90).
Layer 1  사람 유사도 Sim(P,Q) = max(λ, √(max(ε, S_C) · max(ε, S_V)))  — 분야와 상관없는 사람 단위 값
           (12/06: 가중합 0.5·S_C + 0.5·S_V → 가중치 없는 기하평균. 결과·가치가 둘 다 닮아야 높다.
            요소별 하한 ε(cv_eps) 는 한쪽이 0 일 때 전체가 0 이 되는 것을 막는다. ε 는 개발 구간에서 정함)
           S_C = 결과(C) 범주 언급 분포의 코사인: 같은 결과를 생각하며 물건을 보나 (결과는 분야를 넘어 같은 말이 나옴)
           S_V = Schwartz 19칸 가치 언급 분포의 코사인 (찬반 무관, 추론 가치 0.5배)
           근거: APT 는 결과–가치(CV) 연결을 사람 쪽 동기로 따로 잰다 (ter Hofstede et al., 1998)
Layer 2  속성 인식 모으기 — 관련 의견의 무게 = 관련도 × Sim(P, 의견 주인)
           관련도 = 계층 관련도(같은 대상 1.0 · 같은 종류 0.5 · 같은 분야 0.25, 분야가 다르면 0)
                    × max(ε_AC, A·C 겹침)   (12/06: 예전 0.5 + 0.5·겹침 대신. 하한 ε_AC(ac_eps) 는 개발 구간에서 정함)
           A·C 겹침 = 그 의견 상자의 (A 속성 범주 + C 결과 범주) 벡터와 '질의 대상의 A·C 윤곽'의 코사인
           질의 대상의 A·C 윤곽: 이름만 있는 질의라 계층 후보 상자들의 A·C 벡터를 계층 관련도로 가중 합해 추정한다
                    (브랜드 질의(T7)처럼 제품 설명이 있으면 그 A·C 를 qprof 로 넘길 수 있다)
           근거: APT 의 속성–결과(AC) 연결은 제품 쪽 지식이다 (ter Hofstede et al., 1998); 소비자는 제품을 그것이 주는 결과로
                 범주화한다 (Gutman, 1982)
           같은 대상·종류 의견이 near_min(3)개 이상이면 같은 분야의 다른 물건 의견은 뺀다 (가까운 의견 우선, 12/03)
           → π(f) 속성 비중, m(f) 방향 가중평균 (−1 … +1)
Layer 3  본인 판단: U = Σ π(f)·m(f)·β̂(P,f) (다속성 태도 모형, Fishbein, 1963)
           본인 평가 e = 의견 감성 × 방향. β 는 계층 베이즈(HB, hb_taste.py)로 사람 × 속성 범주마다 추정
           v3: 근거가 적은 속성의 사전값을 '전체 평균 μ_f' 대신 'C·V 가 닮은 사람들의 β̂ 를 Sim 으로 가중한 평균'으로
               β̂_v3(P,f) = (n·본인 평균 + κ_f·사전값) / (n + κ_f),  사전값 = Σ_Q Sim(P,Q)·β̂(Q,f) / Σ_Q Sim(P,Q)
               Q = P 를 뺀, 그 속성에 의견이 있는 사람. 아무도 없으면 μ_f. κ_f 는 HB 가 추정 (σ_e²/σ_f²)
               두 단계 근사: β̂(Q,f) 를 고정값으로 쓴다 (사람이 모이면 Sim 행렬을 공분산으로 쓰는 한 번 추정 모형으로)
           c = Σ π(f)·n/(n+κ_f) 본인 근거 비중 → 확신 (답 / 단서 / 보류). 이웃에게서 빌린 취향이 많으면 c 가 낮다

v3 조건 (제거 실험: 한 가지씩 바꿈)
  O3           제안 전체: Sim = C·V, 관련도 = 계층 × A·C, Layer 3 = HB + C·V 이웃 사전값
  O3-noV       Layer 1 에서 V 빼기 (Sim = S_C 만)
  O3-noC       Layer 1 에서 C 빼기 (Sim = S_V 만)
  O3-noAC      Layer 2 에서 A·C 관련도 빼기 (계층 관련도만)
  O3-L3mu      Layer 3 에서 이웃 사전값 빼기 (지금 HB: 전체 평균 μ)
  O3-V4        가치를 상위 4묶음으로 줄여 S_V 계산 (경계 가치 쾌락·체면·겸손 제외; 사람이 적을 때의 임시 단위)

================ v2 (12/03, 조건 O2-…) — 비교용으로 그대로 둔다 ================
Layer 1  Sim(P,Q | 분야) = max(λ, w_A·S_A + w_V·S_V)
           S_A = 같은 대상·종류를 둘 다 말한 의견 짝끼리 같은 속성 범주·방향을 봤는가의 평균 (짝이 없으면 0)
           S_V = Schwartz 가치 언급 분포 코사인
Layer 2  계층 관련도 × Sim 으로 속성 인식 모으기 (가까운 의견 우선)
Layer 3  HB: β[p,f] ~ N(μ_f, σ_f), e ~ N(β, σ_e) — 근거가 적으면 전체 평균 μ_f 쪽으로

조건
  MAJ          본인 Train 최다 찬반 (바닥선)
  O1           본인 온톨로지만: 본인 상자로만 투표, 사전값 0
  O2-HB        v2 제안 (12/03)
  O2-simprior  12/03 이전 Layer 3: 사전값 = Sim 가중 닮은 사람 평균, κ 고정
  O2-HB-all    Layer 2 에서 가까운 의견이 충분해도 같은 분야(먼) 의견까지 전부 반영
  O2-HB-Vsigned S_V 를 찬반 × 효과 부호가 있는 분포로
  O2-HB-Vonly  Sim 을 가치(S_V)로만
  O2-HB-Aonly  Sim 을 속성 일치(S_A)로만
  O2-HB-flat   속성 범주 대신 꼬리표 임베딩 군집 (계층·방향·공리 없음)
  O2-HB-class  promote.py 클래스 (2명 승격, 방향 없음) — classes.json 이 있을 때만
  O2-pol       대조군: 투표 상자의 찬반을 그대로 평균 (다른 사람의 판단을 빌림)
"""
from collections import defaultdict, Counter
import numpy as np
from ftcommon import sym_sim, STANCE_SCORE, POL2STANCE
from profiles import by_person, value_profile, cosine, c_profile, ac_vector

VARIANTS = [("쉐도우", "섀도"), ("섀도우", "섀도"), ("쉐도", "섀도"), ("아이섀도", "섀도"),   # 외래어 표기 변이·줄임말 (순서대로 바꿈)
            ("파데", "파운데이션"), ("썬", "선"), ("BB크림", "비비크림")]


def name_norm(s):
    """이름 표기 통일: 띄어쓰기·끝의 '제품' 제거, 외래어 표기 변이를 한 표기로."""
    s = (s or "").replace(" ", "")
    for a, b in VARIANTS:
        s = s.replace(a, b)
    return s[:-2] if s.endswith("제품") and len(s) > 2 else s


V3_CONDS = ["O3", "O3-noV", "O3-noC", "O3-noAC", "O3-L3mu", "O3-V4"]          # v3 제안과 제거 실험
V2_CONDS = ["O2-HB", "O2-simprior", "O2-HB-all", "O2-HB-Vsigned", "O2-HB-Vonly", "O2-HB-Aonly", "O2-HB-flat", "O2-HB-class", "O2-pol"]
CONDS = ["MAJ", "O1"] + V3_CONDS + V2_CONDS                                    # 돌릴 수 있는 모든 조건
DEFAULT_CONDS = ["MAJ", "O1", "O2-HB"] + V3_CONDS + ["O2-pol"]                 # eval_t6.py 기본 (나머지 v2 조건은 --conds 로)


class TextSim:
    """대상·종류 이름끼리의 유사도표 (한 번에 계산해 둠). 같은 글자면 1."""

    def __init__(self, texts):
        self.idx = {t: i for i, t in enumerate(sorted(set(t for t in texts if t)))}   # 이름 → 번호
        names = list(self.idx)
        self.M = sym_sim(names) if names else np.zeros((0, 0))                       # e5 (없으면 TF-IDF 허용 시)

    def __call__(self, a, b):
        if not a or not b:
            return 0.0
        if a == b:                                                                   # 같은 글자
            return 1.0
        i, j = self.idx.get(a), self.idx.get(b)
        return float(self.M[i, j]) if i is not None and j is not None else 0.0


def flat_clusters(tags, tau):
    """O2-HB-flat: 꼬리표 임베딩 유사도 ≥ τ 로 이어 붙인 군집 (사람 판정·계층·방향 없음)."""
    names = sorted(set(tags))
    if not names:
        return {}
    S = sym_sim(names)
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if S[i, j] >= tau:
                parent[find(i)] = find(j)
    return {n: f"F{find(i):04d}" for i, n in enumerate(names)}


class Twin:
    """Train 상자들과 파라미터로 사람 × 대상 입장을 계산한다. mode: cat(속성 범주) / class / flat."""

    def __init__(self, boxes, params, tsim, mode="cat", sim_mode="AV", flat=None, hb_opts=None, v_signed=False,
                 backoff=True):
        self.backoff = backoff                                                       # Layer 2: 가까운 의견이 충분하면 먼 의견 빼기
        self.P, self.ts, self.mode, self.sim_mode = params, tsim, mode, sim_mode   # sim_mode: AV / V / A
        self.hb_opts = hb_opts or {}                                                 # HB 표집 설정 (draws·tune·chains·seed)
        self._hb = None                                                              # HB 적합 결과 (처음 쓸 때 한 번)
        self.boxes = [b for b in boxes if b["score"] is not None]                    # 찬반이 있는 상자만
        self.flat = flat or {}
        self.items = []                                                              # (상자, 속성 ID, 방향, 감성) — 의견 하나씩
        for b in self.boxes:
            for o in b.get("opinions") or []:
                f = self._feat(o)
                if f:
                    self.items.append((b, f[0], f[1], o["sentiment"]))
        self.ip = defaultdict(list)                                                  # 사람 → 의견 항목
        for it in self.items:
            self.ip[it[0]["holder"]].append(it)
        self.bp = by_person(self.boxes)                                              # 사람 → 상자
        self.vp = {p: value_profile(bs, params["infer_v_weight"], signed=v_signed)        # 가치 분포 (기본: 언급만, 찬반 무관)
                   for p, bs in self.bp.items()}
        self.ev = defaultdict(lambda: defaultdict(list))                             # 사람 → 속성 → 본인 평가 e 목록
        for b, f, d, sen in self.items:
            self.ev[b["holder"]][f].append(sen * d)                                  # e = 의견 감성 × 방향
        self._sim = {}

    def _feat(self, o):
        """속성 의견 → (속성 ID, 방향) 또는 None."""
        if self.mode == "cat":
            return (o["cat"], o["dir"]) if o.get("cat") and o.get("dir") in (1, -1) else None
        if self.mode == "class":
            return (o["A"], 1) if o.get("A") else None                               # 클래스는 방향이 없음 (+1)
        return (self.flat[o["tag"]], 1) if o.get("tag") in self.flat else None       # flat: 방향 없음

    # ---------- Stage 0 / Layer 2 관련도: 대상 계층 ----------
    def rel(self, topic, kind, domain, b):
        """질문 대상과 의견 상자의 관련도. 분야(도메인)는 그 물건을 쓰는 맥락이라, 분야가 다르면
        이름이 같아도 다른 대상으로 본다 (12/03: 리빙의 의자는 디자인, 여행의 의자는 휴대성이 중요할 수 있음).
        라벨 실수는 추출 단계(양식 4)에서 잡는다."""
        R = self.P["rel"]
        if domain != b["domain"]:                                                    # 다른 분야(맥락) → 무관
            return 0.0
        nm = self.P.get("name_norm", False)
        if self.ts(topic, b["topic"]) >= self.P["tau_topic"] or (nm and name_norm(topic) and name_norm(topic) == name_norm(b["topic"])):
            return R["topic"]                                                        # 같은 분야 안 같은 대상
        if self.ts(kind, b["kind"]) >= self.P["tau_kind"] or (nm and name_norm(kind) and name_norm(kind) == name_norm(b["kind"])):
            return R["kind"]                                                         # 같은 분야 안 같은 종류
        return R["domain"]                                                           # 같은 분야의 다른 물건

    # ---------- Layer 1 ----------
    def parts(self, p, q, dom):
        """(S_A, S_V, 짝 수). 짝은 같은 대상·종류를 말한 두 사람의 속성 의견끼리."""
        ip_ = [it for it in self.ip.get(p, []) if it[0]["domain"] == dom]
        iq_ = [it for it in self.ip.get(q, []) if it[0]["domain"] == dom]
        agree = []
        for a in ip_:                                                                # P 의견마다
            near = [b for b in iq_ if self.rel(a[0]["topic"], a[0]["kind"], dom, b[0]) >= self.P["rel"]["kind"]]
            if not near:                                                             # 같은 대상·종류를 말한 Q 의견이 없음
                continue
            same = [b for b in near if b[1] == a[1]]                                 # 같은 속성을 본 Q 의견
            if same:                                                                 # 같은 속성·같은 방향이면 일치
                agree.append(1.0 if any(b[2] == a[2] for b in same) else 0.0)
        s_a = float(np.mean(agree)) if agree else 0.0                                # 짝이 없으면 0 (직접 증거 없음)
        zero = np.zeros(len(next(iter(self.vp.values()))) if self.vp else 19)          # 가치 벡터 길이 (v3: 19)
        s_v = max(0.0, cosine(self.vp.get(p, zero), self.vp.get(q, zero)))
        return s_a, s_v, len(agree)

    def sim(self, p, q, dom):
        if p == q:
            return 1.0
        key = (min(p, q), max(p, q), dom)
        if key not in self._sim:
            s_a, s_v, _ = self.parts(p, q, dom)
            w_a, w_v = self.P["w"]
            s = s_v if self.sim_mode == "V" else s_a if self.sim_mode == "A" else w_a * s_a + w_v * s_v
            self._sim[key] = max(self.P["lam"], s)                                   # 하한 λ
        return self._sim[key]

    # ---------- Layer 2 ----------
    def votes(self, p, topic, kind, dom, borrow):
        """→ π(f), m(f), 빌린 비중, 반영한 의견 목록.
        관련 의견을 가중 평균한다. backoff 이면 같은 대상·종류(가까운) 의견이 near_min 개 이상일 때
        같은 분야의 다른 물건(먼) 의견은 빼고 가까운 의견만 쓴다 — 먼 의견이 많아 가까운 의견을 덮는 것을 막음 (12/03)."""
        wsum, dsum, lst = defaultdict(float), defaultdict(float), []
        own = tot = 0.0
        cand = []                                                                    # (의견, 범주, 방향, 관련도)
        for b, f, d, _ in self.items:                                                # 의견 하나씩 (감성은 안 씀)
            if not borrow and b["holder"] != p:                                      # O1: 본인 의견만
                continue
            r = self.rel(topic, kind, dom, b)
            if r > 0:
                cand.append((b, f, d, r))
        near = self.P["rel"]["kind"]                                                 # 같은 종류 이상 = 가까운 의견
        nmin = self.P.get("near_min", 3)
        if self.backoff and sum(r >= near for *_, r in cand) >= nmin:
            own_near = sum(r >= near and b["holder"] == p for b, _, _, r in cand)
            keep_own = self.P.get("keep_own", False) and own_near < nmin             # 남의 가까운 의견 때문에 본인 의견까지 빼지 않음
            cand = [c for c in cand if c[3] >= near or (keep_own and c[0]["holder"] == p)]   # 가까운 의견이 충분 → 먼 의견 뺌
        for b, f, d, r in cand:
            w = r * (1.0 if b["holder"] == p else self.sim(p, b["holder"], dom))       # 반영 무게 = 관련도 × Sim
            wsum[f] += w
            dsum[f] += w * d                                                         # 방향 가중합
            tot += w
            own += w if b["holder"] == p else 0.0
            lst.append((b, r, w))
        if tot <= 0:
            return {}, {}, 0.0, []
        pi = {k: v / tot for k, v in wsum.items()}
        m = {k: dsum[k] / wsum[k] for k in wsum}                                     # −1 … +1
        return pi, m, 1 - own / tot, lst

    # ---------- Layer 3 ----------
    def hb(self):
        """Layer 3 HB 적합 (사람 × 속성 취향). 같은 자료면 hb_taste 가 캐시해서 조건마다 다시 돌리지 않는다."""
        if self._hb is None:
            from hb_taste import fit_taste
            ev = {p: {f: list(v) for f, v in d.items()} for p, d in self.ev.items()}
            self._hb = fit_taste(ev, **self.hb_opts)
        return self._hb

    def beta(self, p, f, dom, how):
        """→ (β̂ 또는 None, 본인 의견 수 n, 사전값, κ). how: own (O1) / hb (제안) / simprior (12/03 이전)."""
        e = self.ev[p].get(f, [])
        n, k = len(e), self.P["kappa"]
        if how == "hb":                                                              # 계층 베이즈 사후 평균
            r = self.hb()
            if f not in r["mu"]:                                                     # 아무도 의견이 없는 속성
                return None, n, 0.0, k
            return r["beta"][(p, f)] if (p, f) in r["beta"] else r["mu"][f], n, r["mu"][f], r["kappa"][f]
        prior, has_prior = 0.0, False
        if how == "simprior":                                                        # 닮은 사람들의 평균 (Sim × n 가중)
            num = den = 0.0
            for q in self.bp:
                if q == p or not self.ev[q].get(f):
                    continue
                s = self.sim(p, q, dom)
                num += s * sum(self.ev[q][f])
                den += s * len(self.ev[q][f])
            if den > 0:
                prior, has_prior = num / den, True
        if n == 0 and not has_prior:
            return None, 0, prior, k
        mean = float(np.mean(e)) if n else 0.0
        return (n * mean + k * prior) / (n + k), n, prior, k

    def decide(self, U, c):
        th = self.P["theta"]
        stance = "지지" if U >= th else "거절" if U <= -th else "조건부"
        conf = "답" if c >= self.P["c_hi"] else "보류" if c < self.P["c_lo"] else "단서"
        return stance, conf

    def predict(self, p, topic, kind, dom, cond):
        """질의 하나 → 예측 사전 (trace 포함)."""
        borrow = cond != "O1"                                                         # O1 만 본인 상자로만 투표
        how = "own" if cond == "O1" else "simprior" if cond == "O2-simprior" else "hb"
        pi, m, borrowed, lst = self.votes(p, topic, kind, dom, borrow)
        if cond == "O2-pol":                                                         # 대조군: 남의 찬반까지 그대로
            seen, tot, num = set(), 0.0, 0.0
            for b, _, w in lst:                                                      # 상자마다 한 번 (의견 수만큼 겹치지 않게)
                if b["id"] in seen:
                    continue
                seen.add(b["id"])
                tot += w
                num += w * b["score"]
            U = num / tot if tot > 0 else 0.0
            s, conf = self.decide(U, 1.0 if tot > 0 else 0.0)
            return {"pred": s, "confidence": conf, "U": round(U, 4), "c": 1.0 if tot > 0 else 0.0,
                    "borrowed": round(borrowed, 3), "pi": {}, "evidence": []}
        U = c = 0.0
        trace = []
        for f, w in sorted(pi.items(), key=lambda t: -t[1]):
            bh, n, prior, kap = self.beta(p, f, dom, how)
            c += w * n / (n + kap)                                                   # 본인 근거 비중 (HB 면 κ_f = σ_e²/σ_f²)
            if bh is None:
                continue
            U += w * m[f] * bh                                                       # U = Σ π·m·β̂
            trace.append((f, round(w, 3), round(m[f], 2), round(bh, 3), n, round(prior, 3)))
        s, conf = self.decide(U, c)
        own = list(dict.fromkeys(b["id"] for b, _, w in sorted(lst, key=lambda t: -t[2]) if b["holder"] == p))[:3]
        return {"pred": s, "confidence": conf, "U": round(U, 4), "c": round(c, 4), "borrowed": round(borrowed, 3),
                "pi": {t[0]: t[1] for t in trace[:3]}, "trace": trace[:5], "evidence": own,
                "top": max(pi, key=pi.get) if pi else None}


class TwinV3(Twin):
    """v3 (12/04): Layer 1 = C·V 사람 유사도, Layer 2 = 계층 후보 × A·C 관련도, Layer 3 = HB + C·V 이웃 사전값.

    sim_mode: CV (제안) / C (V 빼기) / V (C 빼기)
    ac:       True 면 Layer 2 관련도에 A·C 겹침을 곱함 (False = 계층 관련도만)
    l3:       "cv" = C·V 이웃 사전값 (제안) / "mu" = 지금 HB 의 전체 평균 μ
    v_level:  "19" (기본) / "4" (상위 4묶음)
    v2 Twin 을 물려받아 Stage 0 이름 비교(rel), 의견 목록(items), 본인 평가 e(ev), HB 적합(hb)은 그대로 쓴다."""

    def __init__(self, boxes, params, tsim, sim_mode="CV", ac=True, l3="cv", v_level=None, hb_opts=None, backoff=True):
        super().__init__(boxes, params, tsim, "cat", hb_opts=hb_opts, backoff=backoff)
        self.sim_mode3, self.ac, self.l3 = sim_mode, ac, l3
        level = v_level or params.get("v_level", "19")
        a_cats = sorted({f for _, f, _, _ in self.items})                         # 쓰인 A 속성 범주
        c_cats = sorted({o["C_cat"] for b in self.boxes for o in b.get("opinions") or [] if o.get("C_cat")})   # 쓰인 결과 범주
        self.a_index = {c: i for i, c in enumerate(a_cats)}                        # A 범주 → 벡터 번호
        self.c_index = {c: i for i, c in enumerate(c_cats)}                        # C 범주 → 벡터 번호
        self.vp3 = {p: value_profile(bs, params["infer_v_weight"], signed=False, level=level)   # 가치 언급 분포 (19 또는 4칸)
                    for p, bs in self.bp.items()}
        self.cp = {p: c_profile(bs, self.c_index) for p, bs in self.bp.items()}    # 결과 언급 분포
        self.acv = {b["id"]: ac_vector(b, self.a_index, self.c_index) for b in self.boxes}   # 상자마다 A·C 벡터
        self.no_c = not c_cats                                                     # 결과 범주가 하나도 없음 (예전 추출)
        self._sim3 = {}

    # ---------- Layer 1: C·V 사람 유사도 (분야와 상관없음) ----------
    def parts3(self, p, q):
        """(S_C, S_V). 둘 다 언급 분포의 코사인, 음수는 0으로."""
        zc, zv = np.zeros(len(self.c_index)), np.zeros(len(next(iter(self.vp3.values()))) if self.vp3 else 19)
        s_c = max(0.0, cosine(self.cp.get(p, zc), self.cp.get(q, zc)))
        s_v = max(0.0, cosine(self.vp3.get(p, zv), self.vp3.get(q, zv)))
        return s_c, s_v

    def sim(self, p, q, dom=None):
        """Sim(P,Q) = max(λ, √(max(ε,S_C) · max(ε,S_V))) — 기하평균 (12/06). dom 은 받기만 하고 쓰지 않는다.
        O3-noV / O3-noC 는 한쪽 코사인만 쓰되 O3 와 같은 하한 ε 을 둔다 (12/07 검수: 한 번에 한 가지만 바꾸도록)."""
        if p == q:
            return 1.0
        key = (min(p, q), max(p, q))
        if key not in self._sim3:
            s_c, s_v = self.parts3(p, q)
            eps = self.P.get("cv_eps", 0.0)
            s = max(eps, s_c) if self.sim_mode3 == "C" else max(eps, s_v) if self.sim_mode3 == "V" else \
                float(np.sqrt(max(eps, s_c) * max(eps, s_v)))                      # 기하평균 + 요소별 하한 ε
            self._sim3[key] = max(self.P["lam"], s)                                # 하한 λ
        return self._sim3[key]

    # ---------- Layer 2: 계층 후보 × A·C 관련도 ----------
    def votes(self, p, topic, kind, dom, borrow, qprof=None):
        """→ π(f), m(f), 빌린 비중, 반영한 의견 목록, A·C 정보.
        1) 계층 관련도로 후보를 모은다 (분야가 다르면 0, 가까운 의견 우선 규칙은 v2 와 같음)
        2) 질의 대상의 A·C 윤곽 qprof: 주어지지 않으면 후보 상자들의 A·C 벡터를 계층 관련도로 가중 합
        3) 관련도 = 계층 관련도 × max(ε_AC, cos(상자 A·C, qprof))  (12/06)"""
        cand = []                                                                  # (상자, 범주, 방향, 계층 관련도)
        for b, f, d, _ in self.items:                                              # 의견 하나씩 (감성은 안 씀)
            if not borrow and b["holder"] != p:
                continue
            r = self.rel(topic, kind, dom, b)
            if r > 0:
                cand.append((b, f, d, r))
        near, nmin = self.P["rel"]["kind"], self.P.get("near_min", 3)
        if self.backoff and sum(r >= near for *_, r in cand) >= nmin:                  # 가까운 의견이 충분 → 먼 의견 뺌
            own_near = sum(r >= near and b["holder"] == p for b, _, _, r in cand)
            keep_own = self.P.get("keep_own", False) and own_near < nmin             # 남의 가까운 의견 때문에 본인 의견까지 빼지 않음 (12/03)
            cand = [c for c in cand if c[3] >= near or (keep_own and c[0]["holder"] == p)]
        fit = {}                                                                    # 상자 ID → A·C 겹침
        if self.ac:
            if qprof is None:                                                      # 이름만 있는 질의: 후보로 윤곽 추정
                qprof = np.zeros(len(self.a_index) + len(self.c_index))
                for b in {c[0]["id"]: c for c in cand}.values():                   # 상자마다 한 번
                    qprof = qprof + b[3] * self.acv[b[0]["id"]]
            for b, *_ in cand:
                fit[b["id"]] = cosine(self.acv[b["id"]], qprof) if np.any(qprof) else 1.0
        eps_ac = self.P.get("ac_eps", 0.0)
        wsum, dsum, lst = defaultdict(float), defaultdict(float), []
        own = tot = 0.0
        for b, f, d, r in cand:
            r2 = r * max(eps_ac, fit[b["id"]]) if self.ac else r                     # A·C 관련도로 다시 매김 (하한 ε_AC)
            w = r2 * (1.0 if b["holder"] == p else self.sim(p, b["holder"]))           # 반영 무게 = 관련도 × Sim
            wsum[f] += w
            dsum[f] += w * d
            tot += w
            own += w if b["holder"] == p else 0.0
            lst.append((b, r2, w))
        if tot <= 0:
            return {}, {}, 0.0, []
        pi = {k: v / tot for k, v in wsum.items()}
        m = {k: dsum[k] / wsum[k] for k in wsum}
        return pi, m, 1 - own / tot, lst

    # ---------- Layer 3: HB + C·V 이웃 사전값 ----------
    def beta(self, p, f, dom, how):
        """→ (β̂ 또는 None, 본인 의견 수 n, 사전값, κ_f). how: cv (제안) / hb (전체 평균 μ)."""
        if how != "cv":
            return super().beta(p, f, dom, "hb")                                   # 지금 HB (O3-L3mu)
        r = self.hb()
        e = self.ev[p].get(f, [])
        n = len(e)
        if f not in r["mu"]:                                                       # 아무도 의견이 없는 속성
            return None, n, 0.0, self.P["kappa"]
        num = den = 0.0
        for q in self.bp:                                                          # 이웃: P 를 뺀, 이 속성에 의견이 있는 사람
            if q == p or not r["n"].get((q, f)):
                continue
            s = self.sim(p, q)
            num += s * r["beta"][(q, f)]                                           # 이웃의 HB 취향 점수
            den += s
        prior = num / den if den > 0 else r["mu"][f]                                # 이웃이 없으면 전체 평균
        kap = r["kappa"][f]
        mean = float(np.mean(e)) if n else 0.0
        return (n * mean + kap * prior) / (n + kap), n, prior, kap

    def predict(self, p, topic, kind, dom, cond, qprof=None):
        """질의 하나 → 예측 사전 (trace 포함). 조건 이름은 기록용 — 설정은 만들 때 정했다."""
        pi, m, borrowed, lst = self.votes(p, topic, kind, dom, True, qprof)
        how = "hb" if self.l3 == "mu" else "cv"
        U = c = 0.0
        trace = []
        for f, w in sorted(pi.items(), key=lambda t: -t[1]):
            bh, n, prior, kap = self.beta(p, f, dom, how)
            c += w * n / (n + kap)                                                 # 본인 근거 비중
            if bh is None:
                continue
            U += w * m[f] * bh                                                     # U = Σ π·m·β̂
            trace.append((f, round(w, 3), round(m[f], 2), round(bh, 3), n, round(prior, 3)))
        s, conf = self.decide(U, c)
        own = list(dict.fromkeys(b["id"] for b, _, w in sorted(lst, key=lambda t: -t[2]) if b["holder"] == p))[:3]
        return {"pred": s, "confidence": conf, "U": round(U, 4), "c": round(c, 4), "borrowed": round(borrowed, 3),
                "pi": {t[0]: t[1] for t in trace[:3]}, "trace": trace[:5], "evidence": own,
                "top": max(pi, key=pi.get) if pi else None}


V3_SETUP = {"O3": dict(), "O3-noV": dict(sim_mode="C"), "O3-noC": dict(sim_mode="V"),   # 조건 → TwinV3 설정
            "O3-noAC": dict(ac=False), "O3-L3mu": dict(l3="mu"), "O3-V4": dict(v_level="4")}


def make_twins(boxes, P, ts, hbo, conds, flat_tags=None, classes=None):
    """조건 → 계산기(Twin / TwinV3). 같은 설정은 하나를 같이 쓴다. HB 적합은 자료가 같으면 hb_taste 캐시로 한 번만."""
    made, out = {}, {}

    def get(key, factory):
        if key not in made:
            made[key] = factory()
        return made[key]
    for c in conds:
        if c in V3_SETUP:                                                          # v3
            kw = V3_SETUP[c]
            out[c] = get(("v3",) + tuple(sorted(kw.items())), lambda kw=kw: TwinV3(boxes, P, ts, hb_opts=hbo, **kw))
        elif c in ("O1", "O2-HB", "O2-simprior", "O2-pol"):
            out[c] = get("cat", lambda: Twin(boxes, P, ts, "cat", hb_opts=hbo))
        elif c == "O2-HB-Vonly":
            out[c] = get("vonly", lambda: Twin(boxes, P, ts, "cat", sim_mode="V", hb_opts=hbo))
        elif c == "O2-HB-Aonly":
            out[c] = get("aonly", lambda: Twin(boxes, P, ts, "cat", sim_mode="A", hb_opts=hbo))
        elif c == "O2-HB-Vsigned":
            out[c] = get("vsigned", lambda: Twin(boxes, P, ts, "cat", hb_opts=hbo, v_signed=True))
        elif c == "O2-HB-all":
            out[c] = get("all", lambda: Twin(boxes, P, ts, "cat", hb_opts=hbo, backoff=False))
        elif c == "O2-HB-flat":
            out[c] = get("flat", lambda: Twin(boxes, P, ts, "flat", flat=flat_clusters(flat_tags or [], P["tau_flat"]), hb_opts=hbo))
        elif c == "O2-HB-class" and classes:
            out[c] = get("class", lambda: Twin(boxes, P, ts, "class", hb_opts=hbo))
    return out


def majority(boxes):
    """MAJ 기준선: 사람별 Train 최다 찬반."""
    out = {}
    for p, bs in by_person([b for b in boxes if b["polarity"] in POL2STANCE]).items():
        out[p] = POL2STANCE[Counter(b["polarity"] for b in bs).most_common(1)[0][0]]
    return out
