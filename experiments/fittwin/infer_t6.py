"""T6 처음 보는 대상 추론 — 중간 발표판 (덱 v3 Figure 5: Stage 0 + Layer 1–3). eval_t6.py 가 불러 쓴다.

질의 = 한 사람(P) × 대상 하나 (대상 이름 · 종류 · 도메인). 인터뷰 자료라 브랜드 대신 Holdout 답에 나온 대상을 질의로 쓴다.

Stage 0  질의 대상을 대상 계층에 놓기: 대상 → 종류 → 분야(도메인). 이름 비교에만 임베딩(e5)을 쓴다.
Layer 1  사람 유사도 Sim(P,Q | 도메인)
           짝짓기: 같은 도메인에서 같은 대상·종류를 둘 다 말한 상자끼리 짝
           S_A = 짝끼리 같은 속성 범주·같은 방향을 봤는가의 평균 (짝이 없으면 0 — 직접 증거가 없으므로;
                 관심사의 비슷함은 S_V 가 맡음. 12/03 이전의 '범주 언급 분포 코사인, 상한 0.33' 대체값은 없앰)
           S_V = Schwartz 가치 언급 분포 코사인 (찬반·효과 무관, 추론 가치 0.5배; 12/03 방식 B)
                 '같은 가치를 기준으로 물건을 보나' — 그 가치를 좋아하는지는 보지 않는다
           Sim = max(λ, w_A·S_A + w_V·S_V)  — 찬반 일치는 넣지 않는다
Layer 2  속성 인식 모으기 (대상 계층 관련도: 같은 대상 1.0 · 같은 종류 0.5 · 같은 도메인 0.25)
           관련도는 같은 도메인 안에서만: 도메인(맥락)이 다르면 이름이 같아도 0 (12/03)
           같은 대상·종류 의견이 near_min(3)개 이상이면 같은 도메인의 다른 물건 의견은 빼고 가까운 의견만 씀
           상자 안 속성 의견마다 '속성 범주 + 방향'만 기록 — 감성·찬반·원문 문장은 넘기지 않는다
           반영 무게 = 관련도 × Sim(P, 의견 주인) (본인 의견은 ×1)
           → π(f) 속성 비중, m(f) 방향 가중평균 (−1 … +1)
Layer 3  본인 판단 (다속성 태도 모형: U = Σ π(f)·m(f)·β̂(P,f))
           본인 평가 e = 그 의견의 감성 × 방향 (그 속성의 + 쪽을 얼마나 좋게 보나; 확장 ASQP, 12/03)
           — 전체 찬반이 아니라 속성마다의 감성을 쓰므로 "디자인은 좋은데 한철이라 반대"도 섞이지 않는다
           β̂(P,f) = 계층 베이즈(HB) 사후 평균 (hb_taste.py): β[p,f] ~ N(μ_f, σ_f), e ~ N(β, σ_e)
             사람마다 취향이 얼마나 갈리는지(σ_f)를 데이터에서 추정 → 비슷하면 많이, 제각각이면 적게 전체 평균 쪽으로 당김
             Sim 은 쓰지 않는다 (Sim 은 Layer 2 인식 투표에만)
           c = Σ π(f)·n/(n+κ_f) 본인 근거 비중, κ_f = σ_e²/σ_f² → 확신 (답 / 단서 / 보류)
           O1 은 본인 것만: β̂ = n·본인 평균/(n+κ), κ 고정 (전체 평균 대신 0 쪽으로)

조건
  MAJ          본인 Train 최다 찬반 (바닥선)
  O1           본인 온톨로지만: 본인 상자로만 투표, 사전값 0
  O2-HB        제안: 모두의 상자로 투표(Sim 가중) + Layer 3 HB (취향 퍼짐을 데이터에서 추정)
  O2-simprior  12/03 이전 Layer 3: 사전값 = Sim 가중 닮은 사람 평균, κ 고정 (HB 와 비교용)
  O2-HB-all   Layer 2 에서 가까운 의견이 충분해도 같은 분야(먼) 의견까지 전부 반영 (12/03 이전)
  O2-HB-Vsigned S_V 를 찬반 × 효과 부호가 있는 분포로 (12/03 이전 방식 A: 어떤 가치를 편드나)
  O2-HB-Vonly  Sim 을 가치(S_V)로만
  O2-HB-Aonly  Sim 을 속성 일치(S_A)로만 — V 의 기여 확인용
  O2-HB-flat   속성 범주 대신 꼬리표 임베딩 군집 (계층·방향·공리 없음 — 방향 없이 감성만 쓰는 ASQP 그대로에 해당)
  O2-HB-class  promote.py 클래스 (2명 승격, 방향 없음) — classes.json 이 있을 때만
  O2-pol       대조군: 투표 상자의 찬반을 그대로 평균 (다른 사람의 판단을 빌림)
"""
from collections import defaultdict, Counter
import numpy as np
from ftcommon import sym_sim, STANCE_SCORE, POL2STANCE
from profiles import by_person, value_profile, cosine

VARIANTS = [("쉐도우", "섀도"), ("섀도우", "섀도"), ("쉐도", "섀도"), ("아이섀도", "섀도"),   # 외래어 표기 변이·줄임말 (순서대로 바꿈)
            ("파데", "파운데이션"), ("썬", "선"), ("BB크림", "비비크림")]


def name_norm(s):
    """이름 표기 통일: 띄어쓰기·끝의 '제품' 제거, 외래어 표기 변이를 한 표기로."""
    s = (s or "").replace(" ", "")
    for a, b in VARIANTS:
        s = s.replace(a, b)
    return s[:-2] if s.endswith("제품") and len(s) > 2 else s


CONDS = ["MAJ", "O1", "O2-HB", "O2-simprior", "O2-HB-all", "O2-HB-Vsigned", "O2-HB-Vonly", "O2-HB-Aonly", "O2-HB-flat", "O2-HB-class", "O2-pol"]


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
        s_v = max(0.0, cosine(self.vp.get(p, np.zeros(10)), self.vp.get(q, np.zeros(10))))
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


def majority(boxes):
    """MAJ 기준선: 사람별 Train 최다 찬반."""
    out = {}
    for p, bs in by_person([b for b in boxes if b["polarity"] in POL2STANCE]).items():
        out[p] = POL2STANCE[Counter(b["polarity"] for b in bs).most_common(1)[0][0]]
    return out
