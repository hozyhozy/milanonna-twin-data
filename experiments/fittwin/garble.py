"""깨진 자동 자막 구간 가려내기 (12/07). 수동 자막으로 배운 글자 2-gram 모형의 평균 로그 확률(높을수록 자연스러운 한국어).

score(text) → 글자당 평균 log P(c_i | c_{i-1}). 한글 · 공백만 본다 (숫자 · 영문 · 기호는 빼고 셈).
모형: 수동 자막(subtitle_kind == manual) 구간들. API 없음.
"""
import json, math, os, re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_KEEP = re.compile(r"[^가-힣 ]")


def _norm(t):
    t = re.sub(r"\[[^\]]*\]", " ", t or "")
    return re.sub(r"\s+", " ", _KEEP.sub(" ", t)).strip()


class Garble:
    def __init__(self, texts, k=0.1):
        self.uni, self.bi = Counter(), Counter()
        for t in texts:
            s = " " + _norm(t) + " "
            self.uni.update(s[:-1])
            self.bi.update(zip(s, s[1:]))
        self.V = len(self.uni) + 1
        self.k = k

    def score(self, text):
        s = " " + _norm(text) + " "
        if len(s) < 12:
            return -99.0
        lp = [math.log((self.bi[(a, b)] + self.k) / (self.uni[a] + self.k * self.V)) for a, b in zip(s, s[1:])]
        return sum(lp) / len(lp)


def manual_texts():
    """학습용 수동 자막 구간 (기존 사람의 manual 자막 구간)."""
    out = []
    for l in open(os.path.join(ROOT, "data/influencers/as5/utterances.jsonl"), encoding="utf-8"):
        u = json.loads(l)
        if u.get("subtitle_kind") == "manual":
            out.append(u["text"])
    return out


def model():
    return Garble(manual_texts())


# ---- 판정 규칙 (12/07 사전에 정함, P01 앞 40 · 오자 108 · 기존 5명으로 맞춤) ----
INTERJ = set("아 어 으 오 음 응 헉 헐 우 와 에 예 흠 엥 앗 휴 아아 으으".split())
NOISE_MAX, SCORE_MIN, NOISE_WITH_LOW = 0.12, -4.1, 0.03


def noise(text):
    """감탄사 · [음악] 같은 표시 · 짧은 영어 소문자(인식 잡음) · 한 자리 숫자 낱말의 비율."""
    w = re.sub(r"\[[^\]]*\]", " [M] ", text or "").split()
    return sum(x == "[M]" or x in INTERJ or re.fullmatch(r"[a-z]{1,4}", x) is not None or re.fullmatch(r"\d", x) is not None
               for x in w) / max(1, len(w))


def is_garbled(text, G):
    """깨진 자막: 잡음 비율 ≥ 0.12, 또는 (자연스러움 점수 ≤ -4.1 이고 잡음 ≥ 0.03)."""
    n = noise(text)
    return n >= NOISE_MAX or (G.score(text) <= SCORE_MIN and n >= NOISE_WITH_LOW)
