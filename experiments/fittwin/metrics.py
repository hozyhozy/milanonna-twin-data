"""평가 지표: 3분류 macro-F1, 커버리지, 확신별 정확도, 짝지은 부트스트랩 구간."""
import random
import numpy as np
from ftcommon import STANCES


def macro_f1(gold, pred, labels=STANCES):
    """세 입장 각각의 F1을 평균. 정답에 없는 범주도 예측에 나오면 F1=0으로 계산에 넣음."""
    f1s = []
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))       # 맞게 l이라고 함
        fp = sum(g != l and p == l for g, p in zip(gold, pred))       # 틀리게 l이라고 함
        fn = sum(g == l and p != l for g, p in zip(gold, pred))       # l인데 놓침
        if tp + fp + fn == 0:                                         # 정답에도 예측에도 없는 범주는 빼기
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def summarize(rows, gold):
    """예측 행들 → 지표 사전. 보류는 '답하지 않음'으로 보고 두 가지로 보고:
       macro_f1_all     보류도 그 예측값 그대로 채점 (모든 문항)
       coverage         보류가 아닌 비율
       acc_answered     보류가 아닌 문항의 정확도
       acc_by_conf      확신(답/단서/보류)별 정확도와 개수"""
    g = [gold[r["mention_id"]] for r in rows]
    p = [r["pred"] for r in rows]
    ans = [r for r in rows if r["confidence"] != "보류"]
    out = {"n": len(rows), "macro_f1_all": macro_f1(g, p), "acc_all": float(np.mean([a == b for a, b in zip(g, p)])) if rows else 0,
           "coverage": len(ans) / len(rows) if rows else 0,
           "macro_f1_answered": macro_f1([gold[r["mention_id"]] for r in ans], [r["pred"] for r in ans]) if ans else 0,
           "acc_answered": float(np.mean([gold[r["mention_id"]] == r["pred"] for r in ans])) if ans else 0, "acc_by_conf": {}}
    for c in ["답", "단서", "보류"]:
        rs = [r for r in rows if r["confidence"] == c]
        if rs:
            out["acc_by_conf"][c] = (float(np.mean([gold[r["mention_id"]] == r["pred"] for r in rs])), len(rs))
    return out


def paired_bootstrap(rows_a, rows_b, gold, metric=macro_f1, n=2000, seed=0):
    """같은 문항끼리 짝지어 (A − B) 지표 차이의 95% 구간. 문항을 복원추출로 다시 뽑아 n번 계산."""
    ma = {r["mention_id"]: r["pred"] for r in rows_a}
    mb = {r["mention_id"]: r["pred"] for r in rows_b}
    ids = sorted(set(ma) & set(mb))                                   # 두 조건 모두 있는 문항만
    if not ids:
        return None
    r = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [r.choice(ids) for _ in ids]                              # 복원추출
        g = [gold[i] for i in s]
        diffs.append(metric(g, [ma[i] for i in s]) - metric(g, [mb[i] for i in s]))
    g = [gold[i] for i in ids]
    point = metric(g, [ma[i] for i in ids]) - metric(g, [mb[i] for i in ids])
    return point, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
