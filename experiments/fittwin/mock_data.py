#!/usr/bin/env python3
"""모의 인플루언서 자료 만들기 — 실제 자료가 모이기 전에 파이프라인 전체를 점검하려는 용도.

python3 experiments/fittwin/mock_data.py --run mock --persons 8 --seed 1

정답 구조를 알고 만든 자료라서, 각 단계가 그 구조를 되찾는지 확인할 수 있다.
  - 사람마다 특징(A)별 호불호 β 를 정해 두고(비슷한 두 무리), 발화의 찬반을 그 β에서 만든다.
  - 같은 특징을 여러 표현으로 말하게 해(예: "한철이다"·"금방 질린다") 꼬리표 정규화·2명 승격을 시험한다.
  - 협찬 영상 발화를 섞어 T1의 협찬 제외 규칙을 시험한다.
  - 브랜드는 특징 2–3개와 가치 1–2개를 가진 소개 문구로, 정답 입장은 β·브랜드 특징에서 만든다.
모의 추출(MOCK_LLM=1)은 각 발화의 _gold 를 그대로 돌려준다. 실제 실행에서는 _gold 를 쓰지 않는다.

출력: experiments/runs/fittwin/<run>/data/{persons.json, utterances.jsonl, brands.jsonl, mentions.jsonl, _mock_synonyms.json}
"""
import argparse                    # 명령줄 인자
import os                          # 경로
import random                      # 재현 가능한 난수 (seed 고정)
from ftcommon import run_dir, write_json, write_jsonl

# 잠재 특징: 클래스 이름 → (여러 표현, 결과 C, Schwartz 가치(v3: 19칸 이름), 가치에 대한 효과)
FEATURES = {
    "일시성":   (["한철이다", "금방 질린다", "유행을 탄다"], "쓸모가 금방 끝난다", "안전–개인", "해침"),
    "희소성":   (["흔하지 않다", "한정판이다"], "남과 달라 보인다", "자기주도–행동", "지킴"),
    "가성비":   (["값이 싸다", "가격 대비 좋다"], "돈을 아낀다", "안전–개인", "지킴"),
    "정성":     (["손이 많이 간다", "정성이 들었다"], "오래 아끼게 된다", "전통", "지킴"),
    "친환경":   (["환경을 생각한다", "재활용 소재다"], "덜 버리게 된다", "보편주의–자연", "지킴"),
    "기능성":   (["기능이 좋다", "실용적이다"], "생활이 편해진다", "안전–개인", "지킴"),
    "과시성":   (["로고가 크다", "보여주기용이다"], "남의 눈을 의식하게 된다", "체면", "지킴"),
    "편안함":   (["편하다", "몸을 조이지 않는다"], "하루가 덜 피곤하다", "쾌락", "지킴"),
    "자연성분": (["성분이 순하다", "자연 유래다"], "피부가 덜 상한다", "안전–개인", "지킴"),
    "새로움":   (["요즘 뜨는 것이다", "처음 보는 방식이다"], "신선하게 느껴진다", "자극", "지킴"),
}
NEG = {  # 일부 특징의 '반대' 표현 — 브랜드가 반대를 내세우는 경우 (반대말 연결 시험용)
    "일시성": ["유행을 타지 않는다", "오래 입을 수 있다"],
    "과시성": ["로고가 없다"],
    "새로움": ["오래된 방식 그대로다"],
}
TOPICS = {"패션": ["코트", "운동화", "가방", "청바지"], "뷰티": ["선크림", "립스틱", "토너"],
          "리빙": ["머그컵", "이불", "수납장"], "식품": ["간편식", "커피 원두"], "테크": ["무선 이어폰"]}
GROUPS = [  # 두 무리의 기본 취향 (+1 좋아함, −1 싫어함, 0 무관) — 같은 무리끼리 빌리면 도움이 되게
    {"일시성": -1, "희소성": 1, "정성": 1, "친환경": 1, "과시성": -1, "가성비": 0, "기능성": 1, "편안함": 1, "자연성분": 1, "새로움": -1},
    {"일시성": 1, "희소성": 1, "정성": 0, "친환경": 0, "과시성": 1, "가성비": 1, "기능성": 0, "편안함": 0, "자연성분": 0, "새로움": 1},
]


def stance_of(beta, feats, r, noise=0.25, signs=None):
    """특징들의 β 평균에 잡음을 더해 입장을 정한다 (+ 지지 / 0 근처 조건부 / − 거절).
    signs: 특징마다 +1(그 성질을 내세움) / −1(그 반대를 내세움). 없으면 모두 +1."""
    signs = signs or [1] * len(feats)
    u = sum(s * beta[f] for f, s in zip(feats, signs)) / len(feats) + r.gauss(0, noise)   # 부호 반영 평균 + 잡음
    return "지지" if u > 0.35 else "거절" if u < -0.35 else "조건부"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--persons", type=int, default=8)          # 인플루언서 수 (덱: 약 10명)
    ap.add_argument("--utts", type=int, default=45)            # 한 사람당 Train 발화 구간 수
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tied", action="store_true",
                    help="대상마다 특징 1–2개를 고정 (80%는 그 특징으로 말함) — 대상만 보고 특징을 추론하는 T6 점검용")
    a = ap.parse_args()
    r = random.Random(a.seed)                                   # 같은 seed면 같은 자료
    out = os.path.join(run_dir(a.run), "data")
    os.makedirs(out, exist_ok=True)

    persons, betas = {}, {}
    for i in range(a.persons):
        pid = f"P{i + 1:02d}"                                   # 사람 ID
        base = GROUPS[i % 2]                                    # 무리 번갈아 배정
        beta = {f: v if r.random() > 0.2 else r.choice([-1, 0, 1]) for f, v in base.items()}  # 20%는 개인차
        betas[pid] = beta
        persons[pid] = {"pseudonym": f"인물{i + 1}", "intro": f"인물{i + 1}은 {'패션·리빙' if i % 2 == 0 else '뷰티·패션'} 분야 유튜버입니다."}
    write_json(os.path.join(out, "persons.json"), persons)

    tie = {t: r.sample(list(FEATURES), 2) for ts in TOPICS.values() for t in ts}   # --tied: 대상 → 대표 특징 2개
    utts = []
    for pid, beta in betas.items():
        for j in range(a.utts):
            cat = r.choice(list(TOPICS))                        # 대상 범주
            topic = r.choice(TOPICS[cat])                       # 대상
            f = r.choice(tie[topic]) if (a.tied and r.random() < 0.8) else r.choice(list(FEATURES))   # 이 발화에서 말하는 특징 하나
            forms, cons, val, eff = FEATURES[f]
            form = r.choice(forms)                              # 같은 특징의 여러 표현 중 하나
            pol = {"지지": "찬성", "조건부": "조건부", "거절": "반대"}[stance_of(beta, [f], r, 0.3)]
            # 날짜: 대부분 Train, 일부는 Dev·Holdout 기간 발화(Train에 들어가면 안 되는 것 — MR7 점검)
            y = r.choices(["2022", "2023", "2024a", "2024b", "2025"], [3, 4, 3, 1, 1])[0]
            date = {"2024a": "2024-0%d-15" % r.randint(1, 6), "2024b": "2024-%02d-15" % r.randint(7, 12)}.get(y, f"{y}-%02d-10" % r.randint(1, 12))
            sponsored = r.random() < 0.1                        # 10%는 협찬 영상 발화
            if sponsored:
                pol = "찬성"                                      # 협찬 발화는 본심과 관계없이 칭찬 (그래서 빼야 함)
            text = f"{topic} 얘기를 하자면, {form}. 그래서 {cons}. " + ("저는 그래서 좋아요." if pol == "찬성" else "그건 좀 별로예요." if pol == "반대" else "상황에 따라 달라요.")
            vinf = r.random() < 0.5                             # 가치를 직접 말했는지(아니면 추론)
            utts.append({"utt_id": f"{pid}-U{j + 1:03d}", "person": pid, "video_id": f"{pid}-V{j // 5 + 1:02d}",
                         "date": date, "sponsored": sponsored, "question": None, "text": text,
                         "_gold": {"situation": "기타", "stances": [{
                             "topic": topic, "category": cat, "polarity": pol,
                             "attribute": {"tag": form, "phrase": form}, "consequence": {"tag": cons, "phrase": cons},
                             "value": {"words": val, "schwartz": [val], "effect": eff, "phrase": cons},
                             "evidence_polarity": "직접 진술", "evidence_value": "추론" if vinf else "직접 진술",
                             "topic_phrase": text[:20]}], "episodes": [], "trait_cues": [], "style": ""},
                         "_latent": f})
    write_jsonl(os.path.join(out, "utterances.jsonl"), utts)

    brands = []
    for b in range(a.brands):
        cat = r.choice(list(TOPICS))
        feats = r.sample(list(FEATURES), r.choice([2, 3]))       # 브랜드가 내세우는 특징 2–3개
        signs = [-1 if (f in NEG and r.random() < 0.4) else 1 for f in feats]   # 일부는 그 반대를 내세움
        forms = [r.choice(NEG[f]) if s < 0 else r.choice(FEATURES[f][0]) for f, s in zip(feats, signs)]
        cons = [FEATURES[f][1] for f, s in zip(feats, signs) if s > 0]          # 내세운 성질의 결과만 약속
        text = f"브랜드{b + 1}의 {r.choice(TOPICS[cat])}는 " + ", ".join(forms) + (f". {cons[0]}." if cons else ".")
        brands.append({"brand_id": f"B{b + 1:02d}", "name": f"브랜드{b + 1}", "category": cat, "text": text,
                       "_gold": {"category": cat, "features": forms, "consequences": cons[:1],
                                 "values": [FEATURES[f][2] for f, s in zip(feats, signs) if s > 0]},
                       "_latent": feats, "_signs": signs})
    write_jsonl(os.path.join(out, "brands.jsonl"), brands)

    mentions, n = [], 0
    for pid, beta in betas.items():
        for b in r.sample(brands, 14):                            # 한 사람당 처음 보는 브랜드 언급 14개
            n += 1
            date = r.choice(["2024-09-01", "2024-11-20"]) if r.random() < 0.4 else r.choice(["2025-03-01", "2025-08-15"])
            mentions.append({"mention_id": f"M{n:04d}", "person": pid, "brand_id": b["brand_id"], "date": date,
                             "sponsored": False, "polarity": stance_of(beta, b["_latent"], r, signs=b["_signs"]), "phrase": "(모의)"})
    write_jsonl(os.path.join(out, "mentions.jsonl"), mentions)
    write_json(os.path.join(out, "_mock_synonyms.json"),          # 모의 정규화 판정이 쓰는 정답 묶음
               {**{form: f for f, (forms, *_) in FEATURES.items() for form in forms},
                **{form: "!" + f for f, forms in NEG.items() for form in forms}})   # '!' = 반대 뜻
    write_json(os.path.join(out, "_mock_c_synonyms.json"),        # v3: 모의 결과 코드북·배정이 쓰는 정답 (결과 표현 → 잠재 결과 이름)
               {cons: f"{f} 결과" for f, (_, cons, *_rest) in FEATURES.items()})
    write_json(os.path.join(out, "_mock_betas.json"), betas)       # H2f 점검용 정답 취향
    print(f"모의 자료: 사람 {len(persons)} · 발화 {len(utts)} · 브랜드 {len(brands)} · 언급 {len(mentions)} → {out}")


if __name__ == "__main__":
    main()
