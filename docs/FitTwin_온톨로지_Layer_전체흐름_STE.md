# FitTwin 전체 흐름: 온톨로지 구성과 Layer 구성 (STE 정리)

- 작성: 2026-12-07 (Claude). 기준 코드: `main` (PR #20 머지 후, `a7da82d`).
- 범위: 자료 수집부터 T6 평가까지. 주 조건은 O3다.
- 예시 run: `as5` (외모·스타일 5명: P01·P02·P03·P07·P08).

## 연구 목적과 연구 질문 (논문 초안 v1, 2026-11-30 기준)

**문제: 적합 근거 접근 불가 (fit-rationale inaccessibility).**

- 기업은 협업할 인플루언서를 주로 팔로워 수와 참여율로 고른다.
- 협업 효과는 인플루언서와 제품이 맞을 때만 나타난다.
- 인플루언서가 무엇을 왜 좋아하고 싫어하는지는 영상 발화에 흩어져 있다.
- 브랜드는 이 근거를 협업 전에 정확하게, 빠짐없이 꺼내 볼 수 없다.

**목적.**

- 공개 발화에서 특징(A) → 결과(C) → 가치(V) 사슬을 축으로 하는 인물 온톨로지를 학습한다. 이 설계 틀이 MECOL 이다.
- 그 구현 FitTwin 으로 사람별 판단 근거 지도를 만들고, 처음 보는 대상에 대한 입장을 예측한다.

**연구 질문과 이 문서의 대응.**

| RQ | 질문 | 이 문서의 절 | 가설 |
|---|---|---|---|
| RQ1 | 판단 근거를 표현하는 온톨로지는 어떤 개념과 관계로 이루어져야 하는가? | 4.4 스키마 · 4.9 입장 상자와 공리 · 4.10 HVM | 설계로 답한다 (MR1–MR4) |
| RQ2 | 그 온톨로지를 공개 영상의 발화에서 자동으로 채울 수 있는가? | 4.1–4.8 | H1a · H1b (아직 하지 않음) |
| RQ3 | 채운 온톨로지로 처음 보는 브랜드에 대한 입장을 예측하고, 협업 적합 판단을 도울 수 있는가? | 5 · 6 | H2a–H2e (입장 예측). H3 · H4 는 이 코드의 범위 밖 |

**초안 조건과 지금 조건의 대응.** 초안의 제안 조건 O1(전체)은 지금 주 조건 O3 다. 지금 코드의 O1 은 "본인 상자만" 조건이라 이름이 겹친다.

| 가설 (초안) | 지금 비교 |
|---|---|
| H2a 소개만 준 조건보다 낫다 | O3 − B0-인구 |
| H2b 원문 발췌를 준 조건보다 낫다 | O3 − B1-RAG |
| H2c 사슬 연결을 빼면 덜 정확하다 | O3 − O3-noAC (대응은 추론) |
| H2d 남의 인식 빌리기를 빼면 덜 정확하다 | O3 − O1 |
| H2e 확신이 답 > 단서 > 보류 순으로 정확하다 | O3 확신별 정확도 |
| 오염 점검 | G3-실명 (돌리지 않음) |

as5 결과와 우연 수준 비교는 `experiments/runs/fittwin/as5/diag_t6.md` 에 있다 (로컬, 정답은 LLM 정답).

## 0. 이 문서의 쓰기 규칙 (STE)

이 문서는 Simplified Technical English(STE, ASD-STE100)의 원칙을 한국어에 맞게 적용한다.

1. 한 문장에는 한 가지 내용만 쓴다.
2. 절차 문장은 짧게 쓴다. 목표는 20자–40자다.
3. 절차는 명령형으로 쓴다 ("실행한다", "확인한다").
4. 한 용어는 한 뜻으로만 쓴다. 용어는 1장의 표를 따른다.
5. 동작에는 번호를 붙인다. 순서가 있는 동작은 번호 순서대로 한다.
6. 주의 사항은 "주의:"로 시작한다. 주의 사항은 동작 앞에 둔다.

## 1. 용어

| 용어 | 뜻 |
|---|---|
| 발화 | 자막 한 구간이다. `utterances.jsonl` 의 한 줄이다. |
| 구간 (split) | 시점으로 나눈 자료다. Train · Dev · Holdout 세 가지가 있다. |
| 입장 | 한 사람이 한 대상에 대해 보인 전체 판단이다. 찬성 · 조건부 · 반대 중 하나다. |
| 대상 | 판단을 받는 물건이다. 예: "파스텔 섀도우". |
| 종류 | 대상의 상위 묶음이다. 예: "섀도우". |
| 분야 | 종류의 상위 묶음이다. 예: "뷰티", "패션". |
| 속성 의견 | 입장 안의 의견 하나다. A 꼬리표 · 의견어 · 감성을 가진다. |
| A (속성) | 대상의 성질이다. 예: "발색이 선명하다". |
| C (결과) | 그 성질이 쓰는 사람에게 주는 혜택이나 경험이다. 예: "눈매가 또렷해 보인다". |
| V (가치) | 그 결과가 왜 중요한지다. Schwartz 19 가치 중 하나다. |
| 꼬리표 | LLM 이 원문에서 뽑은 A·C 의 짧은 말이다. |
| 범주 | 꼬리표를 묶은 코드북 항목이다. A 범주(예: D02-05 발색), C 범주(예: C-13 얼굴 인상 연출). |
| 방향 | 꼬리표가 범주의 + 쪽인지 − 쪽인지다 (+1 / −1). |
| 코드북 | 범주 목록이다. A 는 `codebook.json`, C 는 `codebook_c.json` 이다. |
| 배정 | 꼬리표 하나에 범주 하나와 방향 하나를 붙이는 일이다. |
| 대기열 | 맞는 범주가 없는 꼬리표 목록이다 (`queue.csv`, `queue_c.csv`). |
| 입장 상자 | 입장 하나를 담는 온톨로지 단위다 (n-ary 패턴). |
| 사슬 | 의견 하나의 A → C → V 연결이다. |
| 질의 | T6 에서 트윈에게 주는 문제다. (사람, 대상, 종류, 분야)만 준다. |
| 정답 | Holdout 발화에서 뽑은 입장의 찬반이다. 지지 · 조건부 · 거절로 바꾼다. |
| 트윈 | 한 사람의 판단을 흉내 내는 추론 모형이다. |

## 2. 전체 흐름

```mermaid
flowchart TD
  S1[1 자료 수집<br>collect_youtube.py] --> S2[2 말뭉치 · 구간<br>build_corpus.py]
  S2 --> S3[3 표본<br>sample_as5.py]
  S3 --> S4[4 추출 T1·T2<br>extract_stances.py]
  S4 --> S5A[5a A 코드북 귀납<br>induce.py]
  S4 --> S5C[5b C 코드북<br>Claude 작성]
  S5A --> S6A[6a A 배정<br>assign.py]
  S5C --> S6C[6b C 배정<br>assign.py --slot C --manual]
  S6A --> S7[7 검증<br>label_acc.py · forms.py]
  S6C --> S7
  S6A --> S8[8 관계도 T5<br>graph.py]
  S6C --> S8
  S8 --> S9[9 HVM<br>hvm.py]
  S8 --> S10[10 θ 조정 Dev<br>tune_t6.py]
  S10 --> S11[11 T6 평가 Holdout<br>eval_t6.py · infer_t6.py]
  S11 --> S12[12 기준선<br>baselines_t6.py]
  S12 --> S13[13 대시보드<br>build_explorer.py]
```

- 온톨로지 구성은 1–9 단계다.
- Layer 구성(트윈 추론)은 10–11 단계다.
- 비교와 확인은 12–13 단계다.

## 3. 공통 규칙

주의: 아래 규칙을 어기면 평가 결과를 믿을 수 없다.

1. **시점 규칙 (MR7).** 관계도에는 Train 발화만 넣는다.
   - Train: 2024-06-30 까지.
   - Dev: 2024-07 – 2024-12. 파라미터를 정할 때만 쓴다.
   - Holdout: 2025 이후. 채점에만 쓴다.
2. **협찬 규칙.** 협찬 발화(`sponsored=true`)는 뽑지 않는다.
3. **원문 복사 규칙.** 트리거 · 의견어 · C · V 구절은 원문에 그대로 있어야 한다.
4. **실명 규칙.** 실명은 `real_names.json` 에만 둔다. 이 파일은 커밋하지 않는다.
5. **덮어쓰기 규칙.** 사람이 채우는 양식(0 · 2 · 3 · 3b · 4 · 3c)이 이미 있으면 다시 만들지 않는다.
6. **C 규칙.** C 코드북과 C 배정은 Claude 가 한다. DeepSeek 는 C 를 만들거나 배정하지 않는다.
7. **V 규칙.** V 는 원문에 이유가 있을 때만 뽑는다. 이 기준은 넓히지 않는다.

## 4. 온톨로지 구성 절차

### 4.1 자료 수집 (1 단계)

1. 영상 URL 엑셀을 준비한다.
2. `collect_youtube.py --xlsx <엑셀>` 을 실행한다.
3. 결과를 확인한다. 영상마다 설명란 · 조회수 · 자막이 `data/influencers_raw/` 에 저장된다.

주의: 이 폴더에는 실명과 자막 전문이 있다. 공개하지 않는다.

### 4.2 말뭉치와 구간 (2 단계)

1. `build_corpus.py --xlsx <엑셀>` 을 실행한다.
2. 이 스크립트는 자막을 발화로 자른다 (`chunk` 함수).
3. Train 기간 영상의 발화만 `utterances.jsonl` 에 넣는다.
4. Holdout 영상(2025 이후)의 자막은 `utterances.jsonl` 에 넣지 않는다.

### 4.3 표본 (3 단계)

1. `sample_as5.py --out data/influencers/as5` 를 실행한다.
2. 사람마다 Train 300 · Dev 150 · Holdout 150 발화를 고른다.
3. 영상마다 돌아가며 하나씩 고른다. 순서는 `random.Random(0)` 으로 섞는다.
4. 대괄호 표시(예: "[음악]")를 지운 뒤 50자 미만인 발화는 뺀다.
5. P01 · P02 는 이미 추출한 표본을 다시 쓴다.

주의: 출력 폴더가 이미 있으면 스크립트가 멈춘다.

### 4.4 추출: T1 입장 · T2 A·C·V 분해 (4 단계)

1. 구간마다 `extract_stances.py` 를 실행한다.
   - `--split Train` → `extract.jsonl`, `tags.json`
   - `--split Dev` → `extract_dev.jsonl`
   - `--split Holdout` → `extract_holdout.jsonl` (정답용. 관계도에 넣지 않는다.)
2. LLM(DeepSeek)이 발화 하나마다 아래 구조를 낸다 (스키마 acv4).

| 칸 | 개수 | 내용 |
|---|---|---|
| 입장 | 발화당 0개 이상 | 대상 · 종류 · 분야 · 전체 찬반 · 트리거 구절 |
| 속성 의견 | 입장당 0개 이상 | A 꼬리표 · 의견어 · 감성(긍정/부정/중립) |
| 결과 C | 의견당 0–1개 | C 꼬리표 · 구절 · 유형(기능 / 정서·경험) |
| 가치 V (사슬) | 결과당 0–1개 | Schwartz 19 가치 1–2칸 · 효과(지킴/해침) |
| 가치 V (입장) | 입장당 0–1개 | 결과와 이어지지 않는 이유만 |

3. C 규칙을 확인한다.
   - C 는 원문 단서가 가리키는 결과만 쓴다.
   - 단서 없는 먼 결과는 쓰지 않는다.
   - 평가어만 있는 말("좋다", "만족스럽다")은 C 가 아니다.
4. 구절이 원문에 없으면 추출기가 가장 가까운 원문 조각으로 고친다. 그래도 맞지 않으면 `grounded=false` 를 붙인다.

### 4.5 A 코드북 귀납 (5a 단계, TnT-LLM 방식)

상위 틀(A–C–V, Schwartz 19 가치)은 이론으로 고정한다. A 범주만 자료에서 만든다.

1. `induce.py --run <run> --slots A --trials 5 --human-book <사람 코드북>` 을 실행한다.
2. 스크립트는 A 꼬리표를 분야별 묶음으로 나눈다.
   - 꼬리표가 적은 분야는 "소분야"로 합친다.
3. 묶음마다 아래 순서로 범주를 만든다. 온도는 0 이다.
   1. 꼬리표를 무작위 순서로 200개씩 나눈다.
   2. 첫 200개로 초기 범주를 만든다.
   3. 다음 200개마다 범주를 갱신한다 (합치기 · 고치기 · 새로 만들기).
   4. 마지막에 검토한다 (겹침 · A/C 수준 · 양극 척도 꼴).
   5. 범주 수 상한을 지킨다. A 는 묶음당 최대 15개다.
4. 꼬리표 순서만 바꿔 5번 반복한다 (후보 5개).
5. 후보 하나를 고른다.
   - 기준: Dev 꼬리표 포괄률(범주에 들어간 언급 비율)이 가장 높은 후보.
   - 차이가 0.5%p 안이면 다른 후보와 더 닮은 쪽을 고른다.
6. 결과를 확인한다.
   - `codebook.json`: 고른 코드북.
   - `induction.md`: 후보 비교, 안정성(후보 간 ARI), 포화 곡선, 사람 코드북 비교.

범주 하나의 꼴:

| 칸 | 예 |
|---|---|
| ID | D02-05 |
| 이름 | 발색 |
| + 쪽 | 색이 선명하고 잘 표현됨 |
| − 쪽 | 색이 약하거나 원하는 색과 다름 |

주의: 반대말은 새 범주로 만들지 않는다. 같은 범주의 − 쪽으로 둔다.

### 4.6 C 코드북 (5b 단계, Claude 작성)

1. 결과 꼬리표 목록을 덩어리(250개)로 나눈다.
2. Claude 가 꼬리표를 읽고 C 범주를 만든다.
3. C 범주는 분야를 나누지 않는다. 모든 분야가 같은 목록을 쓴다.
4. 범주마다 유형을 붙인다: 기능 또는 정서·경험 (Olson & Reynolds, 1983).
5. 맞는 범주가 없는 꼬리표가 많으면 범주를 더한다. 더한 범주에는 `added` 표시를 남긴다.
   - 예: v2 에서 C-26 옷 활용 – C-29 맛, v3(as5)에서 C-30 스타일 연출 · C-31 내구성.

### 4.7 배정: T4 (6 단계)

**A 배정 (6a)**

1. `assign.py --run <run>` 을 실행한다.
2. DeepSeek 가 꼬리표 25개씩 받아 범주 하나와 방향 하나를 고른다.
3. 호출마다 범주 목록 순서를 섞는다. 섞은 seed 는 `assign_seeds.jsonl` 에 남는다.
4. 맞는 범주가 없으면 꼬리표는 대기열로 간다.
5. 결과: `assign.json`, `queue.csv`, `codebook_check.md`.

**C 배정 (6b)**

1. Claude 가 꼬리표마다 "C-xx+", "C-xx−", "없음" 중 하나를 적는다.
2. 이 배정을 `manual_c.json` 으로 모은다.
3. `assign.py --run <run> --slot C --manual manual_c.json` 을 실행한다.
4. 결과: `assign_c.json`, `queue_c.csv`, `codebook_c_check.md`.

### 4.8 검증 (7 단계)

1. `label_acc.py --run <run> --judge-slots A` 를 실행한다.
2. 문항 하나 = 배정된 범주 vs 같은 묶음의 다른 범주 하나. 순서는 무작위다.
3. 정확도 = 배정된 범주를 고른 비율이다. 우연이면 약 50% 다.
4. DeepSeek 는 A 만 판정한다.
5. 사람은 `3c_라벨정확도_확인.xlsx` (A 50 + C 50)를 채운다.
6. `forms.py --run <run>` 으로 사람 양식을 만든다.

| 양식 | 사람이 하는 일 |
|---|---|
| 0 코더 자격시험 | 10문항을 푼다. 9문항 이상이면 통과다. |
| 2 Holdout 정답 확인 | 입장이 맞는지, 찬반이 맞는지 고른다. |
| 3 · 3b 배정 확인 | 꼬리표마다 범주와 방향을 고른다 (모델 답은 숨김). |
| 3c 라벨 정확도 | 두 범주 중 맞는 것을 고른다. |
| 4 추출 코딩 | 발화 원문만 보고 입장 · 의견 · C · V 를 적는다. |

주의: Claude 가 채운 판정은 사람 판정으로 보고하지 않는다.

### 4.9 관계도: T5 입장 상자 (8 단계)

1. `graph.py --run <run>` 을 실행한다.
2. 스크립트는 Train 추출로 입장 상자를 만든다. 결과는 `graph.json` 이다.

입장 상자의 구조 (W3C n-ary 패턴):

```text
입장 상자
├─ 주체 holder (정확히 1)
├─ 대상 topic · 종류 kind · 분야 domain (정확히 1)
├─ 전체 찬반 polarity (정확히 1: 찬성 / 조건부 / 반대)
├─ 속성 의견 opinions (0개 이상)
│   ├─ A 꼬리표 · 의견어 · 감성
│   ├─ A 범주 · 방향 (T4)
│   └─ 결과 C (0–1)
│       ├─ C 꼬리표 · 유형 · C 범주 · 방향 (T4-C)
│       └─ 가치 V (0–1: Schwartz 칸 1–2 · 지킴/해침)
├─ 입장 가치 V_stance (0–1, 결과와 이어지지 않는 이유)
└─ 근거 발화 evidence (1개 이상, 모두 본인 · Train)
```

3. 스크립트는 공리를 검사한다. 결과는 `check.md` 다.

| 공리 | 검사 내용 |
|---|---|
| N1 | holder · topic · polarity 가 정확히 하나씩 있다. |
| N2 | 감성은 셋 중 하나다. C 는 0–1개다. V 는 1–2칸이다. |
| N3 | 근거 발화가 하나 이상이고 모두 본인 발화다. |
| N4 | 근거 발화가 모두 Train 이다. |
| N11 | A 범주가 있으면 방향도 하나 있다. |
| N13 | 트리거 · 의견어 구절이 원문에 있다. |
| N5–N10, N12, N14–N17 | 보고 항목이다 (예: N12 A 대기열, N15 C 대기열). |

### 4.10 HVM: 위계적 가치 지도 (9 단계)

1. `hvm.py --run <run> --cutoff 3` 을 실행한다.
2. 의견 하나를 사슬 하나로 센다.
   - A → C: 의견에 C 범주가 있을 때.
   - C → V: 결과에 가치가 있을 때.
   - A → V: 간접 연결로 센다.
3. 함의 행렬의 칸은 "직접.간접" 연결 수다.
4. 연결 수가 cutoff 이상인 직접 연결만 지도에 그린다.
5. 결과: `hvm/hvm.md` (Mermaid 지도), `implication_matrix.csv`, 사람별 `hvm_<P>.md`.

## 5. Layer 구성: T6 트윈 추론 (O3)

질의는 (사람 P, 대상, 종류, 분야)다. 트윈은 찬반을 받지 않는다. 트윈은 지지 · 조건부 · 거절 중 하나와 확신을 낸다.

```mermaid
flowchart LR
  Q[질의<br>P · 대상 · 종류 · 분야] --> S0[Stage 0<br>대상 계층에 놓기]
  S0 --> L1[Layer 1<br>사람 유사도 Sim]
  S0 --> L2[Layer 2<br>속성 인식 모으기 π · m]
  L1 --> L2
  L1 --> L3[Layer 3<br>본인 취향 β̂ · HB]
  L2 --> U[판단 U = Σ π·m·β̂]
  L3 --> U
  U --> OUT[입장 · 확신]
```

### 5.1 Stage 0: 대상을 계층에 놓기

1. 질의의 대상 이름을 관계도의 대상과 비교한다.
2. 이름 표기를 먼저 통일한다 (띄어쓰기, 끝의 "제품", 외래어 표기 변이).
3. 글자가 같거나 임베딩(e5) 유사도가 문턱 이상이면 같다고 본다.
   - 같은 대상: 유사도 ≥ 0.92 (`tau_topic`)
   - 같은 종류: 유사도 ≥ 0.90 (`tau_kind`)
4. 처음 보는 대상 = 그 사람의 Train 대상 중 같은 대상이 없는 질의.

### 5.2 Layer 1: 사람 유사도 (사람 단위, 분야와 무관)

```text
Sim(P,Q) = max( λ, √( max(ε, S_C) · max(ε, S_V) ) )
```

1. S_C 를 계산한다. S_C = 두 사람의 C 범주 언급 분포의 코사인이다.
2. S_V 를 계산한다. S_V = 두 사람의 Schwartz 19 가치 언급 분포의 코사인이다.
   - 찬반은 보지 않는다.
   - 추론된 가치는 0.5배로 센다 (`infer_v_weight`).
3. 두 값의 기하평균을 쓴다. 두 값이 모두 높아야 Sim 이 높다.
4. 요소별 하한 ε 를 쓴다 (`cv_eps` = 0.1). 한 값이 0 이어도 Sim 이 0 이 되지 않는다.
5. 전체 하한 λ 를 쓴다 (`lam` = 0.05).

근거: 결과–가치 연결은 사람 쪽 동기다 (ter Hofstede et al., 1998).

### 5.3 Layer 2: 속성 인식 모으기

1. 후보 의견을 모은다. 후보 = 질의와 같은 분야의 모든 사람의 의견.
2. 의견마다 무게를 계산한다.

```text
무게 = 관련도 × Sim(P, 의견 주인)
관련도 = 계층 관련도 × max(ε_AC, A·C 겹침)
계층 관련도 = 같은 대상 1.0 · 같은 종류 0.5 · 같은 분야 0.25 · 다른 분야 0
```

3. A·C 겹침을 계산한다.
   - 의견 상자의 (A 범주 + C 범주) 벡터와 "질의 대상의 A·C 윤곽"의 코사인이다.
   - 질의 대상의 A·C 윤곽 = 계층 후보 상자들의 A·C 벡터를 계층 관련도로 가중 합한 값이다.
   - 하한 ε_AC 를 쓴다 (`ac_eps` = 0.1).
4. 가까운 의견을 먼저 쓴다.
   - 같은 대상 · 종류 의견이 3개(`near_min`) 이상이면 같은 분야의 다른 물건 의견은 뺀다.
   - 본인 의견은 빼지 않는다 (`keep_own`).
5. A 범주 f 마다 두 값을 낸다.
   - π(f): 속성 비중 (무게의 비율).
   - m(f): 방향 가중평균 (−1 … +1).

주의: Layer 2 는 남의 찬반을 빌리지 않는다. 남의 속성 인식(어떤 성질을 보는지)만 빌린다.

근거: 속성–결과 연결은 제품 쪽 지식이다 (ter Hofstede et al., 1998). 소비자는 제품을 결과로 범주화한다 (Gutman, 1982).

### 5.4 Layer 3: 본인 취향 β̂ (계층 베이즈)

1. 본인 평가 e 를 계산한다. e = 의견 감성 × 방향이다.
2. HB 모형을 맞춘다 (`hb_taste.py`, PyMC NUTS, 체인 2개).

```text
β[p,f] ~ N(μ_f, σ_f)
e      ~ N(β[p,f], σ_e)
κ_f    = σ_e² / σ_f²
```

3. 근거가 적은 속성은 사전값 쪽으로 당긴다.

```text
β̂(P,f) = (n · 본인 평균 + κ_f · 사전값) / (n + κ_f)
사전값   = Σ_Q Sim(P,Q) · β̂(Q,f) / Σ_Q Sim(P,Q)
```

   - Q = P 를 뺀, 그 속성에 의견이 있는 사람.
   - 아무도 없으면 사전값 = μ_f 다.

### 5.5 판단과 확신

1. 판단 점수를 계산한다 (다속성 태도 모형, Fishbein, 1963).

```text
U = Σ_f π(f) · m(f) · β̂(P,f)
```

2. U 를 입장으로 바꾼다.
   - U ≥ θ → 지지
   - U ≤ −θ → 거절
   - 그 사이 → 조건부
3. 본인 근거 비중을 계산한다.

```text
c = Σ_f π(f) · n / (n + κ_f)
```

4. c 를 확신으로 바꾼다.
   - c ≥ 0.6 → 답
   - c < 0.3 → 보류
   - 그 사이 → 단서

## 6. 파라미터 정하기와 평가

### 6.1 θ 조정 (10 단계, Dev 만 사용)

1. `tune_t6.py --run <run> --persons <사람들>` 을 실행한다.
2. 스크립트는 Dev 질의마다 U 를 한 번 계산한다.
3. θ 후보(0.05 – 0.6)마다 입장을 다시 자른다.
4. 조건마다 Dev macro-F1 이 가장 높은 θ 를 고른다. 같으면 0.25 에 가까운 θ 를 고른다.
5. 결과: `params_t6.json`, `tune_t6.md`.

주의: Holdout 으로 θ 를 정하지 않는다.

### 6.2 T6 평가 (11 단계, Holdout)

1. `eval_t6.py --run <run> --persons <사람들>` 을 실행한다.
2. 질의를 만든다. Holdout 입장 하나 = 질의 하나다. 찬반이 있는 입장만 쓴다.
3. 정답을 바꾼다: 찬성 → 지지, 조건부 → 조건부, 반대 → 거절.
4. 사람 확인 양식을 채웠으면 `--gold-check 2_Holdout_정답_확인.xlsx` 를 준다.
5. 결과를 읽는다 (`eval_t6.md`).
   - 조건별 macro-F1 · 정확도 · 커버리지 · 확신별 정확도.
   - 본인 경험 단계별 결과 (① 같은 대상 ② 같은 종류만 ③ 같은 분야만 ④ 분야도 처음).
   - 짝지은 부트스트랩 95% 구간 (예: O3 − O2-HB).

### 6.3 비교 조건

| 조건 | 무엇을 바꾸나 |
|---|---|
| MAJ | 본인 Train 최다 찬반. 바닥선이다. |
| O1 | 본인 상자로만 투표한다. 빌리지 않는다. |
| O2-HB | v2 (12/03). Sim = 속성 일치 S_A + 가치 S_V, 관련도 = 계층만, Layer 3 = 전체 평균 μ. |
| **O3** | 주 조건. 5장의 전체 구성. |
| O3-noV | Layer 1 에서 V 를 뺀다 (Sim = S_C). |
| O3-noC | Layer 1 에서 C 를 뺀다 (Sim = S_V). |
| O3-noAC | Layer 2 에서 A·C 관련도를 뺀다. |
| O3-L3mu | Layer 3 사전값을 전체 평균 μ 로 바꾼다. |
| O3-V4 | 가치를 상위 4묶음으로 줄인다. |
| O2-pol | 대조군. 남의 찬반을 그대로 평균한다. |

### 6.4 LLM 기준선 (12 단계)

1. `baselines_t6.py --run <run> --data <자료> --conds <조건들>` 을 실행한다.
2. 기준선은 T6 와 같은 질의 · 정답을 쓴다.

| 기준선 | LLM 에게 주는 것 |
|---|---|
| B1-RAG | 가명 + 본인 Train 원문 발췌 k개 (e5 검색, 기본 k = 8) |
| B1-RAG+분포 | B1-RAG + 본인 Train 찬반 비율 한 줄 |
| B2-원문 | 가명 + 본인 Train 원문 전체 |
| B0-인구 | 가명 + 짧은 소개 |
| G3-실명 | 실명만 (로컬 전용) |

주의: 기준선은 DeepSeek 비용이 든다. 실행 전에 질의 수로 비용을 추정한다.

### 6.5 대시보드 (13 단계)

1. `build_explorer.py --run <run> --data <자료> --ref O3` 를 실행한다.
2. 스크립트는 결과 파일을 읽기만 한다. API 를 부르지 않는다.
3. 결과: `explorer/index.html`. 실명은 "[실명 가림]"으로 바뀐다.
4. 로컬 서버로 연다 (`.claude/launch.json` 의 `as5-explorer`).

## 7. 실행 순서 예 (as5)

```bash
.venv-st/bin/python experiments/fittwin/sample_as5.py --out data/influencers/as5
# 추출: Train · Dev · Holdout
.venv-st/bin/python experiments/fittwin/extract_stances.py --run as5 --data data/influencers/as5 --persons P01,P02,P03,P07,P08 --split Train
.venv-st/bin/python experiments/fittwin/extract_stances.py --run as5 --data data/influencers/as5 --persons P01,P02,P03,P07,P08 --split Dev
.venv-st/bin/python experiments/fittwin/extract_stances.py --run as5 --data data/influencers/as5 --persons P01,P02,P03,P07,P08 --split Holdout
# A 코드북 귀납 · 배정 · 검증
.venv-st/bin/python experiments/fittwin/induce.py --run as5 --data data/influencers/as5 --slots A --trials 5 --human-book experiments/runs/fittwin/mid_yt/codebook.json
.venv-st/bin/python experiments/fittwin/assign.py --run as5
# C 배정 (Claude 가 만든 manual_c.json · codebook_c.json)
.venv-st/bin/python experiments/fittwin/assign.py --run as5 --slot C --manual experiments/runs/fittwin/as5/manual_c.json
.venv-st/bin/python experiments/fittwin/label_acc.py --run as5 --judge-slots A
# 관계도 · 양식 · HVM
.venv-st/bin/python experiments/fittwin/graph.py --run as5
.venv-st/bin/python experiments/fittwin/forms.py --run as5
.venv-st/bin/python experiments/fittwin/hvm.py --run as5
# T6
.venv-st/bin/python experiments/fittwin/tune_t6.py --run as5 --persons P01,P02,P03,P07,P08
.venv-st/bin/python experiments/fittwin/eval_t6.py --run as5 --persons P01,P02,P03,P07,P08
.venv-st/bin/python experiments/fittwin/baselines_t6.py --run as5 --data data/influencers/as5 --conds "B1-RAG,B1-RAG+분포,B0-인구"
.venv-st/bin/python experiments/fittwin/explorer/build_explorer.py --run as5 --data data/influencers/as5 --ref O3
```

## 8. 단계별 DeepSeek 사용

| 단계 | DeepSeek 호출 |
|---|---|
| 추출 (extract_stances) | 있음 |
| A 귀납 (induce) | 있음 (가장 큼: 후보 5개) |
| A 배정 (assign) | 있음 |
| C 코드북 · C 배정 | 없음 (Claude) |
| 라벨 정확도 (label_acc --judge-slots A) | 있음 |
| graph · forms · hvm · tune_t6 · eval_t6 · explorer | 없음 |
| 기준선 (baselines_t6) · 이유 평가 (reason_t6) | 있음 |

## 9. 참고 문헌

- Boughanmi, K., et al. (2025). 고객이 지각하는 혜택으로서의 결과 정의, 코더 자격시험.
- Fishbein, M. (1963). 다속성 태도 모형.
- Gutman, J. (1982). 수단–목적 사슬.
- Olson, J. C., & Reynolds, T. J. (1983). 결과 유형 (기능 / 심리사회).
- Reynolds, T. J., & Gutman, J. (1988). 래더링과 HVM.
- Schwartz, S. H., et al. (2012). 19 가치.
- ter Hofstede, F., Audenaert, A., Steenkamp, J.-B. E. M., & Wedel, M. (1998). APT (AC · CV 연결).
- Wan, M., et al. (2024). TnT-LLM. arXiv:2403.12173.
