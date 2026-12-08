# FitTwin — 인플루언서 판단 근거 온톨로지로 브랜드 협업 적합도 추론

덱 `MECOL_FitTwin_DSR_v2` (2026-12-01)의 설계를 코드로 옮긴 것입니다. 기존 P01 파일럿(`experiments/ontology`)은 그대로 두고,
그 추출 프롬프트(A·C·V 세 질문 칸)와 정리 함수만 가져다 씁니다. 모든 명령은 저장소 루트에서 실행합니다.

## 중간 발표판: T1–T6, P01·P02 (2026-12-02, 덱 v3)

브랜드 지도(T7) 없이, 인터뷰 Holdout 답에 나온 대상을 질의로 써서 "처음 보는 대상의 찬반"을 예측합니다.
설계는 덱 `MECOL_FitTwin_DSR_v3`(11쪽 코드북, Figure 5 Stage 0 + Layer 1–3)를 따릅니다. 아래 표준 파이프라인(T7·평가 2)은 그대로 둡니다.

| 덱 | 파일 | 하는 일 |
|---|---|---|
| 자료 준비 | `prep_anon.py` | 인터뷰 자료(data/anon 형식) → data/influencers. 날짜가 흐려서 자료의 split(Train/Holdout)을 그대로 씀 |
| T1·T2 | `extract_stances.py` (`--split Train/Dev/Holdout`) | **A·C·V v2** (12/04): 입장(대상·종류·분야·전체 찬반·트리거) 아래 **속성 의견 여러 개**(A 꼬리표·의견어·감성) + **C 결과**(원문 단서가 있을 때 LLM이 추론해 씀, 단서 구절 필수) + 가치 V(**Schwartz 19칸**, 이유를 말했을 때만, 억지로 고르지 않음). 예시 5개를 지시문에 넣음. 구절은 원문 복사 제약. Holdout 추출은 정답용으로 따로 저장 |
| T3 | `codebook.py` | 도메인별 **속성 범주** 초안(LLM, 양극 척도, 반대말은 같은 범주의 −쪽) → 사람 검토 → `--apply` 로 v1 고정. 꼬리표가 적은 도메인은 **소분야(S-)**로 모아 그 도메인들만 씀. 공통 범주(G-)는 기본으로 만들지 않음 (`--common` 을 켤 때만 LLM 후보 → 사람 채택) |
| T3-C | `codebook.py --slot C` | (v3) 결과(C) 꼬리표로 **분야 공통 결과 범주** 초안(양극 척도, A 바로 위 한 단계) → 사람 검토(`1b_결과코드북_검토.xlsx`) → `--apply` 로 `codebook_c.json` |
| T4 | `assign.py` | A 꼬리표 → 범주 + 방향(닫힌 배정). 맞는 범주가 없으면 대기열(queue.csv) |
| T4-C | `assign.py --slot C` | (v3) C 꼬리표 → 결과 범주 + 방향(닫힌 배정, 분야 구분 없음). `assign_c.json`, 대기열 `queue_c.csv` |
| T5 | `graph.py` | 입장 상자에 도메인·종류, 의견마다 범주·방향·감성(+ v3 결과 범주·방향). 공리 N2(의견 단위로 고침)·N8–N16 (N14 V 말이 C 되풀이, N15 C 미배정, N16 19칸 밖 가치) |
| T6 | `infer_t6.py` · `eval_t6.py` | Stage 0 대상 계층 → Layer 1 같은 대상 짝의 속성 일치 + 가치 언급 분포(찬반 무관) → Layer 2 대상 계층 관련도(같은 분야 안에서만)로 속성 인식 모으기(숫자만; 같은 대상·종류 의견이 3개 이상이면 같은 분야의 다른 물건 의견은 뺌, 단 본인 가까운 의견이 3개 미만이면 본인 의견은 남김. 대상·종류 이름은 표기 변이를 맞춰 비교) → Layer 3 **계층 베이즈(HB) 취향 점수**(`hb_taste.py`, PyMC: 사람 간 퍼짐을 데이터에서 추정, Sim 안 씀) + 다속성 합산. 본인 평가 e = **의견 감성 × 방향** |
| T6 v3 | `infer_t6.py` (`TwinV3`) · `eval_t6.py` | (12/04, 조건 **O3**) Layer 1 **C·V 사람 유사도** Sim = max(λ, √(max(ε,S_C)·max(ε,S_V))) (12/06 기하평균) (분야와 상관없는 사람 단위) → Layer 2 **계층 후보 × A·C 관련도** (질의 대상의 A·C 윤곽을 후보에서 추정, 관련도 = 계층 관련도 × max(ε_AC, A·C 겹침) (12/06, 예전 0.5 + 0.5·겹침)) → Layer 3 **HB + C·V 이웃 사전값** (근거가 적은 속성은 C·V 가 닮은 사람들의 β̂ 를 Sim 으로 가중한 평균 쪽으로). 제거 실험 O3-noV · noC · noAC · L3mu · V4. 보고: 본인 경험 단계별(①–④) macro-F1, O3 − 각 조건 부트스트랩, w_C 민감도, 사람 단위 S_C·S_V 표. 설계 문서: 프로젝트 문서 `MECOL_T6_v3설계_CV유사도_AC관련도_HB` |
| 사람 라벨링 | `forms.py` (+ `codebook.py`) | 양식 1–4 만들기와 채점 |
| 한 번에 | `run_mid.py` | 위 순서대로 |
| 프롬프트 기준선 | `baselines_t6.py` | eval_t6 와 같은 질의·정답으로 B1-RAG(가명+본인 발췌 k개) · B2-원문(가명+Train 원문 전체) · B0-인구(가명+인구통계 소개) · G3-실명(실명만). 결과 baselines_t6.md (O2-HB 와 짝지은 부트스트랩). B1-RAG+분포 = RAG + 본인 Train 입장 분포 한 줄, `@k` 로 발췌 수. 새 호출부터 원시 응답·해석 성공·검색 발췌·완성 프롬프트(실명 조건 제외) 저장 |
| 개발 구간 조정 | `sample_dev_t6.py` → `extract_stances.py --split Dev` → `tune_t6.py` · `baselines_t6.py --split Dev` | 개발 구간(2024-07~12) 입장으로 θ 를 조건마다 고름 (params_t6.json, eval_t6.py 가 읽음), 기준선 설정(k·분포 유무)도 같은 질의로 고름. Holdout 은 보지 않음 |
| 이유 평가 | `reason_t6.py` | 정답 이유(Holdout 의견 → 배정 범주·감성) 와 각 조건이 낸 이유를 범주 집합 F1·감성 일치로 비교. LLM 기준선은 이미 낸 reason 문장을 정답과 같은 추출기·배정으로 범주화 (예측 LLM 에는 범주 목록을 주지 않음). 온톨로지는 결론 + 비중 큰 범주 k개(2·3, 개발 구간에서)의 근거로 LLM 이 한 문장을 쓰게 해 같은 추출·배정을 거침 (온톨로지 문장, reason_verbal.jsonl), 범주를 바로 채점한 값도 참고로 냄. 결과 reason_t6.md · reason_t6_rows.csv, 사람 확인 표본 labeling/5_이유평가_확인.xlsx · 6_온톨로지문장_확인.xlsx (run 폴더, 있으면 덮어쓰지 않음) |
| 의견 조각 평가 | `aspect_t6.py` | (12/04) ASQP(Zhang et al., 2021) 식 정확히 일치 채점. 의견 조각 = (속성 범주, 방향 +/−, 감정, 결과 범주, 결과 방향) — 칸이 모두 정답과 같아야 맞힘. 수준 ① 속성 범주 ② +방향 ③ +감정(주 지표) ④ +결과 ⑤ 결과만, micro 정밀도·재현율·F1 + 질의별 F1. 온톨로지 조건은 π 순 범주에 방향 = m 의 부호, 감정 = 방향 × β̂ 의 부호, 결과 = 그 범주 의견들의 결과 중 무게 최대. 몇 개 낼지(상위 k·π 문턱)와 중립 문턱 ε 는 개발 구간에서. FREQ 기준선, reason_t6 의 이유 문장 추출이 있으면 LLM 기준선도. 보고: O3 − 각 조건 부트스트랩, 어디서 틀렸나(범주 못 냄/방향/감정), 경험 단계별·사람별. 결과 aspect_t6.md · aspect_t6_rows.csv · aspect_params.json. 시험 실행 주의사항: `docs/T6_의견조각평가_시험실행_주의사항.md` |
| 검증 대시보드 | `explorer/build_explorer.py` (+ `explorer/explorer.html` 틀) | run 폴더를 읽기만 해서 HTML 한 파일로: 결과 재계산·대조, 데이터 흐름, LLM 프롬프트·원시 응답(LLM 캐시에서), O1·O2-HB 단계별 값(재계산해 저장된 U 와 대조), 사례 비교, 이유 평가(reason_t6.py 결과가 있으면). 산출물은 run 폴더 explorer/ (로컬 전용, 실명 가림) |

가중치 민감도: `eval_t6.py` 가 Layer 1 가중치 w_A = 0, 0.25, 0.5, 0.75, 1 의 O2-HB 결과를 고르지 않고 전부 표로 냄(`--w-grid`, `sens_w_t6.csv`). 인터뷰 자료에는 개발 구간이 없어 0.5/0.5 를 미리 정했기 때문.

비교 조건: MAJ(본인 최다 찬반) · O1(본인 것만) · O2-HB(v2, 12/03) · **O3(주 조건, 12/06)** · O2-simprior(12/03 이전 Layer 3: 사전값 = Sim 가중 닮은 사람 평균, κ 고정) · O2-HB-all(Layer 2 에서 먼 의견까지 전부 반영, 12/03 이전) · O2-HB-Vsigned(가치 분포를 찬반 × 효과 부호로, 12/03 이전 방식) · O2-HB-Vonly(유사도를 가치로만) · O2-HB-Aonly(유사도를 속성 일치로만, V 기여 확인) · O2-HB-flat(범주 대신 임베딩 군집) · O2-pol(남의 찬반을 그대로, 대조군) · O2-HB-class(`--with-class`, 2명 승격 클래스).
파일럿의 O2(남의 상자 문장을 프롬프트에 넣음)는 `experiments/ontology` 결과를 그대로 인용합니다.

```bash
# 자료 준비 (한 번)
python3 experiments/fittwin/prep_anon.py --src data/anon --person P01 --pseudonym 노라 --intro "패션 크리에이터"
python3 experiments/fittwin/prep_anon.py --src <P02 자료 폴더> --person P02 --pseudonym <가명> --intro "<짧은 소개>"
# 실행
.venv-st/bin/python experiments/fittwin/run_mid.py --run mid --data data/influencers --persons P01,P02
# 사람 검토 반영
.venv-st/bin/python experiments/fittwin/codebook.py --run mid --apply 1_코드북_검토_채움.xlsx
.venv-st/bin/python experiments/fittwin/run_mid.py --run mid --data data/influencers --persons P01,P02 --stages assign,graph,eval,forms
.venv-st/bin/python experiments/fittwin/eval_t6.py --run mid --persons P01,P02 --gold-check 2_Holdout_정답_확인_채움.xlsx
python3 experiments/fittwin/forms.py --run mid --score-assign 3_속성범주_배정_확인_채움.xlsx
python3 experiments/fittwin/forms.py --run mid --score-coding 4_추출_코딩_코더1.xlsx,4_추출_코딩_코더2.xlsx
```

사람 라벨링 (양식은 `experiments/runs/fittwin/<run>/labeling/`, 로컬 전용). 양식 0 · 2 · 3 · 3b · 4 는 **이미 있으면 덮어쓰지 않습니다** (채운 답 보호, 정답 열쇠 `_key_*.json` 도 그대로). 다시 추출하거나 코드북을 바꾼 뒤 새 빈 양식이 필요하면 예전 파일 이름을 바꾸고 다시 실행합니다.

| 양식 | 무엇을 | 왜 | 양 (P01·P02) |
|---|---|---|---|
| 1_코드북_검토 | 범주마다 유지/수정/삭제/합치기, 선행연구 대응. 범주 추가 시 도메인 칸 필수 | 계산에 쓰는 범주 목록을 사람이 확정 (v1) | 도메인당 범주 3–15개 |
| 2_Holdout_정답_확인 | 이 대상에 대한 입장이 있나, 찬반 (모델 찬반은 숨김) | T6 정답의 질 | Holdout 입장 전부 |
| 3_속성범주_배정_확인 | 꼬리표마다 범주·방향 (모델 답은 숨김) | LLM 배정 신뢰도 κ | 100개 |
| 4_추출_코딩 | 발화 원문만 보고 입장 · 속성 의견(의견어·범주·방향·감성) · C(선택) · V | T1–T2 추출 정확도 (입장 F1, 의견 F1 세 수준, 찬반 κ) | 사람당 20발화 |

### 12/06 추가: HVM 사슬 · 추출 설정 시험 · 사람–모델 검증 (Boughanmi et al., 2025 참고)

| 무엇 | 파일 · 옵션 | 하는 일 |
|---|---|---|
| 사슬 추출 (acv3) | `extract_stances.py` | 가치 V 를 **결과 C 안에** 둠 (A → C → V 사슬). C 와 무관한 이유만 입장 V 로 남음. `--context 1` = 앞뒤 구간을 읽기 전용 맥락으로 줌 (C·V 단서 구절은 맥락에서 와도 됨, `src`='맥락'). `--layers staged` = A → C → V 를 따로 세 번 호출 (호출 약 3배) |
| 범주 순서 섞기 | `assign.py --order shuffle` (기본) · `--reps K` | 배정 호출마다 범주 목록 순서를 섞음 (첫 범주 쏠림 방지, 씨앗은 `assign_seeds*.jsonl`). `--reps` 로 K번 배정해 다수결, 흔들린 꼬리표는 `assign_unstable.csv` 와 대기열 '경계 모호' 칸 |
| 코드북 점검 | `assign.py` → `codebook_check.md` · `codebook_c_check.md` | 배정 비율(덮는 비율), 언급 1% 미만 범주(합치기 후보). `codebook.py --sample N` = 꼬리표 표본으로 초안. 결과 유형(기능적·심리사회적) 칸 |
| HVM | `hvm.py` (`run_mid.py` 단계 `hvm`) | 사슬로 A→C·C→V 직접 연결, A→V 간접 연결 세기 → 함의 행렬(`implication_matrix.csv`, 칸 = 직접.간접), 문턱 표, Mermaid 지도(`hvm.md`, 사람별 `hvm_<P>.md`). `--cutoff 3 --unit chains|persons` |
| 코더 자격시험 | `forms.py` → `0_코더_자격시험.xlsx` (+ 정답지) · `--score-quiz` | 10문항 (층 구분 3 · 범주 2 · A→C 1 · 함정 1 · C→V 1 · 감성 2), 9개 이상 통과. 정답지는 LLM 초안이라 연구자가 먼저 확인. 양식 4는 20발화씩 세션 칸 |
| 사람–모델 검증 | `validate_t6.py --coding 4_채움.xlsx [--twins]` | 층별(A·C·V·A→C·C→V) 일치도·Krippendorff α·F1, 발화당 언급 수 KS, A 상관 행렬 Jennrich(기술 지표), 감성 일치, `--twins` = 같은 표본을 사람 코딩 / 모델 추출로 만든 두 트윈의 Holdout macro-F1. 결과 `validate_t6.md` |
| 추출 설정 요인 시험 | `factorial_t6.py --n 100` → `--extract` → `--score 4f_채움.xlsx` | 맥락(0/1) × 층(한 번에/층별) × 순서(고정/섞기) 8조합을 같은 표본에 돌려 사람 코딩과 비교, 로지스틱 회귀(상호작용 포함)와 호출·토큰 비용. 결과 `factorial_t6.md` |

```bash
.venv-st/bin/python experiments/fittwin/hvm.py --run mid --cutoff 3
python3 experiments/fittwin/forms.py --run mid --score-quiz 0_코더_자격시험_코더1.xlsx
.venv-st/bin/python experiments/fittwin/validate_t6.py --run mid --coding 4_추출_코딩_코더1.xlsx --twins
.venv-st/bin/python experiments/fittwin/factorial_t6.py --run mid --n 100 --persons P01,P02,P03,P04
```

### 12/06 추가 2: 코드북 자동 귀납 — 사람은 통합 대신 검증 (TnT-LLM, Wan et al., 2024)

상위 틀(A–C–V, Schwartz 19 가치)은 이론으로 고정하고 A·C 범주만 데이터에서 귀납합니다. 사람이 하던 통합(양식 1·1b 검토)을 정해진 절차가 대신하고, 사람은 배정이 맞는지 검증만 합니다.

| 무엇 | 파일 | 하는 일 |
|---|---|---|
| ① 귀납 | `induce.py` | Train 꼬리표를 무작위 순서로 200개씩 나눠 초기 → 갱신(묶음마다 합치기·고치기·새로 만들기) → 검토(겹침·A/C 수준·양극 척도). 범주 수 상한(A 분야당 15, C 25), 온도 0 |
| ② 선택 · 안정성 | `induce.py --trials 5` | 순서만 바꿔 5번 귀납 → 개발 구간 꼬리표 포괄률이 가장 높은 후보를 `codebook.json` · `codebook_c.json` (v1-tnt) 으로. 후보끼리 분할 일치 ARI. 확정 코드북이 이미 있으면 멈춤 (`--force`) |
| ③ 포화 곡선 | `induction/saturation.csv` · `induction.md` | 미니배치마다 범주 수 · 새로 생김 · 합침 · 빠짐 (꼬리표는 포화하지 않으므로 범주 단위) |
| ④ 사람 검증 | `label_acc.py` (+ 양식 3 · 3b) | 배정 범주 vs 같은 묶음의 무작위 범주 짝 비교. LLM 이 전체를 판정, 사람은 `3c_라벨정확도_확인.xlsx` 100문항 → `--score` 로 사람 정확도 · 사람–LLM 일치(κ) |
| ⑤ 사람 코드북 비교 | `induce.py --human-book` | 같은 Train 속성 꼬리표를 사람이 검토한 코드북에도 배정 → ARI · 범주 대응표 · 포괄률 비교 |

```bash
.venv-st/bin/python experiments/fittwin/extract_stances.py --run mid_yt_v3 --data data/influencers/mid_yt_dev --persons P01,P02 --split Dev
.venv-st/bin/python experiments/fittwin/induce.py --run mid_yt_v3 --trials 5 --human-book experiments/runs/fittwin/mid_yt/codebook.json
.venv-st/bin/python experiments/fittwin/assign.py --run mid_yt_v3 && .venv-st/bin/python experiments/fittwin/assign.py --run mid_yt_v3 --slot C
.venv-st/bin/python experiments/fittwin/label_acc.py --run mid_yt_v3            # 채운 뒤: --score 3c_라벨정확도_확인_채움.xlsx
```
다음 단계(아직 없음): 범주 상한 민감도(C 15/25/35), 대기열이 많아지면 갱신 지시문으로 v2.

### 12/06 추가 3: 결과(C) = 고객이 지각하는 혜택·경험 (추출 acv4) · C 는 Claude 가 코딩

- **정의:** C 는 그 성질이 쓰는 사람에게 주는 혜택이나 경험이다. 기능 혜택(몸·생활에 생기는 일)과 정서·경험 혜택(느끼는 감정·경험)을 모두 넣는다. Boughanmi et al.(2025)의 "attributes capture the benefits customers seek"를 따르고, 유형 구분은 Olson & Reynolds(1983)의 기능적·심리사회적 결과를 따른다.
- **추출 `extract_stances.py` (schema acv4):**
  - v3 의 "A 바로 위 한 단계만 · 자신감 X" 규칙을 뺐다.
  - 대신 "원문 단서가 가리키는 결과만 쓰고, 단서 없는 먼 결과는 덧붙이지 않는다"는 규칙을 넣었다.
  - `consequence.type` 은 `기능` 또는 `정서·경험`이다.
  - 평가어만 있는 말(좋다, 만족스럽다)은 여전히 C 가 아니다.
  - V 규칙은 바꾸지 않았다 (엄격 기준 유지).
- **C 코드북 · 배정:** LLM API 를 쓰지 않고 Claude(대화 안)가 꼬리표를 읽고 직접 만들고 배정했다 (`codebook_c.json` method `claude`). 배정은 `assign.py --slot C --manual 배정.json` 으로 표준 파일(assign_c.json · csv · 대기열 · 점검표)에 쓴다. `assigned_by` 칸에 누가 배정했는지 남는다.
- **검증:**
  - `label_acc.py --judge-slots A` 로 DeepSeek 은 A 만 판정한다.
  - C 의 독립 검증은 사람 3c 다. Claude 가 자기 배정을 판정하는 것은 독립 검증이 아니다.
  - Claude 가 채운 판정은 `--score 파일 --who Claude` 로 '## Claude 판정' 절에 따로 적는다 (사람 판정으로 보고하지 않음).
  - `--extra N` 은 사람 양식 밖 문항 N개로 `3c_추가표본.xlsx` 를 만든다.

```bash
.venv-st/bin/python experiments/fittwin/extract_stances.py --run mid_yt_v4 --data data/influencers/mid_yt --persons P01,P02 --split Train   # Holdout · Dev 도
.venv-st/bin/python experiments/fittwin/induce.py --run mid_yt_v4 --data data/influencers/mid_yt --slots A --trials 5 --human-book experiments/runs/fittwin/mid_yt/codebook.json
.venv-st/bin/python experiments/fittwin/assign.py --run mid_yt_v4 && .venv-st/bin/python experiments/fittwin/assign.py --run mid_yt_v4 --slot C --manual 배정.json
.venv-st/bin/python experiments/fittwin/label_acc.py --run mid_yt_v4 --judge-slots A --extra 400
```

T6 파라미터는 `ftcommon.T6_PARAMS`(미리 정한 값). 인터뷰 자료에는 개발 구간이 없어 Holdout으로 조정하지 않습니다.

## 덱 ↔ 코드 대응

| 덱 | 파일 | 하는 일 |
|---|---|---|
| T1 입장 추출 · T2 A·C·V 분해 (MR1·MR2·MR4) | `extract_stances.py` | 협찬 발화·Train 밖 발화 제외 → 입장마다 대상·범주·찬반·A·C·V·원문 구절 |
| T3–T4 꼬리표 정규화·2명 승격 (MR3) | `promote.py` | 임베딩 후보 묶음 → LLM 의미 판정 → 2명 이상이면 공유 클래스, 1명이면 대기 |
| T5 입장 상자 · 공리 검사 (MR1·MR4·MR7) | `graph.py` | n-ary 상자 + 공리 N1–N7 (`check.md`) |
| T7 브랜드 지도 · 다층 일치도 (MR6, KT3) | `brand_map.py` | 브랜드 문구를 같은 A·C·V 스키마로 분해, A·C → 클래스 연결(같음/반대/무관 판정), 가치·이유(A·C)·방향 일치도 |
| T6 Layer 1–3 추론 (MR5, Figure 5) | `infer.py` (+ `profiles.py`) | 사람 유사도 → 특징 인식 투표(A만, 찬반은 빌리지 않음) → 본인 점수 β̂ → 입장·확신 |
| MR7 시점 통제 | `ftcommon.split_of`, `tune.py` | Train ~2024-06 / 개발 2024-07~12 (파라미터 결정) / Holdout 2025~ (채점만) |
| 평가 2 기준선 | `baselines.py` | 최다 범주(항상 지지) · G3(실명만) · B0(가명+소개) · B1(원문 발췌) |
| 평가 2 제거 조건 | `infer.py --conds` | O1-list(사슬 연결 제거) · O1-noborrow(인식 투표 제거) · O1-Vonly(가치만) · O1-pol(찬반까지 빌림, 대조군) |
| 평가 2 지표 · H2f (Figure 7) | `eval2.py` (+ `metrics.py`, `h2f_ordinal.py`) | macro-F1·커버리지·확신별 정확도·짝지은 부트스트랩, 판단 구조 비교(순서형 로짓 계층 모형) |
| 퍼포먼스 리포트 | `report.py` (+ `coding.py`) | Q1 구조화 정확도(사람 코딩 비교) · Q2 빌림 효과(빌림 추적) → report.md · report.xlsx · coding_blind.xlsx |
| 한 번에 | `run_all.py` | 위 순서대로 |

평가 1(추출·수렴의 금 표준 비교), 평가 3(협찬 반응), 평가 4(실무자)는 아직 코드가 없습니다.

## 자료 형식 (`data/influencers/`)

| 파일 | 한 줄 / 내용 |
|---|---|
| `persons.json` | `{"P01": {"pseudonym": "노라", "intro": "가명 기준 짧은 소개"}}` |
| `utterances.jsonl` | 자막 한 구간: `utt_id, person, video_id, date(YYYY-MM-DD), sponsored, question(없으면 null), text` |
| `brands.jsonl` | `brand_id, name, category, text(브랜드 소개 문구)` |
| `mentions.jsonl` | 평가 2 정답: `mention_id, person, brand_id, date, sponsored(false), polarity(지지/조건부/거절), phrase` |
| `real_names.json` | **로컬 전용(.gitignore)**. G3 기준선용 `{"P01": "실명"}` |

## 자료 수집 (영상 URL 엑셀 → `data/influencers/`)

수집 항목 기준은 `데이터수집_항목정리_1201.md`입니다. 결과에는 실명·자막 전문·댓글이 들어 있어 `data/influencers_raw/`, `data/influencers/`는 `.gitignore`입니다.

```bash
# 1) 유튜브에서 받기: 엑셀의 분할 시트(평가1_Train·평가2_홀드아웃·평가3_협찬·Train기간_협찬·확인필요)를 읽어 영상마다
#    설명란·조회수·좋아요·댓글 수·구독자 수·한국어 자막(수동 우선, 한글이 30% 미만이면 다음 후보), 평가3_협찬은 댓글(작성자 제외)
.venv-st/bin/python experiments/fittwin/collect_youtube.py --xlsx <엑셀> --limit 2          # 시험: 시트마다 2편
.venv-st/bin/python experiments/fittwin/collect_youtube.py --xlsx <엑셀> --persons P01,P02  # 사람별로 나눠 받기
# 끊겨도 같은 명령을 다시 실행하면 이어서 받음. 유튜브가 막으면(429·봇 확인) 20·40·60분 쉬며 재시도하고, 그래도 안 되면 멈춤

# 2) FitTwin 입력 만들기: persons.json(임시 가명) · real_names.json · utterances.jsonl(Train 기간 영상만)
#    + data/influencers_raw/video_meta.csv(평가 3용 표) · transcripts/(라벨링용 읽기 자막)
.venv-st/bin/python experiments/fittwin/build_corpus.py --xlsx <엑셀>
```

- 날짜는 공개 시각을 한국 시간으로 바꾼 값입니다. 엑셀 '업로드일'은 하루 이른 경우가 있어, 분할 경계를 넘는 영상은 `build_corpus.py`가 알려 줍니다.
- 협찬 1차 기준은 엑셀의 '유료광고 표시(YouTube)'입니다(yt-dlp는 이 값을 주지 않음). 설명란·제목 키워드는 `sponsor_check`에 따로 기록합니다.
- 평가2·평가3(2025~) 영상의 자막은 `utterances.jsonl`에 넣지 않습니다(MR7). 라벨링은 `transcripts/`의 md를 봅니다.
- 브랜드 웹사이트 문구(`brands.jsonl`)와 평가 2 정답(`mentions.jsonl`)은 라벨링 뒤에 만듭니다.

## 실행

```bash
# 1) 모의 자료로 형식 점검 (API·임베딩 없이)
MOCK_LLM=1 EMBED_ALLOW_TFIDF=1 python3 experiments/fittwin/run_all.py --run mock --mock

# 2) 실제 자료 (임베딩 단계가 있으므로 .venv-st)
.venv-st/bin/python experiments/fittwin/run_all.py --run real --data data/influencers

# 단계만 골라서 (예: 추출은 끝났고 승격부터)
.venv-st/bin/python experiments/fittwin/run_all.py --run real --data data/influencers --stages promote,graph,brand,tune,infer,baseline,eval
```

결과는 `experiments/runs/fittwin/<run>/`에 쌓입니다. 사람이 볼 것: `check.md`(공리), `classes.csv`(묶음이 맞는지), `brand_links.csv`(브랜드 꼬리표가 어느 클래스에 같음/반대로 붙었는지),
`congruence.csv`(일치도), `eval2.md`(예측 비교·H2f), `sim_persons.csv`(사람 유사도), `params.json`(개발 구간에서 정한 값).

## 파라미터 (`ftcommon.DEFAULT_PARAMS`, `tune.py`가 개발 구간에서 바꿈)

| 이름 | 기본 | 뜻 |
|---|---|---|
| `w` | ½, ½ | Layer 1 가중치 (S_AC, S_V). 찬반 일치 S_pol은 2026-12-02 제거 |
| `lam` | 0.05 | 사람 유사도 하한 λ |
| `infer_v_weight` | 0.5 | 추론된 가치의 무게 |
| `k` | 20 | Layer 2 표를 받는 상위 상자 수 |
| `kappa` | 2 | 고정 κ (O2-simprior 등 12/03 이전 조건만 씀): β̂ = (n·본인 평균 + κ·사전값)/(n + κ). O2-HB·O3 는 이 값을 쓰지 않고 HB 가 속성마다 κ_f = σ_e²/σ_f² 를 추정 (as5: 128 속성, 0.86–73, 중앙값 3.9) |
| `theta` | 0.25 | 입장 임계값 θ |
| `c_lo`, `c_hi` | 0.3, 0.6 | 확신: c < c_lo 보류, c ≥ c_hi 답, 사이는 단서 |

## 모의 자료에 대해

`mock_data.py`는 사람마다 특징별 호불호를 정해 두고(두 무리), 같은 특징을 여러 표현으로 말하게 하고, 협찬 발화와 Train 밖 발화를 섞습니다.
모의 모드에서 추출·정규화는 정답 구조를 그대로 돌려주므로, **모의 결과의 수치는 코드가 끝까지 도는지 보는 용도이고 가설 검증이 아닙니다.**
(모의 자료에서는 TF-IDF 관련성이 거칠어 O1-noborrow가 O1보다 높게 나옵니다. e5로 실제 자료를 돌려야 의미가 있습니다.)

## 퍼포먼스 리포트 (report.py, 2026-12-02)

교수님 질문 두 가지에 맞춘 리포트입니다.

| 질문 | 보는 것 | 어디에 |
|---|---|---|
| Q1 구조화가 얼마나 정확한가 | 사람 코딩(블라인드)과 모델 입장 상자를 발화 안에서 짝지어 채점: 입장 찾기 P/R/F1, 엄격 F1, 클래스 F1, 칸별 정확도, 어려운 사례, 코더 간 κ | report.md 2절 · 엑셀 'Q1 구조화 정확도', 'Q1 모델 추출 표본' |
| Q2 다른 사람의 인식을 빌려 더 잘 답했나 | O1(인식만 빌림) vs O1-noborrow(빌리지 않음) vs O1-pol(찬반까지 빌림, 대조군), 문항별 승패, 빌림 비중·빌려 준 사람 유사도 3등분별 정확도, 빌림 추적 사례 | report.md 3절 · 엑셀 'Q2 빌림 추적', 'Q2 빌림 효과', '요약' |

순서
1. `run_all.py` 끝까지 실행 → `report` 단계에서 `coding_blind.xlsx`(코딩 양식, 모델 결과 없음)와 리포트 초안이 생김
2. 코더 두 명이 `coding_blind.xlsx`를 따로 채움 (연노랑 칸, '읽는 법'·'예시' 시트 참고)
3. `python3 experiments/fittwin/report.py --run real --coding-in 코더1.xlsx,코더2.xlsx` (합의본이 있으면 `--gold 합의.xlsx`)

엑셀의 정확도·승패 칸은 수식이라 Excel에서 열면 계산됩니다. macro-F1·κ·구간은 report.py가 계산한 값입니다.
표본은 `coding_sample.json`에 고정돼 다시 실행해도 같고, 새로 뽑으려면 `--new-form`.

## 브랜드 A·C·V와 반대말 처리 (2026-12-01 추가)

- 브랜드 문구도 A(내세우는 특징)·C(약속하는 결과)·V(지킨다는 가치)로 뽑습니다. 브랜드가 직접 쓴 글만 넣습니다 (인플루언서 말·리뷰 금지 — 정답 누출).
- 클래스 연결은 임베딩 후보 → LLM 판정(같음 / 반대 / 무관). 임베딩만 쓰면 "유행을 타지 않는다"가 일시성 클래스에 '같은 뜻'으로 붙어 예측이 뒤집힙니다.
- 반대로 판정된 특징은 부호 −1로 저장되고(`feature_signs`), Layer 3에서 U = Σ π(a)·s(a)·β̂(P,a), 일치도의 방향 층, H2f 설계 행렬(+1/−1/0)에 반영됩니다.
- 꼬리표 묶기(T3–T4) 판정 프롬프트에도 "반대말은 묶지 않는다"를 넣었습니다.
- 모의 자료(반대 표현 브랜드 포함)에서 반대 표현이 있는 브랜드 18건의 정답 수: 부호 반영 14 vs 부호 무시 4 (형식 점검용 수치).

## 덱과 다르게 둔 것 · 남은 일

- **H2f 점수 (2026-12-01 교체)**: 실제·트윈 점수 모두 순서형 로짓 계층 모형(`h2f_ordinal.py`, PyMC)입니다.
  거절<조건부<지지의 두 문턱을 데이터에서 추정하고, 사람별 특징 점수는 퍼짐 σ를 데이터에서 추정해 전체 평균 쪽으로 당깁니다.
  사람별 차이의 사전분포 HalfNormal(0.5)는 자료가 적어서 좁게 둔 선택이라 민감도 분석 대상입니다.
  사람 3명 미만, 한 사람당 언급 중앙값 < 특징 수×2, 수렴 점검(R̂>1.05·발산)에 걸리면 '탐색적'으로 표시합니다.
  예전 선형 근사는 `--h2f-model linear`로 남겨 두었습니다(점검용).
  설치: `VIRTUAL_ENV=.venv-st uv pip install "pymc>=5.16,<5.21"` (numpy<2와 맞는 범위). 맥에서 C 컴파일러(Xcode 명령줄 도구)가 없으면 매우 느립니다.
- **H2f의 B1**: 가상 프로필 질문에는 발췌 없이 소개만 줍니다 (가상 브랜드라 찾을 문구가 없음).
- **Schwartz**: 기존 파일럿과 같은 10칸입니다. 19개 세분화 가치로 바꾸려면 `experiments/ontology/common.py`의 `SCHWARTZ`를 바꾸면 추출·검사·일치도가 같이 따라갑니다.
- **O1-noborrow**: "인식 투표 제거"를 브랜드 특징 균등 분포로 구현했습니다. 본인 상자만으로 투표하는 변형이 필요하면 `Twin.votes`에 조건을 하나 더 두면 됩니다.
- 평가 1·3·4 코드는 아직 없습니다.
