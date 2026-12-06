"""FitTwin 공용 모듈: 경로, 시점 분할(MR7), 자료 읽기, 기본 파라미터, 임베딩 유사도, LLM 연결.

설계 기준: 덱 MECOL_FitTwin_DSR_v2 (Figure 2·3·5), 설계 요구 MR1–MR7, 과업 T1–T7.
기존 P01 파일럿(experiments/ontology)은 그대로 두고, 그 추출 프롬프트·정리 함수만 가져다 쓴다.
"""
import json                     # JSON 파일 읽고 쓰기
import os                       # 경로·환경변수
import sys                      # 다른 폴더의 모듈을 import 하려고 경로 추가
import csv                      # CSV 출력
import numpy as np              # 행렬 계산 (유사도·점수)

HERE = os.path.dirname(os.path.abspath(__file__))                     # experiments/fittwin
ROOT = os.path.dirname(os.path.dirname(HERE))                         # 저장소 루트
sys.path.insert(0, os.path.join(ROOT, "experiments/scripts"))         # llm.py, embed.py, retrieve.py
sys.path.insert(0, os.path.join(ROOT, "experiments/ontology"))        # 기존 추출 프롬프트(common.py)·정리 함수(extract.py)

RUNS = os.path.join(ROOT, "experiments/runs/fittwin")                 # 결과가 쌓이는 곳
DEFAULT_DATA = os.path.join(ROOT, "data/influencers")                 # 실제 인플루언서 자료 폴더(아래 형식)
CFG_MODELS = json.load(open(os.path.join(ROOT, "experiments/config/models.json"), encoding="utf-8"))  # 모델 설정

# ---------------- 자료 형식 (data/influencers/) ----------------
# persons.json      {"P01": {"pseudonym": "노라", "intro": "가명 기준 짧은 소개"}, ...}
# utterances.jsonl  한 줄 = 자막 한 구간 {"utt_id", "person", "video_id", "date": "YYYY-MM-DD",
#                    "sponsored": true/false, "question": 인터뷰 질문 또는 null, "text": 본인 발화}
# brands.jsonl      {"brand_id", "name", "category", "text": 브랜드 소개 문구}
# mentions.jsonl    정답(평가 2): {"mention_id", "person", "brand_id", "date", "sponsored": false,
#                    "polarity": "지지|조건부|거절", "phrase": 원문 구절}
# real_names.json   (로컬 전용, .gitignore) G3 기준선용 {"P01": "실명"}

CATEGORIES = ["패션", "뷰티", "리빙", "식품", "테크", "여행·체험", "금융·서비스", "기타"]   # 대상 범주 (Layer 2 질의·브랜드 지도·H2f 프로필)
# 중간 발표판(T1–T6): 입장마다 붙이는 도메인(분야) 라벨. 인터뷰 자료라 제품 분야와 삶의 주제를 함께 둔다.
# 속성 범주 코드북은 이 도메인별로 만든다. 꼬리표가 적은 도메인은 '소분야'로 모아 범주를 함께 만든다.
DOMAINS = ["패션", "뷰티", "리빙", "식품", "여행·체험", "소비·돈", "일·커리어", "관계·가족", "나이 듦·건강", "삶의 태도", "기타"]
COMMON = "공통"                                                       # 모든 도메인이 함께 쓰는 속성 범주 (가격·품질 등, 사람이 채택해야 들어감)
SMALL = "소분야"                                                      # 꼬리표가 적은 도메인들을 모은 묶음 (그 도메인들만 씀)
C_GROUP = "결과"                                                    # v3: 결과(C) 코드북은 분야를 나누지 않는 한 묶음 (C 는 분야를 넘어 같은 말이 나옴)
STANCES = ["지지", "조건부", "거절"]                                     # 예측하는 세 입장
POL2STANCE = {"찬성": "지지", "조건부": "조건부", "반대": "거절"}         # 추출 단계의 찬반 말 → 예측 입장 말
STANCE_SCORE = {"지지": 1.0, "조건부": 0.0, "거절": -1.0}               # 입장을 숫자로 (+1 / 0 / −1)
EFFECT_SIGN = {"지킴": 1.0, "해침": -1.0}                              # 대상이 가치를 지키면 +, 해치면 −

# ---------------- MR7: 시점 분할 ----------------
SPLIT = {"train_end": "2024-06-30",      # Train: 이 날짜까지 → 온톨로지 학습
         "dev_end": "2024-12-31"}        # 개발 구간: 2024-07-01 ~ 이 날짜 → 파라미터 결정. 그 뒤는 Holdout


def split_for(u):
    """발화(또는 추출 레코드)의 구간. 자료에 split 칸이 있으면 그것(인터뷰 자료는 날짜가 '2021(추정)'처럼 흐림),
    없으면 날짜로 나눈다."""
    sp = u.get("split")                                                # prep_anon.py 가 넣어 둔 구간
    if sp in ("Train", "Dev", "Holdout"):
        return sp
    return split_of(u.get("date") or "9999")                           # 날짜 기준 (브랜드 자료 형식)


def split_of(date):
    """날짜(YYYY-MM-DD 문자열)를 Train / Dev / Holdout 으로 나눈다. 문자열 비교로 충분(같은 형식)."""
    if date <= SPLIT["train_end"]:        # 학습 구간
        return "Train"
    if date <= SPLIT["dev_end"]:          # 개발 구간
        return "Dev"
    return "Holdout"                      # 평가 구간 — 파라미터 결정에 쓰지 않음


# ---------------- 기본 파라미터 (tune.py가 Dev에서 바꿈) ----------------
DEFAULT_PARAMS = {
    "w": [0.5, 0.5],              # Layer 1 가중치 (S_AC, S_V) — 찬반 일치 S_pol은 2026-12-02 제거
    "lam": 0.05,                  # Layer 1 하한 λ — 아무리 달라도 표 무게가 0이 되지 않게
    "infer_v_weight": 0.5,        # 추론된 가치는 직접 진술의 0.5배로 센다
    "k": 20,                      # Layer 2 표를 받는 상위 상자 수
    "kappa": 2.0,                 # Layer 3 당기는 강도 κ (상자 수가 κ보다 적으면 평균 쪽으로 많이 당김)
    "theta": 0.25,                # 입장 임계값 θ: U ≥ θ 지지, U ≤ −θ 거절, 그 사이 조건부
    "c_hi": 0.6,                  # 확신: 덮는 비중 c ≥ c_hi → 답
    "c_lo": 0.3,                  # c < c_lo → 보류, 그 사이 → 단서
}


# ---------------- 중간 발표판 T6 파라미터 (infer_t6.py) ----------------
# 인터뷰 자료에는 개발 구간이 따로 없어 기본값을 미리 정해 두고 쓴다 (Holdout으로 조정하지 않음, MR7).
T6_PARAMS = {
    "w": [0.5, 0.5],              # Layer 1 가중치 (S_A 속성 일치, S_V 가치)
    "lam": 0.05,                  # 사람 유사도 하한 λ
    "infer_v_weight": 0.5,        # 추론된 가치는 0.5배
    "tau_topic": 0.92,            # 대상 이름 임베딩 유사도 ≥ 이 값이면 '같은 대상' (e5 기준)
    "tau_kind": 0.90,             # 종류 이름 유사도 ≥ 이 값이면 '같은 종류'
    "rel": {"topic": 1.0, "kind": 0.5, "domain": 0.25},   # Layer 2 제품(대상) 계층 관련도
    "near_min": 3,                # Layer 2: 같은 대상·종류 의견이 이 수 이상이면 같은 분야(먼) 의견은 빼고 가까운 의견만 씀
    "name_norm": True,            # Stage 0: 이름 표기 통일(띄어쓰기·끝의 '제품'·외래어 표기 변이) 후 글자가 같으면 같은 대상/종류 (12/03)
    "keep_own": True,             # Layer 2: 남의 가까운 의견이 많아도 본인 의견은 빼지 않음 (본인 가까운 의견이 near_min 미만일 때) (12/03)
    "kappa": 2.0,                 # Layer 3 당기는 강도 κ
    "theta": 0.25,                # 입장 임계값 θ
    "c_hi": 0.6, "c_lo": 0.3,     # 확신: c ≥ c_hi 답, c < c_lo 보류
    "tau_flat": 0.88,             # O2-HB-flat: 꼬리표 임베딩 군집 문턱 (계층·공리 없이)
    # ---- v3 (12/04): Layer 1 = C·V 사람 유사도, Layer 2 = 계층 후보 × A·C 관련도, Layer 3 = HB + C·V 이웃 사전값 ----
    "cv_eps": 0.1,                # Layer 1 요소별 하한 ε: Sim = √(max(ε, S_C) · max(ε, S_V)) — 한쪽이 0 이어도 전체가 0 이 되지 않게
                                  #   임시값. tune_t6.py --cveps-grid 로 개발 구간 점수를 보고 정한다 (12/06)
    "ac_eps": 0.1,                # Layer 2 A·C 관련도 하한 ε: 관련도 = 계층 관련도 × max(ε, A·C 겹침) (12/06, 예전 0.5 + 0.5·겹침 대신)
                                  #   사람 유사도의 ε 와 같은 꼴. 임시값. tune_t6.py --aceps-grid 로 개발 구간 점수를 보고 정한다
    "v_level": "19",              # 가치 단위: "19" (Schwartz 2012 개정 19개) / "4" (상위 4개 묶음, 경계 가치 3개 제외)
}

# ---------------- Schwartz 가치 (v3, 12/04) ----------------
# Schwartz et al. (2012) Table 2 의 19개 가치. 한국어 이름·정의는 번역. 추출(T2)과 Layer 1 S_V 가 함께 쓴다.
SCHWARTZ19 = {
    "자기주도–사고": "자기 생각과 능력을 키울 자유",
    "자기주도–행동": "자기 행동을 스스로 정할 자유",
    "자극": "흥분, 새로움, 변화",
    "쾌락": "즐거움과 감각적 만족",
    "성취": "사회 기준에 따른 성공",
    "권력–지배": "사람을 통제해서 얻는 권력",
    "권력–자원": "물질·사회 자원을 통제해서 얻는 권력",
    "체면": "공적 이미지를 지키고 굴욕을 피해서 얻는 안전과 권력",
    "안전–개인": "가까운 환경에서의 안전",
    "안전–사회": "넓은 사회의 안전과 안정",
    "전통": "문화·가족·종교 전통을 지키고 보존함",
    "순응–규칙": "규칙, 법, 공식 의무를 따름",
    "순응–대인": "남을 속상하게 하거나 해치지 않음",
    "겸손": "더 큰 틀에서 자신이 작다는 것을 인정함",
    "박애–신뢰": "내집단에서 믿을 만한 구성원이 됨",
    "박애–돌봄": "내집단 구성원의 안녕에 헌신함",
    "보편주의–관심": "모든 사람의 평등, 정의, 보호에 헌신함",
    "보편주의–자연": "자연환경 보존",
    "보편주의–관용": "나와 다른 사람을 받아들이고 이해함",
}
VALUES19 = list(SCHWARTZ19)                                            # 가치 벡터의 축 순서 (19칸)
# 상위 4개 묶음 (Schwartz, 2021 저장소의 배정). 경계 가치(쾌락·체면·겸손)는 두 묶음 사이라 넣지 않는다.
HIGHER4 = {"변화 개방": ["자기주도–사고", "자기주도–행동", "자극"],
           "자기 고양": ["성취", "권력–지배", "권력–자원"],
           "보존": ["안전–개인", "안전–사회", "전통", "순응–규칙", "순응–대인"],
           "자기 초월": ["박애–신뢰", "박애–돌봄", "보편주의–관심", "보편주의–자연", "보편주의–관용"]}
BOUNDARY = ["쾌락", "체면", "겸손"]                                    # 경계 가치 — 태그로만 남김 (4묶음 계산에서 제외)
# 예전 10칸 추출 결과를 읽을 때만 쓰는 호환표: 10칸 하나를 19칸의 하위 가치들에 똑같이 나눠 담는다.
# (새 추출은 19칸으로 바로 뽑으므로 쓰이지 않는다. 나눠 담는 비율은 관례일 뿐 이론값이 아니다.)
LEGACY10 = {"자기주도": ["자기주도–사고", "자기주도–행동"], "권력": ["권력–지배", "권력–자원"],
            "안전": ["안전–개인", "안전–사회"], "순응": ["순응–규칙", "순응–대인"],
            "박애": ["박애–신뢰", "박애–돌봄"], "보편주의": ["보편주의–관심", "보편주의–자연", "보편주의–관용"],
            "자극": ["자극"], "쾌락": ["쾌락"], "성취": ["성취"], "전통": ["전통"]}


def value_axes(name):
    """가치 이름 하나 → [(19칸 이름, 몫)]. 19칸 이름이면 그대로, 예전 10칸 이름이면 하위 가치에 나눠 담는다."""
    if name in SCHWARTZ19:                                                 # 새 체계
        return [(name, 1.0)]
    sub = LEGACY10.get(name)                                               # 예전 10칸
    return [(x, 1.0 / len(sub)) for x in sub] if sub else []               # 모르는 이름은 버림


def load_params(run):
    """run 폴더에 tune.py가 정한 params.json이 있으면 그것, 없으면 기본값."""
    p = os.path.join(run_dir(run), "params.json")          # 개발 구간에서 정한 값
    if os.path.exists(p):
        return {**DEFAULT_PARAMS, **json.load(open(p, encoding="utf-8"))}
    return dict(DEFAULT_PARAMS)


# ---------------- 파일 도우미 ----------------
def run_dir(run):
    d = os.path.join(RUNS, run)          # experiments/runs/fittwin/<run>
    os.makedirs(d, exist_ok=True)        # 없으면 만든다
    return d


def read_jsonl(p):
    if not os.path.exists(p):            # 파일이 없으면 빈 목록
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:                   # 한 줄에 한 레코드
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(p, obj):
    json.dump(obj, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def read_json(p):
    return json.load(open(p, encoding="utf-8"))


def write_csv(p, header, rows):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:   # 엑셀에서 한글이 깨지지 않게 utf-8-sig
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def data_dir(run, data=None):
    """자료 폴더: --data로 준 곳 → run 안의 모의 자료(mock_data.py) → data/influencers 순."""
    if data:
        return data
    mock = os.path.join(run_dir(run), "data")                    # mock_data.py가 여기에 만든다
    return mock if os.path.exists(os.path.join(mock, "utterances.jsonl")) else DEFAULT_DATA


def load_corpus(ddir):
    """자료 네 가지를 읽는다. mentions가 없으면 빈 목록(추출만 할 때)."""
    persons = read_json(os.path.join(ddir, "persons.json"))
    utts = read_jsonl(os.path.join(ddir, "utterances.jsonl"))
    brands = {b["brand_id"]: b for b in read_jsonl(os.path.join(ddir, "brands.jsonl"))}
    mentions = read_jsonl(os.path.join(ddir, "mentions.jsonl"))
    return persons, utts, brands, mentions


# ---------------- 임베딩 유사도 ----------------
_ST_MODEL = None   # sentence-transformers 모델을 한 번만 불러오려고 담아 둠


def sim_matrix(queries, docs, where="FitTwin 임베딩"):
    """queries × docs 코사인 유사도 행렬. e5(query:/passage:)가 기본, 없으면 EMBED_ALLOW_TFIDF=1일 때만 TF-IDF."""
    from embed import require_st                                  # 기존 규칙: .venv-st 가 아니면 멈춤
    from retrieve import embed_tfidf                              # 문자 n-gram TF-IDF 대체
    if not queries or not docs:                                   # 한쪽이 비면 빈 행렬
        return np.zeros((len(queries), len(docs)))
    if require_st(where):                                         # sentence-transformers 사용 가능
        global _ST_MODEL
        from sentence_transformers import SentenceTransformer
        if _ST_MODEL is None:                                     # 처음 한 번만 모델 로드
            _ST_MODEL = SentenceTransformer(CFG_MODELS["roles"]["embedding"]["model"])
        q = _ST_MODEL.encode(["query: " + t for t in queries], normalize_embeddings=True)   # e5 규칙: 질의 접두어
        d = _ST_MODEL.encode(["passage: " + t for t in docs], normalize_embeddings=True)    # 문서 접두어
        return np.asarray(q) @ np.asarray(d).T                   # 정규화 벡터의 내적 = 코사인
    return embed_tfidf(queries, docs)                             # 허용된 경우에만 TF-IDF


def sym_sim(texts):
    """같은 목록끼리의 대칭 유사도 (꼬리표 묶기용). e5는 양쪽 모두 query: 접두어."""
    from embed import require_st
    from retrieve import embed_tfidf
    if len(texts) < 2:
        return np.ones((len(texts), len(texts)))
    if require_st("꼬리표 후보 묶기"):
        global _ST_MODEL
        from sentence_transformers import SentenceTransformer
        if _ST_MODEL is None:
            _ST_MODEL = SentenceTransformer(CFG_MODELS["roles"]["embedding"]["model"])
        e = _ST_MODEL.encode(["query: " + t for t in texts], normalize_embeddings=True)
        return np.asarray(e) @ np.asarray(e).T
    return embed_tfidf(texts, texts)


# ---------------- LLM ----------------
def is_mock():
    return os.environ.get("MOCK_LLM") == "1"     # API 없이 형식만 점검하는 모드


def get_llm(role):
    """역할(tagger / generation / judge)에 맞는 LLM 클라이언트. 모의 모드면 None."""
    if is_mock():
        return None
    from llm import LLM                        # 기존 공용 클라이언트(캐시·재시도 포함)
    return LLM(role=role)


def parse_json(text):
    from common import parse_json as _p          # 기존 ontology/common.py 의 관대한 JSON 파서 (이름이 겹치지 않게 이 파일은 ftcommon)
    return _p(text)
