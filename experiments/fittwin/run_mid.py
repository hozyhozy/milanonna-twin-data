#!/usr/bin/env python3
"""중간 발표판 한 번에 돌리기: T1–T6 (브랜드 지도 T7 없음). 저장소 루트에서 실행.

# 0) 자료 준비 (한 번): 인터뷰 자료 → data/influencers  (P02 폴더 경로는 본인 컴퓨터의 것으로)
python3 experiments/fittwin/prep_anon.py --src data/anon --person P01 --pseudonym 노라 --intro "패션 크리에이터"
python3 experiments/fittwin/prep_anon.py --src <P02 폴더> --person P02 --pseudonym <가명> --intro "<짧은 소개>"

# 1) 실행 (임베딩 단계가 있으므로 .venv-st)
.venv-st/bin/python experiments/fittwin/run_mid.py --run mid --data data/influencers --persons P01,P02

# 모의 자료로 형식 점검 (API·임베딩 없이)
MOCK_LLM=1 EMBED_ALLOW_TFIDF=1 python3 experiments/fittwin/run_mid.py --run mockmid --mock

단계 (--stages, 쉼표)
  extract    T1·T2  Train 발화 → 입장·A·C·V + 도메인·종류
  holdout    T1·T2  Holdout 발화 → 평가 정답 입장 (관계도에 넣지 않음)
  codebook   T3     속성 범주 초안 + 1_코드북_검토.xlsx
  codebook_c T3-C   (v3) 결과 범주 초안 (분야 공통) + 1b_결과코드북_검토.xlsx
  assign     T4     꼬리표 → 속성 범주 + 방향 (닫힌 배정), 대기열
  assign_c   T4-C   (v3) 결과 꼬리표 → 결과 범주 + 방향, 대기열 queue_c.csv
  graph      T5     입장 상자 + 공리 검사
  hvm        (12/06) 함의 행렬 + HVM 지도 (사슬 A → C → V, hvm/hvm.md)
  eval       T6     Stage 0 + Layer 1–3 예측과 채점 (eval_t6.md)
  aspect     T6     의견 조각 평가 (ASQP 식: 속성 범주·방향·감정·결과가 모두 맞아야 맞힘, aspect_t6.md)
  forms      사람 라벨링 양식 2·3·4
  promote    (선택) 2명 승격 클래스 — O2-HB-class 비교 조건을 넣을 때만 (--with-class)

사람 검토를 반영해 다시 돌릴 때
  codebook.py --apply 1_코드북_검토.xlsx  →  --stages assign,graph,eval,forms
  codebook.py --slot C --apply 1b_결과코드북_검토.xlsx  →  --stages assign_c,graph,eval
  eval_t6.py --gold-check 2_Holdout_정답_확인.xlsx
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {"mock": ["mock_data.py"], "extract": ["extract_stances.py"], "holdout": ["extract_stances.py", "--split", "Holdout"],
           "promote": ["promote.py"], "codebook": ["codebook.py"], "assign": ["assign.py"],
           "codebook_c": ["codebook.py", "--slot", "C"], "assign_c": ["assign.py", "--slot", "C"], "graph": ["graph.py"], "hvm": ["hvm.py"],
           "eval": ["eval_t6.py"], "aspect": ["aspect_t6.py"], "forms": ["forms.py"]}
NEEDS_DATA = {"extract", "holdout", "promote", "codebook", "assign", "codebook_c", "assign_c"}           # --data 를 받는 단계
NEEDS_PERSONS = {"extract", "holdout", "eval", "aspect", "forms"}                        # --persons 를 받는 단계


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mid")
    ap.add_argument("--data", default="", help="자료 폴더 (기본: run 안의 모의 자료 → data/influencers)")
    ap.add_argument("--persons", default="", help="사람 (예: P01,P02)")
    ap.add_argument("--stages", default="extract,holdout,codebook,codebook_c,assign,assign_c,graph,hvm,eval,aspect,forms")
    ap.add_argument("--mock", action="store_true", help="맨 앞에 모의 자료 만들기 (4명, 발화 120개씩, 대상–특징 연결)")
    ap.add_argument("--with-class", action="store_true", help="promote 단계를 넣어 O2-HB-class 비교")
    a = ap.parse_args()
    stages = a.stages.split(",")
    if a.with_class and "promote" not in stages:
        stages.insert(stages.index("graph") if "graph" in stages else 0, "promote")
    if a.mock:
        stages = ["mock"] + stages
    for s in stages:
        cmd = [sys.executable, os.path.join(HERE, SCRIPTS[s][0]), *SCRIPTS[s][1:], "--run", a.run]
        if s == "mock":
            cmd += ["--persons", "4", "--utts", "120", "--tied"]
        if a.data and s in NEEDS_DATA:
            cmd += ["--data", a.data]
        if a.persons and s in NEEDS_PERSONS:
            cmd += ["--persons", a.persons]
        print(f"\n===== {s} ({' '.join(SCRIPTS[s])}) =====", flush=True)
        if subprocess.run(cmd, cwd=HERE).returncode:
            raise SystemExit(f"{s} 단계 실패")
    print(f"\n결과: experiments/runs/fittwin/{a.run}/ — eval_t6.md, check.md, assign.csv, queue.csv, labeling/")


if __name__ == "__main__":
    main()
