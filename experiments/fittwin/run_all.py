#!/usr/bin/env python3
"""FitTwin 한 번에 돌리기 (저장소 루트에서 실행). 덱 Figure 3 System Tasks 순서.

.venv-st/bin/python experiments/fittwin/run_all.py --run real --data data/influencers     # 실제 자료
MOCK_LLM=1 EMBED_ALLOW_TFIDF=1 python3 experiments/fittwin/run_all.py --run mock --mock   # 모의 자료로 형식 점검

단계 (--stages 로 골라 실행, 쉼표 구분)
  mock      모의 자료 만들기 (--mock 일 때만 앞에 붙음)
  extract   T1·T2  입장 추출, A·C·V 분해 (협찬·Train 밖 제외)
  promote   T3·T4  꼬리표 정규화, 2명 규칙 승격
  graph     T5     입장 상자 + 공리 검사
  brand     T7     브랜드 지도, 다층 일치도
  tune      MR7    개발 구간(2024 하반기)에서 파라미터 결정
  infer     T6     Layer 1–3 추론 (O1과 제거 조건)
  baseline  평가 2 기준선 (최다 범주·G3·B0·B1)
  eval      평가 2 채점 (Holdout) + 판단 구조 비교(H2f)
  report    퍼포먼스 리포트 (report.md · report.xlsx · coding_blind.xlsx). 코딩을 채운 뒤에는 report.py --coding-in 으로 따로 실행
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {"mock": "mock_data.py", "extract": "extract_stances.py", "promote": "promote.py", "graph": "graph.py",
           "brand": "brand_map.py", "tune": "tune.py", "infer": "infer.py", "baseline": "baselines.py", "eval": "eval2.py",
           "report": "report.py"}
NEEDS_DATA = {"extract", "promote", "brand", "tune", "infer", "baseline", "eval", "report"}   # --data 를 받는 단계


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mock")
    ap.add_argument("--data", default="", help="자료 폴더 (기본: run 안의 모의 자료 → data/influencers)")
    ap.add_argument("--stages", default="extract,promote,graph,brand,tune,infer,baseline,eval,report")
    ap.add_argument("--mock", action="store_true", help="맨 앞에 모의 자료 만들기")
    ap.add_argument("--tau-promote", default="", help="promote.py --tau (TF-IDF면 0.5 정도)")
    ap.add_argument("--tau-brand", default="", help="brand_map.py --tau (TF-IDF면 0.4 정도)")
    a = ap.parse_args()
    stages = (["mock"] if a.mock else []) + a.stages.split(",")
    for s in stages:
        cmd = [sys.executable, os.path.join(HERE, SCRIPTS[s]), "--run", a.run]
        if a.data and s in NEEDS_DATA:
            cmd += ["--data", a.data]
        if s == "promote" and a.tau_promote:
            cmd += ["--tau", a.tau_promote]
        if s == "brand" and a.tau_brand:
            cmd += ["--tau", a.tau_brand]
        print(f"\n===== {s} ({SCRIPTS[s]}) =====", flush=True)
        if subprocess.run(cmd, cwd=HERE).returncode:
            raise SystemExit(f"{s} 단계 실패")
    print(f"\n결과: experiments/runs/fittwin/{a.run}/ (report.md, report.xlsx, coding_blind.xlsx, check.md, eval2.md)")


if __name__ == "__main__":
    main()
