# Train80 동시 routing 결과 · 2026-12-12

[전체 결과 및 진행 현황 통합표](../overview_20261214/README.md)


Seed 46, 차량 비용 100, 이동시간 비용 1. 각 행은 같은 family의 동일한 80개 사례 평균이다. LKH-3는 정적 Train80 이력 경로를 각 지각 가중치로 재채점했다. Raw는 과거 사례 검색이 없는 LLM 가이드다. 서로 다른 실행의 평균을 합치지 않았다.

[설정·출처별 평균](train80_summary.csv) · [동일 사례 비교용 원자료](train80_cases.csv) · [다른 PC 원본 및 학습 기록](../README.md)

| 데이터 | 지각 가중치 | 방법 | 출처 | Reward ↑ | 차량 | 이동시간(분) | 총 지각(분) | 미서비스 |
|---|---:|---|---|---:|---:|---:|---:|---:|
| C101 | 5 | LKH-3 (fixed Train80 history) | local baseline | -2.2944 | 10.00 | 896.11 | 1.16 | 0.00 |
| C101 | 5 | Pure POMO | server train / server test | -2.4919 | 11.00 | 960.58 | 1.02 | 0.00 |
| C101 | 5 | RL + LLM Raw | server train / local test | -2.7176 | 12.50 | 1000.10 | 0.53 | 0.00 |
| R101 | 5 | LKH-3 (fixed Train80 history) | local baseline | -2.2644 | 20.00 | 1723.30 | 2.95 | 0.00 |
| R101 | 5 | Pure POMO | server train / server test | -2.2984 | 20.00 | 1755.23 | 7.81 | 0.00 |
| R101 | 5 | RL + LLM Raw | server train / local test | -2.2410 | 18.50 | 1666.90 | 36.52 | 0.00 |
| RC101 | 1 | LKH-3 (fixed Train80 history) | local baseline | -2.1785 | 19.00 | 1785.71 | 11.15 | 0.00 |
| RC101 | 1 | Pure RL Train80 | other PC | -1.8937 | 14.00 | 1655.49 | 158.04 | 0.00 |
| RC101 | 1 | Subgraph RAG Train80 Library80 | other PC | -1.8945 | 14.49 | 1636.02 | 130.09 | 0.00 |
| RC101 | 2.5 | LKH-3 (fixed Train80 history) | local baseline | -2.1884 | 19.00 | 1785.71 | 11.15 | 0.00 |
| RC101 | 2.5 | Proposed w/o ontology Train80 | other PC | -1.9969 | 15.50 | 1735.86 | 41.14 | 0.00 |
| RC101 | 2.5 | Pure RL Train80 | other PC | -2.0038 | 16.00 | 1727.93 | 28.96 | 0.00 |
| RC101 | 2.5 | Subgraph RAG Train80 Library80 | other PC | -2.0837 | 16.00 | 1757.68 | 71.28 | 0.00 |
| RC101 | 5 | LKH-3 (fixed Train80 history) | local baseline | -2.2048 | 19.00 | 1785.71 | 11.15 | 0.00 |
| RC101 | 5 | Proposed w/o ontology Train80 | other PC | -2.0248 | 15.50 | 1748.88 | 27.41 | 0.00 |
| RC101 | 5 | Pure RL Train80 | other PC | -2.4140 | 21.00 | 1937.31 | 11.83 | 0.00 |
| RC101 | 5 | RL + LLM Raw | this PC records | -2.0958 | 16.00 | 1789.06 | 33.50 | 0.00 |
| RC101 | 5 | Scenario Top-1 RAG Train80 Library20 | other PC | -2.0538 | 16.00 | 1782.40 | 20.57 | 0.00 |
| RC101 | 5 | Subgraph Library20 external Pure AC reference | this PC records | -2.0433 | 16.00 | 1776.69 | 18.12 | 0.00 |
| RC101 | 5 | Subgraph RAG Train80 Library80 (local Pure RL reference) | other PC | -2.0604 | 16.00 | 1769.09 | 25.47 | 0.00 |
| RC101 | 10 | LKH-3 (fixed Train80 history) | local baseline | -2.2377 | 19.00 | 1785.71 | 11.15 | 0.00 |
| RC101 | 10 | Pure POMO (Library80 reference) | this PC records | -2.3640 | 20.00 | 1894.90 | 11.67 | 0.00 |
| RC101 | 10 | Pure POMO repeat | this PC records | -2.4631 | 21.00 | 1960.09 | 11.97 | 0.00 |
| RC101 | 10 | RL + LLM Raw KL=0 | this PC records | -2.2155 | 17.02 | 1862.87 | 19.41 | 0.00 |
| RC101 | 10 | RL + LLM Raw KL=0.1 | this PC records | -2.1368 | 16.55 | 1812.62 | 15.84 | 0.00 |
| RC101 | 10 | Subgraph Library80 external Pure AC late5 reference | this PC records | -2.2099 | 17.49 | 1830.20 | 17.11 | 0.00 |
| RC101 | 10 | Subgraph Library80 matched Pure POMO | this PC records | -2.3068 | 16.88 | 1829.78 | 39.72 | 0.00 |

## 비교 시 유의점

- 주 비교용 Subgraph Library80은 같은 family·지각 가중치의 Pure POMO 경로를 참조한다. 외부 Pure AC 참조 행과 Scenario Library20은 별도 실험이다.
- C101·R101의 λ=5 Subgraph Test80, 이 PC의 RC101 λ=5 KL=0 재실행은 집계 시점에 완료된 결과가 없었다.
- 역사 자료는 이 PC의 result, analysis, server_export 아래 results.json을 조사했다. [색인](historical_index.csv)은 원본 위치·SHA-256·수치 행 개수를 기록한다. [사례별 수치 ZIP](historical_case_metrics.zip)은 사례명과 수치가 있는 파일을 해시별 한 번씩 수록한다. 이 색인에는 진단·부분 평가·동일 파일 복사본도 있으므로 경로 수는 독립 실험 횟수가 아니다. 다른 이름의 과거 출력은 이 색인의 범위 밖이다.
