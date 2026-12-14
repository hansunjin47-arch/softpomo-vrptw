# VRPTW 실험 결과 및 진행 현황

2026-12-14 09:08 KST 기준. 완료 행은 해당 평가 80건의 평균이다. Reward는 클수록 좋고, 이동시간과 총지각의 단위는 분이다. 진행 중인 행에는 마지막으로 완료된 학습 epoch를 표시했다.

Train80의 차량·이동 가중치는 100·1이다. 같은 데이터·지각 가중치 안에서 비교하며 강우 전용과 사고 전용은 독립 평가다. RC101 Subgraph의 캐시 접두어는 학습 시나리오 순서로 계산한 SHA-256이다.

이 PC·서버 수신분 대조로 Train80 Test80 완료 결과 11개를 보충했다. 다른 PC의 진행 표시는 09:08 KST 스냅샷이다. [추가 지표의 원본 경로와 열 순서](local_server_sources.json)

| 구분 | 데이터 | 지각 λ | 방법 | Seed | 상태 | Reward ↑ | 차량 수 | 이동시간 | 총지각 | 미서비스 | 근거 |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| Train80 | C101 | 2.5 | Raw · KL=0 | 46 | 제출 확인 · 285762_2, 현재 상태 미조회 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | C101 | 2.5 | Raw · KL=0.1 | 46 | 평가 완료 | -2.7175 | 12.50 | 1001.34 | 0.53 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | C101 | 2.5 | Pure POMO | 46 | 평가 완료 | -2.9226 | 12.00 | 1110.53 | 44.86 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | C101 | 2.5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2909 | 10.00 | 896.11 | 1.16 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | C101 | 5 | Raw · KL=0 | 46 | 제출 확인 · 285762_0, 현재 상태 미조회 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | C101 | 5 | Subgraph Library80 · KL=0.1 | 46 | 평가 완료 | -2.6374 | 12.00 | 980.61 | 1.13 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | C101 | 5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2944 | 10.00 | 896.11 | 1.16 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | C101 | 5 | Pure POMO | 46 | 평가 완료 | -2.4919 | 11.00 | 960.58 | 1.02 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | C101 | 5 | RL + LLM Raw | 46 | 평가 완료 | -2.7176 | 12.50 | 1000.10 | 0.53 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | C101 | 5 | Subgraph Library80 · KL=0 · 기존 캐시 6009db10 | 46 | **학습 진행 중** · 162/250 | — | — | — | — | — | [자료](../../confidence_caches/local_pc/README.md) |
| Train80 | C101 | 10 | Pure POMO | 46 | 이전 제출 · 마지막 서버 조회 시 완료 파일 없음 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | R101 | 2.5 | Raw · KL=0.1 | 46 | 284073_3 · 이 PC 미수신 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | R101 | 2.5 | Raw · KL=0 | 46 | 제출 확인 · 285762_3, 현재 상태 미조회 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | R101 | 2.5 | Pure POMO | 46 | 평가 완료 | -2.1198 | 18.00 | 1661.28 | 15.25 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | R101 | 2.5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2599 | 20.00 | 1723.30 | 2.95 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | R101 | 5 | Raw · KL=0 | 46 | 제출 확인 · 285762_1, 현재 상태 미조회 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | R101 | 5 | Subgraph Library80 · KL=0.1 | 46 | 평가 완료 | -2.2195 | 19.00 | 1696.63 | 13.48 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | R101 | 5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2644 | 20.00 | 1723.30 | 2.95 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | R101 | 5 | Pure POMO | 46 | 평가 완료 | -2.2984 | 20.00 | 1755.23 | 7.81 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | R101 | 5 | RL + LLM Raw | 46 | 평가 완료 | -2.2410 | 18.50 | 1666.90 | 36.52 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | R101 | 5 | Subgraph Library80 · KL=0 · 기존 캐시 9b856d86 | 46 | **예약 대기** · 0/250 | — | — | — | — | — | [자료](../../confidence_caches/local_pc/README.md) |
| Train80 | R101 | 10 | Pure POMO | 46 | 이전 제출 · 마지막 서버 조회 시 완료 파일 없음 | — | — | — | — | — | 서버 제출 기록 |
| Train80 | RC101 | 1 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.1785 | 19.00 | 1785.71 | 11.15 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 1 | Pure RL Train80 | 46 | 평가 완료 | -1.8937 | 14.00 | 1655.49 | 158.04 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 1 | Subgraph RAG Train80 Library80 · KL=0.1 | 46 | 평가 완료 | -1.8945 | 14.49 | 1636.02 | 130.09 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 2.5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.1884 | 19.00 | 1785.71 | 11.15 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 2.5 | Pure RL Train80 | 46 | 평가 완료 | -2.0038 | 16.00 | 1727.93 | 28.96 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 2.5 | Pure RL · KL=0 재학습 | 46 | 평가 완료 | -2.2751 | 19.00 | 1891.50 | 27.67 | 0.00 | [자료](pure_test80.json) |
| Train80 | RC101 | 2.5 | RAW · KL=0 · 캐시 aec449de | 46 | 평가 완료 | -1.9648 | 15.00 | 1754.92 | 31.72 | 0.00 | [자료](../rc101_raw_kl0_l2p5_s46/test80_results.json) |
| Train80 | RC101 | 2.5 | RAW · KL=0.1 | 46 | 평가 완료 | -1.9969 | 15.50 | 1735.86 | 41.14 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 2.5 | Subgraph Library80 · KL=0 · 기존 캐시 c11f4adf | 46 | **학습 진행 중** · 146/250 | — | — | — | — | — | [자료](../../confidence_caches/local_pc/README.md) |
| Train80 | RC101 | 2.5 | Subgraph Library80 · KL=0 · 새 참조 캐시 51515372 | 46 | 평가 완료 | -2.0640 | 15.00 | 1720.52 | 112.76 | 0.00 | [자료](subgraph_after_pure_test80.json) |
| Train80 | RC101 | 2.5 | Subgraph RAG Train80 Library80 · KL=0.1 · 캐시 c11f4adf | 46 | 평가 완료 | -2.0837 | 16.00 | 1757.68 | 71.28 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | Raw · KL=0 · 이 PC | 46 | 평가 완료 | -2.0995 | 16.50 | 1810.23 | 20.50 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | RC101 | 5 | Pure POMO · 이 PC 재실행 | 46 | 평가 완료 | -2.3499 | 19.00 | 1879.68 | 41.59 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | RC101 | 5 | Subgraph Library80 · KL=0 · 동일 학습 캐시 | 46 | 평가 완료 | -2.0703 | 15.06 | 1759.72 | 49.45 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | RC101 | 5 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2048 | 19.00 | 1785.71 | 11.15 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | Pure RL Train80 | 46 | 평가 완료 | -2.4140 | 21.00 | 1937.31 | 11.83 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | RAW · KL=0.1 | 46 | 평가 완료 | -2.0248 | 15.50 | 1748.88 | 27.41 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | RL + LLM Raw | 46 | 평가 완료 | -2.0958 | 16.00 | 1789.06 | 33.50 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | Scenario Top-1 RAG Train80 Library20 | 46 | 평가 완료 | -2.0538 | 16.00 | 1782.40 | 20.57 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | Subgraph Library20 external Pure AC reference | 46 | 평가 완료 | -2.0433 | 16.00 | 1776.69 | 18.12 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 5 | Subgraph RAG Train80 Library80 (local Pure RL reference) · KL=0.1 | 46 | 평가 완료 | -2.0604 | 16.00 | 1769.09 | 25.47 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | Subgraph Library80 · KL=0 · 동일 학습 캐시 | 46 | 평가 완료 | -2.2318 | 18.00 | 1860.58 | 12.67 | 0.00 | [80건 원본](local_server_cases.json) |
| Train80 | RC101 | 10 | LKH-3 · 고정 Train80 경로 재채점 | — | 평가 완료 | -2.2377 | 19.00 | 1785.71 | 11.15 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | Pure POMO (Library80 reference) | 46 | 평가 완료 | -2.3640 | 20.00 | 1894.90 | 11.67 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | Pure POMO repeat | 46 | 평가 완료 | -2.4631 | 21.00 | 1960.09 | 11.97 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | RL + LLM Raw KL=0 | 46 | 평가 완료 | -2.2155 | 17.02 | 1862.87 | 19.41 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | RL + LLM Raw KL=0.1 | 46 | 평가 완료 | -2.1368 | 16.55 | 1812.62 | 15.84 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | Subgraph Library80 external Pure AC late5 reference | 46 | 평가 완료 | -2.2099 | 17.49 | 1830.20 | 17.11 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| Train80 | RC101 | 10 | Subgraph Library80 matched Pure POMO | 46 | 평가 완료 | -2.3068 | 16.88 | 1829.78 | 39.72 | 0.00 | [자료](../combined_20261212/train80_summary.csv) |
| 기존 실험 | C101 | 5 | AC v2 Proposed | 46 | 평가 완료 | -2.3931 | 10.50 | 922.38 | 2.27 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | AC v2 Pure RL | 46 | 평가 완료 | -2.3015 | 10.00 | 880.69 | 5.42 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Proposed | 42 | 평가 완료 | -2.4733 | 11.00 | 943.91 | 1.26 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Proposed | 43 | 평가 완료 | -2.4731 | 11.00 | 943.72 | 1.26 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Proposed | 44 | 평가 완료 | -2.4835 | 11.00 | 952.55 | 1.23 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Pure RL | 42 | 평가 완료 | -2.2868 | 10.00 | 881.44 | 2.83 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Pure RL | 43 | 평가 완료 | -2.2874 | 10.00 | 879.83 | 3.26 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Capacity mask + LR decay Pure RL | 44 | 평가 완료 | -2.2836 | 10.00 | 874.58 | 3.67 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | LKH-3 · 기존 비교 경로 | — | 평가 완료 | -2.4512 | 11.00 | 926.81 | 1.02 | 0.00 | [자료](../historical_summary_20261205.csv) |
| 기존 실험 | C101 | 5 | POMO KL Proposed | 46 | 평가 완료 | -2.6287 | 12.00 | 973.34 | 1.13 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | POMO Pure RL | 46 | 평가 완료 | -2.4782 | 11.00 | 945.21 | 1.81 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed first-stop NEW head | 42 | 평가 완료 | -2.2899 | 10.00 | 871.23 | 5.40 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed max-confidence NEW head | 42 | 평가 완료 | -2.5523 | 11.00 | 994.22 | 4.30 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed max-confidence NEW head | 43 | 평가 완료 | -2.2850 | 10.00 | 876.34 | 3.56 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed max-confidence NEW head | 44 | 평가 완료 | -2.6463 | 12.00 | 975.51 | 3.62 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed max-confidence NEW head | 45 | 평가 완료 | -36.7763 | 9.39 | 1047.08 | 4508.30 | 1.44 | [자료](../test80_summary.csv) |
| 기존 실험 | C101 | 5 | Proposed max-confidence NEW head | 46 | 평가 완료 | -3.7064 | 9.99 | 881.62 | 103.69 | 0.16 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | AC v2 Proposed | 46 | 평가 완료 | -2.1942 | 18.00 | 1686.81 | 27.07 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | AC v2 Pure RL | 46 | 평가 완료 | -2.2516 | 19.00 | 1715.07 | 20.38 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Proposed | 42 | 평가 완료 | -2.1816 | 18.00 | 1679.71 | 24.32 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Proposed | 43 | 평가 완료 | -2.1834 | 18.00 | 1705.97 | 19.69 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Proposed | 44 | 평가 완료 | -2.2193 | 19.00 | 1705.01 | 11.72 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Pure RL | 42 | 평가 완료 | -2.2294 | 19.00 | 1745.18 | 7.03 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Pure RL | 43 | 평가 완료 | -2.1821 | 17.50 | 1667.26 | 37.00 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Capacity mask + LR decay Pure RL | 44 | 평가 완료 | -2.2106 | 19.00 | 1711.75 | 7.49 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | LKH-3 · 기존 비교 경로 | — | 평가 완료 | -2.3289 | 21.00 | 1731.30 | 2.64 | 0.00 | [자료](../historical_summary_20261205.csv) |
| 기존 실험 | R101 | 5 | POMO KL Proposed | 46 | 평가 완료 | -2.3173 | 20.00 | 1723.59 | 20.36 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | POMO Pure RL | 46 | 평가 완료 | -2.2220 | 19.00 | 1737.22 | 6.19 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | R101 | 5 | Proposed first-stop NEW head | 42 | 평가 완료 | -2.2030 | 19.00 | 1702.67 | 6.82 | 0.00 | [자료](../test80_summary.csv) |
| 강우 전용 | RC101 | 5 | Event-only Proposed KL last 500 | 46 | 평가 완료 | -2.1019 | 16.00 | 1798.42 | 33.69 | 0.00 | [자료](../test80_summary.csv) |
| 강우 전용 | RC101 | 5 | Event-only Pure RL | 46 | 평가 완료 | -2.2267 | 18.00 | 1879.65 | 19.80 | 0.00 | [자료](../test80_summary.csv) |
| 강우 전용 | RC101 | 5 | LKH-3 frozen Train20 history | — | 평가 완료 | -2.1603 | 18.00 | 1800.38 | 13.11 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 5 | KL all last 500 (Slurm 273961 training, local test) | 46 | 평가 완료 | -2.1344 | 17.00 | 1811.74 | 22.03 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 5 | LKH-3 frozen Train20 history | — | 평가 완료 | -2.1548 | 18.00 | 1772.60 | 16.80 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 5 | Local KL0 guided | 46 | 평가 완료 | -2.1565 | 17.00 | 1845.68 | 22.76 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 5 | Subgraph RAG Train40 Library40 (Pure AC reference) | 46 | 평가 완료 | -2.2390 | 16.35 | 1781.26 | 76.63 | 0.00 | [자료](../test80_summary.csv) |
| 사고 전용 | RC101 | 5 | Event-only Proposed KL last 500 | 46 | 평가 완료 | -2.1766 | 17.00 | 1826.77 | 33.36 | 0.00 | [자료](../test80_summary.csv) |
| 사고 전용 | RC101 | 5 | Event-only Pure RL | 46 | 평가 완료 | -2.3017 | 19.00 | 1889.31 | 23.31 | 0.00 | [자료](../test80_summary.csv) |
| 사고 전용 | RC101 | 5 | LKH-3 frozen Train20 history | — | 평가 완료 | -2.1403 | 18.00 | 1755.39 | 15.30 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 10 | Proposed RL+LKH references | 44 | 평가 완료 | -2.2371 | 16.52 | 1836.23 | 30.74 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 10 | Proposed RL+LKH references | 45 | 평가 완료 | -2.1156 | 16.04 | 1774.42 | 21.20 | 0.00 | [자료](../test80_summary.csv) |
| 기존 실험 | RC101 | 10 | Proposed RL+LKH references | 46 | 평가 완료 | -2.3737 | 16.04 | 1841.70 | 58.25 | 0.00 | [자료](../test80_summary.csv) |

기존 집계에 있던 동일 실행은 한 번만 표시했다. 초기에 중단한 RC101 Subgraph 시도는 이번 동일 캐시 재실행으로 표시했다. [기존 실험별 원본 경로](../combined_20261212/historical_index.csv)
