# 로컬 VRPTW 실험 결과 · 2026-12-10

[전체 결과 및 진행 현황 통합표](overview_20261214/README.md)


[두 PC·서버 통합 Train80 결과와 역사 자료 색인](combined_20261212/README.md)

다른 PC의 평가 결과와 비교하려면 [Test80 요약](test80_summary.csv)에서 benchmark, method, seed, late_weight를 선택하고 group을 ALL로 필터링하세요. [사례별 결과](test80_cases.csv)의 source가 같은 행을 선택한 뒤 상대 PC의 결과와 name으로 결합하면 같은 사건에서의 차이를 계산할 수 있습니다. reward는 클수록 좋고 이동시간과 지각의 단위는 분입니다.

[12월 12일 추가된 λ=1, 2.5, 5 Train80 결과](updates_20261212/README.md)

## 최근 RC101 혼합 Test80

강우 40건과 사고 40건, 차량·이동·지각 가중치 100/1/5. RL은 단일 seed 46입니다.

| 방법 | Reward | 차량 | 이동시간 | 총 지각 | 미서비스 |
|---|---:|---:|---:|---:|---:|
| Scenario Top-1 RAG Train80 × Library20 | −2.05384 | 16.00 | 1782.40 | 20.57 | 0 |
| Subgraph RAG Train80 × Library80 | −2.06043 | 16.00 | 1769.09 | 25.47 | 0 |
| LKH-3 혼합 Train20 고정 경로 | −2.15481 | 18.00 | 1772.60 | 16.80 | 0 |
| Subgraph RAG Train40 × Library40 | −2.23897 | 16.35 | 1781.26 | 76.63 | 0 |
| Pure RL Train80 | −2.41400 | 21.00 | 1937.31 | 11.83 | 0 |

두 Subgraph 실행은 각각 500 epoch와 250 epoch 동안 20,000회 업데이트를 시도했습니다. Train40의 참조 경로는 frozen Pure AC로 생성했고, Train80의 참조 경로는 로컬 Train80 Pure RL의 epoch 250 모델로 다시 생성했습니다. 이 비교에는 데이터 규모와 참조 정책의 차이가 함께 들어 있습니다. 실제 Train80 참조 사례는 [Library80](subgraph_library80.zip)에 들어 있습니다.

## 자료 구성

- [test80_summary.csv](test80_summary.csv)에는 80개의 서로 다른 사례가 확인된 평가 49세트의 전체 평균과 사건별 평균이 있습니다. [test80_cases.csv](test80_cases.csv)에는 3,920개의 사례별 기록이 있습니다. LKH-3 재평가도 평가 세트에 포함합니다.
- test_name_set_sha256은 정렬한 사례 이름을 줄바꿈으로 이어 계산한 SHA-256입니다. 같은 이름을 쓰면서 사건 강도가 달라진 실험이 있을 수 있으므로 파일 해시와 목적함수도 확인하세요. [rc101_splits.json](rc101_splits.json)에 최근 RC101의 분할별 이름과 입력 파일 해시를 담았습니다. 사건별 전용 Test80과 혼합 Test80은 별개입니다.
- [training_by_epoch.csv](training_by_epoch.csv)는 로컬에 남아 있는 학습 로그에서 추출한 사례 또는 업데이트별 지표의 epoch 내 산술평균입니다. 중도 종료·진단 실행도 포함합니다. [run_records.csv](run_records.csv)와 각 ZIP의 완료 기록에서 단계와 설정을 확인할 수 있습니다.
- 체크아웃 또는 실행 폴더 이름의 ZIP에는 보관된 설정, 수치 결과, 상태·완료 기록 및 진단 보고서가 들어 있습니다. [test80_action_histories.zip](test80_action_histories.zip)에는 방문 결정 이력이 저장돼 있던 실행의 시뮬레이터 시각과 선택 행동을 담았습니다.
- [historical_summary_20261205.csv](historical_summary_20261205.csv)는 이전에 작성한 비교표로 위 평가와 중복되는 행 및 기준 모델을 포함합니다. rc101_pomo_kl01_all_last500_s46은 서버 작업 273961에서 학습하고 이 PC에서 평가한 결과입니다. 파일 경로는 원래 실험의 출처를 나타냅니다.
