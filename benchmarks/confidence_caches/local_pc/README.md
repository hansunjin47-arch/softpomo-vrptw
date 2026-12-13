# 이 PC의 학습 confidence 및 평가 응답 캐시

기준 브랜치는 `local-results-20261210`이다. 이 폴더의 `manifest.json`은 원래 경로, 학습 사례 수, 파일별 SHA-256, 복원에 필요한 ZIP과 멤버를 연결한다. 복원 도구는 Python 표준 라이브러리만 사용한다.

## 다른 PC에서 우선 실행할 네 조건

| 데이터 | 지각 가중치 | 학습 캐시 | 위치 |
|---|---:|---|---|
| RC101 | 2.5 | Raw Train80 | 상위 폴더의 `proposed_raw_train80_l2p5_s46_train_cache_4556f33a.zip` |
| RC101 | 2.5 | matched Subgraph Train80·Library80 | 상위 폴더의 `subgraph_train80_lib80_matched_l2p5_s46_train_cache_3ec47586.zip` |
| C101 | 5 | matched Subgraph Train80·Library80 | 복원 prefix `result/cr101_subgraph_matched_lib80_l5_s46/c101/cache/train_cache` |
| R101 | 5 | matched Subgraph Train80·Library80 | 복원 prefix `result/cr101_subgraph_matched_lib80_l5_s46/r101/cache/train_cache` |

다음 PowerShell 예시는 Git 저장소 최상위에서 실행한다. C101·R101은 학습 JSON 80개와 상위의 groups, split, base confidence를 함께 복원한다. RC101 두 ZIP도 각각 학습용 폴더에 압축 해제한다. 네 조건은 원래 KL=0.1 학습 캐시를 KL=0 학습에도 그대로 사용한다.

```powershell
$d = "benchmarks/confidence_caches"
Expand-Archive "$d/proposed_raw_train80_l2p5_s46_train_cache_4556f33a.zip" ./cache_transfer/rc101_raw_l2p5
Expand-Archive "$d/subgraph_train80_lib80_matched_l2p5_s46_train_cache_3ec47586.zip" ./cache_transfer/rc101_subgraph_l2p5
foreach ($family in 'c101','r101') {
    $prefix = "result/cr101_subgraph_matched_lib80_l5_s46/$family/cache"
    $dest = "./cache_transfer/${family}_subgraph_l5"
    python "$d/local_pc/restore.py" --prefix "$prefix/train_cache" --out "$dest/train_cache"
    foreach ($file in 'groups.json','split.json','base_confidence.json') {
        python "$d/local_pc/restore.py" --prefix "$prefix/$file" --out "$dest"
    }
}
```

## 다른 캐시 및 Library

`python benchmarks/confidence_caches/local_pc/restore.py --list`로 학습 캐시의 경로와 사례 수를 확인한다. manifest의 파일 경로나 폴더를 `--prefix`로 지정하면 선택한 내용만 복원한다. 예를 들어 C101의 학습 캐시와 같은 조건의 Library는 `result/cr101_subgraph_matched_lib80_l5_s46/c101/library80.json`이다. 보관된 평가 응답은 원래 요청과 실제 공개 상태가 일치할 때 사용한다. `--prefix .`는 전체 스냅샷을 복원한다.

원본 바이트가 동일한 파일은 한 번 저장하고, 기존 ZIP에 동일한 내용이 있으면 그 멤버를 참조한다. 원래 경로별로 서로 다른 응답과 Library가 유지된다. 과거 AC 참조 Library와 현재 Pure POMO 참조 Library는 폴더를 구분해서 사용한다. 모델 체크포인트와 공급자 원본 메타데이터는 이 캐시 묶음의 대상에서 제외했다.
