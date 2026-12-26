# RC101 daily-v1 · Test80 · seed 46

PC1 and PC2 results on the same 80 days. Values are means ± 95% t confidence interval half-widths across scenarios. The intervals do not measure variation across training seeds. LKH-3 uses one fixed plan rescored for each penalty.

PC1 uses distance-only prompts for Raw. K=1 uses original fixed days. K=10 cycles ten draws per event. K=250 uses fresh daily draws in every epoch. B gates NEW and its KL term on public events during dispatch. PC2 reference Raw uses the distribution description.

[PC2 source](../README.md) · [Paired scenario data](cases.csv)

| Late | Model | KL | Source | Cost ↓ | Vehicles ↓ | Travel (min) ↓ | Tardiness (min) ↓ | Unserved |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 2.5 | B distance-only K=10 | 0.1 | [PC1](B25_K10/test80/results.json) | 1.9841 ± 0.1080 | 14.2750 ± 0.1000 | 1633.4989 ± 76.0209 | 122.3972 ± 46.8018 | 0.0000 ± 0.0000 |
| 2.5 | LKH-3 |  | Baseline | 2.1806 ± 0.0608 | 19.0000 ± 0.0000 | 1738.7125 ± 77.4906 | 24.6853 ± 13.6037 | 0.0000 ± 0.0000 |
| 2.5 | Pure POMO | 0.0 | PC2 | 2.1343 ± 0.0979 | 16.0000 ± 0.0000 | 1717.1486 ± 78.2412 | 121.8867 ± 38.3616 | 0.0000 ± 0.0000 |
| 2.5 | Raw | 0.1 | PC2 | 2.1035 ± 0.0859 | 16.4625 ± 0.1970 | 1745.7806 ± 82.3195 | 70.9749 ± 30.3693 | 0.0000 ± 0.0000 |
| 2.5 | Raw | 0.0 | PC2 | 2.0418 ± 0.0945 | 15.0000 ± 0.0000 | 1701.9022 ± 77.8452 | 105.1965 ± 36.0388 | 0.0000 ± 0.0000 |
| 5 | LKH-3 |  | Baseline | 2.2170 ± 0.0782 | 19.0000 ± 0.0000 | 1738.7125 ± 77.4906 | 24.6853 ± 13.6037 | 0.0000 ± 0.0000 |
| 5.0 | Pure POMO | 0.0 | PC2 | 2.2612 ± 0.1108 | 18.0000 ± 0.0000 | 1797.8436 ± 83.3912 | 47.8645 ± 23.5733 | 0.0000 ± 0.0000 |
| 5.0 | Raw | 0.1 | PC2 | 2.1394 ± 0.1312 | 15.7500 ± 0.1032 | 1741.9538 ± 84.6122 | 62.6987 ± 32.8050 | 0.0000 ± 0.0000 |
| 10 | B distance-only K=10 | 0.1 | [PC1](B10_K10/test80/results.json) | 2.1994 ± 0.1504 | 16.0000 ± 0.0000 | 1807.1292 ± 85.8151 | 32.5092 ± 19.0272 | 0.0000 ± 0.0000 |
| 10.0 | B | 0.0 | PC2 | 2.4023 ± 0.1265 | 19.0000 ± 0.0000 | 1894.1643 ± 86.8030 | 28.2405 ± 14.6659 | 0.0000 ± 0.0000 |
| 10.0 | B | 0.1 | PC2 | 2.2158 ± 0.1356 | 17.0000 ± 0.0000 | 1764.8921 ± 81.2264 | 29.5237 ± 16.7057 | 0.0000 ± 0.0000 |
| 10 | LKH-3 |  | Baseline | 2.2897 ± 0.1156 | 19.0000 ± 0.0000 | 1738.7125 ± 77.4906 | 24.6853 ± 13.6037 | 0.0000 ± 0.0000 |
| 10.0 | Pure POMO | 0.0 | PC2 | 2.3679 ± 0.1143 | 19.0000 ± 0.0000 | 1869.8934 ± 83.8932 | 24.8390 ± 13.1677 | 0.0000 ± 0.0000 |
| 10.0 | Raw | 0.1 | PC2 | 2.2780 ± 0.1565 | 17.4750 ± 0.1971 | 1766.2820 ± 82.4071 | 35.1922 ± 21.1021 | 0.0000 ± 0.0000 |
| 10.0 | Raw | 0.0 | PC2 | 2.3440 ± 0.1396 | 18.0000 ± 0.0000 | 1855.3212 ± 83.7532 | 32.2286 ± 17.2046 | 0.0000 ± 0.0000 |
