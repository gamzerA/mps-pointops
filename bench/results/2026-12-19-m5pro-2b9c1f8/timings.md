| Workload | Device | Math | Source | Baseline | ms | Candidate | ms | Ratio |
|---|---|---|---|---|---:|---|---:|---:|
| dense D=64, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | cpu | 1.909 | MPS | 0.627 | 3.05× |
| dense D=64, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | mps_cdist_topk | 0.980 | MPS | 0.627 | 1.56× |
| flat D=64, Q=256, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | cpu | 60.735 | MPS | 2.246 | 27.04× |
| dense D=128, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | cpu | 1.570 | MPS | 1.354 | 1.16× |
| dense D=128, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | mps_cdist_topk | 1.103 | MPS | 1.354 | 0.81× |
| flat D=128, Q=256, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Fast | `2b9c1f85c96e` | cpu | 105.972 | MPS | 2.334 | 45.41× |
| dense D=64, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | cpu | 2.039 | MPS | 0.623 | 3.27× |
| dense D=64, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | mps_cdist_topk | 0.908 | MPS | 0.623 | 1.46× |
| flat D=64, Q=256, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | cpu | 59.663 | MPS | 1.954 | 30.53× |
| dense D=128, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | cpu | 1.531 | MPS | 1.151 | 1.33× |
| dense D=128, Q=1024, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | mps_cdist_topk | 0.954 | MPS | 1.151 | 0.83× |
| flat D=128, Q=256, N=1024, k=20, CPU/MPS differing slots=0 | Apple M5 Pro | Safe | `2b9c1f85c96e` | cpu | 105.762 | MPS | 2.105 | 50.23× |
| flat fps N=1024, ratio=1/64 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 0.223 | MPS | 1.313 | 0.17× |
| flat knn N=1024, Q=32 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 1.231 | MPS | 2.440 | 0.50× |
| flat radius N=1024, Q=32 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 0.496 | MPS | 2.710 | 0.18× |
| flat fps N=4096, ratio=1/64 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 1.622 | MPS | 1.275 | 1.27× |
| flat knn N=4096, Q=128 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 21.251 | MPS | 3.267 | 6.51× |
| flat radius N=4096, Q=128 | Apple M5 Pro | Fast | `2b9c1f85c96e` | CPU | 3.435 | MPS | 2.777 | 1.24× |
| flat fps N=1024, ratio=1/64 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 0.228 | MPS | 1.273 | 0.18× |
| flat knn N=1024, Q=32 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 1.240 | MPS | 2.695 | 0.46× |
| flat radius N=1024, Q=32 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 0.498 | MPS | 2.484 | 0.20× |
| flat fps N=4096, ratio=1/64 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 1.542 | MPS | 1.262 | 1.22× |
| flat knn N=4096, Q=128 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 21.275 | MPS | 3.293 | 6.46× |
| flat radius N=4096, Q=128 | Apple M5 Pro | Safe | `2b9c1f85c96e` | CPU | 3.367 | MPS | 2.938 | 1.15× |
| FPS N=500000, S=1024 | Apple M5 Pro | Fast | `2b9c1f85c96e` | single | 224.519 | multigroup | 37.750 | 5.95× |
| FPS N=1000000, S=1024 | Apple M5 Pro | Fast | `2b9c1f85c96e` | single | 515.043 | multigroup | 68.116 | 7.56× |
| FPS N=500000, S=1024 | Apple M5 Pro | Safe | `2b9c1f85c96e` | single | 225.062 | multigroup | 37.689 | 5.97× |
| FPS N=1000000, S=1024 | Apple M5 Pro | Safe | `2b9c1f85c96e` | single | 525.405 | multigroup | 67.802 | 7.75× |
