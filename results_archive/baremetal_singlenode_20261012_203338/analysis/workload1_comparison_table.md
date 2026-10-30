# Workload #1 Comparison Table

Lid-driven cavity Navier-Stokes scaffold comparison (wall-time speedup vs baseline).

| Framework | 4-rank Speedup | 8-rank Speedup | 16-rank Speedup | Residual (avg) | Divergence (avg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid-ai | 0.997x | 1.013x | 1.015x | 0.120642 | 0.034931 |
| Proposed | 1.000x | 0.999x | 1.018x | 0.120701 | 0.034991 |
| Zoltan | 0.575x | 0.562x | 0.585x | 0.120766 | 0.034983 |
| Diffusion | 1.000x | 0.995x | 1.002x | 0.120701 | 0.034991 |
| Greedy | 1.000x | 1.000x | 1.001x | 0.120701 | 0.034991 |