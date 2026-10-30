# Benchmark Comparison Table

Phase 1 baseline comparison summary for the SL-HLB paper revision.

| Framework | 4-rank Speedup | 8-rank Speedup | 16-rank Speedup | Avg Comm Overhead (bytes) | Energy Savings vs. Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid-ai | 1.034x | 0.992x | 0.965x | 0.0 | 4.71% |
| Proposed | 1.036x | 1.101x | 1.017x | 0.0 | 18.42% |
| Zoltan | 0.637x | 0.668x | 0.659x | 0.0 | 0.00% |
| Diffusion | 1.017x | 1.005x | 0.958x | 0.0 | 0.00% |
| Greedy | 0.999x | 1.009x | 0.986x | 0.0 | 0.00% |

## Significance Notes

- Proposed is significant at 8 ranks (p = 1.7655e-02).