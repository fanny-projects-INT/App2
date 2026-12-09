---
name: statistics
description: Choose and report statistics correctly for repeated-measures mouse data (per-mouse aggregation, paired tests, effect sizes, trends). Use before any statistical claim.
---

# Statistics

- Unit = mouse. Aggregate sessions per mouse first (median or mean, say which), then test across mice. Report n mice and n sessions.
- Two conditions within the same mice: Wilcoxon signed-rank (`scipy.stats.wilcoxon`) or paired t-test if roughly normal. Independent groups: Mann-Whitney U.
- Trends over sessions: per-mouse linear regression (`scipy.stats.linregress`), then test the slopes across mice against 0; or Spearman correlation per mouse.
- Proportions (error rate): when pooling sessions, compute the per-mouse rate from summed counts rather than averaging session rates.
- Always give an effect size and a 95% CI (bootstrap over mice, 10 000 resamples) with the p-value. Correct for multiple comparisons (Holm) when testing several metrics.
- Describe results as associations unless the design is causal. Flag small n (fewer than 5 mice).
- statsmodels is not installed in the sandbox: use the per-mouse approach above and say so when a mixed model would be the textbook choice.
