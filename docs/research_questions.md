# Research questions

**RQ0.** Using only information available before kick-off, can interpretable statistical models, and later machine-learning models, produce EPL outcome and event probabilities that are better calibrated and more accurate than naive baselines and de-margined bookmaker closing prices; and do any model-versus-market discrepancies persist out of sample after realistic margins, price availability and multiple-testing corrections?

The research objective is forecast quality and calibration. The market half of RQ0 is a hypothesis to test, not a result to aim for (D-017).

| ID | Question | Primary metric |
| --- | --- | --- |
| RQ1 | How well can we forecast 1X2 results? | Multiclass log loss (sole selection metric); RPS, Brier score and accuracy secondary (D-001) |
| RQ2 | How accurately can we estimate goal totals? | Binary log loss, Brier score per line |
| RQ3 | Can we model corner totals? | Log loss on O/U lines, count-model deviance |
| RQ4 | Can we model player shots / shots on target? | Poisson / negative-binomial deviance |
| RQ5 | Which pre-match features add information beyond team strength? | Change in log loss under ablation |
| RQ6 | Does extra model complexity help? | Paired log-loss difference with an uncertainty interval (D-042) |
| RQ7 | Are probabilities well calibrated? | Reliability curves, calibration slope and intercept |
| RQ8 | Do model-vs-market gaps persist out of sample? | Closing-line value, log loss vs de-margined close |
| RQ9 | Does any apparent edge survive costs and execution? | Return with intervals, drawdown, after margin and timing |

**Evaluation design.** Chronological walk-forward evaluation. The final test set is three seasons, 2023/24, 2024/25 and 2025/26, opened once (D-014). Paper tracking uses the live 2026/27 season. For 1X2 forecasts, log loss is the only metric used to select models and hyperparameters; RPS, Brier score and accuracy are secondary and never used for selection (D-001).

**Evidence required before claiming an edge.** Positive closing-line value across at least two untouched test seasons, a return interval excluding zero after margin, a strategy fixed before the test seasons were opened, and a correction for the number of strategies tried.
