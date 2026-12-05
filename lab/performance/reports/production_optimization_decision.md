# SentinelOT Production Inference Optimization Decision

## Experiment
Original inference versus adaptive CPU configuration.

## Methodology
- Available dataset: 22000 samples
- Unique samples benchmarked: 1000
- Features: 38
- Batch sizes: 1, 10, 50, 100, 500, 1000
- Warmups: 3
- Repetitions: 10
- XGBoost boosting rounds: 42

## Results
Batch 1:    0.985x speedup
Batch 10:   1.337x speedup
Batch 50:   0.833x speedup
Batch 100:  0.662x speedup
Batch 500:  0.704x speedup
Batch 1000: 0.659x speedup

## Validation
All prediction consistency checks passed.
All probability consistency checks passed.
All anomaly score and flag checks passed.
All SHAP consistency checks passed.
Protected file hashes remained unchanged.

## Limitations
The benchmark measured inference blocks rather than
the complete live detector pipeline.

Isolation Forest n_jobs does not directly control
score_samples parallelism.

Concurrent model execution was not tested in this
specific A/B experiment.

## Final Decision
Reject the tested adaptive CPU configuration for
production deployment.

Retain the original production inference implementation.

Preserve the experimental implementation and benchmark
reports for research and future optimization.

No model weights or anomaly thresholds were changed.
No database modifications or API uploads were performed.
Automatic ML alerts remain disabled.
