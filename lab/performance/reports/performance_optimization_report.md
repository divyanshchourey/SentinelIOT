# SentinelOT Performance Optimization Report

Generated: 2026-11-26T14:14:37.674158

## Hardware
- Intel Core i7-14700HX (20 cores, 28 logical processors)
- 15.71 GB RAM
- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)

## Database
- connection: average 0.072 ms, median 0.057 ms
- current_user: average 0.074 ms, median 0.058 ms
- prediction_count: average 0.125 ms, median 0.093 ms
- incident_count: average 0.065 ms, median 0.062 ms
- alert_count: average 0.072 ms, median 0.061 ms

## Hybrid parallel optimization

- Batch 1: XGBoost threads=2, Isolation Forest workers=1, speedup=0.984x
- Batch 10: XGBoost threads=4, Isolation Forest workers=1, speedup=2.162x
- Batch 100: XGBoost threads=28, Isolation Forest workers=2, speedup=4.827x
- Batch 500: XGBoost threads=28, Isolation Forest workers=2, speedup=6.704x
- Batch 1000: XGBoost threads=28, Isolation Forest workers=2, speedup=8.134x

## ML inference

See performance_summary.json for complete per-model measurements.

## Safety verification

- Production models unchanged.
- Production anomaly threshold unchanged.
- Database untouched by benchmarks.
- Automatic ML alerts remain disabled.
- Prediction, SHAP and anomaly-score consistency verified.

## Recommendations

- Retain current production configuration until separately validated.
- Consider adaptive parallel execution for larger batches.
- Avoid parallel overhead for single-sample inference.
- Repeat benchmarks under controlled load before deployment.
- Validate end-to-end API latency before claiming production improvements.