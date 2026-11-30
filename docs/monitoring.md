# Forecast performance monitoring

The business quantity is observed net invoice revenue over the 30-calendar-day forecast window. Monitoring measures forecast error in the source units once the complete outcome is available. The replay uses the later official production extract from 2019-08-01 through 2019-12-06.

## Logged forecasts

The service records training and prediction attempts in SQLite. Successful predictions record request ID, country, start and end dates, horizon, model version, predicted and baseline revenue, novelty, and the retrospective indicator. The log also tracks UTC time, HTTP status, and latency. Rejected requests record status, timing, and a generated request ID. Raw request bodies, customer IDs, and invoice IDs are absent.

```bash
python -m aavail.monitor logs --state state --actuals data/source/cs-production --output data/live-monitor
```

Use the active model state and a complete, newer invoice extract. Scoring uses the latest successful forecast for each release, country, and start date. The report counts failed and retrospective events, duplicates, out-of-coverage starts, and pending windows. A window is pending until its inclusive end date falls within invoice coverage. The supplied daily reindexing treats dates with no recorded invoice lines as zero. Operational runs should confirm the feed is complete before interpreting results.

## Historical production replay

```bash
python -m aavail.monitor replay --state state --actuals data/source/cs-production --output reports
```

Replay freezes the selected model after 2019-07-31. At each daily origin it forecasts using sales available through the prior day. Earlier days in the production extract become available as time advances. Replay metrics use observed outcomes only when a full window materializes. Replay writes its own report and leaves live transaction logs alone.

The verified replay issued 5,632 forecasts across 44 scopes, with 4,356 scored and 1,276 still pending. Each scope had 99 fully observed windows. For all countries, selected forest RMSE was 34,921.890 and MAE was 29,816.402. The preceding-30-day baseline had RMSE 65,657.026 and MAE 60,503.073. The all-country novelty rate was 0%. Across individual labels, 24 scopes triggered the RMSE alert and 10 triggered the novelty alert. See the [report](../reports/monitor_replay.json) and [actuals overlay](../reports/monitor_replay.png).

## Review thresholds

- **RMSE and MAE** show the size of errors. Bias is the mean of prediction minus actual. Positive bias means overforecasting.
- **Novelty** flags when the preceding 30- or 90-day sum is below the fitted 1st percentile or above the 99th percentile for the scope. Sparse series may have narrow bounds. Inspect the underlying data or the market when a flag repeats.
- **Baseline alert** is raised for a scope with at least 20 mature forecasts and model RMSE above the baseline's RMSE. **Novelty alert** uses the same minimum count and a novelty rate of at least 20%. These are review thresholds. Consecutive 30-day windows overlap and the errors are serially dependent.
- On an alert, confirm that invoice data are current and complete, review actual versus predicted and baseline revenue by date, and inspect the scope's bias. A candidate retrain should be checked on a fresh chronological window before deployment. Repeat monitoring with the new model version.

The logged release is part of the scoring key. To assess an older release later, keep its trusted model bundle and the corresponding transaction database in an archived state directory. Increment `ARTIFACT_VERSION` in [model.py](../aavail/model.py) when changes to features or estimator settings would otherwise reuse the same release ID for the same training files. Replay scores measure forecast performance and do not establish the financial impact of deploying the model.
