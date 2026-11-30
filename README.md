# AAVAIL – AI-Powered Revenue Forecasting and Production Deployment

Forecast 30-day revenue for 43 country labels and the all-country aggregate. The project includes invoice ingestion, a Flask API, a Docker image, and monitoring against observed revenue.

## Reproduce locally

Run commands from the repository root. The project was verified with Python 3.13.15 on Windows and in Docker.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Create and activate the environment in Windows PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

With the environment active, install the dependencies, download the inputs, train, and start the service.

```bash
python -m pip install -r requirements.txt
python -m aavail.data download
python -m aavail.data aggregate
python -m aavail.train --reports reports
python run_tests.py
python -m aavail.serve
```

Training covers 815,011 invoice lines from 2017-11-28 through 2019-07-31 and totals 3,914,197.366 in source units. Aggregation sums the recorded line amounts, including signed amounts and identical source rows. Days with no records inside the observed coverage contribute zero. [Dataset statistics and country totals](reports/dataset_summary.json)

## API

| Method and path | Request and response |
|---|---|
| `GET /health` | Model readiness and active release version. |
| `POST /predict` | JSON `country` plus ISO `date` or separate `year`, `month`, and `day`. Use `all` for the aggregate. Returns the inclusive horizon, revenue forecast, baseline, novelty flag, and model version. |
| `POST /train` | Send `{}` or an empty body. Retrains from the configured data directory and replaces the saved model atomically. |
| `GET /logfile` or `GET /logs` | Latest API events. Filter with `?event=prediction&limit=10` or `event=training`. |

```bash
curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"country":"all","date":"2019-08-01"}'
```

PowerShell can use `Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body '{"country":"all","date":"2019-08-01"}'`.

Country names are case-insensitive. The initial model supports forecast dates from 2018-02-26 through 2019-08-01. Dates on or before the training cutoff are marked `retrospective`. Forecasting beyond 2019-08-01 requires newer observations and a refreshed release. Restrict the training and log endpoints in a shared deployment.

Environment variables `AAVAIL_TRAIN_DIR` and `AAVAIL_STATE_DIR` override the training directory and writable model/log directory. Use `AAVAIL_SEED_MODEL` to point to a trusted model bundle used at startup when no active state model exists.

## Training and results

Each label sums revenue from forecast date `d` through `d + 29`. Trailing and seasonal features use only information available before `d`. Each fitting window ends before its evaluation fold begins. The aggregate has its own model.

Selection weighted 41 validation scopes equally after normalizing RMSE by each scope’s mean absolute training target, floored at 1. Random Forest with a minimum leaf size of 20 had the lowest validation score among the baseline, two Ridge configurations, and two forest configurations. Selection was fixed before holdout scoring.

| Model | Validation normalized RMSE | Holdout all-country RMSE | Holdout all-country MAE |
|---|---:|---:|---:|
| Previous 30 days | 6.1158 | 25,692.913 | 21,480.776 |
| Ridge, alpha 10 | 6.7808 | 176,788.103 | 175,993.444 |
| Ridge, alpha 100 | 5.9806 | 96,830.498 | 95,659.458 |
| Random Forest, leaf 5 | 6.1859 | 51,601.690 | 47,365.926 |
| **Random Forest, leaf 20** | **5.8891** | 48,638.242 | 44,827.103 |

The trailing-30-day baseline had lower aggregate RMSE and MAE on the holdout and lower mean normalized holdout RMSE. The forest had lower aggregate RMSE on the later production replay, 34,921.890 versus 65,657.026. The two periods support different rankings. [Full metrics](reports/model_comparison.json) · [Holdout chart](reports/model_comparison.png) · [Replay chart](reports/monitor_replay.png)

## EDA, tests, and monitoring

Regenerate the [EDA notebook](notebooks/eda.ipynb) and its [market concentration](reports/eda_country_revenue.png) and [calendar](reports/eda_daily_and_weekday.png) charts with `python -m pip install -r requirements-notebook.txt` followed by `python scripts/run_eda.py`.

`python run_tests.py` isolates all 31 tests in temporary directories. With the service running, use a second terminal and the same environment to run all 56 HTTP checks and score the forecasts.

```bash
python -c "import csv; from pathlib import Path; rows = Path('data/daily_revenue_by_country.csv').read_text(encoding='utf-8').splitlines(); Path('data/countries.txt').write_text(chr(10).join(row['country'] for row in csv.DictReader(rows)), encoding='utf-8')"
python scripts/smoke_api.py --train --country-list data/countries.txt --output data/verification_host.json
python -m aavail.monitor replay --output reports
python -m aavail.monitor logs --output data/live-monitor
```

[Monitoring guide](docs/monitoring.md) · [Verification and grading audit](docs/grading_audit.md)

## Docker

Docker trains the model during the build and runs the final image as an unprivileged user. The build stage downloads the invoices. The final image contains the trained bundle and tests.

```bash
docker build -t aavail-ai-capstone:local .
docker run --rm aavail-ai-capstone:local python run_tests.py
docker run --rm --name aavail -p 127.0.0.1:8000:8000 --mount type=volume,source=aavail-state,target=/state aavail-ai-capstone:local
```

To rerun all 56 checks in Docker, use the inputs and country list created above. Free port 8000 and start the container. Wait until `docker inspect --format '{{.State.Health.Status}}' aavail-check` reports `healthy` before running the checks.

```bash
docker run --rm -d --name aavail-check -p 127.0.0.1:8000:8000 --mount "type=bind,source=${PWD}/data/source,target=/data,readonly" aavail-ai-capstone:local
docker cp data/countries.txt aavail-check:/tmp/countries.txt
docker exec aavail-check python scripts/smoke_api.py --train --country-list /tmp/countries.txt
docker stop aavail-check
```

For a clean build, add `--no-cache --pull` to `docker build`. The build requires network access.

## Attribution and disclosure

Invoice data and API conventions come from the pinned [IBM AAVAIL starter](https://github.com/aavail/ai-workflow-capstone/tree/fd6182c4458bccb56024047a1a85f506a90caf98) and its [capstone specification](https://github.com/aavail/ai-workflow-capstone/blob/fd6182c4458bccb56024047a1a85f506a90caf98/README.md#part-3). Raw inputs, logs, and trained artifacts are excluded from version control.

