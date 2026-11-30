FROM python:3.13.15-slim-bookworm@sha256:2325bb286ec344af3e5898cc224b5844e2707ac6e26b1632516fd3edc84a5e26 AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY aavail ./aavail

FROM runtime AS model
RUN python -m aavail.data download --output /build/source --split train \
    && python -m aavail.train --input /build/source/cs-train --state /build/model

FROM runtime AS service
RUN groupadd --system aavail \
    && useradd --system --gid aavail --no-create-home aavail \
    && mkdir /state \
    && chown aavail:aavail /state
COPY --from=model --chown=aavail:aavail /build/model/forecast.joblib /app/defaults/forecast.joblib
COPY tests ./tests
COPY run_tests.py .
COPY scripts/smoke_api.py ./scripts/
ENV AAVAIL_STATE_DIR=/state \
    AAVAIL_SEED_MODEL=/app/defaults/forecast.joblib \
    AAVAIL_TRAIN_DIR=/data/cs-train \
    MPLCONFIGDIR=/tmp/aavail-matplotlib
USER aavail
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=3s --start-period=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "aavail.serve", "--host", "0.0.0.0"]
