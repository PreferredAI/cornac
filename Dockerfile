FROM python:3.11-slim

# Version of Cornac on PyPI, the latest one if not set
ARG CORNAC_VERSION=""

WORKDIR /app

# Set environment variables
ENV MODEL_PATH=""
ENV MODEL_CLASS=""
ENV PORT=5000

COPY ./cornac/serving cornac/serving

RUN apt-get update && \
    apt-get -y --no-install-recommends install libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir "cornac${CORNAC_VERSION:+==$CORNAC_VERSION}" Flask gunicorn

WORKDIR /app/cornac/serving

CMD ["gunicorn", "app:app"]
