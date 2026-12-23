FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

RUN pip install --no-cache-dir \
    pytest==9.2.0 \
    pytest-timeout==2.4.0 \
    coverage==7.18.0 \
    hypothesis==6.177.3

WORKDIR /workspace
