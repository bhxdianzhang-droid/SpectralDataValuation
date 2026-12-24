FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml requirements.txt LICENSE README.md ./
COPY src ./src
COPY baselines ./baselines
COPY scripts ./scripts
COPY configs ./configs
COPY data ./data

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install -e .

EXPOSE 8000

CMD ["sdv", "serve", "--host", "0.0.0.0", "--port", "8000"]
