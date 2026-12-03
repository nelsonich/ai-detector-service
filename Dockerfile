FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 MODEL_PATH=models/model.json
COPY pyproject.toml README.md ./
COPY src ./src

# Training, tests and linting: source, tests, data and models are mounted by compose.
FROM base AS dev
RUN pip install --no-cache-dir -e ".[train,dev]"

# The service itself: no training libraries, no tests, no data.
FROM base AS runtime
RUN pip install --no-cache-dir .
COPY models ./models
EXPOSE 8000
CMD ["uvicorn", "detector.api:app", "--host", "0.0.0.0", "--port", "8000"]
