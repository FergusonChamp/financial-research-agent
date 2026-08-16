FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md AGENTS.md ./
COPY src ./src
COPY apps/host_template ./apps/host_template

RUN pip install --no-cache-dir -e ".[web]"

ENV PYTHONPATH=/app/src:/app
EXPOSE 8000
CMD ["uvicorn", "apps.host_template.main:app", "--host", "0.0.0.0", "--port", "8000"]
