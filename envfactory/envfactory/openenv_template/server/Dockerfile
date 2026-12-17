# __ENV_TITLE__ -- OpenEnv server image. Build from the environment root:
#     docker build -t __ENV_NAME__:latest -f server/Dockerfile .
# The tasks' worlds are python:3.12-slim, so the server image is too.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends procps curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "openenv-core[core]>=0.3" \
    && useradd --create-home --uid 1000 agent \
    && mkdir -p /app && chown agent:agent /app

COPY . /opt/__ENV_NAME__
# The task bank holds the gold answers: root only. The agent works as `agent`.
RUN chown -R root:root /opt/__ENV_NAME__ && chmod -R go-rwx /opt/__ENV_NAME__/tasks

ENV PYTHONPATH=/opt \
    EF_TASKS_DIR=/opt/__ENV_NAME__/tasks \
    EF_WORKSPACE=/app \
    EF_AGENT_USER=agent

WORKDIR /opt/__ENV_NAME__
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "__ENV_NAME__.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
