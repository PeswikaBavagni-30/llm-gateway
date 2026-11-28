FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DASHBOARD_DIR=/app/dashboard
COPY gateway/requirements.txt .
RUN pip install -r requirements.txt
COPY gateway/app ./app
COPY dashboard ./dashboard
COPY loadtest/mock_upstream.py ./mock_upstream.py
RUN useradd -m gw && chown -R gw /app
USER gw
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/healthz')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2", "--no-access-log"]
