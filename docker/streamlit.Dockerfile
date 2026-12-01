# OPA front-end image: Streamlit, talking only to the API (never to a database).
# Build from the repo root:  docker build -f docker/streamlit.Dockerfile -t opa-streamlit .
FROM python:3.10-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    API_URL=http://api:8000

COPY requirements-frontend.txt .
RUN pip install --no-cache-dir -r requirements-frontend.txt

COPY .streamlit/ .streamlit/
COPY src/visualization/ src/visualization/

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "src/visualization/app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true"]
