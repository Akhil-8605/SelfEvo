FROM python:3.11-slim

WORKDIR /app

# Disable Gradio SSR (no Node.js process spawned — prevents SIGTERM crash)
ENV GRADIO_SSR_MODE=0

# Install dependencies first (cached layer — only rebuilds if requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p logs

# Hugging Face Spaces requires port 7860
EXPOSE 7860

# Health check — hits the /health endpoint on the combined app
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Launch the combined Gradio UI + OpenEnv REST API
# app:app  →  app.py (FastAPI app with Gradio mounted at /ui)
# REST endpoints: /reset  /step  /state  /health  /tasks
# Gradio UI:      /ui
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--timeout-keep-alive", "75"]
