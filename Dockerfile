FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY .streamlit/config.toml .streamlit/config.toml
COPY prompts/ prompts/
COPY golden_dataset/ golden_dataset/
COPY run_eval.py streamlit_app.py ./

# Runtime config is injected via env vars, never baked into the image:
#   GEMINI_API_KEY, SLACK_WEBHOOK_URL, WARNING_THRESHOLD, CRITICAL_THRESHOLD,
#   DRIFT_WINDOW, DRIFT_THRESHOLD
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "run_eval.py"]
CMD ["--prompt-version", "v1"]
