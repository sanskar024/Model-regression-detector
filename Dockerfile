FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY prompts/ prompts/
COPY golden_dataset/ golden_dataset/
COPY run_eval.py streamlit_app.py ./

# Runtime config is injected via env vars, never baked into the image:
#   GEMINI_API_KEY, SLACK_WEBHOOK_URL, WARNING_THRESHOLD, CRITICAL_THRESHOLD,
#   DRIFT_WINDOW, DRIFT_THRESHOLD
ENV PYTHONUNBUFFERED=1

# Default: run the CLI eval. Override CMD to launch the Streamlit dashboard instead:
#   docker run -p 8501:8501 <image> streamlit run streamlit_app.py --server.address 0.0.0.0
ENTRYPOINT ["python", "run_eval.py"]
CMD ["--prompt-version", "v1"]
