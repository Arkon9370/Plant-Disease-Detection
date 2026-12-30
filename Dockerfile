FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_THREADS=1 PORT=8000
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY plant_disease/ plant_disease/
COPY templates/ templates/
COPY static/ static/
COPY artifacts/classifier.onnx artifacts/classifier.json artifacts/
RUN useradd --create-home --uid 10001 leaf
USER leaf
EXPOSE 8000
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120 'app:create_app()'"]
