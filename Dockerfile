# Image for the Flask prediction API. The trained model is BAKED into the image:
# the pipeline trains the model first, then this Dockerfile copies model/ in.
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer between builds.
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY model/model.pkl model/metrics.json model/

# Run as a non-root user (good security practice).
RUN useradd --create-home appuser
USER appuser

EXPOSE 5000
# gunicorn is a production web server for Flask: 2 worker processes on port 5000.
CMD ["gunicorn", "--workers", "2", "--bind", "0.0.0.0:5000", "app.app:app"]
