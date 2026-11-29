# Image du service seul : ONNX Runtime sur CPU, sans PyTorch. Les deux modèles ONNX sont copiés.
#   docker build -t detection-service .
#   docker run --rm -p 8000:8000 detection-service
#   docker run --rm -p 8000:8000 -e MODEL_NAME=dfine_nano detection-service
# Avec une limite de processeurs (docker run --cpus=N), fixer aussi -e NUM_THREADS=N : sous Python 3.11,
# os.cpu_count() renvoie le nombre de processeurs de l'hôte, sans tenir compte de cette limite.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt

COPY app/ app/
COPY models/models.json models/*.onnx models/NOTICE.txt models/LICENSE-APACHE-2.0.txt models/

RUN useradd --create-home --uid 1000 service
USER service

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# Un seul processus : chaque processus uvicorn chargerait sa propre copie du modèle.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
