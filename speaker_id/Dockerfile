FROM python:3.13-slim

RUN pip install --no-cache-dir --only-binary=:all: \
    sherpa-onnx==2.0.4 sherpa-onnx-core==2.0.4 numpy==2.5.5

COPY fetch_models.py /app/
RUN python /app/fetch_models.py /models

COPY server.py /app/
CMD ["python", "-u", "/app/server.py"]
