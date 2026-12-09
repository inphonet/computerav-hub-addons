# ComputerAV Kokoro voice - built on the Hub by Home Assistant (v0.1.0, 2026-12-08)
ARG BUILD_FROM
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir kokoro-onnx==0.6.1 wyoming==1.12.0
RUN mkdir -p /models && python3 -c "import urllib.request as u; b='https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'; [u.urlretrieve(b+f, '/models/'+f) for f in ('kokoro-v1.0.onnx', 'voices-v1.0.bin')]"
COPY server.py /app/server.py
CMD ["python3", "/app/server.py"]
