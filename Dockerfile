FROM python:3.11-slim
RUN apt-get update && apt-get install -y default-jdk && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/default-java
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
ENV PYTHONPATH=/app/src
CMD ["python", "scripts/run_pipeline.py"]
