FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf-cache
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# bake the embedding model into the image so cold starts do not need to download it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY . .

# GROQ_API_KEY must be provided as an environment variable / secret at runtime (never baked into the image)
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
