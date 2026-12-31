FROM pytorch/pytorch:2.16.0-cuda13.5-cudnn9-runtime

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

# Drop --extra-index-url and torch so the base image's CUDA torch stays untouched
RUN grep -vE '^(torch|--extra-index-url|[[:space:]]*$)' requirements.txt > requirements-gpu.txt && \
    uv pip install --system --no-cache --break-system-packages -r requirements-gpu.txt && \
    rm requirements-gpu.txt
    
COPY . .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]