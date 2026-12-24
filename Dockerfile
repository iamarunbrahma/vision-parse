FROM python:3.13-slim

# Accept build argument
ARG MODEL_NAME

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    libglib2.0-0 \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama only for Ollama-based models
RUN case "$MODEL_NAME" in \
    "qwen3.5:2b-q4_K_M"|"qwen3.5:4b-q4_K_M"|"glm-ocr"|"deepseek-ocr"|"deepseek-ocr:3b"|"gemma4:e4b") \
    curl -fsSL https://ollama.com/install.sh | sh \
    ;; \
    esac

# Set working directory
WORKDIR /app

# Copy project files
COPY . .

# Install vision-parse with all optional dependencies, and what the example app needs
RUN pip install --no-cache-dir '.[all]' gradio python-dotenv

# Create a startup script
RUN echo '#!/bin/bash\n\
case "$MODEL_NAME" in\n\
    "qwen3.5:2b-q4_K_M"|"qwen3.5:4b-q4_K_M"|"glm-ocr"|"deepseek-ocr"|"deepseek-ocr:3b"|"gemma4:e4b")\n\
        ollama serve > /var/log/ollama.log 2>&1 &\n\
        sleep 10\n\
        ollama pull $MODEL_NAME\n\
        ;;\n\
esac\n\
exec "$@"' > /start.sh && chmod +x /start.sh

ENTRYPOINT ["/start.sh"]
CMD ["tail", "-f", "/dev/null"] 