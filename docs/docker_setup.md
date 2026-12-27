---
title: "Docker Setup"
description: "Build and run Vision Parse and the Gradio demo inside Docker on macOS and Linux."
---

Run Vision Parse inside Docker when you want reproducible system libraries or hard memory limits (`--memory 4g`) around PDF conversions.

## Prerequisites

- Docker and Docker Compose installed
- Optional: an NVIDIA GPU with the NVIDIA Container Toolkit on Linux for GPU-accelerated Ollama models

## Install Docker

**macOS**

Install [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/), which includes Docker Compose.

**Linux**

```bash
# Install Docker Engine
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Install Docker Compose plugin
sudo apt-get install docker-compose-plugin
```

For NVIDIA GPU support on Linux:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

## Get the project files

The `Dockerfile` and `docker-compose.yml` are in the GitHub repository. Run the commands below from its folder:

```bash
git clone https://github.com/iamarunbrahma/vision-parse.git
cd vision-parse
```

## Configure environment variables

Export the model name and any API keys you need:

```bash
# Required by docker-compose.yml: choose any supported model (e.g. indra-tiny or qwen3.5:2b-q4_K_M)
export MODEL_NAME=qwen3.5:2b-q4_K_M

# Set only the keys for providers you plan to use
export OPENAI_API_KEY=your_openai_api_key
export GEMINI_API_KEY=your_gemini_api_key
export MISTRAL_API_KEY=your_mistral_api_key
```

The image is built for the model you set: Ollama is installed only for the models that run in it, and PaddleOCR only for `paddleocr-vl`. Run `docker compose build` again after changing `MODEL_NAME`. `.dockerignore` keeps `.env` files and `.venv` out of the image.

Docker on macOS cannot use the Mac's GPU, so Ollama models and `paddleocr-vl` run on the CPU there and can take minutes per page. On a Mac, run those models outside Docker.

## Build and start the container

1. If you have an NVIDIA GPU, uncomment the `devices` block under `deploy.resources.reservations` in `docker-compose.yml`:
   ```yaml
   devices:
     - driver: nvidia
       count: all
       capabilities: [gpu]
   ```

2. Build and start in detached mode:
   ```bash
   docker compose build
   docker compose up -d
   ```

3. Confirm the container is running:
   ```bash
   docker ps
   ```

## Launch the Gradio demo

```bash
docker compose exec vision-parse python docs/examples/gradio_app.py
```

Open `http://localhost:7860` in your browser. `docker-compose.yml` sets a 16 GB memory limit (8 GB reservation) under `deploy.resources`, which you can adjust for your host. Vision Parse detects Linux cgroup memory limits automatically, so running the container with a memory cap (for example `--memory 2g` or `--memory 4g`) scales down worker count and page render buffers to avoid OOM kills.

## Troubleshooting

Check whether port `11434` is already bound if an Ollama model cannot connect:

```bash
sudo lsof -i :11434
```

Inspect container logs:

```bash
docker compose logs vision-parse
```

## Stop or remove the container

```bash
# Stop and keep container state
docker compose stop

# Stop and remove containers and networks
docker compose down
```
