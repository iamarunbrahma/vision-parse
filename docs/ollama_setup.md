---
title: "Ollama Setup"
description: "Install Ollama locally, pull a vision model, and configure parallel requests and memory cleanup."
---

Use this guide to run local open-weight models (`qwen3.5:2b-q4_K_M`, `qwen3.5:4b-q4_K_M`, `glm-ocr`, `deepseek-ocr`, `gemma4:e4b`, or `paddleocr-vl`) through Ollama.

## 1. Install Ollama

**Linux**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS**
```bash
brew install ollama
```

**Windows**

Download the installer from [ollama.com/download](https://ollama.com/download/OllamaSetup.exe).

## 2. Pull a vision model and start the server

```bash
ollama pull qwen3.5:2b-q4_K_M
ollama serve
```

Vision Parse also pulls missing models automatically on the first `convert_pdf()` call if Ollama is running.

To process multiple pages in parallel with `enable_concurrency=True`, start Ollama with `OLLAMA_NUM_PARALLEL` set to your worker count (each parallel slot uses extra RAM/VRAM for KV cache):

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve
```

## 3. Check the server

```bash
curl http://localhost:11434/api/version
```

## 4. Free model memory after conversion

Large models such as `deepseek-ocr` (6.7 GB) and `gemma4:e4b` (6.6 to 9.5 GB) hold several gigabytes of RAM or VRAM while loaded. Call `parser.unload()` when you are done to evict the model immediately:

```python
from vision_parse import VisionParser

parser = VisionParser(model_name="qwen3.5:2b-q4_K_M")
pages = parser.convert_pdf("document.pdf")
parser.unload()
```

If you point Vision Parse at a remote Ollama server, pass `ollama_config={"OLLAMA_HOST": "http://<host>:11434"}`.
