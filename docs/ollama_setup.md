---
title: "Ollama Setup"
description: "Install Ollama locally, pull a vision model, and configure parallel requests and memory cleanup."
---

Use this guide to run local open-weight models (`qwen3.5:2b-q4_K_M`, `qwen3.5:4b-q4_K_M`, `glm-ocr`, `deepseek-ocr`, `deepseek-ocr:3b`, `gemma4:e4b`, or `paddleocr-vl`) through Ollama.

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

Download or install from [ollama.com/download/windows](https://ollama.com/download/windows).

## 2. Start the server and pull a vision model

Start the Ollama server and pull your model. The Ollama desktop app runs the server in the background, so skip `ollama serve` if you use the app. `brew install ollama` does not include the app:

```bash
ollama serve
# In another shell:
ollama pull qwen3.5:2b-q4_K_M
```

Vision Parse pulls missing models on the first `convert_pdf()` call if Ollama is running. Do not run `ollama pull paddleocr-vl` manually - it is not in Ollama's library, so Vision Parse pulls `hf.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF` and creates the local `paddleocr-vl` model with `num_ctx=8192`.

To process multiple pages in parallel with `enable_concurrency=True`, start Ollama with `OLLAMA_NUM_PARALLEL` set to your worker count (each parallel slot uses extra RAM/VRAM for KV cache):

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve
```

## 3. Check the server

```bash
curl http://localhost:11434/api/version
```

## 4. Free model memory after conversion

Large models such as `deepseek-ocr` (6.7 GB) and `gemma4:e4b` (6.6 to 9.5 GB) hold several gigabytes of RAM or VRAM while loaded. Use a `with` block (or call `parser.unload()` manually) to evict the model when done:

```python
from vision_parse import VisionParser

with VisionParser(model_name="qwen3.5:2b-q4_K_M") as parser:
    pages = parser.convert_pdf("document.pdf")
```

If you point Vision Parse at a remote Ollama server, pass `ollama_config={"OLLAMA_HOST": "http://<host>:11434"}`.
