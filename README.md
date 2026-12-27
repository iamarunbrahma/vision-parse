<div align='center'>

# Vision Parse

[![Docs](https://img.shields.io/badge/Docs-Mintlify-18E299?logo=mintlify&logoColor=white)](https://vision-parse.arunbrahma.com/)
[![PyPI version](https://img.shields.io/pypi/v/vision-parse.svg)](https://pypi.org/project/vision-parse/)
[![Python 3.9-3.14](https://img.shields.io/badge/Python-3.9%20--%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Author: Arun Brahma](https://img.shields.io/badge/Author-Arun%20Brahma-purple)](https://github.com/iamarunbrahma)

> Convert PDF documents into markdown using Vision LLMs and local OCR models - all with just a few lines of code.

[Docs](https://vision-parse.arunbrahma.com/) |
[Getting Started](#getting-started) |
[Usage](#usage) |
[Supported Models](#supported-models) |
[Parameters](#customization-parameters) |
[Benchmarks](#benchmarks)
</div>

## Overview

Vision Parse converts PDF documents into markdown using Vision Language Models and local OCR engines:

- **Scanned Document Processing**: Extracts text, tables, and LaTeX equations from regular and scanned PDF pages into clean markdown
- **Advanced Content Formatting**: Preserves headings, tables, LaTeX equations, hyperlinks, and embedded images
- **Multi-Provider Support**: Integrates with OpenAI, Azure OpenAI, Google Gemini, and Mistral OCR for complex layouts, handwriting, and math
- **Local and Offline Models**: Runs `indra-tiny` on the CPU by default with no API key or Ollama required, plus optional `indra-ocr`, `paddleocr-vl`, and local Ollama vision models

## Getting Started

### Prerequisites

- Python 3.9 to 3.14 (default `indra-tiny` model requires Python 3.10+)
- Ollama (only if you want to run local Ollama models or `paddleocr-vl`)
- API key for OpenAI, Azure OpenAI, Google Gemini, or Mistral (only if you use cloud models)

### Installation

Install the core package with pip (Recommended):

```bash
pip install vision-parse
```

Install optional dependencies for OpenAI or Gemini:

```bash
# Install both OpenAI and Gemini SDKs
pip install 'vision-parse[all]'

# Or install individually
pip install 'vision-parse[openai]'
pip install 'vision-parse[gemini]'
```

Install PaddleOCR for research papers with equations:

```bash
pip install 'vision-parse[paddle]'
```

Install from source:

```bash
pip install 'vision-parse[all] @ git+https://github.com/iamarunbrahma/vision-parse.git'
```

### Setting up Ollama and Docker (Optional)

- See the [Ollama Setup Guide](https://vision-parse.arunbrahma.com/ollama_setup) to run local vision models with Ollama.
- See the [Docker Setup Guide](https://vision-parse.arunbrahma.com/docker_setup) to run Vision Parse with Docker.

## Usage

### Basic Usage (Default Local CPU Model)

```python
from vision_parse import VisionParser

# Runs indra-tiny on the CPU with no Ollama or API key required
with VisionParser() as parser:
    markdown_pages = parser.convert_pdf("input_document.pdf")

for i, page_content in enumerate(markdown_pages):
    print(f"\n--- Page {i + 1} ---\n{page_content}")
```

### Local Models (Ollama and PaddleOCR-VL)

```python
from vision_parse import PDFPageConfig, VisionParser

# Local Ollama vision model
with VisionParser(
    model_name="qwen3.5:2b-q4_K_M",
    page_config=PDFPageConfig(dpi=300, image_format="jpeg"),
    temperature=0.4,
    top_p=0.5,
    image_mode="url",  # "url", "base64", or None
    detailed_extraction=False,
    enable_concurrency=True,
    num_workers=4,
    ollama_config={
        "OLLAMA_REQUEST_TIMEOUT": 240,
        "OLLAMA_KEEP_ALIVE": "10m",
    },
) as parser:
    markdown_pages = parser.convert_pdf("input_document.pdf")

# PaddleOCR-VL for research papers with equations (requires vision-parse[paddle] and Ollama)
with VisionParser(model_name="paddleocr-vl") as parser:
    markdown_pages = parser.convert_pdf("research_paper.pdf")
```

> [!TIP]
> See the [FAQ](https://vision-parse.arunbrahma.com/faq) for tuning local models and [Performance and Memory](https://vision-parse.arunbrahma.com/performance-and-memory) for concurrency and memory tips.

### API Models (OpenAI, Azure OpenAI, Gemini, Mistral)

```python
from vision_parse import VisionParser

# OpenAI
with VisionParser(
    model_name="gpt-6-luna",
    api_key="your-openai-api-key",
    image_mode="url",
    detailed_extraction=False,
    enable_concurrency=True,
) as parser:
    pages = parser.convert_pdf("input_document.pdf")

# Azure OpenAI
with VisionParser(
    model_name="gpt-6-luna",
    image_mode="url",
    detailed_extraction=False,
    enable_concurrency=True,
    openai_config={
        "AZURE_ENDPOINT_URL": "https://your-resource.openai.azure.com/",
        "AZURE_DEPLOYMENT_NAME": "your-deployment-name",
        "AZURE_OPENAI_API_KEY": "your-azure-api-key",
        "AZURE_OPENAI_API_VERSION": "2025-04-01-preview",
    },
) as parser:
    pages = parser.convert_pdf("input_document.pdf")

# Google Gemini
with VisionParser(
    model_name="gemini-3.5-flash-lite",
    api_key="your-gemini-api-key",
    image_mode="url",
    detailed_extraction=False,
    enable_concurrency=True,
) as parser:
    pages = parser.convert_pdf("input_document.pdf")

# Mistral OCR
with VisionParser(
    model_name="mistral-ocr-latest",
    api_key="your-mistral-api-key",
    image_mode="url",
    enable_concurrency=True,
) as parser:
    pages = parser.convert_pdf("input_document.pdf")
```

> [!TIP]
> See the [Docs](https://vision-parse.arunbrahma.com/) for image extraction directories, partial failure handling, async usage, and untrusted PDF isolation.

## Supported Models

| Model Name | Provider |
|:---|:---|
| `indra-tiny` (default) | Indra OCR |
| `indra-ocr` | Indra OCR |
| `gpt-6-luna` | OpenAI |
| `gpt-6.1-terra` | OpenAI |
| `gemini-3.5-flash-lite` | Google |
| `gemini-3.6-flash` | Google |
| `mistral-ocr-latest` | Mistral |
| `qwen3.5:2b-q4_K_M` | Ollama |
| `qwen3.5:4b-q4_K_M` | Ollama |
| `glm-ocr` | Ollama |
| `deepseek-ocr` / `deepseek-ocr:3b` | Ollama |
| `paddleocr-vl` | PaddleOCR + Ollama |
| `gemma4:e4b` | Ollama |

Any other vision model pulled into Ollama is discovered automatically. See [Supported Models](https://vision-parse.arunbrahma.com/models) for details, download sizes, and model licenses.

## Customization Parameters

| Parameter | Description | Type |
|:---|:---|:---|
| `page_config` | PDF rendering settings (`dpi`, `include_annotations`, `image_format`) | `PDFPageConfig` |
| `model_name` | Model to run (defaults to `"indra-tiny"`) | `str` |
| `api_key` | API key for OpenAI, Azure OpenAI, Gemini, or Mistral | `str` |
| `temperature` | Sampling temperature for general vision models (defaults to `0.7`) | `float` |
| `top_p` | Nucleus sampling parameter for general vision models (defaults to `0.7`) | `float` |
| `custom_prompt` | Extra instructions appended to the default prompt | `str` |
| `ollama_config` | Ollama host, timeout, and keep-alive settings | `dict` |
| `openai_config` | OpenAI or Azure OpenAI settings | `dict` |
| `gemini_config` | Arguments forwarded to `genai.Client` | `dict` |
| `image_mode` | `"url"` saves extracted images, `"base64"` embeds data URIs, `None` skips images | `str` |
| `detailed_extraction` | Two-pass extraction for complex layouts with tables and equations | `bool` |
| `enable_concurrency` | Process multiple pages in parallel | `bool` |
| `num_workers` | Maximum pages processed at once when concurrency is enabled | `int` |
| `skip_failed_pages` | Skip failed pages instead of stopping the conversion | `bool` |
| `**kwargs` | Extra provider-specific model options | `Any` |

> [!TIP]
> See [Model Configuration](https://vision-parse.arunbrahma.com/model_config) for provider options and [API Reference](https://vision-parse.arunbrahma.com/api-reference) for full signatures and exceptions.

## Benchmarks

I benchmarked Vision Parse against MarkItDown and Nougat on 100 machine learning papers from arXiv, using the Marker library to generate the reference markdown.

### Results

| Parser | Accuracy Score |
|:-------:|:---------------:|
| Vision Parse | 92% |
| MarkItDown | 67% |
| Nougat | 79% |

> [!NOTE]
> These scores used `gpt-4o` with the settings in `benchmarks/scoring.py`. Results vary by model and settings.

One-page sample PDF benchmarks (3 runs per parser):

| Parser | Accuracy Score | Details |
|:-------:|:---------------:|:-------:|
| Vision Parse with `gpt-4o` | 88% | [January 2025](https://github.com/iamarunbrahma/vision-parse/blob/main/benchmarks/benchmark_results.md) |
| Vision Parse with `deepseek-ocr:3b` (local) | 81% | [December 2026](https://github.com/iamarunbrahma/vision-parse/blob/main/benchmarks/benchmark_results_deepseek_ocr.md) |
| MarkItDown | 52% | Same in both |

### Run Your Own Benchmarks

1. Install packages from `benchmarks/requirements.txt`:
```bash
pip install --no-cache-dir -r benchmarks/requirements.txt
```

2. Run the benchmark script:
```bash
# OpenAI benchmark
python benchmarks/scoring.py

# Local DeepSeek-OCR benchmark (via Ollama)
python benchmarks/scoring_deepseek_ocr.py
```

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](https://github.com/iamarunbrahma/vision-parse/blob/main/CONTRIBUTING.md) for environment setup, code style checks, and the pull request workflow.

## License

MIT License - see [LICENSE](https://github.com/iamarunbrahma/vision-parse/blob/main/LICENSE) for details.
