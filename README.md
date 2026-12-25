<div align='center'>

# Vision Parse

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Author: Arun Brahma](https://img.shields.io/badge/Author-Arun%20Brahma-purple)](https://github.com/iamarunbrahma)
[![PyPI version](https://img.shields.io/pypi/v/vision-parse.svg)](https://pypi.org/project/vision-parse/)

> Convert PDF documents into markdown using Vision LLMs and local OCR models.

[Getting Started](#getting-started) |
[Usage](#usage) |
[Supported Models](#supported-models) |
[Parameters](#customization-parameters) |
[Benchmarks](#benchmarks)
</div>

## Overview

Vision Parse converts regular and scanned PDF pages into markdown, keeping text, tables, headings, LaTeX equations, and embedded images intact.

- **Local by default**: runs `indra-tiny` on the CPU without Ollama or an API key, with optional `indra-ocr`, PaddleOCR-VL, and local Ollama vision models for offline processing.
- **API providers**: supports OpenAI, Azure OpenAI, Google Gemini, and Mistral OCR when you need remote vision models for complex layouts, handwriting, or math.
- **Fast startup and cleanup**: lazy imports and model loading keep startup under a few milliseconds, and `close()` / `unload()` (or `with VisionParser() as parser:`) release local models and HTTP connections when finished.

## Getting Started

### Prerequisites

- Python >= 3.9 (the default `indra-tiny` model requires Python 3.10 to 3.14, and up to 3.13 on Intel Macs)
- On macOS, Python 3.13 needs macOS 13 or later, and Python 3.14 needs macOS 14 or later
- Ollama (only for local Ollama models or PaddleOCR-VL)
- An API key for OpenAI, Google Gemini, or Mistral (only if you use those providers)

### Installation

Install the core package with pip:

```bash
pip install vision-parse
```

Install optional extras for OpenAI and Gemini:

```bash
# Install both OpenAI and Gemini SDKs
pip install 'vision-parse[all]'

# Or install individually
pip install 'vision-parse[openai]'
pip install 'vision-parse[gemini]'
```

Install PaddleOCR for research papers with equations (about 400 MB extra, Python 3.9 to 3.13):

```bash
pip install 'vision-parse[paddle]'

# On headless Linux servers without desktop libraries
apt install libgl1 libglib2.0-0
```

Install from source:

```bash
pip install 'vision-parse[all] @ git+https://github.com/iamarunbrahma/vision-parse.git'
```

### Ollama and Docker

- Local Ollama setup: [Ollama Setup Guide](docs/ollama_setup.md)
- Container setup: [Docker Setup Guide](docs/docker_setup.md)

> [!NOTE]
> Local Ollama vision models are slower than API providers and can struggle on dense forms or complex multi-column tables. For heavy layouts, consider `indra-tiny` (printed Latin text and tables), `paddleocr-vl` (research papers with math), or an API model like `gpt-6-luna` or `gemini-3.5-flash-lite`.

## Usage

### Basic usage (default local CPU model)

```python
from vision_parse import VisionParser

# indra-tiny runs on the CPU without Ollama or an API key
with VisionParser() as parser:
    markdown_pages = parser.convert_pdf("input_document.pdf")

for i, page_content in enumerate(markdown_pages):
    print(f"\n--- Page {i + 1} ---\n{page_content}")
```

> [!IMPORTANT]
> `indra-tiny` is fast and handles printed text and tables in English and other Latin-script languages. It cannot read equations, handwriting, or non-Latin scripts such as Hindi, Chinese, or Russian, and returns wrong characters instead of an error. Pick another model from [Supported Models](#supported-models) for those documents.

### Ollama models

```python
from vision_parse import PDFPageConfig, VisionParser

parser = VisionParser(
    model_name="qwen3.5:2b-q4_K_M",
    page_config=PDFPageConfig(dpi=300, image_format="jpeg"),
    temperature=0.4,
    top_p=0.5,
    image_mode="url",  # "url" saves PNGs in the current folder, "base64" embeds them, None omits them
    detailed_extraction=False,
    enable_concurrency=False,
)

markdown_pages = parser.convert_pdf("input_document.pdf")
parser.unload()  # Evicts the model from Ollama memory right away
```

### PaddleOCR-VL for research papers

```python
from vision_parse import VisionParser

# Requires pip install 'vision-parse[paddle]' and Ollama (2 GB download on first run)
with VisionParser(model_name="paddleocr-vl") as parser:
    markdown_pages = parser.convert_pdf("research_paper.pdf")
```

PaddleOCR detects titles, text, tables, and equations on each page, and the Ollama model reads each region. Extra keyword arguments pass through to [`PaddleOCRVL`](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html) - for example, `markdown_ignore_labels=["header", "footer", "number"]` skips headers, footers, and page numbers.

### Custom Ollama configuration

```python
from vision_parse import VisionParser

custom_prompt = """
Preserve markdown headings, bullet lists, and tables during extraction.
"""

parser = VisionParser(
    model_name="qwen3.5:2b-q4_K_M",
    temperature=0.7,
    top_p=0.6,
    num_ctx=16384,  # 8192 by default; lower values can truncate dense pages
    image_mode="base64",
    custom_prompt=custom_prompt,
    detailed_extraction=True,
    ollama_config={
        "OLLAMA_REQUEST_TIMEOUT": 240,
        "OLLAMA_KEEP_ALIVE": "10m",
    },
    enable_concurrency=True,  # Start Ollama with OLLAMA_NUM_PARALLEL set to num_workers
    num_workers=4,
)

markdown_pages = parser.convert_pdf("input_document.pdf")
parser.unload()
```

See the [FAQ](docs/faq.md) for latency and accuracy tips on local models.

### API models (OpenAI, Azure OpenAI, Gemini, Mistral)

```python
from vision_parse import VisionParser

# OpenAI
with VisionParser(
    model_name="gpt-6-luna",
    api_key="your-openai-api-key",
    temperature=0.7,
    top_p=0.4,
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
        "AZURE_OPENAI_API_VERSION": "2024-08-01-preview",
    },
) as parser:
    pages = parser.convert_pdf("input_document.pdf")

# Google Gemini
with VisionParser(
    model_name="gemini-3.5-flash-lite",
    api_key="your-gemini-api-key",
    temperature=0.7,
    top_p=0.4,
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

If a page fails, `convert_pdf` raises `VisionParserError`. Any pages converted before the failure are available in `error.converted_pages`.

### PDFs from untrusted uploads

A small crafted PDF can keep PDFium busy for hours or exhaust memory, blocking other conversions in the same process. A timeout around `convert_pdf` inside the same process cannot interrupt PDFium mid-render. If your app accepts uploads, convert each PDF in a spawned child process and kill that process on timeout:

```python
from multiprocessing import get_context
from vision_parse import VisionParser


def convert(pdf_path, sender):
    with VisionParser() as parser:
        sender.send(parser.convert_pdf(pdf_path))


def convert_upload(pdf_path, seconds=120):
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=convert, args=(pdf_path, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            raise TimeoutError("The PDF took too long")
        return receiver.recv()  # EOFError if the process crashed or ran out of memory
    finally:
        process.join(1)
        process.kill()
        process.join()


if __name__ == "__main__":
    markdown_pages = convert_upload("upload.pdf")
```

Cap container memory as well, such as `docker run --memory 4g`.

## Supported Models

| Model Name | Provider | Notes |
|:---|:---|:---|
| `indra-tiny` | Indra OCR | Default. Fastest, runs on CPU, 1 MB download. Printed text and tables in Latin script, no equations |
| `indra-ocr` | Indra OCR | Handwriting and 80+ languages, 114 MB download. Misses many longer equations. See license note below |
| `gpt-6-luna` | OpenAI | Lowest cost OpenAI option |
| `gpt-6.1-terra` | OpenAI | Higher capability OpenAI option |
| `gemini-3.5-flash-lite` | Google | Lowest cost Gemini option |
| `gemini-3.6-flash` | Google | Higher capability Gemini option |
| `mistral-ocr-latest` | Mistral | Dedicated OCR API, priced per page |
| `qwen3.5:2b-q4_K_M` | Ollama | Good for equations and headings, weaker on forms and dense tables, 1.9 GB download |
| `qwen3.5:4b-q4_K_M` | Ollama | More accurate than 2B, slower, 3.3 GB download |
| `glm-ocr` | Ollama | 0.9B OCR model; reads text and numbers well, sometimes omits heading marks or table headers, and can leave out a page's title, letterhead or date, 2.7 GB download |
| `deepseek-ocr` | Ollama | 3B OCR model; good for text and equations, unreliable on tables and forms, 6.7 GB download |
| `paddleocr-vl` | PaddleOCR + Ollama | Strongest local option for research papers with equations and tables; logs a warning if a dense form truncates. Needs `vision-parse[paddle]`, 2 GB download |
| `gemma4:e4b` | Ollama | Good for plain text, weaker on tables with empty cells, 6.6 to 9.5 GB download |

Any other vision model pulled into Ollama works automatically via model discovery.

OCR-only models (`glm-ocr`, `deepseek-ocr`, `mistral-ocr-latest`, `paddleocr-vl`, `indra-tiny`, and `indra-ocr`) ignore `custom_prompt` and `detailed_extraction`. `glm-ocr` and `deepseek-ocr` also ignore `temperature` and `top_p`, and run with the settings Ollama ships them with. Indra and PaddleOCR output tables as HTML.

> [!IMPORTANT]
> `indra-ocr` uses [its own license](https://huggingface.co/datalab-to/indra-ocr/blob/main/LICENSE): free for research and personal use, not for companies with more than $5 million in revenue or funding, or for products competing with Datalab. `indra-tiny` is under Apache 2.0.

## Customization Parameters

| Parameter | Description | Type |
|:---|:---|:---|
| `page_config` | `PDFPageConfig(dpi=400, include_annotations=True, image_format="png")`. `indra` and `paddle` default to 200 DPI; set `image_format="jpeg"` for faster API/Ollama encoding | `PDFPageConfig` |
| `model_name` | Model to run (defaults to `"indra-tiny"`) | `str` |
| `api_key` | API key for OpenAI, Gemini, or Mistral | `str` |
| `custom_prompt` | Extra instructions appended to the default prompt (ignored by OCR-only models) | `str` |
| `ollama_config` | Ollama host, timeout, and keep-alive settings | `dict` |
| `openai_config` | OpenAI or Azure OpenAI settings | `dict` |
| `gemini_config` | Arguments forwarded to `genai.Client` | `dict` |
| `image_mode` | `"url"` saves pictures as `image_<page>_<number>.png` in the working directory and links them; `"base64"` embeds data URIs; `None` (default) skips pictures | `str` |
| `detailed_extraction` | Two-pass extraction that inspects page layout before writing markdown (ignored by OCR-only models) | `bool` |
| `enable_concurrency` | Process multiple pages in parallel (automatically bounded by available RAM for local models) | `bool` |
| `num_workers` | Maximum pages processed at once when `enable_concurrency=True` | `int` |

See [Model Configuration](docs/model_config.md) for provider-specific options and memory/cleanup controls.

## Benchmarks

I conducted benchmarking to evaluate Vision Parse's performance against MarkItDown and Nougat. The benchmarking was conducted using a curated dataset of 100 diverse machine learning papers from arXiv, and the Marker library was used to generate the ground truth markdown formatted data.

Since there are no other ground truth data available for this task, I relied on the Marker library to generate the ground truth markdown formatted data.

### Results

| Parser | Accuracy Score |
|:-------:|:---------------:|
| Vision Parse | 92% |
| MarkItDown | 67% |
| Nougat | 79% |

> [!NOTE]
> I used gpt-4o model for Vision Parse to extract markdown content from the pdf documents. I have used model parameter settings as in `scoring.py` script. The above results may vary depending on the model you choose for Vision Parse and the model parameter settings.

The scripts in `benchmarks` use a one-page sample PDF and run each parser three times:

| Parser | Accuracy Score | Details |
|:-------:|:---------------:|:-------:|
| Vision Parse with `gpt-4o` | 88% | [January 2025](benchmarks/benchmark_results.md), `scoring.py` now uses `gpt-6-luna` |
| Vision Parse with `deepseek-ocr:3b` (local) | 81% | [December 2026](benchmarks/benchmark_results_deepseek_ocr.md) |
| MarkItDown | 52% | The same in both |

### Run Your Own Benchmarks

You can benchmark the performance of Vision Parse on your machine using your own dataset. Run `scoring.py` (OpenAI) or `scoring_deepseek_ocr.py` (local, needs [Ollama](docs/ollama_setup.md) and downloads 6.7 GB) to generate a detailed comparison report in the output directory.

1. Install packages from requirements.txt:
```bash
pip install --no-cache-dir -r benchmarks/requirements.txt
```

2. Run the benchmark script:
```bash
# Change `pdf_path` to your pdf file path and `benchmark_results_path` to your desired output path
python benchmarks/scoring.py

# Or with DeepSeek-OCR in Ollama, where the output path is `results_path`
python benchmarks/scoring_deepseek_ocr.py
```

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup, formatting checks, and the pull request workflow.

## License

MIT License - see [LICENSE](LICENSE) for details.
