<div align='center'>

# Vision Parse

[![Docs](https://img.shields.io/badge/Docs-Mintlify-18E299?logo=mintlify&logoColor=white)](https://vision-parse.arunbrahma.com/)
[![PyPI version](https://img.shields.io/pypi/v/vision-parse.svg)](https://pypi.org/project/vision-parse/)
[![Python 3.9-3.14](https://img.shields.io/badge/Python-3.9%20--%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Author: Arun Brahma](https://img.shields.io/badge/Author-Arun%20Brahma-purple)](https://github.com/iamarunbrahma)

> Convert PDF documents into markdown using Vision LLMs and local OCR models.

[Docs](https://vision-parse.arunbrahma.com/) |
[Getting Started](#getting-started) |
[Usage](#usage) |
[Supported Models](#supported-models) |
[Parameters](#customization-parameters) |
[Benchmarks](#benchmarks)
</div>

## Overview

Vision Parse converts regular and scanned PDF pages into markdown, keeping text, tables, headings, LaTeX equations, and embedded images. Current release: **v0.1.15**.

- **Local by default**: runs `indra-tiny` on the CPU with no Ollama or API key, plus optional `indra-ocr`, PaddleOCR-VL, and local Ollama vision models.
- **Cloud APIs**: supports OpenAI, Azure OpenAI, Google Gemini, and Mistral OCR for complex layouts, handwriting, or math.
- **Low overhead**: imports and models load on first use. Exiting a `with VisionParser() as parser:` block (or calling `unload()`) frees local models, evicts Ollama models from RAM/VRAM, and closes HTTP connections. See [Performance and Memory](https://vision-parse.arunbrahma.com/performance-and-memory).

### What's new in v0.1.15

- Python 3.14 support.
- `with VisionParser(...) as parser:` now unloads Ollama and `paddleocr-vl` models on exit.
- `deepseek-ocr` retries once with its document prompt if a scanned page hits the output limit or a page comes back empty; `glm-ocr` and `deepseek-ocr` keep Ollama's built-in temperature 0.
- Invented picture links and `<img>` tags are stripped from Vision LLM output before real extracted images are appended.
- `temperature` and `top_p` are omitted for Gemini and for `gpt-6*` models when `reasoning_effort` is not `"none"`, and the default Azure API version is now `2025-04-01-preview`.
- Docker builds exclude `.env` and `.venv` via `.dockerignore` and install PaddleOCR + Ollama when `MODEL_NAME=paddleocr-vl`.
- Blank pages are returned empty without calling a Vision LLM, which could invent text for them.
- `image_mode="url"` picture files now start with the PDF's file name (`<pdf name>_image_<page>_<number>.png`), so two PDFs converted in one folder keep their own pictures.
- Conversions work in apps that have no stderr, and requests that can't succeed (a wrong key, a refusal) are sent once instead of three times.
- A failing OpenAI or Azure request is sent again only by the OpenAI SDK (`OPENAI_MAX_RETRIES`, default 3), so a page is sent 4 times at most and no longer 12. Azure now takes `OPENAI_MAX_RETRIES` and `OPENAI_TIMEOUT` too.
- `skip_failed_pages=True` leaves a page that fails as an empty string and converts the rest, with the reasons in the `failed_pages` of the returned list (`pages.failed_pages`). Without it, `error.finished_pages` holds every page that finished, including pages after the failed one when `enable_concurrency=True`.
- When Ollama is not running, the error says so. It used to say that the model is not supported, or that it could not be downloaded.
- `convert_pdf(pdf_path, image_dir="...")` saves the picture files of `image_mode="url"` in that folder instead of the working directory, so PDFs with the same file name can keep their own pictures.
- An option that looks misspelled or misplaced, such as `enable_concurency=True` or `image_format="jpeg"` given to `VisionParser`, logs a warning with the likely fix when the parser is created. It used to fail only when a page was converted, and an Ollama model dropped it without a word.
- When Gemini or Mistral answers a rate limit with a time to wait, the next try waits that long (up to 60 seconds) instead of a fixed 4 seconds.
- A page that is over 8 MB as PNG, such as a noisy scan or a full-page photo, is sent as JPEG. This keeps a page under the 20 MB that Gemini takes in one request.
- Warnings about a page that was cut short or came back empty name the page.
- With `enable_concurrency=True` and no `num_workers`, at most 8 pages are converted at once. A server with many cores and no GPU used to convert half as many pages at once as it has cores, such as 48 on 96 cores.
- With `detailed_extraction=True`, a page is no longer sent a second round of times when the provider gave no answer (an HTTP 5xx or 429, a time limit, a failed connection). A failing page is now sent as often as without it, such as 4 times on OpenAI instead of 8.
- A picture is saved no finer than it is stored in the PDF (150 dpi at least). It used to be saved as fine as the page's `dpi`. A 600 x 400 photo of 65 KB used to become a 1600 x 1067 PNG of 2.1 MB at the default `dpi=400`; it is now a 600 x 400 PNG of about 0.4 MB. Figures made of drawings are still saved at the page's `dpi`.

## Documentation

Full documentation is hosted at **[vision-parse.arunbrahma.com](https://vision-parse.arunbrahma.com/)**, built from the Markdown and MDX files in [`docs/`](https://github.com/iamarunbrahma/vision-parse/tree/main/docs):

- [Quickstart](https://vision-parse.arunbrahma.com/quickstart) - installation, first conversion, and provider switching
- [Supported Models](https://vision-parse.arunbrahma.com/models) - download sizes, Python versions, licenses, and tradeoffs
- [Model Configuration](https://vision-parse.arunbrahma.com/model_config) - Ollama, OpenAI, Azure OpenAI, Gemini, Mistral, Indra, and PaddleOCR-VL options
- [Ollama Setup](https://vision-parse.arunbrahma.com/ollama_setup) & [Docker Setup](https://vision-parse.arunbrahma.com/docker_setup) - local server and container setup
- [Performance and Memory](https://vision-parse.arunbrahma.com/performance-and-memory) - concurrency, JPEG encoding, and low-RAM/cgroup caps
- [Untrusted PDFs](https://vision-parse.arunbrahma.com/untrusted-pdfs) - process isolation, timeouts, and HTML sanitization
- [API Reference](https://vision-parse.arunbrahma.com/api-reference) & [FAQ](https://vision-parse.arunbrahma.com/faq) - signatures, exceptions, and tuning tips

## Getting Started

### Prerequisites

- Python 3.9 to 3.14 (the default `indra-tiny` model requires Python 3.10 to 3.14, and up to 3.13 on Intel Macs)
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

- Local Ollama setup: [Ollama Setup Guide](https://vision-parse.arunbrahma.com/ollama_setup)
- Container setup: [Docker Setup Guide](https://vision-parse.arunbrahma.com/docker_setup)

> [!NOTE]
> Local Ollama vision models are slower than API providers and struggle on dense forms or complex multi-column tables. For heavy layouts, use `indra-tiny` (printed Latin text and tables), `paddleocr-vl` (research papers with math), or an API model like `gpt-6-luna` or `gemini-3.5-flash-lite`.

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

with VisionParser(
    model_name="qwen3.5:2b-q4_K_M",
    page_config=PDFPageConfig(dpi=300, image_format="jpeg"),
    temperature=0.4,
    top_p=0.5,
    image_mode="url",  # "url" saves PNGs in the current folder, "base64" embeds them, None omits them
    detailed_extraction=False,
    enable_concurrency=False,
) as parser:
    markdown_pages = parser.convert_pdf("input_document.pdf")
# Exiting the with block calls unload() and evicts the model from Ollama memory right away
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

with VisionParser(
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
) as parser:
    markdown_pages = parser.convert_pdf("input_document.pdf")
```

See the [FAQ](https://vision-parse.arunbrahma.com/faq) for latency and accuracy tips on local models.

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

If a page fails, `convert_pdf` raises `VisionParserError`. Any pages converted before the failure are available in `error.converted_pages`, and every page that finished, by page number, in `error.finished_pages`. Pass `skip_failed_pages=True` to leave a failed page as an empty string and convert the rest; the returned list then gives the reason for each in `pages.failed_pages`.

With `image_mode="url"`, the picture files go to the working directory. Pass `image_dir` to choose another folder, for example one per PDF:

```python
pages = parser.convert_pdf("input_document.pdf", image_dir="input_document_pictures")
```

`convert_pdf` blocks until the whole PDF is done. In an async app such as FastAPI, run it in a thread so other requests are still served:

```python
pages = await asyncio.to_thread(parser.convert_pdf, "input_document.pdf")
```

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

Vision Parse strips picture links and `<img>` tags that a vision model invents in its answer, but this is not a full sanitizer. Before showing markdown from untrusted uploads in a browser, pass it through an HTML sanitizer and block external images. See [Untrusted PDFs](https://vision-parse.arunbrahma.com/untrusted-pdfs) and the upload demo in [docs/examples/gradio_app.py](https://github.com/iamarunbrahma/vision-parse/blob/main/docs/examples/gradio_app.py).

## Supported Models

| Model Name | Provider | Notes |
|:---|:---|:---|
| `indra-tiny` | Indra OCR | Default. Fastest, runs on CPU, 1 MB download. Printed text and tables in Latin script, no equations |
| `indra-ocr` | Indra OCR | Handwriting and 80+ languages, 114 MB download. Misses many longer equations. See license note below |
| `gpt-6-luna` | OpenAI | Lower-cost OpenAI model for mixed layouts |
| `gpt-6.1-terra` | OpenAI | Complex layouts, dense tables, and math |
| `gemini-3.5-flash-lite` | Google | Lower-cost Gemini model |
| `gemini-3.6-flash` | Google | Complex layouts, dense tables, and math |
| `mistral-ocr-latest` | Mistral | Dedicated OCR API, priced per page |
| `qwen3.5:2b-q4_K_M` | Ollama | Good for equations and headings, weaker on forms and dense tables, 1.9 GB download |
| `qwen3.5:4b-q4_K_M` | Ollama | More accurate than 2B, slower, 3.3 GB download |
| `glm-ocr` | Ollama | 0.9B OCR model; reads text and numbers well, sometimes omits heading marks or table headers, and can leave out a page's title, letterhead or date, 2.7 GB download |
| `deepseek-ocr` / `deepseek-ocr:3b` | Ollama | 3B OCR model; good for text and equations, unreliable on tables and forms, 6.7 GB download. Retries once with its document prompt if a scanned page hits the output limit |
| `paddleocr-vl` | PaddleOCR + Ollama | Strongest local option for research papers with equations and tables; logs a warning if a dense form truncates. Needs `vision-parse[paddle]`, 2 GB download |
| `gemma4:e4b` | Ollama | Good for plain text, weaker on tables with empty cells, 6.6 to 9.5 GB download |

Any other vision model pulled into Ollama works automatically via model discovery. Legacy `gpt-4o` and `gpt-4o-mini` are also still in `SUPPORTED_MODELS` (OpenAI switches them off on 14 January 2027; Azure OpenAI keeps them longer).

OCR-only models (`indra-tiny`, `indra-ocr`, `paddleocr-vl`, `mistral-ocr-latest`, `glm-ocr`, `deepseek-ocr`, and `deepseek-ocr:3b`) ignore `custom_prompt`, `detailed_extraction`, `temperature`, and `top_p` (`glm-ocr` and `deepseek-ocr` run with Ollama's built-in temperature 0). Gemini also ignores `temperature` and `top_p`, and `gpt-6*` models omit them when `reasoning_effort` is set to anything other than `"none"`. Indra and PaddleOCR output tables as HTML.

See [Supported Models](https://vision-parse.arunbrahma.com/models) for Python version limits, licenses, and model options.

> [!IMPORTANT]
> `indra-ocr` uses [its own license](https://huggingface.co/datalab-to/indra-ocr/blob/main/LICENSE): free for research and personal use, not for companies with more than $5 million in revenue or funding, or for products competing with Datalab. `indra-tiny` is under Apache 2.0.

## Customization Parameters

| Parameter | Description | Type |
|:---|:---|:---|
| `page_config` | `PDFPageConfig(dpi=400, include_annotations=True, image_format="png")`. `indra` and `paddle` default to 200 DPI; set `image_format="jpeg"` for faster API/Ollama encoding | `PDFPageConfig` |
| `model_name` | Model to run (defaults to `"indra-tiny"`) | `str` |
| `api_key` | API key for OpenAI, Gemini, or Mistral (falls back to provider environment variables such as `OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `MISTRAL_API_KEY`, or `AZURE_OPENAI_API_KEY`) | `str` |
| `temperature` | Sampling temperature for general Ollama and OpenAI vision models (defaults to `0.7`; omitted for OCR-only models, Gemini, and `gpt-6*` with `reasoning_effort` other than `"none"`) | `float` |
| `top_p` | Nucleus sampling parameter (defaults to `0.7`; omitted in the same cases as `temperature`) | `float` |
| `custom_prompt` | Extra instructions appended to the default prompt (ignored by OCR-only models) | `str` |
| `ollama_config` | Ollama host, timeout, and keep-alive settings | `dict` |
| `openai_config` | OpenAI or Azure OpenAI settings | `dict` |
| `gemini_config` | Arguments forwarded to `genai.Client` | `dict` |
| `image_mode` | `"url"` saves pictures as `<pdf name>_image_<page>_<number>.png` in the working directory, or in the `image_dir` given to `convert_pdf`, and links them; `"base64"` embeds data URIs; `None` (default) skips pictures. A picture is saved no finer than it is stored in the PDF (150 dpi at least), so a higher `dpi` does not make its file larger | `str` |
| `detailed_extraction` | Two-pass extraction that inspects page layout before writing markdown (ignored by OCR-only models) | `bool` |
| `enable_concurrency` | Process multiple pages in parallel (automatically bounded by available RAM for local models) | `bool` |
| `num_workers` | Maximum pages processed at once when `enable_concurrency=True` (auto-detected from CPU/GPU and RAM when `None`, 8 at most) | `int` |
| `skip_failed_pages` | Leave a page that fails as an empty string and convert the rest, instead of raising `VisionParserError` (defaults to `False`; the reasons are in `pages.failed_pages`, on the list that `convert_pdf` returns) | `bool` |
| `**kwargs` | Provider-specific options forwarded to `indra_ocr.load`, `PaddleOCRVL`, Ollama `options`, OpenAI chat completions, Gemini `GenerateContentConfig`, or the Mistral OCR payload. A name that looks like a misspelled or misplaced Vision Parse option logs a warning | `Any` |

See [Model Configuration](https://vision-parse.arunbrahma.com/model_config) for provider options and [API Reference](https://vision-parse.arunbrahma.com/api-reference) for full signatures and exceptions.

## Benchmarks

I benchmarked Vision Parse against MarkItDown and Nougat on 100 machine learning papers from arXiv. Because there was no existing ground truth dataset for this task, I used the Marker library to generate the reference markdown.

### Results

| Parser | Accuracy Score |
|:-------:|:---------------:|
| Vision Parse | 92% |
| MarkItDown | 67% |
| Nougat | 79% |

> [!NOTE]
> These scores used `gpt-4o` with the settings in `benchmarks/scoring.py`. Results vary by model and settings.

The scripts in `benchmarks` use a one-page sample PDF and run each parser three times:

| Parser | Accuracy Score | Details |
|:-------:|:---------------:|:-------:|
| Vision Parse with `gpt-4o` | 88% | [January 2025](https://github.com/iamarunbrahma/vision-parse/blob/main/benchmarks/benchmark_results.md), `scoring.py` now uses `gpt-6-luna` |
| Vision Parse with `deepseek-ocr:3b` (local) | 81% | [December 2026](https://github.com/iamarunbrahma/vision-parse/blob/main/benchmarks/benchmark_results_deepseek_ocr.md) |
| MarkItDown | 52% | The same in both |

### Run Your Own Benchmarks

Run `scoring.py` (OpenAI) or `scoring_deepseek_ocr.py` (local, needs [Ollama](https://vision-parse.arunbrahma.com/ollama_setup) and downloads 6.7 GB) to compare Vision Parse and MarkItDown on your own PDFs.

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

Contributions are welcome. Read [CONTRIBUTING.md](https://github.com/iamarunbrahma/vision-parse/blob/main/CONTRIBUTING.md) for environment setup, formatting checks, and the pull request workflow.

## License

MIT License - see [LICENSE](https://github.com/iamarunbrahma/vision-parse/blob/main/LICENSE) for details.
