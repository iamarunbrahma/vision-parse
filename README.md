<div align='center'>

# Vision Parse ✨

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Author: Arun Brahma](https://img.shields.io/badge/Author-Arun%20Brahma-purple)](https://github.com/iamarunbrahma)
[![PyPI version](https://img.shields.io/pypi/v/vision-parse.svg)](https://pypi.org/project/vision-parse/)

> Parse PDF documents into beautifully formatted markdown content using state-of-the-art Vision Language Models - all with just a few lines of code!

[Getting Started](#-getting-started) •
[Usage](#-usage) •
[Supported Models](#-supported-models) •
[Parameters](#-customization-parameters) •
[Benchmarks](#-benchmarks)
</div>

## 🎯 Introduction

Vision Parse harnesses the power of Vision Language Models to revolutionize document processing:

- 📝 **Scanned Document Processing**: Intelligently identifies and extracts text, tables, and LaTeX equations from scanned documents into markdown-formatted content with high precision
- 🎨 **Advanced Content Formatting**: Preserves LaTeX equations, hyperlinks, images, and document hierarchy for markdown-formatted content
- 🤖 **Multi-LLM Support**: Seamlessly integrates with multiple Vision LLM providers such as OpenAI, Gemini, Mistral, and Ollama for optimal accuracy and speed
- 📁 **Local Models**: Reads documents on your own computer with Indra OCR (the default), PaddleOCR or Ollama for secure, no-cost, private, and offline document processing


## 🚀 Getting Started

### Prerequisites

- 🐍 Python >= 3.9 (the default model needs Python 3.10 to 3.14, and up to 3.13 on Intel Macs)
- 🍎 On a Mac, Python 3.13 needs macOS 13 or later, and Python 3.14 needs macOS 14 or later
- 🖥️ Ollama (if you want to use its local models or PaddleOCR)
- 🤖 API Key for OpenAI, Google Gemini or Mistral (if you want to use their models)

### Installation

**Install the core package using pip (Recommended):**

```bash
pip install vision-parse
```

**Install the additional dependencies for OpenAI or Gemini:**

```bash
# To install both
pip install 'vision-parse[all]'
```

**Install PaddleOCR for research papers with equations (about 400 MB more, Python 3.9 to 3.13):**

```bash
pip install 'vision-parse[paddle]'

# Only on Linux without a desktop, such as a server
apt install libgl1 libglib2.0-0
```

**Install the package from source:**

```bash
pip install 'vision-parse[all] @ git+https://github.com/iamarunbrahma/vision-parse.git'
```

### Setting up Ollama (Optional)
See [Ollama Setup Guide](docs/ollama_setup.md) on how to setup Ollama locally.

> [!IMPORTANT]
> While Ollama provides free local model hosting, please note that vision models from Ollama can be significantly slower in processing documents and may not produce optimal results when handling complex PDF documents. For better accuracy and performance with complex layouts in PDF documents, consider using API-based models like OpenAI or Gemini.

### Setting up Vision Parse with Docker (Optional)
Check out [Docker Setup Guide](docs/docker_setup.md) on how to setup Vision Parse with Docker.

## 📚 Usage

### Basic Example Usage

```python
from vision_parse import VisionParser

# The default model, indra-tiny, runs on the CPU without Ollama or an API key
parser = VisionParser()
markdown_pages = parser.convert_pdf("input_document.pdf")

for i, page_content in enumerate(markdown_pages):
    print(f"\n--- Page {i+1} ---\n{page_content}")
```

> [!IMPORTANT]
> `indra-tiny` is fast and good at printed text and tables in English and other languages in Latin script. It can't read equations, handwriting or other scripts such as Hindi, Chinese or Russian, and gives wrong characters instead of an error. For those, choose another model from the [list below](#-supported-models).

### Ollama Models Usage

```python
from vision_parse import VisionParser

# Initialize parser
parser = VisionParser(
    model_name="qwen3.5:2b-q4_K_M", # For local models, you don't need to provide the api key
    temperature=0.4,
    top_p=0.5,
    image_mode="url", # "url" saves the pictures as PNG files in the current folder, "base64" puts them in the text, None leaves them out
    detailed_extraction=False, # Set to True for more detailed extraction
    enable_concurrency=False, # Set to True for parallel processing
)

# Convert PDF to markdown
pdf_path = "input_document.pdf" # local path to your pdf file
markdown_pages = parser.convert_pdf(pdf_path)

# Process results
for i, page_content in enumerate(markdown_pages):
    print(f"\n--- Page {i+1} ---\n{page_content}")
```

### PaddleOCR Usage for Research Papers

```python
from vision_parse import VisionParser

# Needs pip install 'vision-parse[paddle]' and Ollama, and downloads 2 GB on the first run
parser = VisionParser(model_name="paddleocr-vl")
markdown_pages = parser.convert_pdf("research_paper.pdf")
```

PaddleOCR finds the titles, text, tables and equations on a page, and the model in Ollama reads them one by one. Other keyword arguments go to [`PaddleOCRVL`](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html), for example `markdown_ignore_labels=["header", "footer", "number"]` to leave out headers, footers and page numbers.

### Customize Ollama configuration for better performance

```python
from vision_parse import VisionParser

custom_prompt = """
Strictly preserve markdown formatting during text extraction from scanned document.
"""

# Initialize parser with Ollama configuration
parser = VisionParser(
    model_name="qwen3.5:2b-q4_K_M",
    temperature=0.7,
    top_p=0.6,
    num_ctx=16384, # 8192 by default, a lower value can cut dense pages
    image_mode="base64",
    custom_prompt=custom_prompt,
    detailed_extraction=True,
    ollama_config={
        "OLLAMA_REQUEST_TIMEOUT": 240,
        "OLLAMA_KEEP_ALIVE": "10m",
    },
    enable_concurrency=True, # Start Ollama with OLLAMA_NUM_PARALLEL set to num_workers
    num_workers=4,
)

# Convert PDF to markdown
pdf_path = "input_document.pdf" # local path to your pdf file
markdown_pages = parser.convert_pdf(pdf_path)
```
> [!TIP]
> Please refer to [FAQs](docs/faq.md) for more details on how to improve the performance of locally hosted vision models.

### API Models Usage (OpenAI, Azure OpenAI, Gemini, Mistral)

```python
from vision_parse import VisionParser


# Initialize parser with OpenAI model
parser = VisionParser(
    model_name="gpt-6-luna",
    api_key="your-openai-api-key", # Get the OpenAI API key from https://platform.openai.com/api-keys
    temperature=0.7,
    top_p=0.4,
    image_mode="url",
    detailed_extraction=False, # Set to True for more detailed extraction
    enable_concurrency=True,
)

# Initialize parser with Azure OpenAI model
parser = VisionParser(
    model_name="gpt-4o",
    image_mode="url",
    detailed_extraction=False, # Set to True for more detailed extraction
    enable_concurrency=True,
    openai_config={
        "AZURE_ENDPOINT_URL": "https://****.openai.azure.com/", # replace with your azure endpoint url
        "AZURE_DEPLOYMENT_NAME": "*******", # replace with azure deployment name, if needed
        "AZURE_OPENAI_API_KEY": "***********", # replace with your azure openai api key
        "AZURE_OPENAI_API_VERSION": "2024-08-01-preview", # replace with latest azure openai api version
    },
)


# Initialize parser with Google Gemini model
parser = VisionParser(
    model_name="gemini-3.5-flash-lite",
    api_key="your-gemini-api-key", # Get the Gemini API key from https://aistudio.google.com/app/apikey
    temperature=0.7,
    top_p=0.4,
    image_mode="url",
    detailed_extraction=False, # Set to True for more detailed extraction
    enable_concurrency=True,
)


# Initialize parser with Mistral OCR
parser = VisionParser(
    model_name="mistral-ocr-latest",
    api_key="your-mistral-api-key", # Get the Mistral API key from https://console.mistral.ai/api-keys
    image_mode="url",
    enable_concurrency=True,
)
```

If a page fails, `convert_pdf` raises a `VisionParserError`. The pages converted before it are in its `converted_pages`.

### PDFs From People You Don't Trust

A small PDF can be made to keep the program that draws the pages busy for hours, or to fill the memory. That blocks every other conversion in the same process, and a time limit around `convert_pdf` does not stop it. If your app accepts uploads, convert each PDF in its own process and stop that process when it takes too long:

```python
from multiprocessing import get_context
from vision_parse import VisionParser


def convert(pdf_path, sender):
    sender.send(VisionParser().convert_pdf(pdf_path))


def convert_upload(pdf_path, seconds=120):
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=convert, args=(pdf_path, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            raise TimeoutError("The PDF took too long")
        return receiver.recv()  # EOFError if the process failed or ran out of memory
    finally:
        process.join(1)  # Lets it end by itself
        process.kill()
        process.join()


if __name__ == "__main__":
    markdown_pages = convert_upload("upload.pdf")
```

Limit the memory as well, for example by running your app in a container with `docker run --memory 4g`.

## ✅ Supported Models

This package supports the following Vision LLM models:

| **Model Name** | **Provider Name** | **Notes** |
|:------------:|:----------:|:----------|
| indra-tiny | Indra OCR | Default model. Fastest, runs on the CPU, 1 MB download. For printed text and tables in Latin script, no equations |
| indra-ocr | Indra OCR | Nearly as fast, and also made for handwriting and 80+ languages, but misses many longer equations, 114 MB download. See the licence below |
| gpt-6-luna | OpenAI | Lowest cost |
| gpt-6.1-terra | OpenAI | More capable, costs more |
| gemini-3.5-flash-lite | Google | Lowest cost |
| gemini-3.6-flash | Google | More capable, costs more |
| mistral-ocr-latest | Mistral | Made for OCR, priced per page |
| qwen3.5:2b-q4_K_M | Ollama | Good for equations and headings, but can fail on forms and dense tables, 1.9 GB download |
| qwen3.5:4b-q4_K_M | Ollama | More accurate than the 2B model but slower, 3.3 GB download |
| glm-ocr | Ollama | 0.9B model made for OCR, reads text and numbers well, but leaves out heading marks and sometimes a box or a table's headings, 2.7 GB download |
| deepseek-ocr | Ollama | 3B model made for OCR, good for text and equations, unreliable on tables and forms, 6.7 GB download |
| paddleocr-vl | PaddleOCR and Ollama | Best local model for research papers: reads text, tables and equations well, but can lose most of a dense form (it then logs a warning). Needs `vision-parse[paddle]`, 2 GB download |
| gemma4:e4b | Ollama | Good for plain text, weaker on tables with empty cells, 6.6 to 9.5 GB download |

You can also use any other vision model you have pulled into Ollama.

The models made for OCR (`glm-ocr`, `deepseek-ocr`, `mistral-ocr-latest`, `paddleocr-vl`, `indra-tiny` and `indra-ocr`) ignore `custom_prompt` and `detailed_extraction`. Indra and PaddleOCR return tables as HTML.

> [!IMPORTANT]
> The `indra-ocr` model has [its own licence](https://huggingface.co/datalab-to/indra-ocr/blob/main/LICENSE). It is free for research and personal use, but not for companies with more than $5 million in revenue or funding, or for products that compete with Datalab. `indra-tiny` is under Apache 2.0.

> [!NOTE]
> OpenAI switches off gpt-4o and gpt-4o-mini on 14 January 2027. Both still work here until then, and for longer with Azure OpenAI. Ollama 0.30 and later can't load llama3.2-vision.

## 🔧 Customization Parameters

Vision Parse offers several customization parameters to enhance document processing:

| **Parameter** | **Description** | **Value Type** |
|:---------:|:-----------:|:-------------:|
| model_name | Name of the Vision LLM model to use | str |
| custom_prompt | Define custom prompt for the model and it will be used as a suffix to the default prompt | str |
| ollama_config | Specify custom configuration for Ollama client initialization | dict |
| openai_config | Specify custom configuration for OpenAI or Azure OpenAI client initialization | dict |
| gemini_config | Specify custom configuration for Gemini client initialization | dict |
| image_mode | What to do with the pictures in the PDF. `"url"` saves them as `image_<page>_<number>.png` in the current folder and links to them, so convert each PDF in its own folder. `"base64"` puts them in the text. `None` (default) leaves them out | str |
| detailed_extraction | Enable advanced content extraction to extract complex information such as LaTeX equations, tables, images, etc. | bool |
| enable_concurrency | Enable parallel processing of multiple pages in a PDF document in a single request | bool |
| num_workers | Number of pages processed at a time with `enable_concurrency` | int |

> [!TIP]
> For more details on custom model configuration i.e. `openai_config`, `gemini_config`, and `ollama_config`; please refer to [Model Configuration](docs/model_config.md).

## 📊 Benchmarks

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

## 🤝 Contributing

Contributions to Vision Parse are welcome! Whether you're fixing bugs or adding new features, your help is appreciated. Please check out [contributing guidelines](CONTRIBUTING.md) for instructions on setting up the development environment, code style requirements, and the pull request process.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
