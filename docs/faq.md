---
title: "FAQ"
description: "Common questions on scanned PDFs, latency, extraction accuracy, memory usage, and model tuning."
---

## Does Vision Parse work on scanned PDFs?

Yes. Every page is rendered to an image before going to the OCR engine or Vision LLM, so Vision Parse reads scanned PDFs, mixed image-and-text pages, tables, and equations the same way it reads digital PDFs.

## Why are local Ollama models slow, and how can I speed them up?

Running vision models in Ollama is compute-heavy on CPUs and laptop GPUs. To speed up conversions:

- **Use `indra-tiny` for Latin text and tables**: it runs on CPU without Ollama, usually under a second per page (and faster with `enable_concurrency=True`).
- **Use an API provider for complex pages**: `gpt-6-luna`, `gemini-3.5-flash-lite`, and `mistral-ocr-latest` are faster than local Ollama models on dense layouts and equations.
- **Enable concurrency**: pass `enable_concurrency=True`. For Ollama, start the server with `OLLAMA_NUM_PARALLEL=4 ollama serve` (watch RAM/VRAM, as each parallel slot adds KV-cache memory).
- **Use JPEG encoding and disable detailed extraction**: pass `PDFPageConfig(dpi=200, image_format="jpeg")` and keep `detailed_extraction=False` on straightforward pages.

## How do I reduce hallucinations or missing text with local models?

- **Adjust sampling parameters**: on general Ollama and OpenAI vision models, try `temperature=0.7` and `top_p=0.5`. Do not drop `temperature` to `0` on Qwen 3.5, which can cause it to repeat lines on charts and tables until truncated.
- **Raise context and output limits**: for dense pages on Ollama, pass `num_ctx=16384` and `num_predict=8192`. Avoid raising `repeat_penalty`, which causes models to skip repeated words and table cells.
- **Enable two-pass extraction**: set `detailed_extraction=True` on general Vision LLMs (OpenAI, Gemini, Qwen, Gemma) when pages mix tables, equations, and prose.
- **Add a custom prompt**: pass `custom_prompt` with formatting rules tailored to your document type.
- **Pick a specialized model**: use `paddleocr-vl` for research papers with equations, `indra-tiny` for high-volume Latin text and tables, or `gemini-3.5-flash-lite` / `gpt-6-luna` for mixed complex layouts.

## How does Vision Parse behave on low-RAM PCs or containers?

Vision Parse reads available system RAM and Linux cgroup limits in Docker or Kubernetes:

- Parallel Indra workers, local Ollama concurrency, and simultaneous 400 DPI page renders are capped so large PDFs do not OOM the process.
- Large local Ollama models (`deepseek-ocr`, `gemma4:e4b`, etc.) switch their default `OLLAMA_KEEP_ALIVE` from `-1` to `"5m"` when RAM is tight so multi-GB weights do not stay pinned after a run.
- Use `with VisionParser(...) as parser:` or call `parser.unload()` to free local ONNX readers and evict Ollama models.

## Which models ignore `custom_prompt`, `detailed_extraction`, `temperature`, or `top_p`?

OCR-only models (`indra-tiny`, `indra-ocr`, `glm-ocr`, `deepseek-ocr`, `deepseek-ocr:3b`, `mistral-ocr-latest`, and `paddleocr-vl`) use fixed prompts or dedicated OCR pipelines. They ignore `custom_prompt` and `detailed_extraction` (with a logged warning), and `temperature` and `top_p` (without one; `glm-ocr` and `deepseek-ocr` keep Ollama's built-in temperature 0).

Google Gemini models (`gemini-3.5-flash-lite`, `gemini-3.6-flash`) also ignore `temperature` and `top_p` (not sent), and OpenAI `gpt-6*` models omit them unless `reasoning_effort="none"` is passed.

## What happens if one page fails midway through a PDF?

`convert_pdf()` raises `VisionParserError`. All pages converted before the failed page are stored on the exception in `err.converted_pages`, so you do not lose earlier work. With `enable_concurrency=True`, pages after the failed one may have finished too: `err.finished_pages` holds every finished page by page number.

To convert the rest of the PDF instead, pass `skip_failed_pages=True`. The failed page comes back as an empty string, and the returned list gives the reason for each in `pages.failed_pages`. This is meant for the odd bad page: if the provider is down, every remaining page is tried and fails in turn, and `VisionParserError` is raised only when no page could be converted.

## Can I call `convert_pdf()` from async code?

Yes, in a thread. `convert_pdf()` blocks until the whole PDF is done, so calling it directly inside an `async def`, such as a FastAPI route, holds up the event loop and every other request with it:

```python
import asyncio
from vision_parse import VisionParser

parser = VisionParser(model_name="gpt-6-luna", api_key="your-key")


async def convert(path: str) -> list[str]:
    return await asyncio.to_thread(parser.convert_pdf, path)
```
