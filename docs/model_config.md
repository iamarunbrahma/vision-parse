---
title: "Model Configuration"
description: "Provider-specific settings for Ollama, OpenAI, Azure OpenAI, Google Gemini, Mistral, Indra OCR, and PaddleOCR-VL."
---

Pass provider settings through `ollama_config`, `openai_config`, or `gemini_config`, and model-specific generation arguments as keyword arguments to `VisionParser`.

## Ollama

Pass these keys in `ollama_config`:

| Key | Description |
|:---|:---|
| `OLLAMA_REQUEST_TIMEOUT` | Request timeout in seconds (default: `240.0`) |
| `OLLAMA_KEEP_ALIVE` | How long Ollama keeps the model in memory, such as `"10m"` (defaults to `-1` when RAM is plentiful, or `"5m"` for large local models when RAM is tight) |
| `OLLAMA_HOST` | Ollama server URL (defaults to the `OLLAMA_HOST` environment variable, then `http://localhost:11434`) |

`paddleocr-vl` reads only `OLLAMA_HOST` from `ollama_config`.

Model parameters from the [Ollama Modelfile documentation](https://docs.ollama.com/modelfile#valid-parameters-and-values) can be passed as extra keyword arguments to `VisionParser`, such as `num_ctx=16384` (default `8192`), `num_gpu`, or `num_thread`. OCR-only Ollama models (`glm-ocr`, `deepseek-ocr`, `deepseek-ocr:3b`) ignore `temperature` and `top_p` and keep Ollama's built-in temperature 0.

Ollama drops an option it does not know without an error. Vision Parse logs a warning for a name that is close to a known one, such as `num_ctxx`, but it cannot tell for other names, so check their spelling.

`OLLAMA_NUM_PARALLEL` is configured on the Ollama server when you start it:

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve
```

## OpenAI

Pass your API key as `api_key` or set the `OPENAI_API_KEY` environment variable. Pass these keys in `openai_config`:

| Key | Description |
|:---|:---|
| `OPENAI_BASE_URL` | Custom API base URL (default: `None`) |
| `OPENAI_MAX_RETRIES` | How often the OpenAI SDK sends a failed request again on transient errors (default: `3`). Also used for Azure OpenAI |
| `OPENAI_TIMEOUT` | Request timeout in seconds (default: `240.0`). Also used for Azure OpenAI |
| `OPENAI_DEFAULT_HEADERS` | Extra HTTP headers sent on each request (default: `None`) |

Additional keyword arguments (such as `max_completion_tokens`) pass through to the [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat). Vision Parse does not set `reasoning_effort`, so a `gpt-6*` model uses its own default effort. For these models `temperature` and `top_p` are left out of the request, as OpenAI refuses them when the model reasons. Pass `reasoning_effort="none"` to switch reasoning off, which can reduce latency and token use; `temperature` and `top_p` are then sent.

## Azure OpenAI

Pass these keys in `openai_config`:

| Key | Description |
|:---|:---|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key (falls back to `api_key` or the `AZURE_OPENAI_API_KEY` environment variable) |
| `AZURE_ENDPOINT_URL` | Azure OpenAI resource endpoint URL |
| `AZURE_DEPLOYMENT_NAME` | Deployment name in Azure (overrides `model_name` when set) |
| `AZURE_OPENAI_API_VERSION` | API version string (default: `"2025-04-01-preview"`). Use `"2024-12-01-preview"` or later to pass `reasoning_effort`, as earlier versions refuse it |

## Google Gemini

Pass your API key as `api_key` or set the `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) environment variable. Every key in `gemini_config` is forwarded to `genai.Client`, for example `{"http_options": {"timeout": 60000}}`. Timeouts are in milliseconds and default to `240000` (4 minutes).

`google-genai` versions `1.21` through `1.53` ignore request timeouts when `aiohttp` is installed; upgrade to `1.54+` or uninstall `aiohttp` if you hit that range. Additional keyword arguments such as `max_output_tokens` pass through to `GenerateContentConfig`.

`temperature` and `top_p` are not sent to Gemini: Google deprecated them for these models and ignores them.

A request that fails for a passing reason, such as a rate limit, is sent up to 3 times. When Gemini's error names a time to wait, the next try waits that long (up to 60 seconds); otherwise it waits 4 seconds.

## Mistral OCR

Pass your API key as `api_key` or set the `MISTRAL_API_KEY` environment variable. Extra keyword arguments are merged into the JSON body sent to the [Mistral OCR endpoint](https://docs.mistral.ai/api/endpoint/ocr).

A request that fails for a passing reason, such as a rate limit, is sent up to 3 times. When the answer has a `Retry-After` header, the next try waits that long (up to 60 seconds); otherwise it waits 4 seconds.

## Indra OCR

Extra keyword arguments pass through to `indra_ocr.load`, such as `threads=8`, `math=False` (for `indra-ocr`), or `furniture=False` to omit headers, footers, and page numbers.

Pages render at 200 DPI unless you pass a custom `PDFPageConfig`. When `enable_concurrency=True`, Vision Parse runs independent reader workers in parallel, capped to fit available system or container RAM.

## PaddleOCR-VL

Extra keyword arguments pass through to `PaddleOCRVL`, such as `markdown_ignore_labels=["header", "footer", "number"]` (defaults to `[]` so headers, footers, footnotes, and page numbers are kept) or `use_chart_recognition=True`. Pages render at 200 DPI by default and convert one at a time even when `enable_concurrency=True`, as `PaddleOCRVL` is not thread-safe.

## Performance and resource cleanup

- Call `parser.close()` to release local OCR models and close open HTTP clients.
- Wrap `VisionParser` in a `with` block or call `parser.unload()` to also evict a local Ollama model from RAM/VRAM (`keep_alive=0`).
- Pass `PDFPageConfig(image_format="jpeg")` for faster page encoding and smaller uploads with API and Ollama models (default is lossless `"png"`).
