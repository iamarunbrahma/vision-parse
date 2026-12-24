## Custom Configuration for Vision LLM providers:

### Ollama Client:

Pass the following configuration settings to `ollama_config` parameter while initializing the VisionParser class.

| **Custom Configuration** | **Description** |
|:---------:|:-----------:|
| OLLAMA_REQUEST_TIMEOUT | Timeout for requests to the Ollama server (by default, it's set to 240.0) |
| OLLAMA_KEEP_ALIVE | How long the model stays in memory, such as "10m" (defaults to -1 when memory is plentiful, or "5m" for large local models when RAM is tight) |
| OLLAMA_HOST | Host URL for the Ollama server (by default, the `OLLAMA_HOST` environment variable, then http://localhost:11434 ) |

`paddleocr-vl` uses only `OLLAMA_HOST`.

For model-specific parameters (like temperature, top_p, etc.), please refer to the [Ollama Model Parameters documentation](https://github.com/ollama/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values). You can pass model-specific parameters as additional kwargs to the `VisionParser` class, for example `num_ctx=16384` (by default, it's set to 8192), `num_gpu` for the number of layers on the GPU and `num_thread` for the number of CPU threads.

`OLLAMA_NUM_PARALLEL` is a setting of the server, so set it where you start Ollama: `OLLAMA_NUM_PARALLEL=4 ollama serve`.

### OpenAI Client:

Pass the following configuration settings to `openai_config` parameter while initializing the VisionParser class.

| **Custom Configuration** | **Description** |
|:---------:|:-----------:|
| OPENAI_BASE_URL | Base URL for the OpenAI server (by default, it's set to None) |
| OPENAI_MAX_RETRIES | Maximum number of retries for OpenAI requests (by default, it's set to 3) |
| OPENAI_TIMEOUT | Timeout for OpenAI requests (by default, it's set to 240.0) |
| OPENAI_DEFAULT_HEADERS | Default headers for OpenAI requests (by default, it's set to None) |

For model-specific parameters (like temperature, max_tokens, etc.), please refer to the [OpenAI Chat Completion API documentation](https://platform.openai.com/docs/api-reference/chat/create). You can pass model-specific parameters as additional kwargs to the `VisionParser` class.

### Azure OpenAI Client:

Pass the following configuration settings to `openai_config` parameter while initializing the VisionParser class.

| **Custom Configuration** | **Description** |
|:---------:|:-----------:|
| AZURE_OPENAI_API_KEY | Azure OpenAI API key |
| AZURE_ENDPOINT_URL | Azure OpenAI Endpoint URL |
| AZURE_DEPLOYMENT_NAME | Azure OpenAI Deployment Name |
| AZURE_OPENAI_API_VERSION | Azure OpenAI API Version (by default, it's set to "2024-08-01-preview") |

### Gemini Client:

Everything in `gemini_config` is passed to `genai.Client`, for example `{"http_options": {"timeout": 60000}}`. The timeout is in milliseconds (by default, it's set to 240000). `google-genai` 1.21 to 1.53 ignores it when `aiohttp` is installed, so use another version then. You can pass model-specific parameters such as `max_output_tokens` as additional kwargs to the `VisionParser` class.

### Mistral Client:

Pass the key as `api_key`, or set the `MISTRAL_API_KEY` environment variable. Additional kwargs are sent with each request, see the [Mistral OCR API documentation](https://docs.mistral.ai/api/endpoint/ocr).

### Indra OCR:

Additional kwargs are passed to `indra_ocr.load`, for example `threads=8`, or `furniture=False` to leave out headers, footers and page numbers. Pages are drawn at 200 dpi unless you pass your own `page_config`, and run in parallel across worker readers when `enable_concurrency=True`.

### Performance & Resource Cleanup:

- Use `with VisionParser(...) as parser:` or call `parser.close()` to release loaded local OCR models and close open HTTP clients. Call `parser.unload()` to also evict an Ollama model from memory (`keep_alive=0`).
- Pass `PDFPageConfig(image_format="jpeg")` for faster page encoding and smaller payloads with API and Ollama models (default is lossless `"png"`).
