from __future__ import annotations

SUPPORTED_MODELS: dict[str, str] = {
    "qwen3.5:2b-q4_K_M": "ollama",
    "qwen3.5:4b-q4_K_M": "ollama",
    "glm-ocr": "ollama",
    "deepseek-ocr": "ollama",
    "deepseek-ocr:3b": "ollama",
    "gemma4:e4b": "ollama",
    "gpt-6-luna": "openai",
    "gpt-6.1-terra": "openai",
    # OpenAI switches these two off on 14 January 2027; Azure keeps them for longer
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "gemini-3.5-flash-lite": "gemini",
    "gemini-3.6-flash": "gemini",
    "mistral-ocr-latest": "mistral",
    "indra-tiny": "indra",
    "indra-ocr": "indra",
    "paddleocr-vl": "paddle",
}

# Models made only for OCR, with the prompt they were trained on. They can't follow
# the general prompt or describe a page as JSON first. Those with "" take no prompt.
# DeepSeek's other prompt asks for HTML tables, but Ollama drops their <td> and <tr>.
OCR_PROMPTS: dict[str, str] = {
    "deepseek-ocr": "Free OCR.",
    "glm-ocr": "Text Recognition:",
    "mistral-ocr-latest": "",
    "indra-tiny": "",
    "indra-ocr": "",
    "paddleocr-vl": "",
}

# What to ask instead when the prompt above makes a model repeat itself up to the limit.
# DeepSeek's document prompt stopped on every page tried, but is not asked first: see above.
OCR_RETRY_PROMPTS: dict[str, str] = {
    "deepseek-ocr": "<|grounding|>Convert the document to markdown.",
}

# Where Ollama gets a model that is not in its own library
OLLAMA_SOURCES: dict[str, str] = {
    "paddleocr-vl": "hf.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF",
}


# Approximate RAM/VRAM footprint (MB) for local models (weights + runtime overhead).
# Used to keep concurrency and keep-alive safe on low-RAM machines.
LOCAL_MODEL_MEMORY_MB: dict[str, int] = {
    "indra-tiny": 400,
    "indra-ocr": 1200,
    "paddleocr-vl": 3500,
    "qwen3.5:2b-q4_K_M": 3000,
    "glm-ocr": 4000,
    "qwen3.5:4b-q4_K_M": 5000,
    "deepseek-ocr": 8500,
    "deepseek-ocr:3b": 8500,
    "gemma4:e4b": 10000,
}


def discover_ollama_vision_models(host: str | None = None) -> dict[str, str]:
    client = None
    try:
        import ollama
        from .model_detector import ModelDetector

        client = ollama.Client(host=host, trust_env=False)
        detector = ModelDetector(client)
        vision_models = detector.get_vision_models()

        return {model: "ollama" for model in vision_models}
    except ConnectionError:
        # Ollama did not answer: the caller says so, as no models is not the same thing
        raise
    except Exception:
        return {}
    finally:
        if client is not None:
            http_client = getattr(client, "__dict__", {}).get("_client")
            close = getattr(http_client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
