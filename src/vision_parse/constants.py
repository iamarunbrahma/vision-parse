from typing import Dict, Optional

SUPPORTED_MODELS: Dict[str, str] = {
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
OCR_PROMPTS: Dict[str, str] = {
    "deepseek-ocr": "Free OCR.",
    "glm-ocr": "Text Recognition:",
    "mistral-ocr-latest": "",
    "indra-tiny": "",
    "indra-ocr": "",
    "paddleocr-vl": "",
}

# Where Ollama gets a model that is not in its own library
OLLAMA_SOURCES: Dict[str, str] = {
    "paddleocr-vl": "hf.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF",
}


def discover_ollama_vision_models(host: Optional[str] = None) -> Dict[str, str]:
    try:
        import ollama
        from .model_detector import ModelDetector

        client = ollama.Client(host=host, trust_env=False)
        detector = ModelDetector(client)
        vision_models = detector.get_vision_models()

        return {model: "ollama" for model in vision_models}
    except Exception:
        return {}
