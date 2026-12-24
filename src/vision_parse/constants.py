from typing import Dict

SUPPORTED_MODELS: Dict[str, str] = {
    "qwen3.5:2b-q4_K_M": "ollama",
    "qwen3.5:4b-q4_K_M": "ollama",
    "glm-ocr": "ollama",
    "gemma4:e4b": "ollama",
    "gpt-6-luna": "openai",
    "gpt-6.1-terra": "openai",
    # OpenAI switches these two off on 14 January 2027; Azure keeps them for longer
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "gemini-3.5-flash-lite": "gemini",
    "gemini-3.6-flash": "gemini",
}


def discover_ollama_vision_models() -> Dict[str, str]:
    try:
        import ollama
        from .model_detector import ModelDetector

        client = ollama.Client()
        detector = ModelDetector(client)
        vision_models = detector.get_vision_models()

        return {model: "ollama" for model in vision_models}
    except Exception:
        return {}
