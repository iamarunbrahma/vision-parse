from typing import Set, Any
import logging

_logger = logging.getLogger(__name__)


class ModelDetector:
    def __init__(self, client: Any) -> None:
        self._client = client

    def get_vision_models(self) -> Set[str]:
        vision_models = set()

        try:
            models = self._client.list()
            for model in models.get("models", []):
                model_name = model.get("model")
                if model_name and self.is_vision_capable(model_name):
                    vision_models.add(model_name)
        except ConnectionError:
            # Ollama did not answer: the error for an unknown model says so
            raise
        except Exception as e:
            _logger.warning(f"Failed to list models: {e}")

        return vision_models

    def is_vision_capable(self, model_name: str) -> bool:
        try:
            response = self._client.show(model_name)

            capabilities = response.get("capabilities", [])
            if isinstance(capabilities, list) and "vision" in capabilities:
                return True

            families = response.get("details", {}).get("families", [])
            return "clip" in families

        except Exception as e:
            _logger.debug(f"Error detecting capabilities for {model_name}: {e}")
            return False
