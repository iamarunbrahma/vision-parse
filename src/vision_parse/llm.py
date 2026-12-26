from __future__ import annotations

from functools import partial, wraps
import os
import sys
from threading import Lock

from .constants import (
    LOCAL_MODEL_MEMORY_MB,
    OCR_PROMPTS,
    OCR_RETRY_PROMPTS,
    OLLAMA_SOURCES,
    SUPPORTED_MODELS,
    discover_ollama_vision_models,
)
from .utils import (
    PAGE_NAME,
    PRINTED_TEXT,
    ImageData,
    ImageExtractionError,
    get_available_memory_bytes,
    release_process_memory,
)

_LOGGER = None
_PATTERNS: dict[str, object] | None = None
_IMAGE_DESCRIPTION_CLS = None
_IMAGE_DESCRIPTION_LOCK = Lock()


def _get_logger():
    global _LOGGER
    if _LOGGER is None:
        import logging

        _LOGGER = logging.getLogger(__name__)
    return _LOGGER


def _get_patterns() -> dict[str, object]:
    global _PATTERNS
    if _PATTERNS is None:
        import re

        _PATTERNS = {
            "bullet": re.compile(r"(?m)^([ \t]*)• *(?=[^\s•])"),
            "sub_bullet": re.compile(r"(?m)^[ \t]*◦ *(?=\S)"),
            # Some models start a row with a space
            "table": re.compile(
                r"^ {0,3}\|.*\|\n {0,3}\|[-:| ]+\|(\n {0,3}\|.*\|)+$",
                flags=re.MULTILINE,
            ),
            "pipe": re.compile(r"(?<!\\)\|"),
            "whole_fence": re.compile(
                r"\s*```(markdown|md)?[ \t]*\n(.*?)\n?```\s*", flags=re.DOTALL
            ),
            "inner_fence": re.compile(r"```(\w*)"),
            "md_fence": re.compile(
                r"^```(?:markdown|md)[ \t]*\n((?:(?!```).)*?)\n?```[ \t]*$",
                flags=re.DOTALL | re.MULTILINE,
            ),
            # DeepSeek-OCR writes pieces of its chat template, at times cut short or
            # followed by a role name, round a page or in place of one
            "ocr_marker": re.compile(
                r"(?:</?\|\w+\|>|<\|(?:assistant|user)\||</(?:assistant|user|im_start|im_end)>|<nl>)"
                r"(?:(?:assistant|user)[ \t\r]*$)?\n?",
                re.MULTILINE,
            ),
            "inline_math": re.compile(r"(?<!\\)\\[()]"),
            "block_math": re.compile(r"(?<!\\)\\[\[\]]"),
            "mistral_img": re.compile(r"!\[(img-\d+\.\w+)\]\(\1\)\n*"),
            # ![text](address), with one level of [ ] and ( ) inside
            "model_img": re.compile(
                r"!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(((?:[^()]|\([^()]*\))*)\)\n*"
            ),
            "html_img": re.compile(r"<img\b[^<>]*>\n*", re.IGNORECASE),
            "code": re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL),
            "link_mark": re.compile(r"[\\!\[\]()]"),
            "kept_code": re.compile("\x00(\\d+)\x00"),
            "paddle_img": re.compile(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*|<img [^>]*>"),
            "paddle_math": re.compile(
                r"(?m)(^|[ (-]|\S(?= \$ \^)) \$ ([^$\n]+?) \$(?!\$)"
            ),
        }
    return _PATTERNS


def _get_image_description():
    """Lazily define ImageDescription so pydantic is only imported for detailed extraction."""
    global _IMAGE_DESCRIPTION_CLS
    if _IMAGE_DESCRIPTION_CLS is None:
        with _IMAGE_DESCRIPTION_LOCK:
            if _IMAGE_DESCRIPTION_CLS is None:
                from typing import Literal
                from pydantic import create_model

                # create_model passes real type objects rather than stringified PEP 563
                # annotations, so it works across all Pydantic 2.x versions (2.0+).
                _IMAGE_DESCRIPTION_CLS = create_model(
                    "ImageDescription",
                    text_detected=(Literal["Yes", "No"], ...),
                    tables_detected=(Literal["Yes", "No"], ...),
                    images_detected=(Literal["Yes", "No"], ...),
                    latex_equations_detected=(Literal["Yes", "No"], ...),
                    extracted_text=(str, ...),
                    confidence_score_text=(float, ...),
                )
    return _IMAGE_DESCRIPTION_CLS


def __getattr__(name: str):
    if name == "ImageDescription":
        return _get_image_description()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _RetryState:
    __slots__ = ("attempts", "wait_min", "wait_max", "sleep")

    def __init__(
        self, attempts: int = 3, wait_min: float = 4.0, wait_max: float = 10.0
    ):
        self.attempts = attempts
        self.wait_min = wait_min
        self.wait_max = wait_max
        self.sleep = None


def _is_final(error: BaseException) -> bool:
    """Tell whether sending the page again can't help: a refusal, or a request the provider rejects."""
    cause = error.__context__
    if isinstance(cause, _FinalError):
        return True
    # Ollama and Mistral errors keep the HTTP status in `status_code`, Gemini's in `code`
    status = getattr(cause, "status_code", None) or getattr(cause, "code", None)
    return (
        isinstance(status, int)
        and 400 <= status < 500
        and status not in (408, 409, 429)
    )


def _no_answer(error: BaseException) -> bool:
    """Tell whether the provider gave no answer: it failed, was busy, took too long or was not reached."""
    import asyncio

    cause = error.__context__
    status = getattr(cause, "status_code", None) or getattr(cause, "code", None)
    if isinstance(status, int):
        return status >= 500 or status in (408, 409, 429)
    # An HTTP library wraps the time limit or the failed connection that it met
    for _ in range(8):
        if cause is None:
            break
        if isinstance(cause, (OSError, TimeoutError, asyncio.TimeoutError)):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _asked_wait(error: BaseException) -> float | None:
    """Give the seconds a provider asked to wait before the next try, if it named up to a minute."""
    cause = error.__context__
    try:
        asked = cause.response.headers.get("retry-after")
    except AttributeError:
        asked = None
    if asked is None:
        try:
            # Gemini names the wait in the error body, as "34.5s" or "900ms"
            asked = next(
                entry["retryDelay"]
                for entry in cause.details["error"]["details"]
                if "RetryInfo" in entry.get("@type", "")
            )
        except (AttributeError, LookupError, TypeError, StopIteration):
            return None
    try:
        asked = str(asked)
        seconds = (
            float(asked[:-2]) / 1000
            if asked.endswith("ms")
            else float(asked.rstrip("s"))
        )
    except ValueError:
        return None
    # A longer wait means a used-up quota, which the tries that are left would not outlast
    return seconds if 0 < seconds <= 60 else None


def _async_retry(attempts: int = 3, wait_min: float = 4.0, wait_max: float = 10.0):
    """Lightweight exponential-backoff retry decorator."""

    def decorator(func):
        retry_state = _RetryState(
            attempts=attempts, wait_min=wait_min, wait_max=wait_max
        )

        @wraps(func)
        async def wrapper(*args, **kwargs):
            import asyncio

            for attempt in range(1, retry_state.attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as error:
                    if attempt >= retry_state.attempts or _is_final(error):
                        raise
                    sleep_fn = retry_state.sleep or asyncio.sleep
                    delay = _asked_wait(error)
                    if delay is None:
                        delay = min(
                            retry_state.wait_max,
                            max(retry_state.wait_min, float(2 ** (attempt - 1))),
                        )
                    await sleep_fn(delay)

        wrapper.retry = retry_state
        return wrapper

    return decorator


def _image_mime(base64_encoded: str) -> str:
    """Tell a JPEG page from a PNG one by its first bytes, as a page too large as PNG is sent as JPEG."""
    return "image/jpeg" if base64_encoded.startswith("/9j/") else "image/png"


def _is_int_string(value: str) -> bool:
    if not value:
        return False
    if value[0] == "-":
        return len(value) > 1 and value[1:].isascii() and value[1:].isdigit()
    return value.isascii() and value.isdigit()


def _require_package(module_name: str, error_message: str) -> None:
    """Check package availability without importing it, while honoring sys.modules patches."""
    if module_name in sys.modules:
        if sys.modules[module_name] is None:
            raise ImportError(error_message)
        return
    parts = module_name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent in sys.modules and sys.modules[parent] is None:
            raise ImportError(error_message)

    import importlib.util

    try:
        if importlib.util.find_spec(module_name) is None:
            raise ImportError(error_message)
    except (ImportError, ValueError):
        raise ImportError(error_message)


def _resolve_indra_model_dir(indra_ocr, variant: str, kwargs: dict) -> str | None:
    """Locate a cached Indra model snapshot without importing huggingface_hub."""
    if "path" in kwargs or os.environ.get("INDRA_OCR_MODEL_DIR"):
        return None
    # Skip cache resolution when indra_ocr is mocked in tests
    if not isinstance(getattr(indra_ocr, "__file__", None), str):
        return None

    try:
        from pathlib import Path
        from indra_ocr import models as indra_models

        resolved_variant, use_math = indra_models.resolve_variant(
            variant, math=kwargs.get("math")
        )
        repo = indra_models.REPOS[resolved_variant]
        rev = indra_models.VARIANTS[resolved_variant]

        hub_cache = os.environ.get("HF_HUB_CACHE")
        if hub_cache:
            hub_dir = Path(hub_cache)
        elif "HF_HOME" in os.environ:
            hub_dir = Path(os.environ["HF_HOME"]) / "hub"
        else:
            hub_dir = Path.home() / ".cache" / "huggingface" / "hub"

        repo_dir = hub_dir / f"models--{repo.replace('/', '--')}"
        ref_file = repo_dir / "refs" / rev
        if not ref_file.is_file():
            return None
        commit = ref_file.read_text(encoding="utf-8").strip()
        if not commit:
            return None
        snapshot = repo_dir / "snapshots" / commit
        if not snapshot.is_dir():
            return None

        if resolved_variant == "tiny":
            need = indra_models.TINY_FILES
        else:
            need = (
                *indra_models.FILES[:2],
                "meta.json",
                *(indra_models.MATH_FILES if use_math else ()),
            )
        if all((snapshot / f).exists() for f in need):
            return str(snapshot)
    except Exception:
        return None
    return None


def _is_local_ollama_host(host: str | None) -> bool:
    """Return True when Ollama runs on this machine rather than a remote server."""
    raw = (host or os.environ.get("OLLAMA_HOST") or "").strip()
    if not raw:
        return True
    if "://" not in raw:
        raw = f"http://{raw}"
    from urllib.parse import urlparse

    hostname = (urlparse(raw).hostname or "").lower()
    return hostname in ("", "localhost", "127.0.0.1", "::1", "0.0.0.0")


def _parse_param_size_mb(param_size: str) -> int | None:
    """Estimate Q4 model + vision projector RAM (MB) from Ollama parameter_size like '7.6B'."""
    text = param_size.strip().upper()
    if not text:
        return None
    try:
        if text.endswith("B"):
            return max(500, int(float(text[:-1]) * 900) + 800)
        if text.endswith("M"):
            return max(500, int(float(text[:-1]) * 0.9) + 500)
    except ValueError:
        return None
    return None


def _estimate_local_model_bytes(
    model_name: str, parameter_size: str | None = None
) -> int:
    """Estimate RAM/VRAM footprint in bytes for any local model (known or custom-pulled)."""
    mb = LOCAL_MODEL_MEMORY_MB.get(model_name) or LOCAL_MODEL_MEMORY_MB.get(
        model_name.split(":")[0]
    )
    if mb is None and parameter_size:
        mb = _parse_param_size_mb(parameter_size)
    if mb is None:
        mb = 4000
    return mb * 1024 * 1024


def _shutdown_indra_reader(reader) -> None:
    """Shut down OrtOCR's internal ThreadPoolExecutor so worker threads don't linger."""
    if reader is None:
        return
    pool = getattr(getattr(reader, "ocr", None), "pool", None)
    shutdown = getattr(pool, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown(wait=True)
        except Exception:
            pass


def _close_ollama_sync_client(client) -> None:
    if client is None:
        return
    http_client = getattr(client, "__dict__", {}).get("_client")
    close = getattr(http_client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


async def _close_ollama_async_client(client) -> None:
    if client is None:
        return
    http_client = getattr(client, "__dict__", {}).get("_client")
    aclose = getattr(http_client, "aclose", None)
    if callable(aclose):
        try:
            await aclose()
        except Exception:
            pass


class _SessionContext:
    """Async context manager that reuses one HTTP client per convert_pdf() call."""

    __slots__ = ("_llm", "_client", "_var", "_token")

    def __init__(self, llm: LLM):
        self._llm = llm
        self._client = None
        self._var = None
        self._token = None

    async def __aenter__(self):
        llm = self._llm
        llm._ensure_initialized()
        if llm.provider in ("indra", "paddle"):
            return None

        if llm.provider in ("openai", "gemini", "ollama"):
            self._client = llm._new_client()
        elif llm.provider == "mistral":
            import httpx

            self._client = httpx.AsyncClient(timeout=240.0)

        if self._client is not None:
            self._var = llm._get_session_var()
            self._token = self._var.set(self._client)
        return self._client

    async def __aexit__(self, *exc):
        llm = self._llm
        client = self._client
        var = self._var
        token = self._token
        self._client = None
        self._var = None
        self._token = None
        try:
            if var is not None and token is not None:
                var.reset(token)
        finally:
            if client is not None:
                if llm.provider == "openai":
                    await client.close()
                elif llm.provider == "gemini":
                    if hasattr(client.aio, "aclose"):
                        await client.aio.aclose()
                    if hasattr(client, "close"):
                        client.close()
                elif llm.provider == "ollama":
                    await _close_ollama_async_client(client)
                elif llm.provider == "mistral":
                    await client.aclose()


class UnsupportedModelError(Exception):
    pass


class LLMError(Exception):
    pass


class _FinalError(LLMError):
    """An answer that sending the page again can't change, such as a refusal."""


class LLM:
    _IMAGE_ANALYSIS_PROMPT = None
    _MD_PROMPT_TEMPLATE = None
    _TEMPLATE_LOCK = Lock()

    @classmethod
    def _load_templates(cls) -> None:
        if (
            cls._IMAGE_ANALYSIS_PROMPT is not None
            and cls._MD_PROMPT_TEMPLATE is not None
        ):
            return
        with cls._TEMPLATE_LOCK:
            if (
                cls._IMAGE_ANALYSIS_PROMPT is not None
                and cls._MD_PROMPT_TEMPLATE is not None
            ):
                return
            try:
                from importlib.resources import files
                from jinja2 import Template

                pkg = files("vision_parse")
                cls._IMAGE_ANALYSIS_PROMPT = Template(
                    pkg.joinpath("image_analysis.j2").read_text()
                )
                cls._MD_PROMPT_TEMPLATE = Template(
                    pkg.joinpath("markdown_prompt.j2").read_text()
                )
            except Exception as e:
                raise FileNotFoundError(f"Failed to load prompt files: {str(e)}")

    # Accessors for lazily compiled Jinja2 templates
    @property
    def _image_analysis_prompt(self):
        if self._IMAGE_ANALYSIS_PROMPT is None:
            self._load_templates()
        return self._IMAGE_ANALYSIS_PROMPT

    @property
    def _md_prompt_template(self):
        if self._MD_PROMPT_TEMPLATE is None:
            self._load_templates()
        return self._MD_PROMPT_TEMPLATE

    def __init__(
        self,
        model_name: str,
        api_key: str | None,
        temperature: float,
        top_p: float,
        ollama_config: dict | None,
        openai_config: dict | None,
        gemini_config: dict | None,
        image_mode: str | None,
        custom_prompt: str | None,
        detailed_extraction: bool,
        **kwargs,
    ):
        if not isinstance(model_name, str):
            raise TypeError("`model_name` must be text, such as 'indra-tiny'")
        if image_mode not in (None, "url", "base64"):
            raise ValueError("`image_mode` must be 'url', 'base64' or None")
        self.model_name = model_name
        # Ollama adds a tag to the name, such as "glm-ocr:latest"
        self.ocr_prompt = OCR_PROMPTS.get(model_name.split(":")[0])
        self.ocr_retry_prompt = OCR_RETRY_PROMPTS.get(model_name.split(":")[0])
        self.api_key = api_key
        self.ollama_config = ollama_config or {}
        self.openai_config = openai_config or {}
        self.gemini_config = gemini_config or {}
        self.temperature = temperature
        self.top_p = top_p
        self.image_mode = image_mode
        self.custom_prompt = custom_prompt
        self.detailed_extraction = detailed_extraction
        self.kwargs = kwargs

        self.is_azure = bool(
            self.openai_config.get("AZURE_OPENAI_API_KEY")
            or self.openai_config.get("AZURE_ENDPOINT_URL")
        )

        if self.ocr_prompt is not None and (custom_prompt or detailed_extraction):
            _get_logger().warning(
                "%s ignores `custom_prompt` and `detailed_extraction`", model_name
            )

        self.provider = self._get_provider_name(model_name)
        # Google deprecated temperature and top_p for these Gemini models and ignores them
        self._takes_sampling = self.provider != "gemini"
        if self.provider == "openai" and model_name.startswith("gpt-6"):
            # GPT-6 models accept temperature and top_p only with reasoning off
            self.kwargs = {"reasoning_effort": "none", **kwargs}
            self._takes_sampling = self.kwargs["reasoning_effort"] == "none"

        # Lazy runtime state
        self._initialized = False
        self._init_lock = Lock()
        self._indra_lock = Lock()
        self._paddle_lock = Lock()
        self._indra_reader = None
        self._indra_workers: list = []
        self._indra_slots: list = []
        self._paddle_reader = None
        self._genai = None
        self.client = None
        self._new_client = None
        self._default_prompt: str | None = None
        self._analysis_prompt_str: str | None = None
        self._session_var = None
        self._ollama_param_size: str | None = None
        self._ollama_base_url: str | None = None

        self._validate_config()

    def _get_session_var(self):
        if self._session_var is None:
            with self._init_lock:
                if self._session_var is None:
                    from contextvars import ContextVar

                    self._session_var = ContextVar(
                        f"vision_parse_client_{id(self)}", default=None
                    )
        return self._session_var

    def _current_session_client(self):
        if self._session_var is None:
            return None
        return self._session_var.get()

    def _validate_config(self) -> None:
        """Fast validation in __init__ without importing heavy SDKs or loading models."""
        if self.provider == "ollama":
            # Ollama takes "10m" as text, but refuses a number of seconds as text.
            # On low-RAM PCs, avoid pinning multi-GB local models in RAM forever (-1)
            # unless the user explicitly asked for it.
            if "OLLAMA_KEEP_ALIVE" in self.ollama_config:
                self.keep_alive = self.ollama_config["OLLAMA_KEEP_ALIVE"]
            else:
                avail = get_available_memory_bytes()
                model_bytes = _estimate_local_model_bytes(self.model_name)
                if (
                    avail is not None
                    and _is_local_ollama_host(self.ollama_config.get("OLLAMA_HOST"))
                    and avail < int(model_bytes * 2.5)
                ):
                    self.keep_alive = "5m"
                else:
                    self.keep_alive = -1
            if _is_int_string(str(self.keep_alive)):
                self.keep_alive = int(self.keep_alive)

        elif self.provider == "openai":
            _require_package(
                "openai",
                "OpenAI is not installed. Please install it using pip install 'vision-parse[openai]'.",
            )
            if self.is_azure:
                azure_subscription_key = (
                    self.openai_config.get("AZURE_OPENAI_API_KEY")
                    or self.api_key
                    or os.getenv("AZURE_OPENAI_API_KEY")
                )
                azure_endpoint_url = self.openai_config.get("AZURE_ENDPOINT_URL")
                if not azure_endpoint_url or not azure_subscription_key:
                    raise LLMError(
                        "Set `AZURE_ENDPOINT_URL` and `AZURE_OPENAI_API_KEY` environment variables in `openai_config` parameter"
                    )
                if self.openai_config.get("AZURE_DEPLOYMENT_NAME"):
                    self.model_name = self.openai_config.get("AZURE_DEPLOYMENT_NAME")

        elif self.provider == "gemini":
            _require_package(
                "google.genai",
                "Gemini is not installed. Please install it using pip install 'vision-parse[gemini]'.",
            )

        elif self.provider == "mistral":
            self.api_key = self.api_key or os.getenv("MISTRAL_API_KEY")
            if not self.api_key:
                raise LLMError("Set `api_key` or the MISTRAL_API_KEY variable")

        elif self.provider == "indra":
            _require_package(
                "indra_ocr",
                "Indra OCR is not installed. Please install it using pip install indra-ocr (needs Python 3.10 to 3.14, or up to 3.13 on Intel Macs), or choose another `model_name`.",
            )
            if self.ollama_config or self.openai_config or self.gemini_config:
                _get_logger().warning(
                    "%s ignores the Ollama, OpenAI and Gemini settings. Set `model_name` to use another model",
                    self.model_name,
                )

        elif self.provider == "paddle":
            _require_package(
                "paddleocr",
                "PaddleOCR is not installed. Please install it using pip install 'vision-parse[paddle]'.",
            )

    def _ensure_initialized(self) -> None:
        """Lazily initialize the provider SDK, client factory, or local OCR model."""
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            self._init_llm()
            self._initialized = True

    def _init_llm(self) -> None:
        """Prepare `_new_client` or load the local OCR engine on first use."""
        if self.provider == "ollama":
            import ollama

            # Without a host, the client uses the OLLAMA_HOST variable, then localhost
            options = {
                "host": self.ollama_config.get("OLLAMA_HOST"),
                "timeout": self.ollama_config.get("OLLAMA_REQUEST_TIMEOUT", 240.0),
                "trust_env": False,
            }
            self.client = ollama.Client(**options)
            self._new_client = partial(ollama.AsyncClient, **options)

            try:
                self._pull_if_missing(ollama)
            except Exception as e:
                _close_ollama_sync_client(self.client)
                self.client = None
                if isinstance(e, ConnectionError):
                    raise LLMError(
                        f"Ollama did not answer, so {self.model_name} can't be used: {str(e)}"
                    )
                raise LLMError(
                    f"Unable to download {self.model_name} from Ollama: {str(e)}"
                )

            if _is_local_ollama_host(options["host"]):
                avail = get_available_memory_bytes()
                model_bytes = _estimate_local_model_bytes(
                    self.model_name, self._ollama_param_size
                )
                if (
                    "OLLAMA_KEEP_ALIVE" not in self.ollama_config
                    and avail is not None
                    and avail < int(model_bytes * 2.5)
                ):
                    self.keep_alive = "5m"
                if avail is not None and avail < model_bytes:
                    _get_logger().warning(
                        "%s needs roughly %.1f GB of memory, which may exceed available RAM (%.1f GB). "
                        "Consider a lighter model such as 'indra-tiny' or 'qwen3.5:2b-q4_K_M', "
                        "lower DPI, or PDFPageConfig(image_format='jpeg').",
                        self.model_name,
                        model_bytes / (1024**3),
                        avail / (1024**3),
                    )

        elif self.provider == "openai":
            if self.is_azure:
                try:
                    import openai
                    from openai import AsyncAzureOpenAI
                except ImportError:
                    raise ImportError(
                        "OpenAI is not installed. Please install it using pip install 'vision-parse[openai]'."
                    )

                try:
                    azure_subscription_key = (
                        self.openai_config.get("AZURE_OPENAI_API_KEY")
                        or self.api_key
                        or os.getenv("AZURE_OPENAI_API_KEY")
                    )
                    azure_endpoint_url = self.openai_config.get("AZURE_ENDPOINT_URL")

                    if not azure_endpoint_url or not azure_subscription_key:
                        raise LLMError(
                            "Set `AZURE_ENDPOINT_URL` and `AZURE_OPENAI_API_KEY` environment variables in `openai_config` parameter"
                        )

                    # Azure refuses `reasoning_effort`, which GPT-6 models are sent,
                    # on versions before 2024-12-01-preview
                    api_version = self.openai_config.get(
                        "AZURE_OPENAI_API_VERSION", "2025-04-01-preview"
                    )

                    self._new_client = partial(
                        AsyncAzureOpenAI,
                        azure_endpoint=azure_endpoint_url,
                        api_key=azure_subscription_key,
                        api_version=api_version,
                        max_retries=self.openai_config.get("OPENAI_MAX_RETRIES", 3),
                        timeout=self.openai_config.get("OPENAI_TIMEOUT", 240.0),
                    )
                except openai.OpenAIError as e:
                    raise LLMError(
                        f"Unable to initialize Azure OpenAI client: {str(e)}"
                    )
            else:
                try:
                    import openai
                except ImportError:
                    raise ImportError(
                        "OpenAI is not installed. Please install it using pip install 'vision-parse[openai]'."
                    )
                try:
                    self._new_client = partial(
                        openai.AsyncOpenAI,
                        api_key=self.api_key,
                        base_url=self.openai_config.get("OPENAI_BASE_URL", None),
                        max_retries=self.openai_config.get("OPENAI_MAX_RETRIES", 3),
                        timeout=self.openai_config.get("OPENAI_TIMEOUT", 240.0),
                        default_headers=self.openai_config.get(
                            "OPENAI_DEFAULT_HEADERS", None
                        ),
                    )
                except openai.OpenAIError as e:
                    raise LLMError(f"Unable to initialize OpenAI client: {str(e)}")

        elif self.provider == "gemini":
            try:
                from google import genai
            except ImportError:
                raise ImportError(
                    "Gemini is not installed. Please install it using pip install 'vision-parse[gemini]'."
                )

            try:
                self._genai = genai
                options = genai.types.HttpOptions.model_validate(
                    self.gemini_config.get("http_options") or {}
                )
                if options.timeout is None:
                    # google-genai would wait forever for an answer
                    options = options.model_copy(update={"timeout": 240_000})
                self._new_client = partial(
                    genai.Client,
                    **{
                        "api_key": self.api_key,
                        **self.gemini_config,
                        "http_options": options,
                    },
                )
            except Exception as e:
                raise LLMError(f"Unable to initialize Gemini client: {str(e)}")

        elif self.provider == "mistral":
            return

        elif self.provider == "indra":
            reader = self._load_indra_reader()
            self._indra_reader = reader
            self._indra_slots = [(reader, self._indra_lock)]

        elif self.provider == "paddle":
            try:
                from paddleocr import PaddleOCRVL
            except ImportError:
                raise ImportError(
                    "PaddleOCR is not installed. Please install it using pip install 'vision-parse[paddle]'."
                )
            import warnings
            import ollama

            # It says this about its own settings, not the user's
            warnings.filterwarnings(
                "ignore", message="'llama-cpp-server' does not support"
            )
            self.client = ollama.Client(
                host=self.ollama_config.get("OLLAMA_HOST"), trust_env=False
            )
            try:
                self._pull_if_missing(ollama)
                self._ollama_base_url = str(self.client._client.base_url)
                avail = get_available_memory_bytes()
                paddle_bytes = _estimate_local_model_bytes(self.model_name)
                if (
                    avail is not None
                    and _is_local_ollama_host(self.ollama_config.get("OLLAMA_HOST"))
                    and avail < paddle_bytes
                ):
                    _get_logger().warning(
                        "%s uses roughly %.1f GB across PaddleOCR and Ollama, which may exceed available RAM (%.1f GB).",
                        self.model_name,
                        paddle_bytes / (1024**3),
                        avail / (1024**3),
                    )
                # PaddleOCR finds the parts of a page itself, and Ollama reads each one
                self._paddle_reader = PaddleOCRVL(
                    **{
                        "engine": "onnxruntime",
                        "engine_config": {"log_severity_level": 3},
                        "device": "cpu",
                        "vl_rec_backend": "llama-cpp-server",
                        "vl_rec_server_url": f"{self._ollama_base_url}/v1",
                        "vl_rec_api_model_name": self.model_name,
                        # By default it leaves out footnotes, headers and footers
                        "markdown_ignore_labels": [],
                        **self.kwargs,
                    }
                )
            except Exception as e:
                _close_ollama_sync_client(self.client)
                self.client = None
                raise LLMError(f"Unable to load {self.model_name}: {str(e)}")

    def _load_indra_reader(self, threads: int | None = None):
        """Load one Indra OCR reader, resolving a cached HF snapshot without huggingface_hub."""
        try:
            import indra_ocr
        except ImportError:
            raise ImportError(
                "Indra OCR is not installed. Please install it using pip install indra-ocr (needs Python 3.10 to 3.14, or up to 3.13 on Intel Macs), or choose another `model_name`."
            )

        variant = "tiny" if self.model_name == "indra-tiny" else "default"
        load_kwargs = {"furniture": True, **self.kwargs}
        if threads is not None and "threads" not in self.kwargs:
            load_kwargs["threads"] = threads

        cached_path = _resolve_indra_model_dir(indra_ocr, variant, load_kwargs)
        if cached_path is not None:
            load_kwargs["path"] = cached_path

        try:
            return indra_ocr.load(variant=variant, **load_kwargs)
        except Exception as e:
            raise LLMError(f"Unable to load {self.model_name}: {str(e)}")

    def _cap_ollama_workers(self, requested: int) -> int:
        """Bound parallel local Ollama requests so big models don't exhaust RAM/VRAM."""
        if requested <= 1 or self.provider != "ollama":
            return requested
        if not _is_local_ollama_host(self.ollama_config.get("OLLAMA_HOST")):
            return requested
        avail = get_available_memory_bytes()
        if avail is None:
            return requested
        model_bytes = _estimate_local_model_bytes(
            self.model_name, self._ollama_param_size
        )
        # Reserve OS + Python rendering headroom, plus ~1.5 GB KV cache/activations per extra parallel slot
        headroom = avail - model_bytes - (1024 * 1024 * 1024)
        max_slots = 1 if headroom <= 0 else 1 + int(headroom // (1536 * 1024 * 1024))
        capped = min(requested, max_slots)
        if capped < requested:
            _get_logger().warning(
                "Limiting local Ollama concurrency for %s from %d to %d based on available memory",
                self.model_name,
                requested,
                capped,
            )
        return capped

    def _cap_indra_workers(self, requested: int) -> int:
        """Bound parallel Indra readers so low-RAM PCs and containers never OOM."""
        if requested <= 1:
            return 1
        avail = get_available_memory_bytes()
        if avail is None:
            return requested
        reserve = 512 * 1024 * 1024
        per_worker = (
            400 * 1024 * 1024
            if self.model_name == "indra-tiny"
            else 1_200 * 1024 * 1024
        )
        max_by_ram = max(1, (avail - reserve) // per_worker)
        capped = min(requested, max_by_ram)
        if capped < requested:
            _get_logger().warning(
                "Limiting %s parallel workers from %d to %d based on available memory",
                self.model_name,
                requested,
                capped,
            )
        return capped

    def _get_indra_slots(self, count: int) -> list:
        """Return up to `count` `(reader, lock)` pairs so shared parsers stay thread-safe."""
        count = self._cap_indra_workers(count)
        if count <= 1:
            self._ensure_initialized()
            if not self._indra_slots and self._indra_reader is not None:
                self._indra_slots = [(self._indra_reader, self._indra_lock)]
            return list(self._indra_slots[:1])

        try:
            import indra_ocr
        except ImportError:
            raise ImportError(
                "Indra OCR is not installed. Please install it using pip install indra-ocr (needs Python 3.10 to 3.14, or up to 3.13 on Intel Macs), or choose another `model_name`."
            )

        # In mocked tests, keep a single reader so call assertions stay exact
        if not isinstance(getattr(indra_ocr, "__file__", None), str):
            self._ensure_initialized()
            if not self._indra_slots and self._indra_reader is not None:
                self._indra_slots = [(self._indra_reader, self._indra_lock)]
            return list(self._indra_slots[:1])

        with self._init_lock:
            if not self._indra_slots and self._indra_reader is not None:
                self._indra_slots = [(self._indra_reader, self._indra_lock)]

            needed = count - len(self._indra_slots)
            if needed > 0:
                # Ensure the model files are downloaded once before creating workers
                if not self._indra_slots:
                    first = self._load_indra_reader(threads=1)
                    self._indra_slots.append((first, self._indra_lock))
                    self._indra_reader = first
                    self._initialized = True
                    needed -= 1

                if needed > 0:
                    from concurrent.futures import ThreadPoolExecutor

                    if needed == 1:
                        self._indra_slots.append(
                            (self._load_indra_reader(threads=1), Lock())
                        )
                    else:
                        new_readers = []
                        first_err = None
                        with ThreadPoolExecutor(max_workers=needed) as pool:
                            futs = [
                                pool.submit(self._load_indra_reader, 1)
                                for _ in range(needed)
                            ]
                            for fut in futs:
                                try:
                                    new_readers.append(fut.result())
                                except Exception as exc:
                                    if first_err is None:
                                        first_err = exc
                        if first_err is not None:
                            for reader in new_readers:
                                _shutdown_indra_reader(reader)
                            raise first_err
                        for reader in new_readers:
                            self._indra_slots.append((reader, Lock()))

            self._indra_workers = [reader for reader, _ in self._indra_slots]
            return list(self._indra_slots[:count])

    def _get_indra_workers(self, count: int) -> list:
        """Return up to `count` independent Indra readers."""
        return [reader for reader, _ in self._get_indra_slots(count)]

    def session(self) -> _SessionContext:
        """Reuse one async HTTP client and connection pool across all pages of a PDF."""
        return _SessionContext(self)

    def close(self, unload_model: bool = False) -> None:
        """Release loaded local OCR models and close open sync HTTP clients."""
        had_models = False
        slots_to_close = []
        with self._init_lock:
            seen = set()
            for reader, lock in self._indra_slots:
                if reader is not None and id(reader) not in seen:
                    seen.add(id(reader))
                    slots_to_close.append((reader, lock))
            if self._indra_reader is not None and id(self._indra_reader) not in seen:
                slots_to_close.append((self._indra_reader, self._indra_lock))
            self._indra_reader = None
            self._indra_workers.clear()
            self._indra_slots.clear()

            with self._paddle_lock:
                if self._paddle_reader is not None:
                    had_models = True
                self._paddle_reader = None

            if self.client is not None:
                if unload_model and self.provider in ("ollama", "paddle"):
                    try:
                        self.client.chat(
                            model=self.model_name, messages=[], keep_alive=0
                        )
                    except Exception:
                        pass
                _close_ollama_sync_client(self.client)
                self.client = None

            self._new_client = None
            self._initialized = False

        for reader, lock in slots_to_close:
            had_models = True
            with lock:
                _shutdown_indra_reader(reader)

        if had_models:
            release_process_memory()

    def unload(self) -> None:
        """Release all models (including unloading from Ollama if active) and close clients."""
        self.close(unload_model=True)

    def _pull_if_missing(self, ollama) -> None:
        """Download the model if the Ollama server does not have it yet."""
        try:
            info = self.client.show(self.model_name)
            details = (
                info.get("details")
                if hasattr(info, "get")
                else getattr(info, "details", None)
            )
            if details is not None:
                param_size = (
                    details.get("parameter_size")
                    if hasattr(details, "get")
                    else getattr(details, "parameter_size", None)
                )
                if isinstance(param_size, str):
                    self._ollama_param_size = param_size
            return
        except ollama.ResponseError as e:
            if e.status_code != 404:
                return

        import tqdm as _tqdm

        source = OLLAMA_SOURCES.get(self.model_name, self.model_name)
        current_digest, bars = "", {}
        for progress in self.client.pull(source, stream=True):
            digest = progress.get("digest", "")
            if digest != current_digest and current_digest in bars:
                bars[current_digest].close()

            if not digest:
                _get_logger().info(progress.get("status"))
                continue

            if digest not in bars and (total := progress.get("total")):
                bars[digest] = _tqdm.tqdm(
                    total=total,
                    desc=f"pulling {digest[7:19]}",
                    unit="B",
                    unit_scale=True,
                )

            if completed := progress.get("completed"):
                bars[digest].update(completed - bars[digest].n)

            current_digest = digest

        if source != self.model_name:
            # Ollama's own default for num_ctx is 4096 on small GPUs, which cuts big tables
            self.client.create(
                model=self.model_name, from_=source, parameters={"num_ctx": 8192}
            )

    def _get_provider_name(self, model_name: str) -> str:
        """Get the provider name for a given model name."""
        try:
            return SUPPORTED_MODELS[model_name]
        except KeyError:
            try:
                dynamic_models = discover_ollama_vision_models(
                    self.ollama_config.get("OLLAMA_HOST")
                )
            except ConnectionError as e:
                # The name may be a model pulled into Ollama: without Ollama, that can't be told
                built_in = ", ".join(
                    f"'{model}' from {provider}"
                    for model, provider in SUPPORTED_MODELS.items()
                )
                raise UnsupportedModelError(
                    f"Model '{model_name}' is not a built-in model, and Ollama did not answer, "
                    f"so the models pulled there could not be checked ({str(e)}). "
                    f"If it is an Ollama model, start Ollama and try again. "
                    f"Built-in models are: {built_in}"
                ) from None
            # Ollama lists a model pulled without a tag as "name:latest"
            for name in (model_name, f"{model_name}:latest"):
                if name in dynamic_models:
                    return dynamic_models[name]

            all_models = {**SUPPORTED_MODELS, **dynamic_models}
            supported_models = ", ".join(
                f"'{model}' from {provider}" for model, provider in all_models.items()
            )
            raise UnsupportedModelError(
                f"Model '{model_name}' is not supported. "
                f"Supported models are: {supported_models}"
            )

    def _get_default_prompt(self) -> str:
        if self._default_prompt is None:
            self._default_prompt = self._md_prompt_template.render(
                extracted_text="",
                tables_detected="Yes",
                latex_equations_detected="No",
                confidence_score_text=0.0,
                custom_prompt=self.custom_prompt,
            )
        return self._default_prompt

    def _get_analysis_prompt(self) -> str:
        if self._analysis_prompt_str is None:
            self._analysis_prompt_str = self._image_analysis_prompt.render()
        return self._analysis_prompt_str

    def _sampling(self, structured: bool) -> dict:
        """Give `temperature` and `top_p`, or nothing for a model that refuses or ignores them."""
        if not self._takes_sampling:
            return {}
        if structured:
            return {"temperature": 0.0, "top_p": 0.4}
        return {"temperature": self.temperature, "top_p": self.top_p}

    async def _get_response(
        self, base64_encoded: str, prompt: str, structured: bool = False
    ):
        if self.provider == "ollama":
            return await self._ollama(base64_encoded, prompt, structured)
        elif self.provider == "openai":
            return await self._openai(base64_encoded, prompt, structured)
        elif self.provider == "gemini":
            return await self._gemini(base64_encoded, prompt, structured)
        elif self.provider == "mistral":
            return await self._mistral(base64_encoded)
        elif self.provider == "indra":
            return self._indra(base64_encoded)
        elif self.provider == "paddle":
            return self._paddle(base64_encoded)

    def _postprocess_markdown(
        self,
        markdown_content: str,
        page_image,
        page_number: int,
        picture_boxes=None,
    ) -> str:
        markdown_content = self._widen_table_headers(markdown_content)
        markdown_content = self._mark_bullets(markdown_content)

        if self.image_mode is not None:
            markdown_content += self._picture_links(
                page_image, page_number, picture_boxes
            )
        return markdown_content

    def _prepare_pictures(self, page_image, page_number: int, picture_boxes):
        """Crop pictures before slow API/Ollama calls so the full 45 MB page bitmap can be freed."""
        if self.image_mode is None or page_image is None:
            return None
        try:
            crops = ImageData.crop_images(page_image, page_number, boxes=picture_boxes)
            if self.image_mode == "base64":
                return (
                    "links",
                    self._format_picture_links(
                        ImageData.encode_crops(crops, "base64", page_number)
                    ),
                )
            return ("crops", crops)
        except ImageExtractionError as e:
            _get_logger().warning(
                "No pictures taken from page %d: %s", page_number + 1, e
            )
            return ("links", "")

    def _finalize_prepared_pictures(self, prepared, page_number: int) -> str:
        if prepared is None:
            return ""
        kind, payload = prepared
        if kind == "links":
            return payload
        try:
            return self._format_picture_links(
                ImageData.encode_crops(payload, self.image_mode, page_number)
            )
        except ImageExtractionError as e:
            _get_logger().warning(
                "No pictures taken from page %d: %s", page_number + 1, e
            )
            return ""

    @staticmethod
    def _format_picture_links(images) -> str:
        import re
        from urllib.parse import quote

        def address(path: str) -> str:
            # A space or a bracket in the folder's name would end the link early
            return re.sub(
                r"[^\w./:~-]",
                lambda mark: quote(mark.group()),
                path.replace(os.sep, "/"),
            )

        return "".join(
            f"\n\n![{os.path.basename(image.image_url)}]"
            f"({image.base64_encoded or address(image.image_url)})"
            for image in images
        )

    async def _generate_markdown_core(
        self,
        base64_encoded: str,
        page_number: int,
    ) -> str:
        self._ensure_initialized()
        PAGE_NAME.set(f"page {page_number + 1}")
        markdown_content = None
        prompt = self.ocr_prompt
        ocr_only = prompt is not None
        if not ocr_only:
            prompt = self._get_default_prompt()

        if self.detailed_extraction and not ocr_only:
            try:
                response = await self._get_response(
                    base64_encoded,
                    self._get_analysis_prompt(),
                    structured=True,
                )

                image_desc_cls = _get_image_description()
                json_response = image_desc_cls.model_validate_json(response)

                if json_response.text_detected.strip() == "No":
                    markdown_content = ""
                elif (
                    self.provider == "ollama"
                    and self.custom_prompt is None
                    and float(json_response.confidence_score_text) > 0.6
                    and json_response.tables_detected.strip() == "No"
                    and json_response.latex_equations_detected.strip() == "No"
                ):
                    markdown_content = self._strip_code_fence(
                        json_response.extracted_text
                    )
                else:
                    prompt = self._md_prompt_template.render(
                        extracted_text=json_response.extracted_text,
                        tables_detected=json_response.tables_detected,
                        latex_equations_detected=json_response.latex_equations_detected,
                        confidence_score_text=float(
                            json_response.confidence_score_text
                        ),
                        custom_prompt=self.custom_prompt,
                    )

            except Exception as error:
                if _no_answer(error):
                    # It was sent again already, and the simple request would end the same way
                    raise
                _get_logger().warning(
                    "Detailed extraction failed on page %d. Falling back to simple extraction.",
                    page_number + 1,
                )

        if markdown_content is None:
            markdown_content = await self._get_response(
                base64_encoded, prompt, structured=False
            )

        markdown_content = self._drop_model_pictures(markdown_content)
        markdown_content = self._widen_table_headers(markdown_content)
        return self._mark_bullets(markdown_content)

    async def generate_markdown(
        self,
        base64_encoded: str,
        page_image,
        page_number: int,
        picture_boxes=None,
    ):
        """Generate markdown formatted text from a base64-encoded image using appropriate model provider."""
        prepared = self._prepare_pictures(page_image, page_number, picture_boxes)
        page_image = None
        picture_boxes = None

        markdown_content = await self._generate_markdown_core(
            base64_encoded, page_number
        )
        return markdown_content + self._finalize_prepared_pictures(
            prepared, page_number
        )

    def _picture_links(
        self,
        page_image,
        page_number: int,
        picture_boxes,
    ) -> str:
        """Cut the pictures out of a page and return the markdown links to them."""
        try:
            images = ImageData.extract_images(
                page_image, self.image_mode, page_number, boxes=picture_boxes
            )
        except ImageExtractionError as e:
            _get_logger().warning(
                "No pictures taken from page %d: %s", page_number + 1, e
            )
            return ""

        return self._format_picture_links(images)

    def _warn_incomplete(self, reason) -> None:
        _get_logger().warning(
            "%s stopped before the end of %s (%s), so its text is incomplete.",
            self.model_name,
            PAGE_NAME.get(),
            reason,
        )

    @staticmethod
    def _drop_model_pictures(text: str) -> str:
        """Remove the picture links and `<img>` tags a model wrote in its answer.

        A model can't know where a picture is kept, so an address it writes is made up,
        at times on another site. The real pictures are added afterwards. Pictures with
        a `data:` address and text in code marks are kept, and a link that the page itself
        prints is kept as text. This tidies what models usually write and is not a full
        clean-up of text from a PDF made to mislead.
        """
        if "![" not in text and "<img" not in text.lower():
            return text
        patterns = _get_patterns()
        code = []
        printed = "".join(PRINTED_TEXT.get().split())

        def hide(match) -> str:
            code.append(match.group(0))
            return f"\x00{len(code) - 1}\x00"

        def unless_data(match) -> str:
            whole = match.group(0)
            address = match.group(1).lstrip(" <").lower()
            if address.startswith("data:") and "![" not in whole[2:]:
                return whole
            link = whole.rstrip("\n")
            # A backtick or an HTML bracket of its own could still be read as markup,
            # and \x00 marks code that was set aside
            plain = not any(mark in link for mark in "`<>\x00")
            if printed and plain and "".join(link.split()) in printed:
                # With each mark escaped the printed link is shown as text and loads
                # nothing. Code marks round it could be undone by a backtick before it.
                escaped = patterns["link_mark"].sub(r"\\\g<0>", link)
                return escaped + whole[len(link) :]
            return ""

        text = patterns["code"].sub(hide, text.replace("\x00", ""))
        text = patterns["model_img"].sub(unless_data, text)
        text = patterns["html_img"].sub("", text)
        return patterns["kept_code"].sub(lambda m: code[int(m.group(1))], text)

    @staticmethod
    def _mark_bullets(text: str) -> str:
        """Turn printed bullets into markdown lists, which otherwise run together."""
        if "•" not in text and "◦" not in text:
            return text
        patterns = _get_patterns()
        text = patterns["bullet"].sub(r"\1- ", text)
        # Three spaces put these under both "- " and "1. "
        return patterns["sub_bullet"].sub("   - ", text)

    @staticmethod
    def _widen_table_headers(text: str) -> str:
        """Give each table header as many columns as the widest row, as viewers hide the cells beyond it."""
        if "|" not in text:
            return text
        patterns = _get_patterns()
        pipe = patterns["pipe"]

        def widen(table) -> str:
            rows = table.group().split("\n")
            widths = [len(pipe.findall(row)) - 1 for row in rows]
            max_width = max(widths)
            rows[0] += "  |" * (max_width - widths[0])
            rows[1] += "---|" * (max_width - widths[1])
            return "\n".join(rows)

        return patterns["table"].sub(widen, text)

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        """Remove the code fence that some models put around the whole answer."""
        if "```" not in text:
            return text
        patterns = _get_patterns()
        whole = patterns["whole_fence"].fullmatch(text)
        # Other fences inside belong to the page, so only a "markdown" fence can go round them.
        # A closing fence names no language, so one that does starts a second block.
        if whole:
            inner_fences = patterns["inner_fence"].findall(whole.group(2))
            if not inner_fences or (
                whole.group(1)
                and len(inner_fences) % 2 == 0
                and not any(inner_fences[1::2])
            ):
                return whole.group(2)

        return patterns["md_fence"].sub(r"\1", text)

    @_async_retry(attempts=3, wait_min=4.0, wait_max=10.0)
    async def _ollama(self, base64_encoded: str, prompt: str, structured: bool = False):
        """Process base64-encoded image through Ollama vision models."""
        self._ensure_initialized()
        shared = self._current_session_client()
        client = shared if shared is not None else self._new_client()
        # Ollama's own default is 4096 on small GPUs, which cuts dense pages
        options = {"num_ctx": 8192}
        # An OCR-only model keeps the settings Ollama ships it with (temperature 0).
        # At 0.7, DeepSeek-OCR at times wrote a loop in place of a page it reads at 0.
        if self.ocr_prompt is None:
            options["temperature"] = 0.0 if structured else self.temperature
            options["top_p"] = 0.4 if structured else self.top_p
        options.update(self.kwargs)

        async def ask(prompt: str):
            return await client.chat(
                model=self.model_name,
                format=(
                    _get_image_description().model_json_schema() if structured else None
                ),
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [base64_encoded],
                    }
                ],
                options=options,
                think=False,
                keep_alive=self.keep_alive,
            )

        def read(response) -> str:
            text = response["message"]["content"]
            if self.ocr_prompt is not None:
                # DeepSeek-OCR leaves markers such as <|md_start|>, and \( \) round equations
                patterns = _get_patterns()
                text = patterns["ocr_marker"].sub("", text)
                text = patterns["inline_math"].sub("$", text)
                text = patterns["block_math"].sub("$$", text)
            return text

        try:
            response = await ask(prompt)
            text = read(response)

            if self.ocr_retry_prompt and (
                response.get("done_reason") == "length" or not text.strip()
            ):
                # DeepSeek-OCR repeats itself up to the limit on some pages, mostly scans,
                # and answers some pages that it can read with nothing
                again = await ask(self.ocr_retry_prompt)
                if again.get("done_reason") != "length":
                    response, text = again, read(again)

            if response.get("done_reason") == "length":
                self._warn_incomplete("length")
            elif self.ocr_prompt is not None and not text.strip():
                _get_logger().warning(
                    "%s gave no text for %s. If the page is not empty, try another `dpi` or model.",
                    self.model_name,
                    PAGE_NAME.get(),
                )

            return self._strip_code_fence(text)
        except Exception as e:
            raise LLMError(f"Ollama Model processing failed: {str(e) or repr(e)}")
        finally:
            if shared is None:
                await _close_ollama_async_client(client)

    # The OpenAI SDK sends a failed call again itself (`OPENAI_MAX_RETRIES`), so it is
    # not repeated here: with both, one failing page was sent 12 times
    async def _openai(self, base64_encoded: str, prompt: str, structured: bool = False):
        """Process base64-encoded image through OpenAI vision models."""
        self._ensure_initialized()
        shared = self._current_session_client()
        client = shared if shared is not None else self._new_client()
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{_image_mime(base64_encoded)};base64,{base64_encoded}"
                            },
                        },
                    ],
                }
            ]

            if structured:
                response = await client.beta.chat.completions.parse(
                    model=self.model_name,
                    response_format=_get_image_description(),
                    messages=messages,
                    **self._sampling(structured),
                    **self.kwargs,
                )
                return response.choices[0].message.content

            response = await client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                **self._sampling(structured),
                stream=False,
                **self.kwargs,
            )

            choice = response.choices[0]
            if choice.message.content is None:
                raise _FinalError(choice.message.refusal or choice.finish_reason)
            if choice.finish_reason in ("length", "content_filter"):
                self._warn_incomplete(choice.finish_reason)

            return self._strip_code_fence(choice.message.content)
        except Exception as e:
            raise LLMError(f"OpenAI Model processing failed: {str(e) or repr(e)}")
        finally:
            if shared is None:
                await client.close()

    @_async_retry(attempts=3, wait_min=4.0, wait_max=10.0)
    async def _gemini(self, base64_encoded: str, prompt: str, structured: bool = False):
        """Process base64-encoded image through Gemini vision models."""
        import base64

        self._ensure_initialized()
        shared = self._current_session_client()
        client = shared if shared is not None else self._new_client()
        try:
            image_bytes = base64.b64decode(base64_encoded)

            response = await client.aio.models.generate_content(
                model=self.model_name,
                contents=[
                    self._genai.types.Part.from_bytes(
                        data=image_bytes, mime_type=_image_mime(base64_encoded)
                    ),
                    prompt,
                ],
                config=self._genai.types.GenerateContentConfig(
                    response_mime_type="application/json" if structured else None,
                    response_schema=(_get_image_description() if structured else None),
                    **self._sampling(structured),
                    **self.kwargs,
                ),
            )

            text = response.text  # Reading it prints a warning, so read it once
            reason = response.candidates and response.candidates[0].finish_reason
            finished = reason == self._genai.types.FinishReason.STOP
            if not text and not finished:
                raise _FinalError(f"no text returned, finish reason: {reason}")
            if not finished:
                self._warn_incomplete(reason)

            return self._strip_code_fence(text or "")
        except self._genai.errors.APIError as e:
            raise LLMError(f"Gemini API error: {str(e)}")
        except Exception as e:
            raise LLMError(f"Gemini Model processing failed: {str(e) or repr(e)}")
        finally:
            # Older versions of google-genai have no way to close it
            if shared is None:
                if hasattr(client.aio, "aclose"):
                    await client.aio.aclose()
                if hasattr(client, "close"):
                    client.close()

    @_async_retry(attempts=3, wait_min=4.0, wait_max=10.0)
    async def _mistral(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with Mistral's OCR API, which takes no prompt."""
        import httpx

        shared = self._current_session_client()
        client = shared if shared is not None else httpx.AsyncClient(timeout=240.0)
        try:
            response = await client.post(
                "https://api.mistral.ai/v1/ocr",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model_name,
                    "document": {
                        "type": "image_url",
                        "image_url": f"data:{_image_mime(base64_encoded)};base64,{base64_encoded}",
                    },
                    **self.kwargs,
                },
            )
            if response.is_error:
                error = LLMError(f"{response.status_code} {response.text}")
                error.status_code = response.status_code
                error.response = response
                raise error

            # Each picture leaves a link to a file that was not sent back
            return _get_patterns()["mistral_img"].sub(
                "", response.json()["pages"][0]["markdown"]
            )
        except Exception as e:
            raise LLMError(f"Mistral Model processing failed: {str(e) or repr(e)}")
        finally:
            if shared is None:
                await client.aclose()

    @staticmethod
    def _cut_page(image) -> list:
        """Cut a long page into pieces of at most twice its width, between its lines of text."""
        import numpy as np

        limit = 2 * max(image.shape[1], 500)
        pieces = []
        while len(image) > limit:
            # Cut the lower half of the piece in the middle of its widest gap
            rows = image[limit // 2 : limit].astype(np.int16)
            changes = np.abs(np.diff(rows)).sum(axis=1)
            edges = np.flatnonzero(
                np.diff(changes == changes.min(), prepend=0, append=0)
            )
            starts, ends = edges[::2], edges[1::2]
            widest = (ends - starts).argmax()
            cut = limit // 2 + int(starts[widest] + ends[widest]) // 2
            pieces.append(image[:cut])
            image = image[cut:]
        return [*pieces, image]

    def _run_indra_ocr(self, reader, image) -> str:
        text = reader.ocr(image).markdown or ""
        if len(image) > 3 * image.shape[1]:
            # Indra looks for text on a small copy of the page. The lines of a long
            # receipt or web page can be too small on it, and it then finds next to
            # nothing. Cuts can split a table, so they are only used in that case
            pieces = [reader.ocr(piece).markdown for piece in self._cut_page(image)]
            joined = "\n\n".join(filter(None, pieces))
            if len(joined) > 2 * len(text):
                text = joined
        return text

    def _indra_from_array(self, image, reader=None, slot=None) -> str:
        """Read a 2D grayscale numpy array directly with Indra OCR (no PNG/base64 round-trip)."""
        try:
            if slot is not None:
                slot_reader, slot_lock = slot
                with slot_lock:
                    return self._run_indra_ocr(slot_reader, image)
            if reader is not None:
                return self._run_indra_ocr(reader, image)
            self._ensure_initialized()
            # A reader can't be used by two threads at the same time
            with self._indra_lock:
                return self._run_indra_ocr(self._indra_reader, image)
        except Exception as e:
            raise LLMError(f"Indra Model processing failed: {str(e) or repr(e)}")

    def _indra(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with Indra OCR, which runs in this process."""
        import base64
        import cv2
        import numpy as np

        try:
            png = np.frombuffer(base64.b64decode(base64_encoded), np.uint8)
            image = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
        except Exception as e:
            raise LLMError(f"Indra Model processing failed: {str(e) or repr(e)}")
        return self._indra_from_array(image)

    def _paddle_from_array(self, image) -> str:
        """Read a BGR numpy array directly with PaddleOCR (no PNG/base64 round-trip)."""
        from pathlib import Path
        from tempfile import TemporaryDirectory

        self._ensure_initialized()
        try:
            with self._paddle_lock, TemporaryDirectory() as folder:
                (page,) = self._paddle_reader.predict(image)
                # `page.markdown` has HTML around titles and pictures, but a saved file can go without
                page.save_to_markdown(
                    f"{folder}/page.md", pretty=False, show_formula_number=True
                )
                text = Path(folder, "page.md").read_text(encoding="utf-8")
                blocks = list(page.json["res"]["parsing_res_list"])
                del page

            for block in blocks:
                content = block["block_content"]
                # PaddleOCR makes a paragraph of each line, so put the line breaks back
                text = text.replace(content.replace("\n", "\n\n"), content)

                # On dense forms the model repeats one mark until its limit, which leaves one row
                top, bottom = block["block_bbox"][1::2]
                if (
                    block["block_label"] == "table"
                    and content.count("<tr>") < 2
                    and bottom - top > len(image) / 4
                ):
                    self._warn_incomplete("a table or form was too dense")

            # Each picture leaves a link to a file in that folder
            patterns = _get_patterns()
            text = patterns["paddle_img"].sub("", text)
            # Viewers show "$x$" as an equation, but not "$ x $"
            return patterns["paddle_math"].sub(r"\1$\2$", text)
        except Exception as e:
            raise LLMError(f"PaddleOCR Model processing failed: {str(e) or repr(e)}")

    def _paddle(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with PaddleOCR and the model in Ollama."""
        import base64
        import cv2
        import numpy as np

        try:
            png = np.frombuffer(base64.b64decode(base64_encoded), np.uint8)
            image = cv2.imdecode(png, cv2.IMREAD_COLOR)
        except Exception as e:
            raise LLMError(f"PaddleOCR Model processing failed: {str(e) or repr(e)}")
        return self._paddle_from_array(image)
