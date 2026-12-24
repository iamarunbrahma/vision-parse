from typing import Literal, Dict, Any, List, Tuple, Union
from pydantic import BaseModel
from jinja2 import Template
import cv2
import httpx
import re
import numpy as np
import os
import base64
import warnings
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from tqdm import tqdm
from .utils import ImageData, ImageExtractionError
from tenacity import retry, stop_after_attempt, wait_exponential
from .constants import (
    OCR_PROMPTS,
    OLLAMA_SOURCES,
    SUPPORTED_MODELS,
    discover_ollama_vision_models,
)
import logging

_logger = logging.getLogger(__name__)


class ImageDescription(BaseModel):
    text_detected: Literal["Yes", "No"]
    tables_detected: Literal["Yes", "No"]
    images_detected: Literal["Yes", "No"]
    latex_equations_detected: Literal["Yes", "No"]
    extracted_text: str
    confidence_score_text: float


class UnsupportedModelError(Exception):
    pass


class LLMError(Exception):
    pass


class LLM:
    try:
        from importlib.resources import files

        _IMAGE_ANALYSIS_PROMPT = Template(
            files("vision_parse").joinpath("image_analysis.j2").read_text()
        )
        _MD_PROMPT_TEMPLATE = Template(
            files("vision_parse").joinpath("markdown_prompt.j2").read_text()
        )
    except Exception as e:
        raise FileNotFoundError(f"Failed to load prompt files: {str(e)}")

    # Accessors for class-level Jinja2 templates to keep instance usage consistent
    @property
    def _image_analysis_prompt(self) -> Template:
        return self._IMAGE_ANALYSIS_PROMPT

    @property
    def _md_prompt_template(self) -> Template:
        return self._MD_PROMPT_TEMPLATE

    def __init__(
        self,
        model_name: str,
        api_key: Union[str, None],
        temperature: float,
        top_p: float,
        ollama_config: Union[Dict, None],
        openai_config: Union[Dict, None],
        gemini_config: Union[Dict, None],
        image_mode: Literal["url", "base64", None],
        custom_prompt: Union[str, None],
        detailed_extraction: bool,
        **kwargs: Any,
    ):
        self.model_name = model_name
        # Ollama adds a tag to the name, such as "glm-ocr:latest"
        self.ocr_prompt = OCR_PROMPTS.get(model_name.split(":")[0])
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
            _logger.warning(
                "%s ignores `custom_prompt` and `detailed_extraction`", model_name
            )

        self.provider = self._get_provider_name(model_name)
        if self.provider == "openai" and model_name.startswith("gpt-6"):
            # GPT-6 models accept temperature and top_p only with reasoning off
            self.kwargs = {"reasoning_effort": "none", **kwargs}
        self._init_llm()

    def _init_llm(self) -> None:
        """Prepare `_new_client`, which makes the client for one request.

        A client cannot be kept, as its connections belong to one event loop and
        each PDF is converted in its own.
        """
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

            # Ollama takes "10m" as text, but refuses a number of seconds as text
            self.keep_alive = self.ollama_config.get("OLLAMA_KEEP_ALIVE", -1)
            if re.fullmatch(r"-?\d+", str(self.keep_alive)):
                self.keep_alive = int(self.keep_alive)

            try:
                self._pull_if_missing(ollama)
            except Exception as e:
                raise LLMError(
                    f"Unable to download {self.model_name} from Ollama: {str(e)}"
                )

        elif self.provider == "openai":
            #  support azure openai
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

                    if self.openai_config.get("AZURE_DEPLOYMENT_NAME"):
                        self.model_name = self.openai_config.get(
                            "AZURE_DEPLOYMENT_NAME"
                        )

                    api_version = self.openai_config.get(
                        "AZURE_OPENAI_API_VERSION", "2024-08-01-preview"
                    )

                    # Initialize Azure OpenAI client with key-based authentication
                    self._new_client = partial(
                        AsyncAzureOpenAI,
                        azure_endpoint=azure_endpoint_url,
                        api_key=azure_subscription_key,
                        api_version=api_version,
                    )
                    self._new_client()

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
                    self._new_client()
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
                self._new_client()
            except Exception as e:
                raise LLMError(f"Unable to initialize Gemini client: {str(e)}")

        elif self.provider == "mistral":
            self.api_key = self.api_key or os.getenv("MISTRAL_API_KEY")
            if not self.api_key:
                raise LLMError("Set `api_key` or the MISTRAL_API_KEY variable")

        elif self.provider == "indra":
            try:
                import indra_ocr
            except ImportError:
                raise ImportError(
                    "Indra OCR is not installed. Please install it using pip install indra-ocr (needs Python 3.10 to 3.14), or choose another `model_name`."
                )

            if self.ollama_config or self.openai_config or self.gemini_config:
                _logger.warning(
                    "%s ignores the Ollama, OpenAI and Gemini settings. Set `model_name` to use another model",
                    self.model_name,
                )

            variant = "tiny" if self.model_name == "indra-tiny" else "default"
            try:
                # Downloads the model on the first run
                self._indra_reader = indra_ocr.load(
                    variant=variant,
                    # By default it leaves out headers and footers
                    **{"furniture": True, **self.kwargs},
                )
            except Exception as e:
                raise LLMError(f"Unable to load {self.model_name}: {str(e)}")
            self._indra_lock = Lock()

        elif self.provider == "paddle":
            try:
                from paddleocr import PaddleOCRVL
            except ImportError:
                raise ImportError(
                    "PaddleOCR is not installed. Please install it using pip install 'vision-parse[paddle]'."
                )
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
                # PaddleOCR finds the parts of a page itself, and Ollama reads each one
                self._paddle_reader = PaddleOCRVL(
                    **{
                        "engine": "onnxruntime",
                        "engine_config": {"log_severity_level": 3},
                        "device": "cpu",
                        "vl_rec_backend": "llama-cpp-server",
                        "vl_rec_server_url": f"{self.client._client.base_url}/v1",
                        "vl_rec_api_model_name": self.model_name,
                        # By default it leaves out footnotes, headers and footers
                        "markdown_ignore_labels": [],
                        **self.kwargs,
                    }
                )
            except Exception as e:
                raise LLMError(f"Unable to load {self.model_name}: {str(e)}")
            self._paddle_lock = Lock()

    def _pull_if_missing(self, ollama: Any) -> None:
        """Download the model if the Ollama server does not have it yet."""
        try:
            self.client.show(self.model_name)
            return
        except ollama.ResponseError as e:
            if e.status_code != 404:
                return

        source = OLLAMA_SOURCES.get(self.model_name, self.model_name)
        current_digest, bars = "", {}
        for progress in self.client.pull(source, stream=True):
            digest = progress.get("digest", "")
            if digest != current_digest and current_digest in bars:
                bars[current_digest].close()

            if not digest:
                _logger.info(progress.get("status"))
                continue

            if digest not in bars and (total := progress.get("total")):
                bars[digest] = tqdm(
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
            dynamic_models = discover_ollama_vision_models(
                self.ollama_config.get("OLLAMA_HOST")
            )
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

    async def generate_markdown(
        self,
        base64_encoded: str,
        page_image: Union[np.ndarray, None],
        page_number: int,
        picture_boxes: Union[List[Tuple[int, int, int, int]], None] = None,
    ) -> Any:
        """Generate markdown formatted text from a base64-encoded image using appropriate model provider."""
        markdown_content = None
        prompt = self.ocr_prompt
        ocr_only = prompt is not None
        if not ocr_only:
            prompt = self._md_prompt_template.render(
                extracted_text="",
                tables_detected="Yes",
                latex_equations_detected="No",
                confidence_score_text=0.0,
                custom_prompt=self.custom_prompt,
            )

        if self.detailed_extraction and not ocr_only:
            try:
                response = await self._get_response(
                    base64_encoded,
                    self._image_analysis_prompt.render(),
                    structured=True,
                )

                json_response = ImageDescription.model_validate_json(response)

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

            except Exception:
                _logger.warning(
                    "Detailed extraction failed on page %d. Falling back to simple extraction.",
                    page_number + 1,
                )

        if markdown_content is None:
            markdown_content = await self._get_response(
                base64_encoded, prompt, structured=False
            )

        markdown_content = self._widen_table_headers(markdown_content)
        markdown_content = self._mark_bullets(markdown_content)

        if self.image_mode is not None:
            markdown_content += self._picture_links(
                page_image, page_number, picture_boxes
            )

        return markdown_content

    def _picture_links(
        self,
        page_image: Union[np.ndarray, None],
        page_number: int,
        picture_boxes: Union[List[Tuple[int, int, int, int]], None],
    ) -> str:
        """Cut the pictures out of a page and return the markdown links to them."""
        try:
            images = ImageData.extract_images(
                page_image, self.image_mode, page_number, boxes=picture_boxes
            )
        except ImageExtractionError as e:
            _logger.warning("No pictures taken from page %d: %s", page_number + 1, e)
            return ""

        return "".join(
            f"\n\n![{image.image_url}]({image.base64_encoded or image.image_url})"
            for image in images
        )

    def _warn_incomplete(self, reason: Any) -> None:
        _logger.warning(
            "%s stopped before the end of the page (%s), so its text is incomplete.",
            self.model_name,
            reason,
        )

    @staticmethod
    def _mark_bullets(text: str) -> str:
        """Turn printed bullets into markdown lists, which otherwise run together."""
        text = re.sub(r"(?m)^([ \t]*)• *(?=[^\s•])", r"\1- ", text)
        # Three spaces put these under both "- " and "1. "
        return re.sub(r"(?m)^[ \t]*◦ *(?=\S)", "   - ", text)

    @staticmethod
    def _widen_table_headers(text: str) -> str:
        """Give each table header as many columns as the widest row, as viewers hide the cells beyond it."""

        def widen(table: re.Match) -> str:
            rows = table.group().split("\n")
            widths = [len(re.findall(r"(?<!\\)\|", row)) - 1 for row in rows]
            rows[0] += "  |" * (max(widths) - widths[0])
            rows[1] += "---|" * (max(widths) - widths[1])
            return "\n".join(rows)

        return re.sub(
            r"^\|.*\|\n\|[-:| ]+\|(\n\|.*\|)+$", widen, text, flags=re.MULTILINE
        )

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        """Remove the code fence that some models put around the whole answer."""
        whole = re.fullmatch(
            r"\s*```(markdown|md)?[ \t]*\n(.*?)\n?```\s*", text, flags=re.DOTALL
        )
        # Other fences inside belong to the page, so only a "markdown" fence can go round them.
        # A closing fence names no language, so one that does starts a second block.
        if whole:
            inner_fences = re.findall(r"```(\w*)", whole.group(2))
            if not inner_fences or (
                whole.group(1)
                and len(inner_fences) % 2 == 0
                and not any(inner_fences[1::2])
            ):
                return whole.group(2)

        return re.sub(
            r"^```(?:markdown|md)[ \t]*\n((?:(?!```).)*?)\n?```[ \t]*$",
            r"\1",
            text,
            flags=re.DOTALL | re.MULTILINE,
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
    )
    async def _ollama(
        self, base64_encoded: str, prompt: str, structured: bool = False
    ) -> Any:
        """Process base64-encoded image through Ollama vision models."""
        try:
            client = self._new_client()
            response = await client.chat(
                model=self.model_name,
                format=ImageDescription.model_json_schema() if structured else None,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [base64_encoded],
                    }
                ],
                options={
                    # Ollama's own default is 4096 on small GPUs, which cuts dense pages
                    "num_ctx": 8192,
                    "temperature": 0.0 if structured else self.temperature,
                    "top_p": 0.4 if structured else self.top_p,
                    **self.kwargs,
                },
                think=False,
                keep_alive=self.keep_alive,
            )

            if response.get("done_reason") == "length":
                self._warn_incomplete("length")

            text = response["message"]["content"]
            if self.ocr_prompt is not None:
                # DeepSeek-OCR leaves markers such as <|md_start|>, and \( \) round equations
                text = re.sub(r"<\|\w+\|>\n?", "", text)
                text = re.sub(r"(?<!\\)\\[()]", "$", text)
                text = re.sub(r"(?<!\\)\\[\[\]]", "$$", text)

            return self._strip_code_fence(text)
        except Exception as e:
            raise LLMError(f"Ollama Model processing failed: {str(e) or repr(e)}")

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
    )
    async def _openai(
        self, base64_encoded: str, prompt: str, structured: bool = False
    ) -> Any:
        """Process base64-encoded image through OpenAI vision models."""
        client = self._new_client()
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_encoded}"
                            },
                        },
                    ],
                }
            ]

            if structured:
                response = await client.beta.chat.completions.parse(
                    model=self.model_name,
                    response_format=ImageDescription,
                    messages=messages,
                    temperature=0.0,
                    top_p=0.4,
                    **self.kwargs,
                )
                return response.choices[0].message.content

            response = await client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=False,
                **self.kwargs,
            )

            choice = response.choices[0]
            if choice.message.content is None:
                raise LLMError(choice.message.refusal or choice.finish_reason)
            if choice.finish_reason in ("length", "content_filter"):
                self._warn_incomplete(choice.finish_reason)

            return self._strip_code_fence(choice.message.content)
        except Exception as e:
            raise LLMError(f"OpenAI Model processing failed: {str(e) or repr(e)}")
        finally:
            await client.close()

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
    )
    async def _gemini(
        self, base64_encoded: str, prompt: str, structured: bool = False
    ) -> Any:
        """Process base64-encoded image through Gemini vision models."""
        client = self._new_client()
        try:
            image_bytes = base64.b64decode(base64_encoded)

            response = await client.aio.models.generate_content(
                model=self.model_name,
                contents=[
                    self._genai.types.Part.from_bytes(
                        data=image_bytes, mime_type="image/png"
                    ),
                    prompt,
                ],
                config=self._genai.types.GenerateContentConfig(
                    response_mime_type="application/json" if structured else None,
                    response_schema=ImageDescription if structured else None,
                    temperature=0.0 if structured else self.temperature,
                    top_p=0.4 if structured else self.top_p,
                    **self.kwargs,
                ),
            )

            text = response.text  # Reading it prints a warning, so read it once
            reason = response.candidates and response.candidates[0].finish_reason
            finished = reason == self._genai.types.FinishReason.STOP
            if not text and not finished:
                raise LLMError(f"no text returned, finish reason: {reason}")
            if not finished:
                self._warn_incomplete(reason)

            return self._strip_code_fence(text or "")
        except self._genai.errors.APIError as e:
            raise LLMError(f"Gemini API error: {str(e)}")
        except Exception as e:
            raise LLMError(f"Gemini Model processing failed: {str(e) or repr(e)}")
        finally:
            # Older versions of google-genai have no way to close it
            if hasattr(client.aio, "aclose"):
                await client.aio.aclose()

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
    )
    async def _mistral(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with Mistral's OCR API, which takes no prompt."""
        try:
            async with httpx.AsyncClient(timeout=240.0) as client:
                response = await client.post(
                    "https://api.mistral.ai/v1/ocr",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model_name,
                        "document": {
                            "type": "image_url",
                            "image_url": f"data:image/png;base64,{base64_encoded}",
                        },
                        **self.kwargs,
                    },
                )
            if response.is_error:
                raise LLMError(f"{response.status_code} {response.text}")

            # Each picture leaves a link to a file that was not sent back
            return re.sub(
                r"!\[(img-\d+\.\w+)\]\(\1\)\n*",
                "",
                response.json()["pages"][0]["markdown"],
            )
        except Exception as e:
            raise LLMError(f"Mistral Model processing failed: {str(e) or repr(e)}")

    @staticmethod
    def _cut_page(image: np.ndarray) -> List[np.ndarray]:
        """Cut a long page into pieces of at most twice its width, between its lines of text."""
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

    def _indra(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with Indra OCR, which runs in this process."""
        try:
            png = np.frombuffer(base64.b64decode(base64_encoded), np.uint8)
            image = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
            # A reader can't be used by two threads at the same time
            with self._indra_lock:
                text = self._indra_reader.ocr(image).markdown or ""
                if len(image) > 3 * image.shape[1]:
                    # Indra looks for text on a small copy of the page. The lines of a long
                    # receipt or web page can be too small on it, and it then finds next to
                    # nothing. Cuts can split a table, so they are only used in that case
                    pieces = [
                        self._indra_reader.ocr(piece).markdown
                        for piece in self._cut_page(image)
                    ]
                    joined = "\n\n".join(filter(None, pieces))
                    if len(joined) > 2 * len(text):
                        text = joined
            return text
        except Exception as e:
            raise LLMError(f"Indra Model processing failed: {str(e) or repr(e)}")

    def _paddle(self, base64_encoded: str) -> str:
        """Read a base64-encoded image with PaddleOCR and the model in Ollama."""
        try:
            png = np.frombuffer(base64.b64decode(base64_encoded), np.uint8)
            image = cv2.imdecode(png, cv2.IMREAD_COLOR)
            with self._paddle_lock, TemporaryDirectory() as folder:
                (page,) = self._paddle_reader.predict(image)
                # `page.markdown` has HTML around titles and pictures, but a saved file can go without
                page.save_to_markdown(
                    f"{folder}/page.md", pretty=False, show_formula_number=True
                )
                text = Path(folder, "page.md").read_text(encoding="utf-8")

            for block in page.json["res"]["parsing_res_list"]:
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
            text = re.sub(r"!\[[^\]]*\]\(imgs/[^)]*\)\n*|<img [^>]*>", "", text)
            # Viewers show "$x$" as an equation, but not "$ x $"
            return re.sub(
                r"(?m)(^|[ (-]|\S(?= \$ \^)) \$ ([^$\n]+?) \$(?!\$)", r"\1$\2$", text
            )
        except Exception as e:
            raise LLMError(f"PaddleOCR Model processing failed: {str(e) or repr(e)}")
