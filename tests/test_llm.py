import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import json
import base64
import sys
from pathlib import Path
import cv2
import httpx
import numpy as np
import ollama
from google.genai import types
from vision_parse.constants import SUPPORTED_MODELS
from vision_parse.llm import LLM, UnsupportedModelError, LLMError

ANALYSIS = {
    "text_detected": "Yes",
    "tables_detected": "No",
    "images_detected": "No",
    "latex_equations_detected": "No",
    "extracted_text": "Test content",
    "confidence_score_text": 0.9,
}


def make_llm(**options):
    defaults = dict(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        api_key=None,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=False,
    )
    return LLM(**{**defaults, **options})


@pytest.fixture
def sample_base64_image():
    return base64.b64encode(b"test_image").decode("utf-8")


def test_unsupported_model():
    """Test error handling for unsupported models."""
    with pytest.raises(UnsupportedModelError) as exc_info:
        LLM(
            model_name="unsupported-model",
            temperature=0.7,
            top_p=0.7,
            api_key=None,
            ollama_config=None,
            openai_config=None,
            gemini_config=None,
            image_mode=None,
            custom_prompt=None,
            detailed_extraction=False,
        )
    assert "is not supported" in str(exc_info.value)


@pytest.mark.asyncio
@patch("ollama.AsyncClient")
async def test_ollama_generate_markdown(
    mock_async_client,
    sample_base64_image,
):
    """Test markdown generation using Ollama."""
    # Mock the Ollama async client
    mock_client = AsyncMock()
    mock_async_client.return_value = mock_client

    # Mock the chat responses
    mock_chat = AsyncMock()
    mock_chat.side_effect = [
        {
            "message": {
                "content": json.dumps(
                    {
                        "text_detected": "Yes",
                        "tables_detected": "No",
                        "images_detected": "No",
                        "latex_equations_detected": "No",
                        "extracted_text": "Test content",
                        "confidence_score_text": 0.9,
                    }
                )
            }
        }
    ]
    mock_client.chat = mock_chat

    llm = LLM(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        api_key=None,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=True,
    )
    result = await llm.generate_markdown(sample_base64_image, None, 0)

    assert isinstance(result, str)
    assert "Test content" in result
    assert mock_chat.call_count == 1


@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_openai_generate_markdown(MockAsyncOpenAI, sample_base64_image):
    """Test markdown generation using OpenAI."""
    mock_client = AsyncMock()
    MockAsyncOpenAI.return_value = mock_client

    # Mock structured analysis response
    mock_parse = AsyncMock()
    mock_parse.choices = [
        AsyncMock(
            message=AsyncMock(
                content=json.dumps(
                    {
                        "text_detected": "Yes",
                        "tables_detected": "No",
                        "images_detected": "No",
                        "latex_equations_detected": "No",
                        "extracted_text": "Test content",
                        "confidence_score_text": 0.9,
                    }
                )
            )
        )
    ]
    mock_client.beta.chat.completions.parse = AsyncMock(return_value=mock_parse)

    # Mock markdown conversion response
    mock_create = AsyncMock()
    mock_create.choices = [
        AsyncMock(message=AsyncMock(content="# Test Header\n\nTest content"))
    ]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_create)

    llm = LLM(
        model_name="gpt-4o",
        api_key="test-key",
        temperature=0.7,
        top_p=0.7,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=True,
    )
    result = await llm.generate_markdown(sample_base64_image, None, 0)

    assert isinstance(result, str)
    assert "Test content" in result
    assert mock_client.beta.chat.completions.parse.called
    assert mock_client.chat.completions.create.called


@pytest.mark.asyncio
@patch("openai.AsyncAzureOpenAI")
async def test_azure_openai_generate_markdown(
    MockAsyncAzureOpenAI, sample_base64_image
):
    """Test markdown generation using Azure OpenAI."""

    mock_client = AsyncMock()
    MockAsyncAzureOpenAI.return_value = mock_client

    # Mock structured analysis response
    mock_parse = AsyncMock()
    mock_parse.choices = [
        AsyncMock(
            message=AsyncMock(
                content=json.dumps(
                    {
                        "text_detected": "Yes",
                        "tables_detected": "No",
                        "images_detected": "No",
                        "latex_equations_detected": "No",
                        "extracted_text": "Test content",
                        "confidence_score_text": 0.9,
                    }
                )
            )
        )
    ]

    # Mock markdown conversion response
    mock_create = AsyncMock()
    mock_create.choices = [
        AsyncMock(message=AsyncMock(content="# Test Header\n\nTest content"))
    ]
    mock_client.beta.chat.completions.parse = AsyncMock(return_value=mock_parse)
    mock_client.chat.completions.create = AsyncMock(return_value=mock_create)

    llm = LLM(
        model_name="gpt-4o",
        api_key=None,
        temperature=0.7,
        top_p=0.7,
        ollama_config=None,
        openai_config={
            "AZURE_ENDPOINT_URL": "https://test.openai.azure.com/",
            "AZURE_DEPLOYMENT_NAME": "gpt-4o",
            "AZURE_OPENAI_API_KEY": "test-key",
            "AZURE_OPENAI_API_VERSION": "2024-08-01-preview",
        },
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=True,
    )
    result = await llm.generate_markdown(sample_base64_image, None, 0)

    assert isinstance(result, str)
    assert "Test content" in result
    assert mock_client.beta.chat.completions.parse.called
    assert mock_client.chat.completions.create.called


@pytest.mark.asyncio
@patch("google.genai.Client")
async def test_gemini_generate_markdown(MockGenaiClient, sample_base64_image):
    """Test markdown generation using Gemini (google-genai SDK)."""
    # Prepare mocked responses
    mock_response1 = AsyncMock()
    mock_response1.text = json.dumps(
        {
            "text_detected": "Yes",
            "tables_detected": "No",
            "images_detected": "No",
            "latex_equations_detected": "No",
            "extracted_text": "Test content",
            "confidence_score_text": 0.9,
        }
    )
    mock_response2 = AsyncMock()
    mock_response2.text = "# Test Header\n\nTest content"

    # Build the nested async client shape used by the implementation
    mock_async_models = MagicMock()
    mock_async_models.generate_content = AsyncMock(
        side_effect=[mock_response1, mock_response2]
    )
    mock_client_instance = MagicMock()
    mock_client_instance.aio = AsyncMock()
    mock_client_instance.aio.models = mock_async_models

    MockGenaiClient.return_value = mock_client_instance

    llm = LLM(
        model_name="gemini-3.5-flash-lite",
        api_key="test-key",
        temperature=0.7,
        top_p=0.7,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=True,
    )
    result = await llm.generate_markdown(sample_base64_image, None, 0)

    assert isinstance(result, str)
    assert "Test content" in result
    assert mock_async_models.generate_content.call_count == 2


@pytest.mark.asyncio
@patch("ollama.AsyncClient")
async def test_ollama_base64_image_mode(
    mock_async_client,
    sample_base64_image,
):
    """Test markdown generation with base64 image mode."""
    # Mock the Ollama async client
    mock_client = AsyncMock()
    mock_async_client.return_value = mock_client

    # Mock the chat responses
    mock_chat = AsyncMock()
    mock_chat.side_effect = [
        {
            "message": {
                "content": json.dumps(
                    {
                        "text_detected": "Yes",
                        "tables_detected": "No",
                        "images_detected": "Yes",
                        "extracted_text": "Test content with image",
                        "confidence_score_text": 0.9,
                    }
                )
            }
        },
        {
            "message": {
                "content": "# Test Header\n\n![Image 1](data:image/png;base64,test_image)"
            }
        },
    ]
    mock_client.chat = mock_chat

    llm = LLM(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        api_key=None,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode="base64",
        custom_prompt=None,
        detailed_extraction=True,
    )
    page_image = np.zeros((200, 200, 3), np.uint8)
    result = await llm.generate_markdown(sample_base64_image, page_image, 0)

    assert isinstance(result, str)
    assert "# Test Header" in result
    assert "data:image/png;base64,test_image" in result
    assert mock_chat.call_count == 2


@pytest.mark.asyncio
@patch("ollama.AsyncClient")
async def test_ollama_llm_error(mock_async_client, sample_base64_image):
    """Test LLMError handling for Ollama."""
    # Mock the Ollama async client
    mock_client = AsyncMock()
    mock_async_client.return_value = mock_client

    # Mock a failed Ollama API call
    mock_client.chat.side_effect = Exception("Ollama processing failed")

    llm = LLM(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        api_key=None,
        ollama_config=None,
        openai_config=None,
        gemini_config=None,
        image_mode=None,
        custom_prompt=None,
        detailed_extraction=True,
    )

    with patch.object(LLM._ollama.retry, "sleep", AsyncMock()):
        with pytest.raises(LLMError) as exc_info:
            await llm.generate_markdown(sample_base64_image, None, 0)
    assert "Ollama Model processing failed" in str(exc_info.value)
    # Retries and fallback can cause multiple chat attempts; ensure at least one occurred
    assert mock_client.chat.call_count >= 1


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("```markdown\n# Title\n\nText\n```", "# Title\n\nText"),
        ("```\n# Title\n```", "# Title"),
        ("Here it is:\n```markdown\n# Title\n```", "Here it is:\n# Title"),
        # Code blocks that belong to the page stay as they are
        (
            "Run:\n```python\na()\n```\nthen\n```bash\nb\n```",
            "Run:\n```python\na()\n```\nthen\n```bash\nb\n```",
        ),
        ("```markdown\nRun:\n```\na()\n```\n```", "Run:\n```\na()\n```"),
    ],
)
def test_strip_code_fence(answer, expected):
    assert LLM._strip_code_fence(answer) == expected


def test_widen_table_headers():
    """Test that a header narrower than the rows below it does not hide their cells."""
    table = "| Item | 2025 |\n|---|---|\n| Food | 1 | 2 |\n| Fuel | 3 | 4 |"
    wide = "| Item | 2025 |  |\n|---|---|---|\n| Food | 1 | 2 |\n| Fuel | 3 | 4 |"
    text = "Before | after\n\n{}\n\n| a \\| b |\n|---|\n| c |"
    assert LLM._widen_table_headers(text.format(table)) == text.format(wide)


@pytest.mark.asyncio
async def test_detailed_extraction_stays_on_after_a_bad_page(mock_ollama_client):
    """Test that one page with a broken analysis does not switch it off for the next."""
    chat = mock_ollama_client.return_value.chat
    llm = make_llm(detailed_extraction=True)

    chat.return_value = {"message": {"content": "not JSON"}}
    assert await llm.generate_markdown("", None, 0) == "not JSON"

    chat.return_value = {"message": {"content": json.dumps(ANALYSIS)}}
    assert await llm.generate_markdown("", None, 1) == "Test content"


@pytest.mark.asyncio
async def test_custom_prompt_in_detailed_extraction(mock_ollama_client):
    """Test that the custom prompt reaches the model, exactly as written."""
    chat = mock_ollama_client.return_value.chat
    chat.side_effect = [
        {"message": {"content": json.dumps(ANALYSIS)}},
        {"message": {"content": "Answer"}},
    ]
    llm = make_llm(detailed_extraction=True, custom_prompt='Keep "R&D" <br>')

    assert await llm.generate_markdown("", None, 0) == "Answer"
    assert 'Keep "R&D" <br>' in chat.call_args.kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_cut_answer_logs_a_warning(mock_ollama_client, caplog):
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": "Half a"}, "done_reason": "length"}

    assert await make_llm().generate_markdown("", None, 0) == "Half a"
    assert "incomplete" in caplog.text


@pytest.mark.asyncio
async def test_ollama_options(mock_ollama_client):
    """Test the settings sent to Ollama, which refuses a number of seconds as text."""
    chat = mock_ollama_client.return_value.chat
    await make_llm(ollama_config={"OLLAMA_KEEP_ALIVE": "300"})._ollama("", "")
    assert chat.call_args.kwargs["keep_alive"] == 300
    assert chat.call_args.kwargs["options"]["num_ctx"] == 8192

    await make_llm(num_ctx=16384)._ollama("", "")
    assert chat.call_args.kwargs["options"]["num_ctx"] == 16384


@patch("vision_parse.llm.discover_ollama_vision_models")
def test_pulled_model_is_found_on_the_configured_host(mock_discover):
    mock_discover.return_value = {"minicpm-v:latest": "ollama"}
    host = "http://192.168.1.5:11434"
    llm = make_llm(model_name="minicpm-v", ollama_config={"OLLAMA_HOST": host})
    assert llm.provider == "ollama"
    mock_discover.assert_called_once_with(host)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name, prompt",
    [
        ("deepseek-ocr", "Free OCR."),
        ("deepseek-ocr:latest", "Free OCR."),
        ("glm-ocr", "Text Recognition:"),
        ("glm-ocr:latest", "Text Recognition:"),
    ],
)
async def test_ocr_only_model_gets_its_own_prompt(
    mock_ollama_client, monkeypatch, model_name, prompt
):
    monkeypatch.setitem(SUPPORTED_MODELS, model_name, "ollama")
    chat = mock_ollama_client.return_value.chat
    answer = "<|md_start|>\n# Title\n<|md_end|>\nIf \\(a\\) then\n\\[b\\]"
    chat.return_value = {"message": {"content": answer}}
    llm = make_llm(model_name=model_name, detailed_extraction=True)

    assert await llm.generate_markdown("", None, 0) == "# Title\nIf $a$ then\n$$b$$"
    chat.assert_called_once()
    assert chat.call_args.kwargs["messages"][0]["content"] == prompt


@pytest.mark.asyncio
@patch("httpx.AsyncClient.post")
async def test_mistral_generate_markdown(mock_post):
    """Test that Mistral OCR is called once and its empty picture links are removed."""
    text = "# Title\n\n![img-0.jpeg](img-0.jpeg)\n\nText"
    mock_post.return_value = httpx.Response(200, json={"pages": [{"markdown": text}]})
    llm = make_llm(
        model_name="mistral-ocr-latest", api_key="test-key", detailed_extraction=True
    )

    assert await llm.generate_markdown("cGFnZQ==", None, 0) == "# Title\n\nText"
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"] == {
        "model": "mistral-ocr-latest",
        "document": {
            "type": "image_url",
            "image_url": "data:image/png;base64,cGFnZQ==",
        },
    }


def test_mistral_without_a_key(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(LLMError, match="MISTRAL_API_KEY"):
        make_llm(model_name="mistral-ocr-latest")


@pytest.mark.asyncio
@patch("google.genai.Client")
async def test_gemini_empty_page(mock_client):
    """Test that an empty page is not an error, but a blocked one is."""
    client = mock_client.return_value
    client.aio = AsyncMock()
    llm = make_llm(model_name="gemini-3.5-flash-lite", api_key="test-key")

    def answer(reason):
        return types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason=reason)]
        )

    client.aio.models.generate_content.return_value = answer("STOP")
    assert await llm.generate_markdown("", None, 0) == ""

    client.aio.models.generate_content.return_value = answer("RECITATION")
    with patch.object(LLM._gemini.retry, "sleep", AsyncMock()):
        with pytest.raises(LLMError, match="RECITATION"):
            await llm.generate_markdown("", None, 0)


@pytest.mark.parametrize(
    "http_options, timeout",
    [
        (None, 240_000),
        ({"timeout": 60_000}, 60_000),
        (types.HttpOptions(api_version="v1"), 240_000),
    ],
)
@patch("google.genai.Client")
def test_gemini_timeout(mock_client, http_options, timeout):
    """Test that Gemini has a time limit, as google-genai would wait forever."""
    make_llm(
        model_name="gemini-3.5-flash-lite",
        api_key="test-key",
        gemini_config={"http_options": http_options} if http_options else None,
    )
    used = mock_client.call_args.kwargs["http_options"]
    assert used.timeout == timeout
    if isinstance(http_options, types.HttpOptions):
        assert used.api_version == "v1"
        assert http_options.timeout is None  # The user's own object stays as it was


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name, variant", [("indra-tiny", "tiny"), ("indra-ocr", "default")]
)
async def test_indra_generate_markdown(monkeypatch, caplog, model_name, variant):
    """Test that Indra gets the page as a grey picture, and its own settings."""
    indra = MagicMock()
    indra.load.return_value.ocr.return_value.markdown = "# Title"
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    llm = make_llm(model_name=model_name, detailed_extraction=True, threads=2)
    assert "ignores `custom_prompt` and `detailed_extraction`" in caplog.text
    page = cv2.imencode(".png", np.full((20, 10, 3), 255, np.uint8))[1]

    result = await llm.generate_markdown(base64.b64encode(page).decode(), None, 0)
    assert result == "# Title"
    indra.load.assert_called_once_with(variant=variant, furniture=True, threads=2)
    (image,) = indra.load.return_value.ocr.call_args.args
    assert image.shape == (20, 10)


def test_printed_bullets_become_lists():
    text = "1. Uses\n◦ Drug discovery\n• IBM\n•D-Wave\n•\n5 • 6"
    assert LLM._mark_bullets(text) == (
        "1. Uses\n   - Drug discovery\n- IBM\n- D-Wave\n•\n5 • 6"
    )
    # A masked card number
    assert LLM._mark_bullets("•••• 1234\n• • •") == "•••• 1234\n• • •"


def test_several_markdown_blocks_lose_their_fences():
    text = "```markdown\n# A\n```\n\n```markdown\n| b |\n```"
    assert LLM._strip_code_fence(text) == "# A\n\n| b |"
    text = "```markdown\n# A\n```\n\n```python\nx=1\n```"
    assert LLM._strip_code_fence(text) == "# A\n\n```python\nx=1\n```"


def test_indra_warns_about_settings_for_other_models(monkeypatch, caplog):
    """Test that callers who relied on the old Ollama default are told about it."""
    monkeypatch.setitem(sys.modules, "indra_ocr", MagicMock())
    make_llm(model_name="indra-tiny", ollama_config={"OLLAMA_KEEP_ALIVE": 0})
    assert "Set `model_name`" in caplog.text


def test_long_page_is_cut_between_its_lines():
    page = np.full((5000, 600), 255, np.uint8)
    for top in range(20, 4960, 40):
        page[top : top + 30, 50:550:7] = 0
    page[1000:1100] = 255  # The widest gap in the first piece

    pieces = LLM._cut_page(page)
    assert np.array_equal(np.concatenate(pieces), page)
    assert max(map(len, pieces)) <= 1200
    assert 1000 < len(pieces[0]) < 1100
    assert all((piece[[0, -1]] == 255).all() for piece in pieces)


@pytest.mark.parametrize(
    "whole, expected",
    [("", "piece\n\npiece\n\npiece"), ("the whole long page", "the whole long page")],
)
def test_long_page_that_indra_misses_is_read_in_pieces(monkeypatch, whole, expected):
    """Test that a long receipt or web page does not come back empty."""
    indra = MagicMock()
    indra.load.return_value.ocr.side_effect = lambda image: MagicMock(
        markdown=whole if len(image) == 2500 else "piece"
    )
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    page = cv2.imencode(".png", np.full((2500, 600), 255, np.uint8))[1]
    llm = make_llm(model_name="indra-tiny")
    assert llm._indra(base64.b64encode(page).decode()) == expected


def test_indra_headers_and_footers_can_be_left_out(monkeypatch):
    indra = MagicMock()
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    make_llm(model_name="indra-tiny", furniture=False)
    indra.load.assert_called_once_with(variant="tiny", furniture=False)


def test_indra_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "indra_ocr", None)
    with pytest.raises(ImportError, match="pip install indra-ocr"):
        make_llm(model_name="indra-tiny")


PADDLE_PAGE = """## 2 Data

![](imgs/img_in_image_box_1_2.jpg)

Let  $ x_{i} $  and ( $ y $) be top- $ K $ here $ ^{3} $ in  $ \\mathbb{R} $. It costs

$ 5 now and $ 6 later.

 $$ a=b $$ 
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("bottom, warns", [(15, True), (4, False)])
async def test_paddle_generate_markdown(monkeypatch, caplog, bottom, warns):
    """Test that PaddleOCR gets the page, and its picture links and spaced maths are fixed."""
    paddle = MagicMock()
    page = MagicMock()
    page.save_to_markdown = lambda path, **_: Path(path).write_text(PADDLE_PAGE)
    table = {"block_label": "table", "block_content": "<table><tr></tr></table>"}
    lines = "It costs\n$ 5 now and $ 6 later."
    blocks = [
        {**table, "block_bbox": [0, 0, 10, bottom]},
        {"block_label": "text", "block_content": lines, "block_bbox": [0, 0, 1, 1]},
    ]
    page.json = {"res": {"parsing_res_list": blocks}}
    paddle.PaddleOCRVL.return_value.predict.return_value = [page]
    monkeypatch.setitem(sys.modules, "paddleocr", paddle)
    with patch("ollama.Client") as client:
        client.return_value._client.base_url = "http://127.0.0.1:11434"
        llm = make_llm(model_name="paddleocr-vl", use_chart_recognition=True)

    options = paddle.PaddleOCRVL.call_args.kwargs
    assert options["vl_rec_server_url"] == "http://127.0.0.1:11434/v1"
    assert options["use_chart_recognition"] is True

    png = cv2.imencode(".png", np.full((20, 10, 3), 255, np.uint8))[1]
    result = await llm.generate_markdown(base64.b64encode(png).decode(), None, 0)
    assert result == (
        "## 2 Data\n\n"
        "Let $x_{i}$  and ($y$) be top-$K$ here$^{3}$ in $\\mathbb{R}$. It costs\n$ 5 now and $ 6 later."
        "\n\n $$ a=b $$ \n"
    )
    (image,) = paddle.PaddleOCRVL.return_value.predict.call_args.args
    assert image.shape == (20, 10, 3)
    # A table that fills the page but has one row
    assert ("its text is incomplete" in caplog.text) == warns


def test_paddle_model_is_downloaded_under_its_short_name(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", MagicMock())
    with patch("ollama.Client") as client:
        client.return_value.show.side_effect = ollama.ResponseError("not found", 404)
        client.return_value.pull.return_value = []
        make_llm(model_name="paddleocr-vl")

    source = "hf.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF"
    client.return_value.pull.assert_called_once_with(source, stream=True)
    client.return_value.create.assert_called_once_with(
        model="paddleocr-vl", from_=source, parameters={"num_ctx": 8192}
    )


def test_paddle_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    with pytest.raises(ImportError, match=r"vision-parse\[paddle\]"):
        make_llm(model_name="paddleocr-vl")
