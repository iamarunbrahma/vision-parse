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
import openai
from google.genai import errors as genai_errors, types
from vision_parse.constants import SUPPORTED_MODELS
from vision_parse.llm import LLM, UnsupportedModelError, LLMError
from vision_parse.utils import PRINTED_TEXT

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


@patch("openai.AsyncAzureOpenAI")
def test_azure_default_api_version_takes_reasoning_effort(MockAzureOpenAI):
    """GPT-6 models are sent `reasoning_effort`, which Azure takes from 2024-12-01-preview on."""
    llm = make_llm(
        model_name="gpt-6-luna",
        openai_config={
            "AZURE_ENDPOINT_URL": "https://test.openai.azure.com/",
            "AZURE_OPENAI_API_KEY": "test-key",
        },
    )
    llm._ensure_initialized()
    llm._new_client()

    assert llm.kwargs["reasoning_effort"] == "none"
    assert MockAzureOpenAI.call_args.kwargs["api_version"] >= "2024-12-01-preview"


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
@patch("google.genai.Client")
async def test_gemini_is_not_sent_sampling_settings(
    MockGenaiClient, sample_base64_image
):
    """Google deprecated `temperature` and `top_p` for these models, and may refuse them."""
    generate_content = AsyncMock(return_value=AsyncMock(text="# Test"))
    MockGenaiClient.return_value.aio = AsyncMock()
    MockGenaiClient.return_value.aio.models.generate_content = generate_content

    llm = make_llm(model_name="gemini-3.6-flash", api_key="test-key")
    await llm._gemini(sample_base64_image, "prompt", structured=True)
    await llm._gemini(sample_base64_image, "prompt")

    assert generate_content.call_count == 2
    for call in generate_content.call_args_list:
        assert call.kwargs["config"].temperature is None
        assert call.kwargs["config"].top_p is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name, options, sampling_sent",
    [
        ("gpt-6-luna", {}, True),
        ("gpt-6-luna", {"reasoning_effort": "none"}, True),
        # OpenAI refuses `temperature` and `top_p` when a GPT-6 model reasons
        ("gpt-6-luna", {"reasoning_effort": "low"}, False),
        ("gpt-6.1-terra", {"reasoning_effort": None}, False),
        ("gpt-4o", {}, True),
    ],
)
@patch("openai.AsyncOpenAI")
async def test_openai_sampling_settings(
    MockAsyncOpenAI, sample_base64_image, model_name, options, sampling_sent
):
    client = MockAsyncOpenAI.return_value = AsyncMock()

    llm = make_llm(model_name=model_name, api_key="test-key", **options)
    await llm._openai(sample_base64_image, "prompt", structured=True)
    await llm._openai(sample_base64_image, "prompt")

    for call in (
        client.beta.chat.completions.parse.call_args,
        client.chat.completions.create.call_args,
    ):
        assert ("temperature" in call.kwargs) == sampling_sent
        assert ("top_p" in call.kwargs) == sampling_sent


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
async def test_picture_link_made_up_by_the_model_is_left_out(mock_ollama_client):
    """Test that a picture link the model invents is dropped, and other links stay."""
    chat = mock_ollama_client.return_value.chat
    made_up = "![Figure 1](https://i.imgur.com/placeholder.png)"
    answer = (
        f"See [the data](https://example.org/data).\n\n{made_up}\n\n*Figure 1. Rain.*"
    )
    chat.return_value = {"message": {"content": answer}}

    for image_mode in (None, "url"):
        llm = make_llm(image_mode=image_mode)
        assert await llm.generate_markdown("", None, 0) == (
            "See [the data](https://example.org/data).\n\n*Figure 1. Rain.*"
        )


@pytest.mark.parametrize(
    "text, expected",
    [
        ('A\n![a [b]](https://x.test/p_(1).png "t")\nB', "A\nB"),
        ("A\n![two\nlines](<https://x.test/p q.png>)\nB", "A\nB"),
        ('A\n<IMG SRC="//x.test/p.png" alt="a">\nB', "A\nB"),
        ("![a ![b](https://x.test/p.png)](data:image/png;base64,AAAA)", ""),
        # Text in code marks is shown as written, so it stays
        (
            "A `![a](b.png)` B\n```html\n<img src=c.png>\n```\n![a](b.png)",
            "A `![a](b.png)` B\n```html\n<img src=c.png>\n```\n",
        ),
        # These load nothing or are not pictures, so they stay as they are
        ("![a](data:image/png;base64,AAAA)", None),
        ("let v = vec![1, 2];\n\n[1]: https://example.org", None),
        ("if ![ -f a ]; then b (c); fi and [d](https://example.org)", None),
    ],
)
def test_drop_model_pictures(text, expected):
    assert LLM._drop_model_pictures(text) == (text if expected is None else expected)


@pytest.mark.asyncio
async def test_cut_answer_logs_a_warning(mock_ollama_client, caplog):
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": "Half a"}, "done_reason": "length"}

    assert await make_llm().generate_markdown("", None, 0) == "Half a"
    assert "incomplete" in caplog.text


@pytest.mark.asyncio
async def test_warnings_name_the_page(mock_ollama_client, caplog):
    """Test that a warning says which page was cut short or came back empty."""
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": "Half a"}, "done_reason": "length"}
    await make_llm().generate_markdown("", None, 4)
    assert "before the end of page 5 " in caplog.text

    chat.return_value = {"message": {"content": ""}}
    await make_llm(model_name="glm-ocr").generate_markdown("", None, 2)
    assert "gave no text for page 3." in caplog.text


@pytest.mark.asyncio
async def test_deepseek_ocr_asks_again_after_running_to_the_limit(
    mock_ollama_client, caplog
):
    """Test that DeepSeek-OCR gets its document prompt when it repeats itself to the limit."""
    chat = mock_ollama_client.return_value.chat
    looped = {"message": {"content": "A\nA\nA"}, "done_reason": "length"}
    chat.side_effect = [looped, {"message": {"content": "<|docname|># Title"}}]
    llm = make_llm(model_name="deepseek-ocr:3b")

    assert await llm.generate_markdown("", None, 0) == "# Title"
    prompts = [call.kwargs["messages"][0]["content"] for call in chat.call_args_list]
    assert prompts == ["Free OCR.", "<|grounding|>Convert the document to markdown."]
    assert "incomplete" not in caplog.text

    # A second answer that also runs to the limit is no better, so the first one stays
    chat.side_effect = [looped, {"message": {"content": "B"}, "done_reason": "length"}]
    assert await llm.generate_markdown("", None, 0) == "A\nA\nA"
    assert "incomplete" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3.5:2b-q4_K_M", "glm-ocr"])
async def test_cut_answer_is_asked_for_once(mock_ollama_client, model_name):
    """Test that a model with no other prompt to try gets no second try."""
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": "Half a"}, "done_reason": "length"}

    assert await make_llm(model_name=model_name)._ollama("", "") == "Half a"
    chat.assert_called_once()


@pytest.mark.asyncio
async def test_ocr_only_ollama_model_keeps_its_own_sampling_settings(
    mock_ollama_client,
):
    """Test that only general models are sent `temperature` and `top_p`."""
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": "text"}}

    await make_llm(model_name="deepseek-ocr", temperature=0.9)._ollama("", "")
    assert chat.call_args.kwargs["options"] == {"num_ctx": 8192}

    await make_llm(temperature=0.9, top_p=0.5)._ollama("", "")
    assert chat.call_args.kwargs["options"] == {
        "num_ctx": 8192,
        "temperature": 0.9,
        "top_p": 0.5,
    }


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


OLLAMA_IS_OFF = ConnectionError("Failed to connect to Ollama.")


def test_unknown_model_says_that_ollama_did_not_answer():
    with patch("ollama.Client") as client:
        client.return_value.list.side_effect = OLLAMA_IS_OFF
        with pytest.raises(UnsupportedModelError) as exc_info:
            make_llm(model_name="llava:7b")
    message = str(exc_info.value)
    assert message.startswith(
        "Model 'llava:7b' is not a built-in model, and Ollama did not answer"
    )
    assert "Failed to connect to Ollama." in message
    assert "is not supported" not in message
    assert "'gpt-4o' from openai" in message


def test_built_in_ollama_model_says_that_ollama_did_not_answer():
    with patch("ollama.Client") as client:
        client.return_value.show.side_effect = OLLAMA_IS_OFF
        with pytest.raises(LLMError) as exc_info:
            make_llm()._ensure_initialized()
    message = str(exc_info.value)
    assert message == (
        "Ollama did not answer, so qwen3.5:2b-q4_K_M can't be used: "
        "Failed to connect to Ollama."
    )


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
    # A blocked page stays blocked, so it is sent once
    assert client.aio.models.generate_content.call_count == 2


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
    llm = make_llm(
        model_name="gemini-3.5-flash-lite",
        api_key="test-key",
        gemini_config={"http_options": http_options} if http_options else None,
    )
    assert mock_client.call_count == 0
    llm._ensure_initialized()
    llm._new_client()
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
    llm = make_llm(model_name="indra-tiny", furniture=False)
    indra.load.assert_not_called()
    llm._ensure_initialized()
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
        paddle.PaddleOCRVL.assert_not_called()

        png = cv2.imencode(".png", np.full((20, 10, 3), 255, np.uint8))[1]
        result = await llm.generate_markdown(base64.b64encode(png).decode(), None, 0)

    options = paddle.PaddleOCRVL.call_args.kwargs
    assert options["vl_rec_server_url"] == "http://127.0.0.1:11434/v1"
    assert options["use_chart_recognition"] is True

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
        llm = make_llm(model_name="paddleocr-vl")
        llm._ensure_initialized()

    source = "hf.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF"
    client.return_value.pull.assert_called_once_with(source, stream=True)
    client.return_value.create.assert_called_once_with(
        model="paddleocr-vl", from_=source, parameters={"num_ctx": 8192}
    )


def test_paddle_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    with pytest.raises(ImportError, match=r"vision-parse\[paddle\]"):
        make_llm(model_name="paddleocr-vl")


# The first bytes of a JPEG file, which is what tells it from a PNG
JPEG = base64.b64encode(b"\xff\xd8\xff\xe0page").decode()


@pytest.mark.asyncio
@patch("httpx.AsyncClient.post")
async def test_mistral_is_told_that_a_page_is_jpeg(mock_post):
    """Test that a page sent as JPEG is named so, whatever `image_format` is."""
    mock_post.return_value = httpx.Response(200, json={"pages": [{"markdown": "OK"}]})
    llm = make_llm(model_name="mistral-ocr-latest", api_key="test-key")
    assert await llm.generate_markdown(JPEG, None, 0) == "OK"
    assert (
        mock_post.call_args.kwargs["json"]["document"]["image_url"]
        == f"data:image/jpeg;base64,{JPEG}"
    )


@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_openai_is_told_that_a_page_is_jpeg(MockAsyncOpenAI):
    client = AsyncMock()
    MockAsyncOpenAI.return_value = client
    answer = MagicMock(message=MagicMock(content="OK"), finish_reason="stop")
    client.chat.completions.create = AsyncMock(return_value=MagicMock(choices=[answer]))
    llm = make_llm(model_name="gpt-4o", api_key="test-key")

    assert await llm.generate_markdown(JPEG, None, 0) == "OK"
    content = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert content[1]["image_url"]["url"] == f"data:image/jpeg;base64,{JPEG}"


@pytest.mark.asyncio
@patch("google.genai.Client")
async def test_gemini_is_told_that_a_page_is_jpeg(mock_client):
    client = mock_client.return_value
    client.aio = AsyncMock()
    client.aio.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason="STOP")]
    )
    llm = make_llm(model_name="gemini-3.5-flash-lite", api_key="test-key")

    await llm.generate_markdown(JPEG, None, 0)
    page = client.aio.models.generate_content.call_args.kwargs["contents"][0]
    assert page.inline_data.mime_type == "image/jpeg"


def test_llm_close_and_unload_releases_resources(monkeypatch):
    """Test that close() and unload() release local models and close Ollama clients."""
    indra = MagicMock()
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    llm = make_llm(model_name="indra-tiny")
    llm._ensure_initialized()
    assert llm._indra_reader is not None

    llm.close()
    assert llm._indra_reader is None
    assert llm._initialized is False

    # Re-use after close cleanly re-initializes
    llm._ensure_initialized()
    assert llm._indra_reader is not None

    # Ollama unload sends keep_alive=0 and closes the sync HTTP client
    with patch("ollama.Client") as mock_ollama:
        ollama_llm = make_llm(model_name="qwen3.5:2b-q4_K_M")
        ollama_llm._ensure_initialized()
        http_client = MagicMock()
        ollama_llm.client.__dict__["_client"] = http_client

        ollama_llm.unload()
        mock_ollama.return_value.chat.assert_called_once_with(
            model="qwen3.5:2b-q4_K_M", messages=[], keep_alive=0
        )
        http_client.close.assert_called_once()
        assert ollama_llm.client is None
        assert ollama_llm._initialized is False


def test_lazy_image_description_export():
    """Test that ImageDescription remains importable from vision_parse.llm."""
    from vision_parse.llm import ImageDescription

    parsed = ImageDescription.model_validate(ANALYSIS)
    assert parsed.text_detected == "Yes"


def test_large_local_ollama_models_adapt_to_low_ram(monkeypatch, caplog):
    """Test keep_alive, concurrency capping, and warnings for large local Ollama models."""
    from vision_parse import llm as llm_mod

    eight_gb = 8 * 1024 * 1024 * 1024
    monkeypatch.setattr(llm_mod, "get_available_memory_bytes", lambda: eight_gb)

    # 8.5 GB deepseek-ocr on an 8 GB PC: avoids pinning forever (-1), caps parallel slots to 1, warns
    with patch("ollama.Client") as mock_client:
        mock_client.return_value.show.return_value = {
            "details": {"parameter_size": "3B"}
        }
        ds = make_llm(model_name="deepseek-ocr")
        assert ds.keep_alive == "5m"
        assert ds._cap_ollama_workers(8) == 1
        ds._ensure_initialized()
    assert "may exceed available RAM" in caplog.text

    # Explicit OLLAMA_KEEP_ALIVE overrides the automatic low-RAM default
    explicit = make_llm(
        model_name="gemma4:e4b", ollama_config={"OLLAMA_KEEP_ALIVE": -1}
    )
    assert explicit.keep_alive == -1

    # Remote Ollama server is not constrained by local PC RAM
    remote = make_llm(
        model_name="gemma4:e4b",
        ollama_config={"OLLAMA_HOST": "http://192.168.1.50:11434"},
    )
    assert remote.keep_alive == -1
    assert remote._cap_ollama_workers(8) == 8

    # Custom pulled 11B Ollama model picks up parameter_size from a real ShowResponse
    show_resp = ollama.ShowResponse(details={"parameter_size": "11B"}, model_info={})
    with patch("vision_parse.llm.discover_ollama_vision_models") as mock_discover:
        mock_discover.return_value = {"custom-vl:11b": "ollama"}
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.show.return_value = show_resp
            custom = make_llm(model_name="custom-vl:11b")
            custom._ensure_initialized()
            assert custom._ollama_param_size == "11B"
            assert custom.keep_alive == "5m"
            assert custom._cap_ollama_workers(6) == 1


def test_indra_slots_respect_budget_and_cleanup_on_partial_failure(monkeypatch):
    """Test that multi-reader Indra loading reuses the initial reader and cleans up on error."""
    from types import SimpleNamespace

    created = []
    fail_on_third = {"enabled": False}

    def fake_load(**kwargs):
        if fail_on_third["enabled"] and len(created) == 2:
            raise RuntimeError("oom loading worker")
        pool = MagicMock()
        reader = SimpleNamespace(ocr=SimpleNamespace(pool=pool))
        created.append((reader, pool))
        return reader

    fake_indra = SimpleNamespace(__file__="/fake/indra_ocr/__init__.py", load=fake_load)
    monkeypatch.setitem(sys.modules, "indra_ocr", fake_indra)
    monkeypatch.setattr("vision_parse.llm._resolve_indra_model_dir", lambda *a: None)
    monkeypatch.setattr(
        "vision_parse.llm.get_available_memory_bytes", lambda: 16 * 1024**3
    )

    # 1-page init followed by 2-worker parallel call must only load 2 total readers (not 3)
    llm = make_llm(model_name="indra-tiny")
    llm._ensure_initialized()
    assert len(created) == 1
    slots = llm._get_indra_slots(2)
    assert len(slots) == 2
    assert len(created) == 2
    llm.close()
    assert all(pool.shutdown.call_count == 1 for _, pool in created)

    # Partial failure during parallel worker creation must shut down newly created readers
    created.clear()
    fail_on_third["enabled"] = True
    llm2 = make_llm(model_name="indra-tiny")
    with pytest.raises(LLMError, match="oom loading worker"):
        llm2._get_indra_slots(3)
    # Worker #2 succeeded before worker #3 failed and must be shut down without leaking
    assert created[1][1].shutdown.call_count == 1
    llm2.close()


def test_widen_table_headers_with_indented_rows():
    """Test that rows a model starts with a space still count as rows of the table."""
    table = (
        "| Team | Morning |\n| --- | --- |\n | Lead | Count | Lead |\n | A | 1 | 2 |"
    )
    wide = "| Team | Morning |  |\n| --- | --- |---|\n | Lead | Count | Lead |\n | A | 1 | 2 |"
    assert LLM._widen_table_headers(table) == wide


# Pieces of its chat template that DeepSeek-OCR wrote in place of a page, or round one
NOTHING = "</assistant>\n<|user|\n<|im_start|>user\n<|im_end|>"
WRAPPED = (
    "<|im_end|>assistant \r\n<|im_start|>user\n<|im_end|>user \r\n"
    "<|im_start|>Page 12\n<|im_end|>\n</|im_start|>The assistant\nleft.<nl>"
)


@pytest.mark.asyncio
async def test_deepseek_ocr_asks_again_after_an_empty_answer(mock_ollama_client):
    """Test that DeepSeek-OCR gets its document prompt when it answers a page with nothing."""
    chat = mock_ollama_client.return_value.chat
    chat.side_effect = [
        {"message": {"content": NOTHING}},
        {"message": {"content": WRAPPED}},
    ]
    llm = make_llm(model_name="deepseek-ocr")

    assert await llm.generate_markdown("", None, 0) == "Page 12\nThe assistant\nleft."
    prompts = [call.kwargs["messages"][0]["content"] for call in chat.call_args_list]
    assert prompts == ["Free OCR.", "<|grounding|>Convert the document to markdown."]


@pytest.mark.asyncio
async def test_deepseek_ocr_page_with_no_answer_logs_a_warning(
    mock_ollama_client, caplog
):
    """Test that a page left empty by both prompts is reported, as it may hold text."""
    chat = mock_ollama_client.return_value.chat
    chat.return_value = {"message": {"content": NOTHING}}

    assert (
        await make_llm(model_name="deepseek-ocr").generate_markdown("", None, 0) == ""
    )
    assert chat.call_count == 2
    assert "deepseek-ocr gave no text" in caplog.text


def openai_failure(status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://x.test"))
    return openai.APIStatusError("refused", response=response, body=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        {"side_effect": openai_failure(401)},
        {
            "return_value": MagicMock(
                choices=[MagicMock(message=MagicMock(content=None, refusal="refused"))]
            )
        },
        {"side_effect": openai_failure(429)},
        {"side_effect": TimeoutError("refused")},
    ],
)
@patch("openai.AsyncOpenAI")
async def test_openai_page_is_sent_again_by_its_sdk_alone(MockAsyncOpenAI, failure):
    """Test that a failed call is not repeated on top of the tries the OpenAI SDK makes itself."""
    client = AsyncMock()
    MockAsyncOpenAI.return_value = client
    client.chat.completions.create = AsyncMock(**failure)
    llm = make_llm(model_name="gpt-4o", api_key="test-key")

    with pytest.raises(LLMError, match="refused"):
        await llm.generate_markdown("", None, 0)
    assert client.chat.completions.create.call_count == 1


@pytest.mark.parametrize("azure", [False, True])
@pytest.mark.parametrize(
    "settings, max_retries, timeout",
    [({}, 3, 240.0), ({"OPENAI_MAX_RETRIES": 0, "OPENAI_TIMEOUT": 30}, 0, 30)],
)
def test_openai_and_azure_clients_take_the_retry_settings(
    azure, settings, max_retries, timeout
):
    """Test that both services get the tries and the time limit set in `openai_config`."""
    if azure:
        settings = {
            "AZURE_ENDPOINT_URL": "https://test.openai.azure.com/",
            "AZURE_OPENAI_API_KEY": "test-key",
            **settings,
        }
    with patch("openai.AsyncAzureOpenAI" if azure else "openai.AsyncOpenAI") as client:
        llm = make_llm(model_name="gpt-4o", api_key="test-key", openai_config=settings)
        llm._ensure_initialized()
        llm._new_client()

    assert client.call_args.kwargs["max_retries"] == max_retries
    assert client.call_args.kwargs["timeout"] == timeout


@pytest.mark.asyncio
@pytest.mark.parametrize("status, calls", [(401, 1), (429, 3), (500, 3)])
@patch("httpx.AsyncClient.post")
async def test_mistral_error_is_sent_again_only_if_that_can_help(
    mock_post, status, calls
):
    mock_post.return_value = httpx.Response(status, text="refused")
    llm = make_llm(model_name="mistral-ocr-latest", api_key="test-key")

    with patch.object(LLM._mistral.retry, "sleep", AsyncMock()):
        with pytest.raises(LLMError, match=f"{status} refused"):
            await llm.generate_markdown("", None, 0)
    assert mock_post.call_count == calls


@pytest.mark.asyncio
@patch("google.genai.Client")
async def test_gemini_wrong_key_is_sent_once(mock_client):
    client = mock_client.return_value
    client.aio = AsyncMock()
    client.aio.models.generate_content.side_effect = genai_errors.ClientError(
        401, {"error": {"message": "API key not valid"}}
    )
    llm = make_llm(model_name="gemini-3.5-flash-lite", api_key="test-key")

    with patch.object(LLM._gemini.retry, "sleep", AsyncMock()):
        with pytest.raises(LLMError, match="API key not valid"):
            await llm.generate_markdown("", None, 0)
    assert client.aio.models.generate_content.call_count == 1


def test_picture_link_that_the_page_prints_is_kept_as_text():
    """Test that a printed picture link is kept with its marks escaped, so it loads nothing."""
    token = PRINTED_TEXT.set("Write ![chart](figures/\nchart.png) and `x`.")
    try:
        text = "![chart](figures/chart.png)\n\n![made up](figures/other.png)\nEnd"
        kept = LLM._drop_model_pictures(text)
    finally:
        PRINTED_TEXT.reset(token)
    assert kept == "\\!\\[chart\\]\\(figures/chart.png\\)\n\nEnd"


KEPT_LINK = "\\!\\[a\\]\\(http://example.com/a.png\\) end"


@pytest.mark.parametrize(
    "text, kept",
    [
        ("`![a](http://example.com/a.png) end", "`" + KEPT_LINK),
        ("\\![a](http://example.com/a.png) end", "\\" + KEPT_LINK),
        ("``a``![a](http://example.com/a.png) end", "``a``" + KEPT_LINK),
        ("x ` y ![a](http://example.com/a.png) end", "x ` y " + KEPT_LINK),
        # A backtick or an HTML bracket of its own could still be read as markup
        ("![a`b](u.png) end", " end"),
        ("![a](<http://example.com/a.png>) end", " end"),
        ("<!x ![<img src=http://example.com/a.png>](u.png) end", "<!x  end"),
        # Code inside the link is set aside under a number, which the page can't print
        ("![`x`](u.png) end", " end"),
    ],
)
def test_printed_picture_link_stays_text_whatever_is_near_it(text, kept):
    """Test that no backtick, backslash or HTML near a printed picture link makes it a picture again."""
    token = PRINTED_TEXT.set(text + " ![\x000\x00](u.png)")
    try:
        assert LLM._drop_model_pictures(text) == kept
    finally:
        PRINTED_TEXT.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "asked, waits",
    [
        ("20", [20.0, 20.0]),
        ("0.5", [0.5, 0.5]),
        # No time named, one that is no number, and one over a minute keep the usual wait
        (None, [4.0, 4.0]),
        ("soon", [4.0, 4.0]),
        ("3600", [4.0, 4.0]),
    ],
)
@patch("httpx.AsyncClient.post")
async def test_mistral_waits_as_long_as_the_provider_asks(mock_post, asked, waits):
    """Test that the `Retry-After` time of a rate limit is waited before the next try."""
    headers = {} if asked is None else {"Retry-After": asked}
    mock_post.return_value = httpx.Response(429, text="slow down", headers=headers)
    llm = make_llm(model_name="mistral-ocr-latest", api_key="test-key")
    sleep = AsyncMock()

    with patch.object(LLM._mistral.retry, "sleep", sleep):
        with pytest.raises(LLMError, match="429 slow down"):
            await llm.generate_markdown("", None, 0)
    assert [call.args[0] for call in sleep.call_args_list] == waits


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "details, headers, waits",
    [
        # Gemini names the wait in the error body
        ([{"@type": "x/google.rpc.RetryInfo", "retryDelay": "34.5s"}], {}, [34.5] * 2),
        ([{"@type": "x/google.rpc.RetryInfo", "retryDelay": "900ms"}], {}, [0.9] * 2),
        ([{"@type": "x/google.rpc.RetryInfo", "retryDelay": "3600s"}], {}, [4.0] * 2),
        ([{"@type": "x/google.rpc.QuotaFailure"}], {}, [4.0] * 2),
        ([], {"Retry-After": "20"}, [20.0] * 2),
    ],
)
@patch("google.genai.Client")
async def test_gemini_waits_as_long_as_the_provider_asks(
    mock_client, details, headers, waits
):
    """Test that the wait a Gemini rate limit names is kept before the next try."""
    client = mock_client.return_value
    client.aio = AsyncMock()
    client.aio.models.generate_content.side_effect = genai_errors.ClientError(
        429,
        {"error": {"message": "Quota exceeded", "details": details}},
        httpx.Response(429, headers=headers),
    )
    llm = make_llm(model_name="gemini-3.5-flash-lite", api_key="test-key")
    sleep = AsyncMock()

    with patch.object(LLM._gemini.retry, "sleep", sleep):
        with pytest.raises(LLMError, match="Quota exceeded"):
            await llm.generate_markdown("", None, 0)
    assert [call.args[0] for call in sleep.call_args_list] == waits


def chained(error, *causes):
    """Chain errors the way an HTTP library wraps the one it met."""
    link = error
    for cause in causes:
        link.__cause__ = cause
        link = cause
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        ollama.ResponseError("overloaded", 503),
        ollama.ResponseError("too many requests", 429),
        genai_errors.ServerError(
            503, {"error": {"message": "unavailable"}}, httpx.Response(503)
        ),
        ConnectionError("Failed to connect to Ollama"),
        chained(httpx.ReadTimeout("timed out"), TimeoutError()),
        chained(
            openai.APIConnectionError(request=httpx.Request("POST", "http://test")),
            httpx.ConnectError("refused"),
            ConnectionRefusedError(),
        ),
    ],
)
async def test_detailed_extraction_has_one_round_of_tries_when_no_answer_comes(
    mock_ollama_client, failure
):
    """Test that a provider that is down, busy or too slow is not sent the simple request as well."""
    chat = mock_ollama_client.return_value.chat
    chat.side_effect = failure
    llm = make_llm(detailed_extraction=True)

    with patch.object(LLM._ollama.retry, "sleep", AsyncMock()):
        with pytest.raises(LLMError, match="Ollama Model processing failed"):
            await llm.generate_markdown("", None, 0)
    assert chat.call_count == 3


@pytest.mark.asyncio
async def test_detailed_extraction_falls_back_when_its_request_is_refused(
    mock_ollama_client,
):
    """Test that the simple request is still sent when the provider rejects the detailed one."""
    chat = mock_ollama_client.return_value.chat
    chat.side_effect = [
        ollama.ResponseError("format is not supported", 400),
        {"message": {"content": "Simple text"}},
    ]
    llm = make_llm(detailed_extraction=True)

    assert await llm.generate_markdown("", None, 0) == "Simple text"
    assert chat.call_count == 2
