import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch
import pypdfium2 as pdfium  # pypdfium2 library for PDF handling
from vision_parse.parser import PDFPageConfig, VisionParser


# Fixture keeping the tests from downloading a model into the local Ollama
@pytest.fixture(autouse=True)
def mock_ollama_client():
    with patch("ollama.Client"), patch("ollama.AsyncClient") as mock_client:
        mock_client.return_value.chat = AsyncMock(
            return_value={"message": {"content": "# Test Header\n\nTest content"}}
        )
        yield mock_client


# Fixture providing the path to the test PDF file
@pytest.fixture
def pdf_path():
    return Path("tests/Texas-Holdem-Rules.pdf")


# Fixture configuring PDF page rendering settings
@pytest.fixture
def page_config():
    return PDFPageConfig(
        dpi=400,  # High DPI for better image quality
        include_annotations=True,  # Include PDF annotations in output
    )


# Fixture initializing the vision-based markdown parser with specific model settings
@pytest.fixture
def markdown_parser(page_config):
    return VisionParser(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        page_config=page_config,
    )


# Fixture handling PDF document lifecycle with proper cleanup
@pytest.fixture
def pdf_document(pdf_path):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        yield doc
    finally:
        try:
            doc.close()
        except Exception:
            pass
