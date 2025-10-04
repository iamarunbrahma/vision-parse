import pytest
import pypdfium2 as pdfium
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock
from vision_parse.parser import PDFPageConfig, VisionParser


@pytest.fixture(autouse=True, scope="session")
def mock_ollama_library():
    """Mocks the entire ollama library for all tests."""
    mock_ollama = MagicMock()

    # Mock Client
    mock_client_instance = MagicMock()
    mock_client_instance.show.return_value = {}
    mock_client_instance.chat.return_value = {"message": {"content": "mocked response"}}
    mock_ollama.Client.return_value = mock_client_instance

    # Mock AsyncClient
    mock_async_client_instance = AsyncMock()
    mock_async_client_instance.chat.return_value = {"message": {"content": "mocked async response"}}
    mock_ollama.AsyncClient.return_value = mock_async_client_instance

    with patch.dict('sys.modules', {'ollama': mock_ollama}):
        yield


@pytest.fixture(scope="session")
def pdf_path() -> Path:
    """Return the path to the test PDF file."""
    return Path(__file__).parent / "Texas-Holdem-Rules.pdf"


@pytest.fixture(scope="session")
def pdf_document(pdf_path) -> pdfium.PdfDocument:
    """Return a PdfDocument object for the test PDF."""
    return pdfium.PdfDocument(pdf_path)


@pytest.fixture(scope="function")
def page_config() -> PDFPageConfig:
    """Return a default PDFPageConfig object."""
    return PDFPageConfig()


@pytest.fixture(scope="function")
def markdown_parser() -> VisionParser:
    """Return a VisionParser object with default settings."""
    parser = VisionParser(
        page_config=PDFPageConfig(dpi=300),
        model_name="llama3.2-vision:11b",
        temperature=0.7,
        top_p=0.7,
    )
    return parser