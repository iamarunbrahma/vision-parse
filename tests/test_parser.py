import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from vision_parse import (
    VisionParserError,
    UnsupportedFileError,
    VisionParser,
    PDFPageConfig,
)
from vision_parse.utils import ImageData, _join_tiles, get_picture_boxes

QWEN = "qwen3.5:2b-q4_K_M"


def test_convert_pdf_nonexistent_file(markdown_parser):
    """Test error handling for non-existent PDF files."""
    with pytest.raises(FileNotFoundError) as exc_info:
        markdown_parser.convert_pdf("non-existent.pdf")
    assert "PDF file not found" in str(exc_info.value)


def test_convert_pdf_invalid_file(markdown_parser, tmp_path):
    """Test error handling for invalid file types."""
    # Create a temporary text file
    invalid_file = tmp_path / "test.txt"
    invalid_file.write_text("test content")

    with pytest.raises(UnsupportedFileError) as exc_info:
        markdown_parser.convert_pdf(invalid_file)
    assert "File is not a PDF" in str(exc_info.value)


def test_rotated_page_is_drawn_upright(markdown_parser, tmp_path):
    """Test that a page stored with a rotation is turned once and drawn at the given DPI."""
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(612, 792).set_rotation(90)
    pdf.save(tmp_path / "rotated.pdf")

    sizes = []

    async def record_size(base64_encoded, *args):
        png = io.BytesIO(base64.b64decode(base64_encoded))
        sizes.append(Image.open(png).size)
        return ""

    markdown_parser.llm.generate_markdown = record_size
    markdown_parser.convert_pdf(tmp_path / "rotated.pdf")
    assert sizes == [(4400, 3400)]


@pytest.mark.parametrize(
    "width, height, drawn",
    [(612, 792, (880, 1138)), (0.001, 10_000_000, (1, 30_000))],
)
def test_large_page_is_drawn_smaller(
    markdown_parser, tmp_path, monkeypatch, caplog, width, height, drawn
):
    """Test that the page size stated in a PDF can't use up the memory."""
    monkeypatch.setattr("vision_parse.parser.MAX_PAGE_PIXELS", 1_000_000)
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(width, height)
    pdf.save(tmp_path / "large.pdf")

    sizes = []

    async def record_size(base64_encoded, *args):
        png = io.BytesIO(base64.b64decode(base64_encoded))
        sizes.append(Image.open(png).size)
        return ""

    markdown_parser.llm.generate_markdown = record_size
    markdown_parser.convert_pdf(tmp_path / "large.pdf")
    assert sizes == [drawn]
    assert "Page 1 is too large" in caplog.text


def test_picture_links_without_detailed_extraction(tmp_path, monkeypatch):
    """Test that image_mode works in simple mode and finds each picture stored in the PDF."""
    monkeypatch.chdir(tmp_path)
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    for left in (330, 60):
        picture = pdfium.PdfImage.new(pdf)
        picture.set_bitmap(
            pdfium.PdfBitmap.from_pil(Image.effect_noise((200, 100), 60).convert("RGB"))
        )
        picture.set_matrix(pdfium.PdfMatrix().scale(200, 100).translate(left, 500))
        page.insert_obj(picture)
    page.gen_content()
    pdf.save("pictures.pdf")

    pages = VisionParser(model_name=QWEN, image_mode="url").convert_pdf("pictures.pdf")

    assert pages[0].endswith(
        "![image_1_1.png](image_1_1.png)\n\n![image_1_2.png](image_1_2.png)"
    )
    width, height = Image.open("image_1_1.png").size
    assert abs(width - 200 * 400 / 72) < 3 and abs(height - 100 * 400 / 72) < 3


def test_tiles_of_one_picture_are_joined():
    """Test that a scan stored in pieces gives one box, and pictures apart stay apart."""
    tiles = [(x, y, 100, 50) for x in (10, 110, 210) for y in (20, 70, 121)]
    assert _join_tiles(tiles + [(10, 400, 100, 50)]) == [
        (10, 20, 300, 151),
        (10, 400, 100, 50),
    ]


def test_form_around_the_whole_page_is_no_picture():
    """Test that a stamped page, which is one large form, is not taken for a picture."""
    inner = pdfium.PdfDocument.new()
    page = inner.new_page(400, 400)
    noise = Image.effect_noise((64, 64), 60).convert("RGB")
    for left, bottom in ((10, 10), (290, 290)):
        picture = pdfium.PdfImage.new(inner)
        picture.set_bitmap(pdfium.PdfBitmap.from_pil(noise))
        picture.set_matrix(pdfium.PdfMatrix().scale(100, 100).translate(left, bottom))
        page.insert_obj(picture)
    page.gen_content()

    pdf = pdfium.PdfDocument.new()
    whole, part = pdf.new_page(400, 400), pdf.new_page(400, 400)
    form = inner.page_as_xobject(0, pdf)
    whole.insert_obj(form.as_pageobject())
    small = form.as_pageobject()
    small.set_matrix(pdfium.PdfMatrix().scale(0.5, 0.5))
    part.insert_obj(small)
    for page in (whole, part):
        page.gen_content()
    assert get_picture_boxes(whole, whole.render()) == []
    assert len(get_picture_boxes(part, part.render())) == 1


def test_overlapping_pictures_are_limited(tmp_path, monkeypatch):
    """Test that a small PDF can't fill the disk with cuts of the same page."""
    monkeypatch.chdir(tmp_path)
    page = np.zeros((1000, 1000, 3), np.uint8)
    boxes = [(x, 0, 900, 1000) for x in range(100)]
    assert len(ImageData.extract_images(page, "url", 0, boxes=boxes)) == 4


# A page with a filled-in form field that draws a black box
FORM_PDF = b"""%PDF-1.7
1 0 obj <</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[4 0 R]>>>> endobj
2 0 obj <</Type/Pages/Kids[3 0 R]/Count 1>> endobj
3 0 obj <</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[4 0 R]>> endobj
4 0 obj <</Type/Annot/Subtype/Widget/FT/Tx/T(name)/V(Jo)/Rect[50 50 150 150]/F 4/AP<</N 5 0 R>>>> endobj
5 0 obj <</Type/XObject/Subtype/Form/BBox[0 0 100 100]/Length 18>> stream
0 0 100 100 re f
endstream endobj
trailer <</Root 1 0 R>>
"""


@pytest.mark.parametrize("include_annotations, darkest", [(True, 0), (False, 255)])
def test_filled_form_fields_are_drawn(tmp_path, include_annotations, darkest):
    """Test that what was filled into a form reaches the model."""
    (tmp_path / "form.pdf").write_bytes(FORM_PDF)
    parser = VisionParser(
        page_config=PDFPageConfig(include_annotations=include_annotations),
        model_name=QWEN,
    )
    pages = []

    async def record_page(base64_encoded, *args):
        pages.append(Image.open(io.BytesIO(base64.b64decode(base64_encoded))))
        return ""

    parser.llm.generate_markdown = record_page
    parser.convert_pdf(tmp_path / "form.pdf")
    assert pages[0].convert("L").getextrema()[0] == darkest


@pytest.fixture
def four_pages(tmp_path):
    pdf = pdfium.PdfDocument.new()
    for _ in range(4):
        pdf.new_page(200, 200)
    pdf.save(tmp_path / "four_pages.pdf")
    return tmp_path / "four_pages.pdf"


@pytest.mark.parametrize("enable_concurrency", [True, False])
def test_one_parser_in_several_threads(four_pages, enable_concurrency):
    """Test that threads can share a parser. PDFium crashes if they enter it together."""
    parser = VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name=QWEN,
        enable_concurrency=enable_concurrency,
    )
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(parser.convert_pdf, [four_pages] * 12))
    assert results == [["# Test Header\n\nTest content"] * 4] * 12


@pytest.mark.parametrize("enable_concurrency", [True, False])
def test_failed_page_keeps_the_pages_before_it(four_pages, enable_concurrency):
    parser = VisionParser(
        model_name=QWEN, enable_concurrency=enable_concurrency, num_workers=4
    )

    async def fail_on_page_3(base64_encoded, page_image, page_number, boxes):
        if page_number == 2:
            raise ValueError("no answer")
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = fail_on_page_3
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert str(exc_info.value) == "Failed to convert page 3: no answer"
    assert exc_info.value.converted_pages == ["Page 1", "Page 2"]


def test_convert_pdf_integration(markdown_parser, pdf_path):
    """Integration test for PDF to markdown conversion."""
    converted_pages = markdown_parser.convert_pdf(pdf_path)
    assert isinstance(converted_pages, list)
    assert len(converted_pages) > 0
    assert any(
        isinstance(page, str) and len(page.strip()) > 0 for page in converted_pages
    )


def test_convert_pdf_vision_parser_error(markdown_parser, monkeypatch, pdf_path):
    """Test VisionParserError handling in convert_pdf method."""

    def mock_convert_page(*args, **kwargs):
        raise Exception("Failed to process page")

    monkeypatch.setattr(markdown_parser, "_convert_page", mock_convert_page)

    with pytest.raises(VisionParserError) as exc_info:
        markdown_parser.convert_pdf(pdf_path)
    assert "Failed to process page" in str(exc_info.value)


@pytest.mark.asyncio
@patch("ollama.AsyncClient")
@patch("tqdm.tqdm")
async def test_parser_with_base64_image_mode(mock_tqdm, mock_async_client, pdf_path):
    """Test parser with base64 image mode configuration."""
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

    parser = VisionParser(
        page_config=PDFPageConfig(dpi=300),
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        image_mode="base64",
        detailed_extraction=True,
        enable_concurrency=True,
    )

    # Mock the PDF document
    with patch("pypdfium2.PdfDocument") as mock_open:
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_bitmap = MagicMock()
        mock_bitmap.to_numpy.return_value = b"\x00" * (
            200 * 200 * 3
        )  # Create correct size buffer
        mock_bitmap.to_pil.return_value = MagicMock()
        mock_bitmap.close = MagicMock()
        mock_page.render.return_value = mock_bitmap
        mock_page.get_rotation.return_value = 0
        mock_page.get_size.return_value = (612, 792)
        mock_doc.__len__.return_value = 1
        mock_doc.get_page.return_value = mock_page
        mock_open.return_value = mock_doc

        # Mock tqdm
        mock_progress = MagicMock()
        mock_tqdm.return_value.__enter__.return_value = mock_progress

        converted_pages = parser.convert_pdf(pdf_path)
        assert isinstance(converted_pages, list)
        assert len(converted_pages) > 0
        # Check if any page contains base64 image data
        assert any("data:image/png;base64," in page for page in converted_pages if page)
        assert mock_chat.call_count == 2


@pytest.mark.asyncio
@patch("ollama.AsyncClient")
@patch("tqdm.tqdm")
async def test_parser_with_concurrent_processing(
    mock_tqdm, mock_async_client, pdf_path
):
    """Test parser with concurrent processing enabled."""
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
                        "extracted_text": f"Test content for page {i}",
                        "confidence_score_text": 0.9,
                    }
                )
            }
        }
        for i in range(2)
    ] + [
        {"message": {"content": f"# Page {i}\n\nTest content for page {i}"}}
        for i in range(2)
    ]
    mock_client.chat = mock_chat

    parser = VisionParser(
        page_config=PDFPageConfig(dpi=300),
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        enable_concurrency=True,
    )

    # Mock the PDF document
    with patch("pypdfium2.PdfDocument") as mock_open:
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_bitmap = MagicMock()
        mock_bitmap.to_numpy.return_value = b"\x00" * (
            200 * 200 * 3
        )  # Create correct size buffer
        mock_bitmap.to_pil.return_value = MagicMock()
        mock_bitmap.close = MagicMock()
        mock_page.render.return_value = mock_bitmap
        mock_page.get_rotation.return_value = 0
        mock_page.get_size.return_value = (612, 792)
        mock_doc.__len__.return_value = 2
        mock_doc.get_page.return_value = mock_page
        mock_open.return_value = mock_doc

        # Mock tqdm
        mock_progress = MagicMock()
        mock_tqdm.return_value.__enter__.return_value = mock_progress

        converted_pages = parser.convert_pdf(pdf_path)
        assert isinstance(converted_pages, list)
        assert len(converted_pages) > 0
        assert mock_chat.call_count == 2
        assert all(
            f"Test content for page {i}" in page
            for i, page in enumerate(converted_pages)
        )


def test_parser_with_custom_page_config():
    """Test parser initialization with custom page configuration."""
    custom_config = PDFPageConfig(
        dpi=600,
        include_annotations=False,
    )
    parser = VisionParser(
        page_config=custom_config,
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
    )
    assert parser.page_config.dpi == 600
    assert not parser.page_config.include_annotations


def test_parser_with_ollama_config():
    ollama_config = {
        "OLLAMA_HOST": "http://localhost:11434",
        "OLLAMA_NUM_GPU": "1",
        "OLLAMA_NUM_THREAD": "4",
    }
    parser = VisionParser(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        ollama_config=ollama_config,
    )
    assert parser.llm.ollama_config == ollama_config


def test_parser_custom_num_workers():
    custom_num_workers = 10
    parser = VisionParser(
        model_name="qwen3.5:2b-q4_K_M",
        temperature=0.7,
        top_p=0.7,
        num_workers=custom_num_workers,
    )
    assert parser.num_workers == custom_num_workers


def test_parser_rejects_zero_workers():
    with pytest.raises(ValueError, match="num_workers"):
        VisionParser(model_name=QWEN, enable_concurrency=True, num_workers=0)
    VisionParser(model_name=QWEN, num_workers=0)


def test_default_model(monkeypatch):
    """Test that plain VisionParser() uses indra-tiny, at the 200 dpi it is made for."""
    monkeypatch.setitem(sys.modules, "indra_ocr", MagicMock())
    parser = VisionParser()
    assert parser.llm.model_name == "indra-tiny"
    assert parser.page_config.dpi == 200
    assert VisionParser(page_config=PDFPageConfig(dpi=300)).page_config.dpi == 300
