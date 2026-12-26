import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import asyncio
import base64
import io
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
        "![pictures_image_1_1.png](pictures_image_1_1.png)\n\n"
        "![pictures_image_1_2.png](pictures_image_1_2.png)"
    )
    # Stored at 72 dpi, so it is saved at the lowest resolution a picture gets
    width, height = Image.open("pictures_image_1_1.png").size
    assert abs(width - 200 * 150 / 72) < 3 and abs(height - 100 * 150 / 72) < 3


@pytest.mark.parametrize(
    "stored, dpi, saved",
    [
        # Stored at 150 dpi on a page drawn at 400 dpi
        ((600, 400), 400, (600, 400)),
        # Stored finer than the page is drawn: it is never made larger
        ((1200, 800), 150, (600, 400)),
        # Stored at 36 dpi: saved at 150 dpi, so a small code stays readable
        ((144, 96), 400, (600, 400)),
    ],
)
def test_picture_is_saved_no_finer_than_it_is_stored(
    tmp_path, monkeypatch, stored, dpi, saved
):
    """Test that a page drawn at a high dpi does not make a picture's file larger than its content."""
    monkeypatch.chdir(tmp_path)
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    picture = pdfium.PdfImage.new(pdf)
    picture.set_bitmap(
        pdfium.PdfBitmap.from_pil(Image.effect_noise(stored, 60).convert("RGB"))
    )
    # 4 by 2.67 inches on the page
    picture.set_matrix(pdfium.PdfMatrix().scale(288, 192).translate(60, 500))
    page.insert_obj(picture)
    page.gen_content()
    pdf.save("photo.pdf")

    VisionParser(
        model_name=QWEN, image_mode="url", page_config=PDFPageConfig(dpi=dpi)
    ).convert_pdf("photo.pdf")

    width, height = Image.open("photo_image_1_1.png").size
    assert abs(width - saved[0]) < 3 and abs(height - saved[1]) < 3


def test_tilted_picture_is_measured_by_its_own_area(tmp_path, monkeypatch):
    """Test that a tilted picture, whose box on the page is larger than it, keeps its detail."""
    monkeypatch.chdir(tmp_path)
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    picture = pdfium.PdfImage.new(pdf)
    picture.set_bitmap(
        pdfium.PdfBitmap.from_pil(Image.effect_noise((1200, 800), 60).convert("RGB"))
    )
    # Stored at 300 dpi and turned by 30 degrees
    picture.set_matrix(
        pdfium.PdfMatrix().scale(288, 192).rotate(30).translate(150, 400)
    )
    page.insert_obj(picture)
    page.gen_content()
    pdf.save("tilted.pdf")

    VisionParser(model_name=QWEN, image_mode="url").convert_pdf("tilted.pdf")

    # Its box is 345 by 310 points, saved at 300 dpi
    width, height = Image.open("tilted_image_1_1.png").size
    assert abs(width - 345.4 * 300 / 72) < 4 and abs(height - 310.3 * 300 / 72) < 4


def test_pictures_drawn_in_one_place_are_one_picture():
    """Test that layers of one picture, stored at different sizes, give one cut at the finest size."""
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    for stored in ((144, 96), (864, 576)):
        layer = pdfium.PdfImage.new(pdf)
        layer.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", stored, "navy")))
        layer.set_matrix(pdfium.PdfMatrix().scale(288, 192).translate(60, 500))
        page.insert_obj(layer)
    page.gen_content()

    boxes = get_picture_boxes(page, page.render(scale=400 / 72))

    # The finer layer is stored at 216 dpi
    assert len(boxes) == 1 and boxes[0][2] == 1600
    assert abs(boxes[0][4] - 216 / 400) < 0.01


def test_tiles_of_one_picture_are_joined():
    """Test that a scan stored in pieces gives one box, and pictures apart stay apart."""
    tiles = [(x, y, 100, 50) for x in (10, 110, 210) for y in (20, 70, 121)]
    assert _join_tiles(tiles + [(10, 400, 100, 50)]) == [
        (10, 20, 300, 151),
        (10, 400, 100, 50),
    ]
    # Joined pictures are saved as fine as the finest of them
    assert _join_tiles([(10, 20, 100, 50, 0.4), (110, 20, 100, 50, 0.8)]) == [
        (10, 20, 200, 50, 0.8)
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


def test_drawing_is_saved_as_fine_as_the_page(tmp_path, monkeypatch):
    """Test that a figure made of drawings, which has no stored size, is cut as the page is drawn."""
    monkeypatch.chdir(tmp_path)
    inner = pdfium.PdfDocument.new()
    page = inner.new_page(200, 200)
    picture = pdfium.PdfImage.new(inner)
    picture.set_bitmap(
        pdfium.PdfBitmap.from_pil(Image.effect_noise((32, 32), 60).convert("RGB"))
    )
    picture.set_matrix(pdfium.PdfMatrix().scale(200, 200))
    page.insert_obj(picture)
    page.gen_content()

    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    figure = inner.page_as_xobject(0, pdf).as_pageobject()
    figure.set_matrix(pdfium.PdfMatrix().translate(60, 500))
    page.insert_obj(figure)
    page.gen_content()
    pdf.save("figure.pdf")

    VisionParser(model_name=QWEN, image_mode="url").convert_pdf("figure.pdf")

    width, height = Image.open("figure_image_1_1.png").size
    assert abs(width - 200 * 400 / 72) < 3 and abs(height - 200 * 400 / 72) < 3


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
        # A black square, as a blank page is not sent to the model
        page = pdf.new_page(200, 200)
        square = pdfium.PdfImage.new(pdf)
        square.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", (8, 8))))
        square.set_matrix(pdfium.PdfMatrix().scale(20, 20).translate(90, 90))
        page.insert_obj(square)
        page.gen_content()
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


def test_failed_page_keeps_the_pages_finished_after_it(four_pages):
    parser = VisionParser(model_name=QWEN, enable_concurrency=True, num_workers=4)
    finished = []

    async def page_2_fails_last(base64_encoded, page_image, page_number, boxes):
        if page_number == 1:
            while len(finished) < 3:
                await asyncio.sleep(0)
            raise ValueError("no answer")
        finished.append(page_number)
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = page_2_fails_last
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert exc_info.value.converted_pages == ["Page 1"]
    assert exc_info.value.finished_pages == {1: "Page 1", 3: "Page 3", 4: "Page 4"}


def test_failed_page_lists_the_finished_pages_one_at_a_time(four_pages):
    parser = VisionParser(model_name=QWEN)

    async def fail_on_page_3(base64_encoded, page_image, page_number, boxes):
        if page_number == 2:
            raise ValueError("no answer")
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = fail_on_page_3
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert exc_info.value.finished_pages == {1: "Page 1", 2: "Page 2"}


def test_each_error_has_its_own_pages():
    first, second = VisionParserError("a"), VisionParserError("b")
    first.converted_pages.append("Page 1")
    first.finished_pages[1] = "Page 1"
    assert second.converted_pages == []
    assert second.finished_pages == {}


@pytest.mark.parametrize("enable_concurrency", [True, False])
def test_failed_page_is_skipped_when_asked(four_pages, enable_concurrency, caplog):
    parser = VisionParser(
        model_name=QWEN,
        enable_concurrency=enable_concurrency,
        num_workers=4,
        skip_failed_pages=True,
    )

    async def fail_on_page_3(base64_encoded, page_image, page_number, boxes):
        if page_number == 2:
            raise ValueError("no answer")
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = fail_on_page_3
    assert parser.convert_pdf(four_pages) == ["Page 1", "Page 2", "", "Page 4"]
    assert parser.failed_pages == {3: "Failed to convert page 3: no answer"}
    # The reason can be text from a provider or a model, so the log leaves it out
    assert "Page 3 failed (ValueError) and is left empty." in caplog.text
    assert "no answer" not in caplog.text

    async def every_page_works(base64_encoded, page_image, page_number, boxes):
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = every_page_works
    parser.convert_pdf(four_pages)
    assert parser.failed_pages == {}


@pytest.mark.parametrize("enable_concurrency", [True, False])
def test_failed_pages_come_with_the_pages(four_pages, enable_concurrency):
    """Test that the returned list, still a list of text, carries the reasons of its own call."""
    parser = VisionParser(
        model_name=QWEN,
        enable_concurrency=enable_concurrency,
        num_workers=4,
        skip_failed_pages=True,
    )

    async def fail_on_page_3(base64_encoded, page_image, page_number, boxes):
        if page_number == 2:
            raise ValueError("no answer")
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = fail_on_page_3
    pages = parser.convert_pdf(four_pages)
    assert isinstance(pages, list)
    assert pages == ["Page 1", "Page 2", "", "Page 4"]
    assert pages.failed_pages == {3: "Failed to convert page 3: no answer"}

    async def every_page_works(base64_encoded, page_image, page_number, boxes):
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = every_page_works
    assert parser.convert_pdf(four_pages).failed_pages == {}
    # The next call leaves the reasons of the first one as they were
    assert pages.failed_pages == {3: "Failed to convert page 3: no answer"}


def test_two_callers_of_one_parser_get_their_own_failed_pages(four_pages):
    """Test that a parser shared by two threads gives each call the reasons of its own pages."""
    parser = VisionParser(model_name=QWEN, skip_failed_pages=True)
    first_is_done = threading.Event()

    async def page_2_of_the_first_caller_fails(
        base64_encoded, page_image, page_number, boxes
    ):
        first = threading.current_thread().name == "first"
        if first and page_number == 1:
            raise ValueError("no answer")
        if not first and page_number == 3:
            # The second caller is still at work when the first one has its pages
            first_is_done.wait(10)
        return f"Page {page_number + 1}"

    parser.llm.generate_markdown = page_2_of_the_first_caller_fails
    pages = {}

    def convert(name):
        pages[name] = parser.convert_pdf(four_pages)
        first_is_done.set()

    callers = [
        threading.Thread(target=convert, name=name, args=(name,))
        for name in ("first", "second")
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()

    assert pages["first"] == ["Page 1", "", "Page 3", "Page 4"]
    assert pages["first"].failed_pages == {2: "Failed to convert page 2: no answer"}
    assert pages["second"].failed_pages == {}


@pytest.mark.parametrize(
    "skip_failed_pages, failed", [(True, [1, 2, 3, 4]), (False, [1])]
)
def test_error_carries_the_failed_pages(four_pages, skip_failed_pages, failed):
    """Test that the reasons are on the error too, when no page of the call worked."""
    parser = VisionParser(model_name=QWEN, skip_failed_pages=skip_failed_pages)

    async def fail(base64_encoded, page_image, page_number, boxes):
        raise ValueError("wrong key")

    parser.llm.generate_markdown = fail
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert sorted(exc_info.value.failed_pages) == failed
    assert exc_info.value.failed_pages[1] == "Failed to convert page 1: wrong key"


@pytest.mark.parametrize("enable_concurrency", [True, False])
def test_skipping_still_fails_when_no_page_works(four_pages, enable_concurrency):
    parser = VisionParser(
        model_name=QWEN,
        enable_concurrency=enable_concurrency,
        num_workers=4,
        skip_failed_pages=True,
    )

    async def fail(base64_encoded, page_image, page_number, boxes):
        raise ValueError("wrong key")

    parser.llm.generate_markdown = fail
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert str(exc_info.value) == "Failed to convert page 1: wrong key"
    assert sorted(parser.failed_pages) == [1, 2, 3, 4]


@pytest.mark.parametrize("enable_concurrency", [False, True])
def test_indra_failed_page_is_skipped_when_asked(
    four_pages, monkeypatch, enable_concurrency
):
    indra = MagicMock()
    counter = {"n": 0}

    def fail_on_third(image):
        counter["n"] += 1
        if counter["n"] == 3:
            raise RuntimeError("boom")
        return MagicMock(markdown=f"OK {counter['n']}")

    indra.load.return_value.ocr.side_effect = fail_on_third
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)

    parser = VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name="indra-tiny",
        enable_concurrency=enable_concurrency,
        num_workers=2,
        skip_failed_pages=True,
    )
    pages = parser.convert_pdf(four_pages)
    assert len(pages) == 4
    (failed,) = parser.failed_pages
    assert pages[failed - 1] == ""
    assert parser.failed_pages[failed].endswith("Indra Model processing failed: boom")
    assert all(page.startswith("OK") for page in pages if page)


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
        # The pages are drawn at the same time, so either can reach the model first
        assert all(
            any(f"Test content for page {i}" in page for page in converted_pages)
            for i in range(2)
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


def test_lazy_import_and_init_avoid_heavy_modules():
    """Test that importing vision_parse and creating VisionParser() stay lightweight."""
    import subprocess

    code = (
        "import sys, vision_parse\n"
        "from vision_parse import VisionParser, PDFPageConfig\n"
        "assert 'vision_parse' in sys.modules\n"
        "assert vision_parse.__version__\n"
        "p = VisionParser(model_name='mistral-ocr-latest', api_key='x')\n"
        "heavy = ['cv2','numpy','pypdfium2','httpx','pydantic','jinja2','tqdm','PIL','onnxruntime','huggingface_hub']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert loaded == [], f'unexpectedly loaded: {loaded}'\n"
        "p.close()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_shared_async_client_reused_across_pages(four_pages, mock_ollama_client):
    """Test that convert_pdf creates one async client per document instead of one per page."""
    parser = VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name=QWEN,
        enable_concurrency=True,
        num_workers=4,
    )
    pages = parser.convert_pdf(four_pages)
    assert len(pages) == 4
    assert mock_ollama_client.call_count == 1
    assert mock_ollama_client.return_value.chat.call_count == 4


def test_jpeg_image_format_config_and_encoding(tmp_path):
    """Test optional JPEG page encoding and config validation."""
    with pytest.raises(ValueError, match="image_format"):
        PDFPageConfig(image_format="bmp")
    with pytest.raises(ValueError, match="dpi"):
        PDFPageConfig(dpi=0)

    cfg = PDFPageConfig(dpi=72, image_format="jpeg")
    assert cfg.model_dump() == {
        "dpi": 72,
        "include_annotations": True,
        "image_format": "jpeg",
    }

    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(tmp_path / "one.pdf")

    formats = []

    async def record_format(base64_encoded, *args):
        img = Image.open(io.BytesIO(base64.b64decode(base64_encoded)))
        formats.append(img.format)
        return "ok"

    parser = VisionParser(page_config=cfg, model_name=QWEN)
    parser.llm.generate_markdown = record_format
    assert parser.convert_pdf(tmp_path / "one.pdf") == ["ok"]
    assert formats == ["JPEG"]


def test_page_too_large_as_png_is_sent_as_jpeg(tmp_path, monkeypatch):
    """Test that a scan or photo, which is many times larger as PNG, is sent as JPEG."""
    monkeypatch.setattr("vision_parse.parser.MAX_PNG_BYTES", 20_000)
    noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    pdf = pdfium.PdfDocument.new()
    for picture in (Image.fromarray(noise), Image.new("RGB", (8, 8))):
        page = pdf.new_page(200, 200)
        image = pdfium.PdfImage.new(pdf)
        image.set_bitmap(pdfium.PdfBitmap.from_pil(picture))
        image.set_matrix(pdfium.PdfMatrix().scale(180, 180).translate(10, 10))
        page.insert_obj(image)
        page.gen_content()
    pdf.save(tmp_path / "scan_then_text.pdf")

    formats = []

    async def record_format(base64_encoded, *args):
        img = Image.open(io.BytesIO(base64.b64decode(base64_encoded)))
        formats.append((img.format, img.size))
        return "ok"

    parser = VisionParser(page_config=PDFPageConfig(dpi=72), model_name=QWEN)
    parser.llm.generate_markdown = record_format
    assert parser.convert_pdf(tmp_path / "scan_then_text.pdf") == ["ok", "ok"]
    assert formats == [("JPEG", (200, 200)), ("PNG", (200, 200))]


def test_paddle_warning_names_the_page(four_pages, monkeypatch, caplog):
    """Test that a warning from a reader that runs in this process says which page it is about."""
    monkeypatch.setitem(sys.modules, "paddleocr", MagicMock())
    parser = VisionParser(model_name="paddleocr-vl")

    def read(image):
        parser.llm._warn_incomplete("a table or form was too dense")
        return "text"

    monkeypatch.setattr(parser.llm, "_paddle_from_array", read)
    assert parser.convert_pdf(four_pages) == ["text"] * 4
    assert [f"the end of page {n} " in caplog.text for n in (1, 2, 3, 4)] == [True] * 4


@pytest.mark.parametrize("enable_concurrency", [False, True])
def test_indra_direct_sync_path_and_context_manager(
    four_pages, monkeypatch, enable_concurrency
):
    """Test direct grayscale Indra path, concurrency, error preservation, and context manager."""
    indra = MagicMock()
    calls = []

    def fake_ocr(image):
        calls.append(image.ndim)
        return MagicMock(markdown=f"Page {len(calls)}")

    indra.load.return_value.ocr.side_effect = fake_ocr
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)

    with VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name="indra-tiny",
        enable_concurrency=enable_concurrency,
        num_workers=4,
    ) as parser:
        indra.load.assert_not_called()
        pages = parser.convert_pdf(four_pages)
        assert len(pages) == 4
        assert all(ndim == 2 for ndim in calls)
        assert parser.llm._indra_reader is not None

    assert parser.llm._indra_reader is None
    assert parser.llm._initialized is False


def test_with_block_unloads_ollama_model():
    """Leaving the with block removes the model from Ollama's memory."""
    with patch("ollama.Client") as mock_ollama:
        with VisionParser(model_name="qwen3.5:2b-q4_K_M") as parser:
            parser.llm._ensure_initialized()

        mock_ollama.return_value.chat.assert_called_once_with(
            model="qwen3.5:2b-q4_K_M", messages=[], keep_alive=0
        )
    assert parser.llm.client is None


@pytest.mark.parametrize("enable_concurrency", [False, True])
def test_indra_failed_page_keeps_previous_pages(
    four_pages, monkeypatch, enable_concurrency
):
    """Test that direct local Indra path preserves converted_pages on failure."""
    indra = MagicMock()
    counter = {"n": 0}

    def fail_on_third(image):
        counter["n"] += 1
        if counter["n"] == 3:
            raise RuntimeError("boom")
        return MagicMock(markdown=f"OK {counter['n']}")

    indra.load.return_value.ocr.side_effect = fail_on_third
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)

    parser = VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name="indra-tiny",
        enable_concurrency=enable_concurrency,
        num_workers=2,
    )
    with pytest.raises(VisionParserError) as exc_info:
        parser.convert_pdf(four_pages)
    assert "boom" in str(exc_info.value)
    assert len(exc_info.value.converted_pages) <= 2


def test_low_ram_caps_workers_render_concurrency_and_page_pixels(monkeypatch):
    """Test that low available memory automatically bounds Indra workers, render buffers, and page size."""
    from vision_parse import llm as llm_mod, parser as parser_mod, utils as utils_mod

    monkeypatch.setitem(sys.modules, "indra_ocr", MagicMock())

    # Simulate a 1 GB RAM machine / container
    one_gb = 1024 * 1024 * 1024
    monkeypatch.setattr(utils_mod, "get_available_memory_bytes", lambda: one_gb)
    monkeypatch.setattr(llm_mod, "get_available_memory_bytes", lambda: one_gb)
    monkeypatch.setattr(parser_mod, "get_available_memory_bytes", lambda: one_gb)
    monkeypatch.setattr(utils_mod, "_DEFAULT_NUM_WORKERS", None)

    assert utils_mod.get_default_num_workers() <= 2
    assert VisionParser._max_render_concurrency(8) == 1

    tiny_parser = VisionParser(
        model_name="indra-tiny", enable_concurrency=True, num_workers=8
    )
    assert tiny_parser.llm._cap_indra_workers(8) == 1

    # On a 2 GB machine, indra-tiny allows parallel workers while indra-ocr still stays at 1
    two_gb = 2 * one_gb
    monkeypatch.setattr(llm_mod, "get_available_memory_bytes", lambda: two_gb)
    assert tiny_parser.llm._cap_indra_workers(8) == 3

    full_parser = VisionParser(
        model_name="indra-ocr", enable_concurrency=True, num_workers=8
    )
    assert full_parser.llm._cap_indra_workers(8) == 1

    # Verify OrtOCR's internal ThreadPoolExecutor is shut down cleanly on close()
    fake_pool = MagicMock()
    tiny_parser.llm._indra_reader = MagicMock(ocr=MagicMock(pool=fake_pool))
    tiny_parser.close()
    fake_pool.shutdown.assert_called_once_with(wait=True)


@pytest.mark.parametrize("cores, workers", [(8, 4), (32, 8), (96, 8)])
def test_default_num_workers_stops_at_eight_without_a_gpu(monkeypatch, cores, workers):
    """Test that a server with many cores and no GPU does not convert half that many pages at once."""
    import shutil
    from vision_parse import utils as utils_mod

    monkeypatch.setattr(utils_mod, "_DEFAULT_NUM_WORKERS", None)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(utils_mod, "get_available_memory_bytes", lambda: 256 * 1024**3)

    assert utils_mod.get_default_num_workers() == workers


def test_url_image_mode_leaves_no_orphan_files_on_api_error(tmp_path, monkeypatch):
    """Test that cropping early for low RAM does not write PNG files if the API call fails."""
    monkeypatch.chdir(tmp_path)
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    picture = pdfium.PdfImage.new(pdf)
    picture.set_bitmap(
        pdfium.PdfBitmap.from_pil(Image.effect_noise((200, 100), 60).convert("RGB"))
    )
    picture.set_matrix(pdfium.PdfMatrix().scale(200, 100).translate(60, 500))
    page.insert_obj(picture)
    page.gen_content()
    pdf.save("pic.pdf")

    parser = VisionParser(
        model_name="mistral-ocr-latest",
        api_key="test-key",
        image_mode="url",
        page_config=PDFPageConfig(dpi=72),
    )

    async def fail_api(b64):
        raise RuntimeError("api down")

    parser.llm._mistral = fail_api
    with pytest.raises(VisionParserError, match="api down"):
        parser.convert_pdf("pic.pdf")

    assert list(tmp_path.glob("*.png")) == []


def test_available_memory_detection_and_cgroup_stat_parsing(tmp_path):
    """Test real host RAM detection (including macOS) and Linux cgroup reclaimable cache parsing."""
    from vision_parse.utils import (
        _read_cgroup_reclaimable_bytes,
        get_available_memory_bytes,
    )

    mem = get_available_memory_bytes()
    assert isinstance(mem, int) and mem > 128 * 1024 * 1024

    stat_v2 = tmp_path / "memory.stat"
    stat_v2.write_text("anon 1048576\ninactive_file 536870912\n")
    assert _read_cgroup_reclaimable_bytes(str(stat_v2), ("inactive_file",)) == 536870912

    stat_v1 = tmp_path / "memory_v1.stat"
    stat_v1.write_text("cache 268435456\ntotal_inactive_file 134217728\n")
    assert (
        _read_cgroup_reclaimable_bytes(str(stat_v1), ("total_inactive_file", "cache"))
        == 134217728
    )


def test_shared_parallel_indra_parser_never_races_same_reader(four_pages, monkeypatch):
    """Test that concurrent threads sharing a parallel Indra parser serialize access per reader."""
    import threading
    import time
    from types import SimpleNamespace

    class NonThreadSafeReader:
        def __init__(self):
            self._busy = False
            self._guard = threading.Lock()
            self.ocr_obj = SimpleNamespace(pool=None)

        def ocr(self, image):
            with self._guard:
                assert not self._busy, "concurrent ocr() call on the same Indra reader!"
                self._busy = True
            try:
                time.sleep(0.01)
                return SimpleNamespace(markdown="ok")
            finally:
                with self._guard:
                    self._busy = False

    fake_indra = SimpleNamespace(
        __file__="/fake/indra_ocr/__init__.py",
        load=lambda **kwargs: NonThreadSafeReader(),
    )
    monkeypatch.setitem(sys.modules, "indra_ocr", fake_indra)
    monkeypatch.setattr("vision_parse.llm._resolve_indra_model_dir", lambda *a: None)
    monkeypatch.setattr(
        "vision_parse.llm.get_available_memory_bytes", lambda: 16 * 1024**3
    )

    with VisionParser(
        page_config=PDFPageConfig(dpi=36),
        model_name="indra-tiny",
        enable_concurrency=True,
        num_workers=2,
    ) as parser:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(parser.convert_pdf, [four_pages] * 6))
        assert results == [["ok"] * 4] * 6


def test_blank_page_is_not_sent_to_the_model(tmp_path, mock_ollama_client):
    """Test that an empty page gives no text. A model asked to read one makes text up."""
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(tmp_path / "blank.pdf")

    for image_mode in (None, "url"):
        parser = VisionParser(
            model_name=QWEN, image_mode=image_mode, page_config=PDFPageConfig(dpi=36)
        )
        assert parser.convert_pdf(tmp_path / "blank.pdf") == [""]
    mock_ollama_client.return_value.chat.assert_not_called()


def test_conversion_works_without_stderr(four_pages, monkeypatch):
    """Test that an app with no stderr, such as a windowed one, can convert a PDF."""
    monkeypatch.setattr(sys, "stderr", None)
    parser = VisionParser(model_name=QWEN, page_config=PDFPageConfig(dpi=36))

    async def slow_page(*args):
        # Longer than the time between two updates of the progress bar
        await asyncio.sleep(0.15)
        return "text"

    parser.llm.generate_markdown = slow_page
    assert parser.convert_pdf(four_pages) == ["text"] * 4


def test_tqdm_disable_variable_still_hides_the_bar(four_pages):
    """Test that the parser's own setting for the bar leaves `TQDM_DISABLE=1` in force."""
    import subprocess

    code = (
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "indra = MagicMock()\n"
        "indra.load.return_value.ocr.return_value = MagicMock(markdown='text')\n"
        "sys.modules['indra_ocr'] = indra\n"
        "from vision_parse import VisionParser\n"
        "assert VisionParser().convert_pdf(sys.argv[1]) == ['text'] * 4\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "TQDM_DISABLE"}
    for setting, shown in (({}, True), ({"TQDM_DISABLE": "1"}, False)):
        result = subprocess.run(
            [sys.executable, "-c", code, str(four_pages)],
            env={**env, **setting},
            capture_output=True,
            text=True,
            check=True,
        )
        assert ("Converting pages" in result.stderr) == shown


def picture_pdf(name, pages=1):
    pdf = pdfium.PdfDocument.new()
    for _ in range(pages):
        page = pdf.new_page(612, 792)
        picture = pdfium.PdfImage.new(pdf)
        picture.set_bitmap(
            pdfium.PdfBitmap.from_pil(Image.effect_noise((200, 100), 60).convert("RGB"))
        )
        picture.set_matrix(pdfium.PdfMatrix().scale(200, 100).translate(60, 500))
        page.insert_obj(picture)
        page.gen_content()
    pdf.save(name)


def test_pictures_of_two_pdfs_in_one_folder_are_kept_apart(tmp_path, monkeypatch):
    """Test that picture files carry the PDF's name, so a second PDF does not overwrite them."""
    monkeypatch.chdir(tmp_path)
    parser = VisionParser(
        model_name=QWEN, image_mode="url", page_config=PDFPageConfig(dpi=72)
    )
    for name in ("first.pdf", "second report (2).pdf"):
        picture_pdf(name)
        pages = parser.convert_pdf(name)

    link = "![second_report_2_image_1_1.png](second_report_2_image_1_1.png)"
    assert pages[0].endswith(link)
    assert sorted(path.name for path in tmp_path.glob("*.png")) == [
        "first_image_1_1.png",
        "second_report_2_image_1_1.png",
    ]


@pytest.mark.parametrize("enable_concurrency", [False, True])
def test_indra_pictures_carry_the_pdf_name(tmp_path, monkeypatch, enable_concurrency):
    """Test that the local path names pictures after the PDF, also from its worker threads."""
    monkeypatch.chdir(tmp_path)
    indra = MagicMock()
    indra.load.return_value.ocr.return_value = MagicMock(markdown="text")
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    picture_pdf("scan.pdf", pages=2)

    parser = VisionParser(
        model_name="indra-tiny",
        image_mode="url",
        page_config=PDFPageConfig(dpi=72),
        enable_concurrency=enable_concurrency,
        num_workers=2,
    )
    assert parser.convert_pdf("scan.pdf") == [
        "text\n\n![scan_image_1_1.png](scan_image_1_1.png)",
        "text\n\n![scan_image_2_1.png](scan_image_2_1.png)",
    ]


# A page that prints a picture link as text
LINK_PDF = b"""%PDF-1.7
1 0 obj <</Type/Catalog/Pages 2 0 R>> endobj
2 0 obj <</Type/Pages/Kids[3 0 R]/Count 1>> endobj
3 0 obj <</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>> endobj
4 0 obj <</Length 63>> stream
BT /F1 12 Tf 20 100 Td (![chart]\\(figures/chart.png\\)) Tj ET
endstream endobj
5 0 obj <</Type/Font/Subtype/Type1/BaseFont/Helvetica>> endobj
trailer <</Root 1 0 R>>
"""


def test_picture_link_printed_on_the_page_is_kept(tmp_path, mock_ollama_client):
    """Test that a picture link the page prints stays as text, and a made-up one goes."""
    (tmp_path / "link.pdf").write_bytes(LINK_PDF)
    answer = "Write ![chart](figures/chart.png) here.\n\n![Figure 1](figure1.png)"
    mock_ollama_client.return_value.chat.return_value = {"message": {"content": answer}}

    parser = VisionParser(model_name=QWEN, page_config=PDFPageConfig(dpi=72))
    assert parser.convert_pdf(tmp_path / "link.pdf") == [
        "Write \\!\\[chart\\]\\(figures/chart.png\\) here.\n\n"
    ]


def test_path_given_as_bytes(markdown_parser, four_pages):
    """Test that a path in bytes, as `os.listdir(b".")` gives, is read as a PDF."""
    markdown_parser.llm.generate_markdown = AsyncMock(return_value="text")
    assert markdown_parser.convert_pdf(os.fsencode(four_pages)) == ["text"] * 4


@pytest.mark.parametrize(
    "options, error",
    [
        ({"page_config": {"dpi": 200}}, TypeError),
        ({"num_workers": "4"}, TypeError),
        ({"num_workers": 2.5}, TypeError),
        ({"model_name": None}, TypeError),
        ({"image_mode": "bogus"}, ValueError),
    ],
)
def test_wrong_setting_is_refused_by_name(options, error):
    """Test that a setting of the wrong kind is refused at once, with its name in the message."""
    with pytest.raises(error, match=f"`{next(iter(options))}` must be"):
        VisionParser(**{"model_name": QWEN, **options})


def test_pictures_go_to_the_folder_given(tmp_path, monkeypatch):
    """Test that `image_dir` takes the pictures, so two PDFs with one name keep their own."""
    monkeypatch.chdir(tmp_path)
    parser = VisionParser(
        model_name=QWEN, image_mode="url", page_config=PDFPageConfig(dpi=72)
    )
    for folder in ("a", "b"):
        os.mkdir(folder)
        picture_pdf(f"{folder}/upload.pdf")
        pages = parser.convert_pdf(f"{folder}/upload.pdf", image_dir=f"out/{folder}")
        link = f"![upload_image_1_1.png](out/{folder}/upload_image_1_1.png)"
        assert pages[0].endswith(link)

    assert sorted(path.as_posix() for path in Path(".").rglob("*.png")) == [
        "out/a/upload_image_1_1.png",
        "out/b/upload_image_1_1.png",
    ]


@pytest.mark.parametrize("enable_concurrency", [False, True])
def test_indra_pictures_go_to_the_folder_given(
    tmp_path, monkeypatch, enable_concurrency
):
    """Test that the local path saves into `image_dir` too, also from its worker threads."""
    monkeypatch.chdir(tmp_path)
    indra = MagicMock()
    indra.load.return_value.ocr.return_value = MagicMock(markdown="text")
    monkeypatch.setitem(sys.modules, "indra_ocr", indra)
    picture_pdf("scan.pdf", pages=2)

    parser = VisionParser(
        model_name="indra-tiny",
        image_mode="url",
        page_config=PDFPageConfig(dpi=72),
        enable_concurrency=enable_concurrency,
        num_workers=2,
    )
    assert parser.convert_pdf("scan.pdf", image_dir=Path("pictures")) == [
        "text\n\n![scan_image_1_1.png](pictures/scan_image_1_1.png)",
        "text\n\n![scan_image_2_1.png](pictures/scan_image_2_1.png)",
    ]
    assert len(list(Path("pictures").glob("scan_image_*_1.png"))) == 2


@pytest.mark.asyncio
async def test_picture_folder_is_used_inside_a_running_event_loop(
    tmp_path, monkeypatch
):
    """Test that `image_dir` reaches the thread that converts when a loop already runs."""
    monkeypatch.chdir(tmp_path)
    picture_pdf("scan.pdf")
    parser = VisionParser(
        model_name=QWEN, image_mode="url", page_config=PDFPageConfig(dpi=72)
    )
    pages = parser.convert_pdf("scan.pdf", image_dir="pictures")

    assert pages[0].endswith("![scan_image_1_1.png](pictures/scan_image_1_1.png)")
    assert os.path.isfile("pictures/scan_image_1_1.png")


def test_picture_folder_with_a_space_gives_a_link_that_works(tmp_path, monkeypatch):
    """Test that marks which end a markdown link early are written in their percent form."""
    monkeypatch.chdir(tmp_path)
    picture_pdf("scan.pdf")
    parser = VisionParser(
        model_name=QWEN, image_mode="url", page_config=PDFPageConfig(dpi=72)
    )
    pages = parser.convert_pdf("scan.pdf", image_dir="my pictures (1)/é")

    assert pages[0].endswith(
        "![scan_image_1_1.png](my%20pictures%20%281%29/é/scan_image_1_1.png)"
    )
    assert os.path.isfile("my pictures (1)/é/scan_image_1_1.png")


@pytest.mark.parametrize("image_mode", [None, "base64"])
def test_image_dir_needs_the_url_image_mode(tmp_path, monkeypatch, image_mode):
    """Test that a picture folder is refused when no picture file would be saved."""
    monkeypatch.chdir(tmp_path)
    picture_pdf("scan.pdf")
    parser = VisionParser(model_name=QWEN, image_mode=image_mode)

    with pytest.raises(ValueError, match="`image_dir` needs `image_mode='url'`"):
        parser.convert_pdf("scan.pdf", image_dir="pictures")
    assert not os.path.exists("pictures")


@pytest.mark.parametrize(
    "model_name, option, hint",
    [
        (QWEN, "enable_concurency", "Did you mean `enable_concurrency`?"),
        ("gpt-4o", "skip_failed_page", "Did you mean `skip_failed_pages`?"),
        ("indra-tiny", "detailed_extration", "Did you mean `detailed_extraction`?"),
        # An Ollama model option, which Ollama would drop without a word
        (QWEN, "num_ctxx", "Did you mean `num_ctx`?"),
        ("gpt-4o", "image_format", "`image_format` is a `PDFPageConfig` setting"),
        (QWEN, "dpi", "`dpi` is a `PDFPageConfig` setting"),
        (QWEN, "image_dir", "`image_dir` is an argument of `convert_pdf()`"),
    ],
)
def test_option_that_looks_misspelled_or_misplaced_gets_a_warning(
    monkeypatch, caplog, model_name, option, hint
):
    """Test that an extra option close to a known one is named when the parser is made."""
    monkeypatch.setitem(sys.modules, "indra_ocr", MagicMock())
    VisionParser(model_name=model_name, api_key="test-key", **{option: 1})
    assert f"`{option}`" in caplog.text
    assert hint in caplog.text


def test_options_for_the_model_get_no_warning(monkeypatch, caplog):
    """Test that options meant for the model pass without a word, known to us or not."""
    monkeypatch.setitem(sys.modules, "indra_ocr", MagicMock())
    # `min_p` is an Ollama option that the `ollama` package does not list
    VisionParser(model_name=QWEN, num_ctx=4096, top_k=20, min_p=0.05, seed=1)
    VisionParser(model_name="gpt-4o", api_key="test-key", max_tokens=100, seed=1)
    # Only Ollama models take Ollama's options
    VisionParser(model_name="gpt-4o", api_key="test-key", num_ctxx=4096)
    VisionParser(model_name="indra-tiny", threads=2, furniture=False)
    assert "Did you mean" not in caplog.text
    assert "is a `PDFPageConfig` setting" not in caplog.text
