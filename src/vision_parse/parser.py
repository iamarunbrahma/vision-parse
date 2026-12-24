import pypdfium2 as pdfium  # pypdfium2 library for PDF processing
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Union, Literal, Any
from tqdm import tqdm
import base64
import io
from pydantic import BaseModel
import asyncio
from .utils import get_default_num_workers, get_picture_boxes
from .llm import LLM
from concurrent.futures import Future
from threading import Event, Lock, Thread
import numpy as np
import logging
import warnings

_logger = logging.getLogger(__name__)

# A PDF can state any page size, and each pixel takes about 7 bytes while a page is drawn
MAX_PAGE_PIXELS = 100_000_000
# PDFium leaves out text that is more than about 32,000 pixels from the top
MAX_PAGE_SIDE = 30_000

# PDFium crashes the whole process when two threads use it at the same time
_PDFIUM_LOCK = Lock()


class PDFPageConfig(BaseModel):
    """Configuration settings for PDF page conversion."""

    dpi: int = 400  # Resolution for PDF to image conversion
    include_annotations: bool = True  # Include PDF annotations and filled form fields


class UnsupportedFileError(Exception):
    """Custom exception for handling unsupported file errors."""

    pass


class VisionParserError(Exception):
    """Custom exception for handling Markdown Parser errors."""

    # Markdown of the pages before the one that failed
    converted_pages: List[str] = []


class VisionParser:
    """Convert PDF pages to base64-encoded images and then extract text from the images in markdown format."""

    def __init__(
        self,
        page_config: Optional[PDFPageConfig] = None,
        model_name: str = "indra-tiny",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.7,
        ollama_config: Optional[Dict] = None,
        openai_config: Optional[Dict] = None,
        gemini_config: Optional[Dict] = None,
        image_mode: Literal["url", "base64", None] = None,
        custom_prompt: Optional[str] = None,
        detailed_extraction: bool = False,
        extraction_complexity: bool = False,
        enable_concurrency: bool = False,
        num_workers: Optional[int] = None,
        **kwargs: Any,
    ):
        """Initialize parser with PDFPageConfig and LLM configuration."""
        self.page_config = page_config or PDFPageConfig()
        self.num_workers = (
            num_workers if num_workers is not None else get_default_num_workers()
        )
        self.enable_concurrency = enable_concurrency

        if enable_concurrency and self.num_workers < 1:
            raise ValueError("`num_workers` must be 1 or more")

        if extraction_complexity:
            if not detailed_extraction:
                detailed_extraction = True
                warnings.warn(
                    "`extraction_complexity` is deprecated, and was renamed to `detailed_extraction`.",
                    DeprecationWarning,
                )

            else:
                raise ValueError(
                    "`extraction_complexity` is deprecated, and was renamed to `detailed_extraction`. Please use `detailed_extraction` instead."
                )

        self.llm = LLM(
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            ollama_config=ollama_config,
            openai_config=openai_config,
            gemini_config=gemini_config,
            image_mode=image_mode,
            detailed_extraction=detailed_extraction,
            custom_prompt=custom_prompt,
            **kwargs,
        )
        if page_config is None and self.llm.provider in ("indra", "paddle"):
            # These are made for about 200 dpi, and are slower at the default
            self.page_config = PDFPageConfig(dpi=200)

    def _draw_page(
        self, pdf_document: pdfium.PdfDocument, page_number: int, stop: Event
    ) -> Tuple[str, Optional[np.ndarray], Optional[List[Tuple[int, int, int, int]]]]:
        """Draw a page as base64-encoded PNG, and as an array with its picture boxes for image_mode."""
        with _PDFIUM_LOCK:
            if stop.is_set():
                raise VisionParserError("The conversion was interrupted")
            page = pdf_document.get_page(page_number)
            bitmap = None
            try:
                scale = self.page_config.dpi / 72
                width, height = page.get_size()
                max_scale = min(
                    (MAX_PAGE_PIXELS / max(width * height, 1)) ** 0.5,
                    MAX_PAGE_SIDE / max(width, height, 1),
                )
                if scale > max_scale:
                    scale = max_scale
                    _logger.warning(
                        "Page %d is too large for %d dpi, so it is drawn at %d dpi",
                        page_number + 1,
                        self.page_config.dpi,
                        scale * 72,
                    )

                # Create high-quality image from PDF page using pypdfium2, which
                # already applies the rotation stored in the page
                bitmap = page.render(
                    scale=scale,
                    rev_byteorder=False,  # Keep BGR format for consistency
                    draw_annots=self.page_config.include_annotations,
                    may_draw_forms=self.page_config.include_annotations,
                )

                # Convert bitmap to PIL Image and then to base64 PNG
                buffer = io.BytesIO()
                bitmap.to_pil().save(buffer, format="PNG")
                base64_encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

                if self.llm.image_mode is None:
                    return base64_encoded, None, None

                page_image = np.array(bitmap.to_numpy())
                return base64_encoded, page_image, get_picture_boxes(page, bitmap)
            finally:
                # Clean up to free memory
                if bitmap is not None:
                    bitmap.close()
                page.close()

    async def _convert_page(
        self, pdf_document: pdfium.PdfDocument, page_number: int, stop: Event
    ) -> str:
        """Convert a single PDF page into base64-encoded PNG and extract markdown formatted text."""
        try:
            base64_encoded, page_image, picture_boxes = self._draw_page(
                pdf_document, page_number, stop
            )
            return await self.llm.generate_markdown(
                base64_encoded, page_image, page_number, picture_boxes
            )
        except Exception as e:
            raise VisionParserError(
                f"Failed to convert page {page_number + 1}: {str(e)}"
            ) from e

    async def _convert_document(self, pdf_path: Path, stop: Event) -> List[str]:
        """Convert the pages one by one, or in batches of num_workers with concurrency enabled."""
        batch_size = self.num_workers if self.enable_concurrency else 1
        converted_pages = []

        with _PDFIUM_LOCK:
            pdf_document = pdfium.PdfDocument(pdf_path)
        try:
            with _PDFIUM_LOCK:
                if self.page_config.include_annotations:
                    # Without this, PDFium leaves out what was filled into a form
                    pdf_document.init_forms()
                total_pages = len(pdf_document)

            with tqdm(
                total=total_pages,
                desc="Converting pages in PDF file into markdown format",
            ) as pbar:
                for start in range(0, total_pages, batch_size):
                    if stop.is_set():
                        break
                    batch = range(start, min(start + batch_size, total_pages))
                    results = await asyncio.gather(
                        *(
                            self._convert_page(pdf_document, number, stop)
                            for number in batch
                        ),
                        return_exceptions=True,
                    )
                    for page in results:
                        if isinstance(page, BaseException):
                            raise page
                        converted_pages.append(page)
                    pbar.update(len(batch))

            return converted_pages
        except VisionParserError as e:
            e.converted_pages = converted_pages
            raise
        finally:
            with _PDFIUM_LOCK:
                pdf_document.close()

    def convert_pdf(self, pdf_path: Union[str, Path]) -> List[str]:
        """Convert all pages in the given PDF file to markdown text."""
        pdf_path = Path(pdf_path)

        if not pdf_path.exists() or not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise UnsupportedFileError(f"File is not a PDF: {pdf_path}")

        result = Future()
        stop = Event()

        def run() -> None:
            try:
                result.set_result(asyncio.run(self._convert_document(pdf_path, stop)))
            except BaseException as e:
                result.set_exception(e)

        # A new thread has its own event loop; notebooks and web apps already run one here
        Thread(target=run, daemon=True).start()
        try:
            return result.result()
        except KeyboardInterrupt:
            # Leaving Python while PDFium draws a page crashes, so wait for that page
            stop.set()
            with _PDFIUM_LOCK:
                raise
        except VisionParserError:
            raise
        except Exception as e:
            raise VisionParserError(
                f"Failed to convert PDF file into markdown content: {str(e)}"
            ) from e
        finally:
            # After an interrupt, the thread stops at the end of the current batch
            stop.set()
