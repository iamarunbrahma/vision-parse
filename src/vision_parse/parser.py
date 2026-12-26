from __future__ import annotations

from numbers import Integral
import os
import sys
from threading import Event, Lock

from .llm import LLM
from .utils import (
    PAGE_NAME,
    PICTURE_PREFIX,
    PRINTED_TEXT,
    get_available_memory_bytes,
    get_default_num_workers,
    get_picture_boxes,
)

_LOGGER = None

# A PDF can state any page size, and each pixel takes about 7 bytes while a page is drawn
MAX_PAGE_PIXELS = 100_000_000
# PDFium leaves out text that is more than about 32,000 pixels from the top
MAX_PAGE_SIDE = 30_000
# A page of text is a few MB as PNG. A scan or photo can be 40 MB, which is slow to send
# and more than Gemini takes in one request (20 MB), so such a page is sent as JPEG
MAX_PNG_BYTES = 8 * 1024 * 1024

# PDFium crashes the whole process when two threads use it at the same time
_PDFIUM_LOCK = Lock()


def _get_logger():
    global _LOGGER
    if _LOGGER is None:
        import logging

        _LOGGER = logging.getLogger(__name__)
    return _LOGGER


def _bar_options() -> dict:
    """Switch the progress bar off in an app with no stderr, such as a windowed one, where it fails."""
    # Nothing is passed otherwise, as that would overrule the `TQDM_DISABLE` variable
    return {"disable": True} if sys.stderr is None else {}


def _picture_prefix(pdf_path: str) -> str:
    """Give the start of a PDF's picture file names, so two PDFs in one folder keep their own."""
    import re

    name = os.path.splitext(os.path.basename(pdf_path))[0]
    # A space or a bracket would break the markdown link to the file
    name = re.sub(r"[^\w.-]+", "_", name).strip("_.")
    return f"{name}_" if name else ""


class PDFPageConfig:
    """Configuration settings for PDF page conversion."""

    __slots__ = ("dpi", "include_annotations", "image_format")

    def __init__(
        self,
        dpi: int = 400,
        include_annotations: bool = True,
        image_format: str = "png",
    ):
        dpi = int(dpi)
        if dpi < 1:
            raise ValueError("`dpi` must be 1 or more")
        if image_format not in ("png", "jpeg"):
            raise ValueError("`image_format` must be 'png' or 'jpeg'")
        self.dpi = dpi
        self.include_annotations = bool(include_annotations)
        self.image_format = image_format

    def model_dump(self) -> dict:
        return {
            "dpi": self.dpi,
            "include_annotations": self.include_annotations,
            "image_format": self.image_format,
        }

    def __repr__(self) -> str:
        return (
            f"PDFPageConfig(dpi={self.dpi!r}, "
            f"include_annotations={self.include_annotations!r}, "
            f"image_format={self.image_format!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PDFPageConfig):
            return NotImplemented
        return (
            self.dpi == other.dpi
            and self.include_annotations == other.include_annotations
            and self.image_format == other.image_format
        )


class UnsupportedFileError(Exception):
    """Custom exception for handling unsupported file errors."""

    pass


def _warn_about_options(options: dict, provider: str) -> None:
    """Name each extra option that looks like a misplaced or misspelled setting.

    Extra options go to the model as they are, so a slip in a name shows only when a
    page is converted, or never: Ollama drops an option it does not know.
    """
    import difflib
    import inspect

    known = [
        name
        for name in inspect.signature(VisionParser.__init__).parameters
        if name not in ("self", "kwargs")
    ]
    if provider == "ollama":
        import ollama

        # Ollama takes more options than the package lists, so a name is not
        # wrong for being absent here, only for being close to one that is here
        known += ollama.Options.model_fields

    for name in options:
        if name in known:
            continue
        if name in PDFPageConfig.__slots__:
            what = "is a `PDFPageConfig` setting"
            fix = f"Use `page_config=PDFPageConfig({name}=...)`."
        elif name == "image_dir":
            what, fix = "is an argument of `convert_pdf()`", "Give it there."
        else:
            close = difflib.get_close_matches(name, known, n=1, cutoff=0.85)
            if not close:
                continue
            what, fix = "is not a known option", f"Did you mean `{close[0]}`?"
        _get_logger().warning(
            "`%s` %s, so it is passed to the model as it is. %s", name, what, fix
        )


class VisionParserError(Exception):
    """Custom exception for handling Markdown Parser errors."""

    def __init__(self, *args):
        super().__init__(*args)
        # Markdown of the pages before the one that failed
        self.converted_pages: list[str] = []
        # Markdown of every page that was finished, by page number (from 1). With
        # `enable_concurrency`, this can hold pages after the one that failed
        self.finished_pages: dict[int, str] = {}
        # Why each page that failed in this call failed, by page number (from 1)
        self.failed_pages: dict[int, str] = {}


class ConvertedPages(list):
    """The markdown of each page, with the reasons for the pages that failed."""

    def __init__(self, pages, failed_pages: dict[int, str]):
        super().__init__(pages)
        # Why each page that failed in this call failed, by page number (from 1).
        # It is kept here as one parser can serve several callers at once
        self.failed_pages = failed_pages


class VisionParser:
    """Convert PDF pages to images and extract markdown text using Vision LLMs or local OCR."""

    def __init__(
        self,
        page_config: PDFPageConfig | None = None,
        model_name: str = "indra-tiny",
        api_key: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.7,
        ollama_config: dict | None = None,
        openai_config: dict | None = None,
        gemini_config: dict | None = None,
        image_mode: str | None = None,
        custom_prompt: str | None = None,
        detailed_extraction: bool = False,
        extraction_complexity: bool = False,
        enable_concurrency: bool = False,
        num_workers: int | None = None,
        skip_failed_pages: bool = False,
        **kwargs,
    ):
        """Initialize parser with PDFPageConfig and LLM configuration."""
        if page_config is not None and not isinstance(page_config, PDFPageConfig):
            raise TypeError("`page_config` must be a `PDFPageConfig`")
        if num_workers is not None and not isinstance(num_workers, Integral):
            raise TypeError("`num_workers` must be a whole number")
        self.page_config = page_config or PDFPageConfig()
        self.num_workers = (
            num_workers if num_workers is not None else get_default_num_workers()
        )
        self.enable_concurrency = enable_concurrency
        self.skip_failed_pages = skip_failed_pages
        # The `failed_pages` of the latest `convert_pdf` call. With several callers at
        # once it is the one that ended last, so each reads it from its own result
        self.failed_pages: dict[int, str] = {}

        if enable_concurrency and self.num_workers < 1:
            raise ValueError("`num_workers` must be 1 or more")

        if extraction_complexity:
            if not detailed_extraction:
                import warnings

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
        if kwargs:
            _warn_about_options(kwargs, self.llm.provider)
        if page_config is None and self.llm.provider in ("indra", "paddle"):
            # These are made for about 200 dpi, and are slower at the default
            self.page_config = PDFPageConfig(dpi=200)

        self._render_sem_var = None
        self._render_sem_lock = Lock()

    def close(self, unload_model: bool = False) -> None:
        """Release loaded models and close open HTTP connections."""
        self.llm.close(unload_model=unload_model)

    def unload(self) -> None:
        """Unload local models (including Ollama models if active) and close connections."""
        self.close(unload_model=True)

    def __enter__(self) -> VisionParser:
        return self

    def __exit__(self, *exc) -> None:
        self.unload()

    def _compute_scale(self, page, page_number: int) -> float:
        scale = self.page_config.dpi / 72
        width, height = page.get_size()
        max_pixels = MAX_PAGE_PIXELS
        avail = get_available_memory_bytes()
        if avail is not None and avail < 2 * 1024 * 1024 * 1024:
            # Keep single-page bitmap + encoding headroom inside low-RAM machines/containers
            max_pixels = min(max_pixels, max(4_000_000, avail // 25))
        max_scale = min(
            (max_pixels / max(width * height, 1)) ** 0.5,
            MAX_PAGE_SIDE / max(width, height, 1),
        )
        if scale > max_scale:
            scale = max_scale
            _get_logger().warning(
                "Page %d is too large for %d dpi, so it is drawn at %d dpi",
                page_number + 1,
                self.page_config.dpi,
                scale * 72,
            )
        return scale

    @staticmethod
    def _printed_text(page) -> str:
        """Give the page's own text if it prints a picture link, to tell it from a made-up one."""
        try:
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_bounded()
            finally:
                textpage.close()
        except Exception:
            return ""
        return text if isinstance(text, str) and "![" in text else ""

    @staticmethod
    def _is_blank(image) -> bool:
        """Tell whether a page is one flat colour. A vision model makes up text for such a page."""
        if not isinstance(getattr(image, "ndim", None), int):
            return False
        first = image[0, 0]
        # A few pixels rule out most pages, so only a page that passes is compared in full
        return bool((image[::16, ::16] == first).all() and (image == first).all())

    def _render_page_for_api(self, pdf_document, page_number: int, stop: Event):
        """Render a PDF page under _PDFIUM_LOCK and detach pixel buffers quickly."""
        with _PDFIUM_LOCK:
            if stop.is_set():
                raise VisionParserError("The conversion was interrupted")
            page = pdf_document.get_page(page_number)
            bitmap = None
            try:
                printed_text = self._printed_text(page)
                scale = self._compute_scale(page, page_number)
                # Render directly into RGB when image_mode is off to avoid BGR->RGB swizzle under the lock
                rev = self.llm.image_mode is None
                bitmap = page.render(
                    scale=scale,
                    rev_byteorder=rev,
                    draw_annots=self.page_config.include_annotations,
                    may_draw_forms=self.page_config.include_annotations,
                )

                if rev:
                    raw = bitmap.to_numpy()
                    # Fast 1ms memcpy for real PdfBitmap; fall back to to_pil() for mocked bitmaps
                    if isinstance(getattr(raw, "ndim", None), int) and raw.ndim >= 2:
                        return raw.copy(), None, None, False, printed_text
                    pil_image = bitmap.to_pil()
                    if getattr(bitmap, "mode", None) in ("RGBA", "RGBX", "L"):
                        pil_image = pil_image.copy()
                    return pil_image, None, None, False, printed_text

                import numpy as np

                raw = bitmap.to_numpy()
                if isinstance(getattr(raw, "ndim", None), int) and raw.ndim >= 2:
                    # Single 45 MB copy shared for encoding and picture cropping (no extra to_pil() copy)
                    page_image = raw.copy()
                    return (
                        page_image,
                        page_image,
                        get_picture_boxes(page, bitmap),
                        True,
                        printed_text,
                    )

                pil_image = bitmap.to_pil()
                if getattr(bitmap, "mode", None) in ("RGBA", "RGBX", "L"):
                    pil_image = pil_image.copy()
                page_image = np.array(raw, copy=True)
                return (
                    pil_image,
                    page_image,
                    get_picture_boxes(page, bitmap),
                    False,
                    printed_text,
                )
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()

    def _encode_image(self, image_obj, is_bgr: bool = False) -> str:
        """Encode a detached RGB/BGR array or PIL image outside _PDFIUM_LOCK without extra pixel copies."""
        import base64
        import io

        if isinstance(getattr(image_obj, "ndim", None), int):
            from PIL import Image

            if not image_obj.flags.c_contiguous:
                import numpy as np

                image_obj = np.ascontiguousarray(image_obj)
            height, width = image_obj.shape[:2]
            channels = image_obj.shape[2] if image_obj.ndim == 3 else 1
            if channels == 4:
                mode, raw_mode = "RGBA", ("BGRA" if is_bgr else "RGBA")
            elif channels == 3:
                mode, raw_mode = "RGB", ("BGR" if is_bgr else "RGB")
            else:
                mode, raw_mode = "L", "L"
            pil_image = Image.frombuffer(
                mode, (width, height), image_obj, "raw", raw_mode, 0, 1
            )
        else:
            pil_image = image_obj

        buffer = io.BytesIO()
        try:
            image_format = self.page_config.image_format
            if image_format == "png":
                pil_image.save(buffer, format="PNG", compress_level=1)
                if buffer.tell() > MAX_PNG_BYTES:
                    buffer.seek(0)
                    buffer.truncate()
                    image_format = "jpeg"
            if image_format == "jpeg":
                mode = getattr(pil_image, "mode", "RGB")
                if isinstance(mode, str) and mode != "RGB":
                    pil_image = pil_image.convert("RGB")
                pil_image.save(buffer, format="JPEG", quality=92)
            return base64.b64encode(buffer.getbuffer()).decode("ascii")
        finally:
            buffer.close()
            del pil_image, image_obj

    def _draw_page(self, pdf_document, page_number: int, stop: Event):
        """Draw a page as a base64-encoded image, plus array and picture boxes for image_mode."""
        image_obj, page_image, picture_boxes, is_bgr, printed_text = (
            self._render_page_for_api(pdf_document, page_number, stop)
        )
        # A `generate_markdown` of the caller's own still gets every page
        if "generate_markdown" not in self.llm.__dict__ and self._is_blank(image_obj):
            return None, None, None, ""
        base64_encoded = self._encode_image(image_obj, is_bgr=is_bgr)
        return base64_encoded, page_image, picture_boxes, printed_text

    def _draw_page_prepared(self, pdf_document, page_number: int, stop: Event):
        """Render, encode, and crop any pictures so the 45 MB full page array is freed before API I/O."""
        image_obj, page_image, picture_boxes, is_bgr, printed_text = (
            self._render_page_for_api(pdf_document, page_number, stop)
        )
        if self._is_blank(image_obj):
            return None, None, ""
        base64_encoded = self._encode_image(image_obj, is_bgr=is_bgr)
        del image_obj
        prepared = self.llm._prepare_pictures(page_image, page_number, picture_boxes)
        del page_image, picture_boxes
        return base64_encoded, prepared, printed_text

    def _render_page_for_local(self, pdf_document, page_number: int, stop: Event):
        """Render a page directly to a numpy array for Indra/Paddle (zero PNG/base64 round-trip)."""
        import cv2
        import numpy as np

        with _PDFIUM_LOCK:
            if stop.is_set():
                raise VisionParserError("The conversion was interrupted")
            page = pdf_document.get_page(page_number)
            bitmap = None
            try:
                scale = self._compute_scale(page, page_number)
                # Render BGR then convert with OpenCV so pixels match cv2.imdecode(..., IMREAD_GRAYSCALE)
                bitmap = page.render(
                    scale=scale,
                    rev_byteorder=False,
                    draw_annots=self.page_config.include_annotations,
                    may_draw_forms=self.page_config.include_annotations,
                )
                color_array = np.array(bitmap.to_numpy(), copy=True)
                picture_boxes = (
                    get_picture_boxes(page, bitmap)
                    if self.llm.image_mode is not None
                    else None
                )
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()

        if self.llm.provider == "indra":
            code = (
                cv2.COLOR_BGRA2GRAY if color_array.shape[2] == 4 else cv2.COLOR_BGR2GRAY
            )
            gray = cv2.cvtColor(color_array, code)
            if self.llm.image_mode is None:
                del color_array
                return gray, None, None
            return gray, color_array, picture_boxes

        bgr = (
            cv2.cvtColor(color_array, cv2.COLOR_BGRA2BGR)
            if color_array.shape[2] == 4
            else color_array
        )
        return (
            bgr,
            color_array if self.llm.image_mode is not None else None,
            picture_boxes,
        )

    def _can_use_local_sync(self) -> bool:
        """Use the direct zero-PNG synchronous path when local OCR isn't overridden."""
        return (
            self.llm.provider in ("indra", "paddle")
            and "generate_markdown" not in self.llm.__dict__
            and "_convert_page" not in self.__dict__
        )

    def _pages_or_error(
        self, results: list[str | None], errors: dict[int, BaseException]
    ) -> ConvertedPages:
        """Return the pages of a run, or raise the error of the first page that failed."""
        failed_pages = {n + 1: str(errors[n]) for n in sorted(errors)}
        self.failed_pages = failed_pages
        # Skipping is for the odd bad page: when no page worked, the error is the answer
        if errors and (not self.skip_failed_pages or len(errors) == len(results)):
            first_failed = min(errors)
            err = errors[first_failed]
            if isinstance(err, VisionParserError):
                err.converted_pages = [
                    results[i] for i in range(first_failed) if results[i] is not None
                ]
                err.finished_pages = {
                    i + 1: page for i, page in enumerate(results) if page is not None
                }
                err.failed_pages = failed_pages
            raise err

        for n in sorted(errors):
            # The reason can be text from a provider or a model, so it stays out of the log
            _get_logger().warning(
                "Page %d failed (%s) and is left empty. The reason is in `failed_pages`.",
                n + 1,
                type(errors[n].__cause__ or errors[n]).__name__,
            )
        return ConvertedPages(
            (
                "" if i in errors else page
                for i, page in enumerate(results)
                if i in errors or page is not None
            ),
            failed_pages,
        )

    def _convert_document_local(
        self, pdf_path: str, stop: Event, picture_prefix: str
    ) -> list[str]:
        """Direct synchronous conversion for Indra/Paddle with zero PNG/base64 or asyncio overhead."""
        import pypdfium2 as pdfium
        import tqdm as _tqdm

        with _PDFIUM_LOCK:
            pdf_document = pdfium.PdfDocument(pdf_path)
        prefix_token = PICTURE_PREFIX.set(picture_prefix)
        try:
            with _PDFIUM_LOCK:
                if self.page_config.include_annotations:
                    # Without this, PDFium leaves out what was filled into a form
                    pdf_document.init_forms()
                total_pages = len(pdf_document)

            if total_pages == 0:
                return []

            workers = (
                self.llm._cap_indra_workers(min(self.num_workers, total_pages))
                if (
                    self.llm.provider == "indra"
                    and self.enable_concurrency
                    and total_pages > 1
                    and self.num_workers > 1
                )
                else 1
            )
            use_parallel_indra = workers > 1

            results: list[str | None] = [None] * total_pages
            errors: dict[int, BaseException] = {}

            if not use_parallel_indra:
                self.llm._ensure_initialized()
                with _tqdm.tqdm(
                    total=total_pages,
                    desc="Converting pages in PDF file into markdown format",
                    **_bar_options(),
                ) as pbar:
                    for page_number in range(total_pages):
                        if stop.is_set():
                            break
                        try:
                            PAGE_NAME.set(f"page {page_number + 1}")
                            model_img, page_image, picture_boxes = (
                                self._render_page_for_local(
                                    pdf_document, page_number, stop
                                )
                            )
                            if self.llm.provider == "indra":
                                raw_md = self.llm._indra_from_array(model_img)
                            else:
                                raw_md = self.llm._paddle_from_array(model_img)
                            results[page_number] = self.llm._postprocess_markdown(
                                raw_md, page_image, page_number, picture_boxes
                            )
                            del model_img, page_image, picture_boxes
                        except VisionParserError as e:
                            errors[page_number] = e
                        except Exception as e:
                            err = VisionParserError(
                                f"Failed to convert page {page_number + 1}: {str(e)}"
                            )
                            err.__cause__ = e
                            errors[page_number] = err
                        if errors and not self.skip_failed_pages:
                            break
                        pbar.update(1)
                return self._pages_or_error(results, errors)

            # Parallel pipelined Indra OCR: main thread renders 1 page ahead while workers run ONNX
            from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
            from contextvars import copy_context
            from queue import Queue

            slots = self.llm._get_indra_slots(workers)
            slot_pool: Queue = Queue()
            for slot in slots:
                slot_pool.put(slot)

            # Keep only 1 extra rendered page queued so memory stays bounded on large PDFs
            max_in_flight = len(slots) + 1

            def ocr_page(
                page_number: int, gray, page_image, picture_boxes
            ) -> tuple[int, str]:
                slot = slot_pool.get()
                try:
                    raw_md = self.llm._indra_from_array(gray, slot=slot)
                    return page_number, self.llm._postprocess_markdown(
                        raw_md, page_image, page_number, picture_boxes
                    )
                finally:
                    del gray, page_image, picture_boxes
                    slot_pool.put(slot)

            in_flight: dict = {}
            with ThreadPoolExecutor(max_workers=len(slots)) as pool:
                with _tqdm.tqdm(
                    total=total_pages,
                    desc="Converting pages in PDF file into markdown format",
                    **_bar_options(),
                ) as pbar:
                    try:
                        for page_number in range(total_pages):
                            if stop.is_set() or (errors and not self.skip_failed_pages):
                                break
                            try:
                                gray, page_image, picture_boxes = (
                                    self._render_page_for_local(
                                        pdf_document, page_number, stop
                                    )
                                )
                            except Exception as e:
                                err = VisionParserError(
                                    f"Failed to convert page {page_number + 1}: {str(e)}"
                                )
                                err.__cause__ = e
                                errors[page_number] = err
                                if self.skip_failed_pages:
                                    pbar.update(1)
                                    continue
                                stop.set()
                                break

                            # A worker thread starts without the picture prefix set above
                            fut = pool.submit(
                                copy_context().run,
                                ocr_page,
                                page_number,
                                gray,
                                page_image,
                                picture_boxes,
                            )
                            in_flight[fut] = page_number

                            while len(in_flight) >= max_in_flight:
                                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                                for completed in done:
                                    pnum = in_flight.pop(completed)
                                    try:
                                        _, md = completed.result()
                                        results[pnum] = md
                                    except Exception as e:
                                        err = VisionParserError(
                                            f"Failed to convert page {pnum + 1}: {str(e)}"
                                        )
                                        err.__cause__ = e
                                        errors[pnum] = err
                                        if not self.skip_failed_pages:
                                            stop.set()
                                    pbar.update(1)
                    finally:
                        while in_flight:
                            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                            for completed in done:
                                pnum = in_flight.pop(completed)
                                try:
                                    _, md = completed.result()
                                    results[pnum] = md
                                except Exception as e:
                                    if pnum not in errors:
                                        err = VisionParserError(
                                            f"Failed to convert page {pnum + 1}: {str(e)}"
                                        )
                                        err.__cause__ = e
                                        errors[pnum] = err
                                pbar.update(1)

            return self._pages_or_error(results, errors)
        finally:
            PICTURE_PREFIX.reset(prefix_token)
            with _PDFIUM_LOCK:
                pdf_document.close()

    def _get_render_sem_var(self):
        if self._render_sem_var is None:
            with self._render_sem_lock:
                if self._render_sem_var is None:
                    from contextvars import ContextVar

                    self._render_sem_var = ContextVar(
                        f"vision_parse_render_sem_{id(self)}", default=None
                    )
        return self._render_sem_var

    @staticmethod
    def _max_render_concurrency(batch_size: int) -> int:
        """Bound simultaneous uncompressed page bitmaps while keeping all HTTP calls concurrent."""
        if batch_size <= 1:
            return 1
        avail = get_available_memory_bytes()
        if avail is None:
            return min(batch_size, 2)
        if avail < 2 * 1024 * 1024 * 1024:
            return 1
        if avail < 6 * 1024 * 1024 * 1024:
            return min(batch_size, 2)
        return min(batch_size, 4)

    async def _convert_page(self, pdf_document, page_number: int, stop: Event) -> str:
        """Convert a single PDF page into an encoded image and extract markdown text."""
        import asyncio

        try:
            render_sem = (
                self._render_sem_var.get() if self._render_sem_var is not None else None
            )
            custom_generate = "generate_markdown" in self.llm.__dict__
            if not custom_generate and self.llm.image_mode is not None:
                if render_sem is not None:
                    async with render_sem:
                        base64_encoded, prepared, printed_text = (
                            await asyncio.to_thread(
                                self._draw_page_prepared,
                                pdf_document,
                                page_number,
                                stop,
                            )
                        )
                else:
                    base64_encoded, prepared, printed_text = await asyncio.to_thread(
                        self._draw_page_prepared, pdf_document, page_number, stop
                    )
                if base64_encoded is None:
                    return ""
                PRINTED_TEXT.set(printed_text)
                markdown_content = await self.llm._generate_markdown_core(
                    base64_encoded, page_number
                )
                return markdown_content + self.llm._finalize_prepared_pictures(
                    prepared, page_number
                )

            if render_sem is not None:
                async with render_sem:
                    base64_encoded, page_image, picture_boxes, printed_text = (
                        await asyncio.to_thread(
                            self._draw_page, pdf_document, page_number, stop
                        )
                    )
            else:
                base64_encoded, page_image, picture_boxes, printed_text = (
                    await asyncio.to_thread(
                        self._draw_page, pdf_document, page_number, stop
                    )
                )
            if base64_encoded is None:
                return ""
            PRINTED_TEXT.set(printed_text)
            return await self.llm.generate_markdown(
                base64_encoded, page_image, page_number, picture_boxes
            )
        except Exception as e:
            raise VisionParserError(
                f"Failed to convert page {page_number + 1}: {str(e)}"
            ) from e

    async def _convert_document(
        self, pdf_path, stop: Event, picture_prefix: str
    ) -> list[str]:
        """Convert pages sequentially or via a sliding concurrency window sharing one HTTP client."""
        import asyncio
        import pypdfium2 as pdfium
        import tqdm as _tqdm

        batch_size = self.num_workers if self.enable_concurrency else 1
        with _PDFIUM_LOCK:
            pdf_document = pdfium.PdfDocument(pdf_path)
        prefix_token = PICTURE_PREFIX.set(picture_prefix)
        try:
            with _PDFIUM_LOCK:
                if self.page_config.include_annotations:
                    # Without this, PDFium leaves out what was filled into a form
                    pdf_document.init_forms()
                total_pages = len(pdf_document)

            if total_pages == 0:
                return []

            results: list[str | None] = [None] * total_pages
            errors: dict[int, BaseException] = {}
            first_error_page: int | None = None
            async with self.llm.session():
                if batch_size > 1 and self.llm.provider == "ollama":
                    batch_size = self.llm._cap_ollama_workers(batch_size)
                sem = asyncio.Semaphore(batch_size)
                with _tqdm.tqdm(
                    total=total_pages,
                    desc="Converting pages in PDF file into markdown format",
                    **_bar_options(),
                ) as pbar:
                    if batch_size == 1:
                        for page_number in range(total_pages):
                            if stop.is_set():
                                break
                            try:
                                results[page_number] = await self._convert_page(
                                    pdf_document, page_number, stop
                                )
                            except VisionParserError as e:
                                errors[page_number] = e
                                if not self.skip_failed_pages:
                                    break
                            pbar.update(1)
                        return self._pages_or_error(results, errors)

                    async def run_page(page_number: int) -> None:
                        nonlocal first_error_page
                        try:
                            if stop.is_set() or (
                                first_error_page is not None
                                and page_number > first_error_page
                            ):
                                return
                            results[page_number] = await self._convert_page(
                                pdf_document, page_number, stop
                            )
                        except Exception as exc:
                            errors[page_number] = exc
                            if not self.skip_failed_pages and (
                                first_error_page is None
                                or page_number < first_error_page
                            ):
                                first_error_page = page_number
                        finally:
                            sem.release()
                            pbar.update(1)

                    render_sem = asyncio.Semaphore(
                        self._max_render_concurrency(batch_size)
                    )
                    render_var = self._get_render_sem_var()
                    render_token = render_var.set(render_sem)
                    active_tasks = set()
                    try:
                        for page_number in range(total_pages):
                            await sem.acquire()
                            if stop.is_set() or first_error_page is not None:
                                sem.release()
                                break
                            task = asyncio.create_task(run_page(page_number))
                            active_tasks.add(task)
                            task.add_done_callback(active_tasks.discard)

                        if active_tasks:
                            await asyncio.gather(*list(active_tasks))
                    except BaseException:
                        stop.set()
                        pending = list(active_tasks)
                        for task in pending:
                            task.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        raise
                    finally:
                        render_var.reset(render_token)

            return self._pages_or_error(results, errors)
        finally:
            PICTURE_PREFIX.reset(prefix_token)
            with _PDFIUM_LOCK:
                pdf_document.close()

    def convert_pdf(self, pdf_path, image_dir=None) -> ConvertedPages:
        """Convert all pages in the given PDF file to markdown text.

        With `image_mode="url"`, `image_dir` is the folder the pictures are saved in
        (the working folder when it is not given).
        """
        self.failed_pages = {}
        path_str = os.fsdecode(pdf_path)

        if not os.path.isfile(path_str):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        if os.path.splitext(path_str)[1].lower() != ".pdf":
            raise UnsupportedFileError(f"File is not a PDF: {pdf_path}")

        picture_prefix = _picture_prefix(path_str)
        if image_dir is not None:
            if self.llm.image_mode != "url":
                raise ValueError(
                    "`image_dir` needs `image_mode='url'`, as no picture file is saved otherwise"
                )
            image_dir = os.fsdecode(image_dir)
            os.makedirs(image_dir, exist_ok=True)
            picture_prefix = os.path.join(image_dir, picture_prefix)

        stop = Event()

        if self._can_use_local_sync():
            try:
                return self._convert_document_local(path_str, stop, picture_prefix)
            except KeyboardInterrupt:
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
                stop.set()

        import asyncio

        has_running_loop = False
        try:
            asyncio.get_running_loop()
            has_running_loop = True
        except RuntimeError:
            has_running_loop = False

        if not has_running_loop:
            try:
                return asyncio.run(
                    self._convert_document(path_str, stop, picture_prefix)
                )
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
                stop.set()

        from concurrent.futures import Future
        from threading import Thread

        result: Future = Future()

        def run() -> None:
            try:
                result.set_result(
                    asyncio.run(self._convert_document(path_str, stop, picture_prefix))
                )
            except BaseException as e:
                result.set_exception(e)

        # Notebooks and web apps already run an event loop on this thread
        worker = Thread(target=run, daemon=True)
        worker.start()
        interrupted = False
        try:
            return result.result()
        except KeyboardInterrupt:
            interrupted = True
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
            stop.set()
            if not interrupted:
                worker.join()
