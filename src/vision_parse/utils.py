import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import numpy as np
import cv2
import base64
from ctypes import c_int
from typing import Iterable, List, Tuple, Literal, ClassVar, Optional
from dataclasses import dataclass
from threading import Lock
import logging

_logger = logging.getLogger(__name__)


class ImageExtractionError(Exception):
    pass


def get_picture_boxes(
    page: pdfium.PdfPage, bitmap: pdfium.PdfBitmap
) -> List[Tuple[int, int, int, int]]:
    """Find the pictures and figures stored in a page, as x, y, width and height on its bitmap."""
    boxes = set()
    # Embedded figures, such as the plots in LaTeX papers, are stored as forms
    kinds = [pdfium_c.FPDF_PAGEOBJ_IMAGE, pdfium_c.FPDF_PAGEOBJ_FORM]
    drawings = [
        pdfium_c.FPDF_PAGEOBJ_IMAGE,
        pdfium_c.FPDF_PAGEOBJ_PATH,
        pdfium_c.FPDF_PAGEOBJ_SHADING,
    ]
    page_has_text = any(page.get_objects([pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=1))
    for obj in page.get_objects(filter=kinds, max_depth=1):
        # pypdfium2 4 calls it get_pos
        get_bounds = getattr(obj, "get_bounds", None) or obj.get_pos
        left, bottom, right, top = get_bounds()
        corners = []
        for page_x, page_y in ((left, top), (right, bottom)):
            x, y = c_int(), c_int()
            pdfium_c.FPDF_PageToDevice(
                page, 0, 0, bitmap.width, bitmap.height, 0, page_x, page_y, x, y
            )
            corners.append(
                (
                    min(max(x.value, 0), bitmap.width),
                    min(max(y.value, 0), bitmap.height),
                )
            )
        # The corners change places on a rotated page
        (x1, x2), (y1, y2) = (sorted(values) for values in zip(*corners))
        width, height = x2 - x1, y2 - y1
        if obj.type == pdfium_c.FPDF_PAGEOBJ_FORM:
            # A form can also be a text stamp, or hold the whole page in stamped files
            has_drawing = any(page.get_objects(drawings, max_depth=15, form=obj))
            large = width * height > bitmap.width * bitmap.height / 2
            if not has_drawing or (large and not page_has_text):
                continue
        boxes.add((x1, y1, width, height))
    return _join_tiles(boxes)


def _join_tiles(
    boxes: Iterable[Tuple[int, int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """Join the strips or tiles that one scan or photo can be stored as."""
    boxes = [list(box) for box in boxes]
    # First down each column, then across
    for side, along in ((0, 1), (1, 0)):
        joined = []
        for box in sorted(boxes, key=lambda b: (b[side], b[side + 2], b[along])):
            last = joined[-1] if joined else None
            if (
                last
                and (last[side], last[side + 2]) == (box[side], box[side + 2])
                and abs(last[along] + last[along + 2] - box[along]) <= 2
            ):
                last[along + 2] = box[along] + box[along + 2] - last[along]
            else:
                joined.append(box)
        boxes = joined
    return [tuple(box) for box in boxes]


@dataclass
class ImageData:
    image_url: str
    base64_encoded: Optional[str] = None

    _lock: ClassVar[Lock] = Lock()

    @staticmethod
    def _prepare_image_for_detection(image: np.ndarray) -> np.ndarray:
        try:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            smooth = cv2.GaussianBlur(grayscale, (5, 5), 0)
            binary = cv2.adaptiveThreshold(
                smooth,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                11,
                2,
            )
            return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        except Exception as e:
            raise ImageExtractionError(f"Image detection failed: {str(e)}")

    @staticmethod
    def _check_region_validity(
        region: np.ndarray, contour: np.ndarray, region_dims: Tuple[int, int]
    ) -> bool:
        try:
            width, height = region_dims
            region_area = cv2.contourArea(contour) / (width * height)
            region_variance = cv2.Laplacian(
                cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), cv2.CV_64F
            ).var()

            return (
                np.std(region) > 25
                and 20 < np.mean(region) < 235
                and region_area > 0.4
                and region_variance < 500
            )
        except Exception as e:
            raise ImageExtractionError(f"Region validity check failed: {str(e)}")

    @classmethod
    def _detect_boxes(
        cls, page_image: np.ndarray, min_dimensions: Tuple[int, int]
    ) -> List[Tuple[int, int, int, int]]:
        """Look for pictures on the drawn page, for scans and pages without stored pictures."""
        contours, _ = cv2.findContours(
            cls._prepare_image_for_detection(page_image),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < min_dimensions[0] or h < min_dimensions[1]:
                continue
            region = page_image[y : y + h, x : x + w]
            if cls._check_region_validity(region, contour, (w, h)):
                boxes.append((x, y, w, h))
        return boxes

    @classmethod
    def extract_images(
        cls,
        page_array: np.ndarray,
        image_mode: Literal["url", "base64", None],
        page_number: int,
        min_dimensions: Tuple[int, int] = (100, 100),
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List["ImageData"]:
        """Cut out the pictures at the given boxes, or look for pictures if there are none."""
        with cls._lock:
            try:
                min_width, min_height = min_dimensions
                # pypdfium2 uses BGR by default, but we need to handle different formats
                if page_array.shape[2] == 4:  # BGRA format
                    page_image = cv2.cvtColor(page_array, cv2.COLOR_BGRA2BGR)
                elif page_array.shape[2] == 3:  # BGR format (default for pypdfium2)
                    page_image = page_array
                else:
                    raise ImageExtractionError(
                        f"Unsupported image format with {page_array.shape[2]} channels"
                    )
                img_height, img_width = page_image.shape[:2]

                def is_picture(box: Tuple[int, int, int, int]) -> bool:
                    # A box as large as the page is a scan, not a picture in it
                    return (
                        box[2] >= min_width
                        and box[3] >= min_height
                        and (box[2] <= img_width * 0.95 or box[3] <= img_height * 0.95)
                    )

                boxes = [box for box in boxes or [] if is_picture(box)]
                if not boxes:
                    boxes = [
                        box
                        for box in cls._detect_boxes(page_image, min_dimensions)
                        if is_picture(box)
                    ]

                idx = 1
                extracted_images = []

                def reading_order(box: Tuple[int, int, int, int]) -> Tuple[int, int]:
                    # Pictures in one row can start a few pixels apart
                    return round(box[1] / img_height * 50), box[0]

                # A crafted PDF can draw one picture thousands of times
                area_left = 4 * img_width * img_height

                for x, y, w, h in sorted(boxes, key=reading_order):
                    area_left -= w * h
                    if area_left < 0:
                        _logger.warning(
                            "Too many overlapping pictures on page %d, left some out",
                            page_number + 1,
                        )
                        break
                    region = page_image[y : y + h, x : x + w].copy()

                    # Encode image based on mode
                    if image_mode == "url":
                        image_url = f"image_{page_number+1}_{idx}.png"

                        if not cv2.imwrite(image_url, region):
                            _logger.warning("Could not save the picture %s", image_url)
                            continue

                        idx += 1

                        extracted_images.append(
                            ImageData(
                                image_url=image_url,
                                base64_encoded=None,
                            )
                        )
                    else:  # base64 mode
                        image_url = f"image_{page_number+1}_{idx}.png"

                        img_bytes = cv2.imencode(".png", region)[1].tobytes()
                        if not img_bytes:
                            continue
                        base64_encoded = f"data:image/png;base64,{base64.b64encode(img_bytes).decode('utf-8', errors='ignore')}"
                        idx += 1

                        extracted_images.append(
                            ImageData(
                                image_url=image_url,
                                base64_encoded=base64_encoded,
                            )
                        )

                return extracted_images
            except Exception as e:
                raise ImageExtractionError(f"Image processing failed: {str(e)}")


def get_device_config() -> Tuple[Literal["cuda", "mps", "cpu"], int]:
    import platform
    import subprocess
    import os

    try:
        nvidia_smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=gpu_name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if nvidia_smi.returncode == 0:
            return "cuda", min(len(nvidia_smi.stdout.strip().split("\n")) * 2, 8)
    except Exception:
        pass

    if platform.system() == "Darwin" and platform.processor() == "arm":
        return "mps", 4
    return "cpu", max(2, (os.cpu_count() or 1) // 2)
