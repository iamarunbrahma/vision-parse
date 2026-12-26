from __future__ import annotations

from contextvars import ContextVar
import os
import sys

# Downscale very high-DPI pages before fallback contour detection
_DETECT_MAX_SIDE = 1200
# A picture stored coarser than this is saved at this resolution, so that a small
# code in it or text drawn over it stays readable
MIN_PICTURE_DPI = 150
_DEFAULT_NUM_WORKERS: int | None = None
_DARWIN_MEM_BYTES: int | None = None
_LOGGER = None

# What the PDF being converted puts at the start of its picture file names
PICTURE_PREFIX: ContextVar[str] = ContextVar("vision_parse_picture_prefix", default="")
# The text of the page being read, when the page itself prints a picture link
PRINTED_TEXT: ContextVar[str] = ContextVar("vision_parse_printed_text", default="")
# The page being read, as a warning names it
PAGE_NAME: ContextVar[str] = ContextVar("vision_parse_page_name", default="this page")


def _get_logger():
    global _LOGGER
    if _LOGGER is None:
        import logging

        _LOGGER = logging.getLogger(__name__)
    return _LOGGER


class ImageExtractionError(Exception):
    pass


def get_picture_boxes(page, bitmap) -> list[tuple]:
    """Find the pictures and figures stored in a page, as x, y, width and height on its bitmap.

    The fifth value is how far to shrink the cut, as a page drawn finer than a picture
    is stored makes its file larger and no sharper.
    """
    from ctypes import c_int, c_uint
    import pypdfium2.raw as pdfium_c

    boxes = {}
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
        corners, drawn = [], []
        for page_x, page_y in ((left, top), (right, bottom)):
            x, y = c_int(), c_int()
            pdfium_c.FPDF_PageToDevice(
                page, 0, 0, bitmap.width, bitmap.height, 0, page_x, page_y, x, y
            )
            drawn.append((x.value, y.value))
            corners.append(
                (
                    min(max(x.value, 0), bitmap.width),
                    min(max(y.value, 0), bitmap.height),
                )
            )
        shrink = 1.0
        if obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            stored_x, stored_y = c_uint(), c_uint()
            pdfium_c.FPDFImageObj_GetImagePixelSize(obj, stored_x, stored_y)
            stored_area = stored_x.value * stored_y.value
            drawn_area = abs((drawn[1][0] - drawn[0][0]) * (drawn[1][1] - drawn[0][1]))
            box_area = abs((right - left) * (top - bottom))
            # The area the picture itself covers: its box is larger when it is tilted
            matrix = obj.get_matrix()
            own_area = abs(matrix.a * matrix.d - matrix.b * matrix.c)
            if stored_area and drawn_area and box_area and own_area:
                stored_dpi = 72 * (stored_area / own_area) ** 0.5
                drawn_dpi = 72 * (drawn_area / box_area) ** 0.5
                shrink = min(1.0, max(stored_dpi, MIN_PICTURE_DPI) / drawn_dpi)
        # The corners change places on a rotated page
        (x1, x2), (y1, y2) = (sorted(values) for values in zip(*corners))
        width, height = x2 - x1, y2 - y1
        if obj.type == pdfium_c.FPDF_PAGEOBJ_FORM:
            # A form can also be a text stamp, or hold the whole page in stamped files
            has_drawing = any(page.get_objects(drawings, max_depth=15, form=obj))
            large = width * height > bitmap.width * bitmap.height / 2
            if not has_drawing or (large and not page_has_text):
                continue
        # Pictures drawn in one place, such as the layers of a scan, are one picture
        place = (x1, y1, width, height)
        boxes[place] = max(shrink, boxes.get(place, 0))
    return _join_tiles(place + (shrink,) for place, shrink in boxes.items())


def _join_tiles(boxes) -> list[tuple]:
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
                # The joined picture is shrunk no further than its finest piece
                last[4:] = [max(pair) for pair in zip(last[4:], box[4:])]
            else:
                joined.append(box)
        boxes = joined
    return [tuple(box) for box in boxes]


class ImageData:
    __slots__ = ("image_url", "base64_encoded")

    def __init__(self, image_url: str, base64_encoded: str | None = None):
        self.image_url = image_url
        self.base64_encoded = base64_encoded

    def __repr__(self) -> str:
        return (
            f"ImageData(image_url={self.image_url!r}, "
            f"base64_encoded={self.base64_encoded!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImageData):
            return NotImplemented
        return (
            self.image_url == other.image_url
            and self.base64_encoded == other.base64_encoded
        )

    @staticmethod
    def _prepare_image_for_detection(image):
        import cv2
        import numpy as np

        try:
            grayscale = (
                image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            )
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
        region, contour, region_dims: tuple[int, int], grayscale_region=None
    ) -> bool:
        import cv2
        import numpy as np

        try:
            width, height = region_dims
            region_area = cv2.contourArea(contour) / (width * height)
            if region_area <= 0.4:
                return False

            if float(np.std(region)) <= 25:
                return False

            mean_val = float(np.mean(region))
            if not (20 < mean_val < 235):
                return False

            gray = (
                grayscale_region
                if grayscale_region is not None
                else cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            )
            region_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
            return region_variance < 500
        except Exception as e:
            raise ImageExtractionError(f"Region validity check failed: {str(e)}")

    @classmethod
    def _detect_boxes(
        cls, page_image, min_dimensions: tuple[int, int]
    ) -> list[tuple[int, int, int, int]]:
        """Look for pictures on the drawn page, for scans and pages without stored pictures."""
        import cv2

        img_height, img_width = page_image.shape[:2]
        max_side = max(img_height, img_width)
        step = max(1, (max_side + _DETECT_MAX_SIDE - 1) // _DETECT_MAX_SIDE)
        work_image = page_image[::step, ::step] if step > 1 else page_image
        work_gray = cv2.cvtColor(work_image, cv2.COLOR_BGR2GRAY)

        contours, _ = cv2.findContours(
            cls._prepare_image_for_detection(work_gray),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        min_w = max(1, min_dimensions[0] // step)
        min_h = max(1, min_dimensions[1] // step)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < min_w or h < min_h:
                continue
            region = work_image[y : y + h, x : x + w]
            gray_region = work_gray[y : y + h, x : x + w]
            if cls._check_region_validity(region, contour, (w, h), gray_region):
                if step > 1:
                    x1 = min(x * step, img_width)
                    y1 = min(y * step, img_height)
                    x2 = min((x + w) * step, img_width)
                    y2 = min((y + h) * step, img_height)
                    boxes.append((x1, y1, x2 - x1, y2 - y1))
                else:
                    boxes.append((x, y, w, h))
        return boxes

    @classmethod
    def crop_images(
        cls,
        page_array,
        page_number: int,
        min_dimensions: tuple[int, int] = (100, 100),
        boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list:
        """Crop picture regions out of a page array so the full page bitmap can be freed early."""
        import cv2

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

            def is_picture(box: tuple[int, int, int, int]) -> bool:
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

            def reading_order(box: tuple[int, int, int, int]) -> tuple[int, int]:
                # Pictures in one row can start a few pixels apart
                return round(box[1] / img_height * 50), box[0]

            # A crafted PDF can draw one picture thousands of times
            area_left = 4 * img_width * img_height
            crops = []

            for x, y, w, h, *shrink in sorted(boxes, key=reading_order):
                area_left -= w * h
                if area_left < 0:
                    _get_logger().warning(
                        "Too many overlapping pictures on page %d, left some out",
                        page_number + 1,
                    )
                    break
                crop = page_image[y : y + h, x : x + w]
                if shrink and shrink[0] < 1:
                    size = (max(1, round(w * shrink[0])), max(1, round(h * shrink[0])))
                    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                else:
                    # Copy only the small crop so the full-page array is not retained as a base
                    crop = crop.copy()
                crops.append(crop)

            return crops
        except ImageExtractionError:
            raise
        except Exception as e:
            raise ImageExtractionError(f"Image processing failed: {str(e)}")

    @classmethod
    def encode_crops(
        cls,
        crops: list,
        image_mode: str | None,
        page_number: int,
    ) -> list[ImageData]:
        """Save or base64-encode cropped picture arrays."""
        import base64
        import cv2

        try:
            idx = 1
            extracted_images = []
            png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
            for region in crops:
                image_url = f"{PICTURE_PREFIX.get()}image_{page_number+1}_{idx}.png"
                if image_mode == "url":
                    if not cv2.imwrite(image_url, region, png_params):
                        _get_logger().warning(
                            "Could not save the picture %s", image_url
                        )
                        continue
                    idx += 1
                    extracted_images.append(
                        ImageData(image_url=image_url, base64_encoded=None)
                    )
                else:  # base64 mode
                    ok, encoded = cv2.imencode(".png", region, png_params)
                    if not ok or len(encoded) == 0:
                        continue
                    base64_encoded = f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii', errors='ignore')}"
                    idx += 1
                    extracted_images.append(
                        ImageData(image_url=image_url, base64_encoded=base64_encoded)
                    )
            return extracted_images
        except Exception as e:
            raise ImageExtractionError(f"Image processing failed: {str(e)}")

    @classmethod
    def extract_images(
        cls,
        page_array,
        image_mode: str | None,
        page_number: int,
        min_dimensions: tuple[int, int] = (100, 100),
        boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list[ImageData]:
        """Cut out the pictures at the given boxes, or look for pictures if there are none."""
        crops = cls.crop_images(page_array, page_number, min_dimensions, boxes=boxes)
        return cls.encode_crops(crops, image_mode, page_number)


def _read_cgroup_reclaimable_bytes(stat_path: str, keys: tuple[str, ...]) -> int:
    """Read reclaimable file cache bytes from a Linux cgroup memory.stat file."""
    try:
        values = {}
        with open(stat_path, encoding="utf-8") as sf:
            for line in sf:
                parts = line.split()
                if len(parts) == 2 and parts[0] in keys:
                    values[parts[0]] = int(parts[1])
        for key in keys:
            if key in values:
                return values[key]
    except (OSError, ValueError):
        pass
    return 0


def get_available_memory_bytes() -> int | None:
    """Return usable RAM in bytes, respecting Linux cgroup container limits when present."""
    global _DARWIN_MEM_BYTES

    if sys.platform == "darwin":
        if _DARWIN_MEM_BYTES is not None:
            return _DARWIN_MEM_BYTES
        try:
            import ctypes

            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            mem = ctypes.c_uint64(0)
            size = ctypes.c_size_t(ctypes.sizeof(mem))
            if (
                libc.sysctlbyname(
                    b"hw.memsize", ctypes.byref(mem), ctypes.byref(size), None, 0
                )
                == 0
                and mem.value > 0
            ):
                _DARWIN_MEM_BYTES = int(mem.value)
                return _DARWIN_MEM_BYTES
        except Exception:
            pass
        return None

    if sys.platform.startswith("linux"):
        host_avail = None
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                mem_total = None
                for line in f:
                    if line.startswith("MemAvailable:"):
                        host_avail = int(line.split()[1]) * 1024
                        break
                    if line.startswith("MemTotal:"):
                        mem_total = int(line.split()[1]) * 1024
                if host_avail is None:
                    host_avail = mem_total
        except OSError:
            pass

        cgroup_avail = None
        for limit_path, usage_path, stat_path, cache_keys in (
            (
                "/sys/fs/cgroup/memory.max",
                "/sys/fs/cgroup/memory.current",
                "/sys/fs/cgroup/memory.stat",
                ("inactive_file",),
            ),
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                "/sys/fs/cgroup/memory/memory.stat",
                ("total_inactive_file", "cache"),
            ),
        ):
            try:
                with open(limit_path, encoding="utf-8") as f:
                    raw = f.read().strip()
                if not raw or raw == "max":
                    continue
                limit = int(raw)
                # cgroup v1 uses a huge sentinel (~2^63) for unlimited
                if limit <= 0 or limit >= (1 << 60):
                    continue
                usage = 0
                try:
                    with open(usage_path, encoding="utf-8") as uf:
                        usage = int(uf.read().strip())
                except (OSError, ValueError):
                    pass
                reclaimable = _read_cgroup_reclaimable_bytes(stat_path, cache_keys)
                working_set = max(0, usage - reclaimable)
                cgroup_avail = max(0, limit - working_set)
                break
            except (OSError, ValueError):
                continue

        if host_avail is not None and cgroup_avail is not None:
            return min(host_avail, cgroup_avail)
        return cgroup_avail if cgroup_avail is not None else host_avail

    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
        except (OSError, ValueError):
            pass

    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
        except Exception:
            pass

    return None


def release_process_memory() -> None:
    """Encourage Python and glibc to return freed buffers to the OS after close/unload."""
    import gc

    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def get_default_num_workers() -> int:
    global _DEFAULT_NUM_WORKERS
    if _DEFAULT_NUM_WORKERS is not None:
        return _DEFAULT_NUM_WORKERS

    workers = None
    if sys.platform == "darwin" and hasattr(os, "uname"):
        if os.uname().machine in ("arm64", "arm"):
            workers = min(8, max(4, (os.cpu_count() or 4) // 2))

    if workers is None:
        import shutil
        import subprocess

        nvidia_smi_path = shutil.which("nvidia-smi")
        if nvidia_smi_path:
            try:
                nvidia_smi = subprocess.run(
                    [nvidia_smi_path, "--query-gpu=gpu_name", "--format=csv,noheader"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=5,
                )
                if nvidia_smi.returncode == 0:
                    gpus = [
                        g for g in nvidia_smi.stdout.strip().splitlines() if g.strip()
                    ]
                    if gpus:
                        workers = min(len(gpus) * 2, 8)
            except Exception:
                pass

    if workers is None:
        # A server with many cores would send far more pages at once than a provider takes
        workers = min(8, max(2, (os.cpu_count() or 1) // 2))

    avail = get_available_memory_bytes()
    if avail is not None:
        ram_cap = max(1, avail // (512 * 1024 * 1024))
        workers = min(workers, ram_cap)

    _DEFAULT_NUM_WORKERS = max(1, workers)
    return _DEFAULT_NUM_WORKERS
