"""Image validation and privacy safe preprocessing.

Every image that reaches a model passes through here first. The guard
rejects oversized or malformed files, strips metadata by reencoding,
records a content hash for idempotency and measures simple quality
signals that later explain tricky case failures.
"""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import asdict, dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 40_000_000
MIN_SIDE = 32
MAX_SIDE = 4096
MODEL_MAX_SIDE = 1024
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageRejected(ValueError):
    """Raised when an image fails a guard rule. The message is user safe."""


@dataclass(frozen=True)
class ImageReport:
    sha256: str
    source_format: str
    width: int
    height: int
    byte_size: int
    mean_brightness: float
    contrast: float
    sharpness: float
    quality_flags: tuple[str, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["quality_flags"] = list(self.quality_flags)
        return data


@dataclass(frozen=True)
class PreparedImage:
    report: ImageReport
    png_bytes: bytes

    @property
    def sha256(self) -> str:
        return self.report.sha256


def _quality(image: Image.Image) -> tuple[float, float, float]:
    """Brightness, contrast and a Laplacian variance sharpness estimate."""
    gray = image.convert("L")
    gray.thumbnail((256, 256))
    pixels = list(gray.getdata())
    count = len(pixels)
    mean = sum(pixels) / count
    variance = sum((p - mean) ** 2 for p in pixels) / count
    width, height = gray.size
    laplacian: list[float] = []
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            i = row + x
            laplacian.append(
                4 * pixels[i] - pixels[i - 1] - pixels[i + 1]
                - pixels[i - width] - pixels[i + width]
            )
    if laplacian:
        lap_mean = sum(laplacian) / len(laplacian)
        sharpness = sum((v - lap_mean) ** 2 for v in laplacian) / len(laplacian)
    else:
        sharpness = 0.0
    return round(mean / 255.0, 4), round(math.sqrt(variance) / 255.0, 4), round(sharpness, 2)


def prepare_image(raw: bytes) -> PreparedImage:
    """Validate raw bytes and return a metadata free PNG plus a report."""
    if not raw:
        raise ImageRejected("The image file is empty.")
    if len(raw) > MAX_BYTES:
        raise ImageRejected("The image is larger than the 12 MB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            source_format = probe.format or ""
            if source_format not in ALLOWED_FORMATS:
                raise ImageRejected(
                    "Only PNG, JPEG and WebP images are accepted. "
                    f"This file reports format {source_format or 'unknown'}."
                )
            width, height = probe.size
            if width < MIN_SIDE or height < MIN_SIDE:
                raise ImageRejected("The image is too small to read reliably.")
            if width > MAX_SIDE or height > MAX_SIDE:
                raise ImageRejected("The image side exceeds the 4096 pixel limit.")
            if width * height > MAX_PIXELS:
                raise ImageRejected("The image has too many pixels to process safely.")
            probe.verify()
        with Image.open(io.BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except ImageRejected:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageRejected("The file could not be decoded as an image.") from exc

    brightness, contrast, sharpness = _quality(image)
    flags: list[str] = []
    if sharpness < 250:
        flags.append("possibly blurry")
    if brightness < 0.18:
        flags.append("very dark")
    if brightness > 0.96:
        flags.append("possibly washed out")
    if contrast < 0.08:
        flags.append("low contrast")

    prepared = image.copy()
    prepared.thumbnail((MODEL_MAX_SIDE, MODEL_MAX_SIDE), Image.LANCZOS)
    buffer = io.BytesIO()
    # Reencoding from pixels drops EXIF, GPS and every other metadata block.
    prepared.save(buffer, format="PNG", optimize=True)
    png_bytes = buffer.getvalue()
    report = ImageReport(
        sha256=hashlib.sha256(png_bytes).hexdigest(),
        source_format=source_format,
        width=image.width,
        height=image.height,
        byte_size=len(raw),
        mean_brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        quality_flags=tuple(flags),
    )
    return PreparedImage(report=report, png_bytes=png_bytes)


def prepare_path(path: str) -> PreparedImage:
    with open(path, "rb") as handle:
        return prepare_image(handle.read())
