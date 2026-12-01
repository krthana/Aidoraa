"""Input validation and security checks for uploaded media and coordinates."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image, UnidentifiedImageError

from disaster_ai.config import (
    SUPPORTED_DISASTER_TYPES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating an input payload."""

    valid: bool
    message: str
    media_kind: str = ""
    file_size_mb: float = 0.0


def _extract_extension(filename: str) -> str:
    if not filename or "." not in filename:
        return ""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def validate_uploaded_media(
    filename: str,
    file_bytes: bytes,
    max_image_mb: int = 25,
    max_video_mb: int = 50,
) -> ValidationResult:
    """Validate file extension, byte size, and basic content integrity."""
    if not filename:
        return ValidationResult(False, "Missing filename.")
    if not file_bytes:
        return ValidationResult(False, "Uploaded file is empty.")

    ext = _extract_extension(filename)
    size_mb = len(file_bytes) / (1024 * 1024)

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        if size_mb > max_image_mb:
            return ValidationResult(
                False,
                f"Image exceeds maximum allowed size of {max_image_mb} MB ({size_mb:.2f} MB uploaded).",
                media_kind="image",
                file_size_mb=size_mb,
            )
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            return ValidationResult(
                False,
                "Uploaded file is not a valid or supported image.",
                media_kind="image",
                file_size_mb=size_mb,
            )
        return ValidationResult(
            True,
            f"Valid image ({ext.upper()}, {size_mb:.2f} MB).",
            media_kind="image",
            file_size_mb=size_mb,
        )

    if ext in SUPPORTED_VIDEO_EXTENSIONS:
        if size_mb > max_video_mb:
            return ValidationResult(
                False,
                f"Video exceeds maximum allowed size of {max_video_mb} MB ({size_mb:.2f} MB uploaded).",
                media_kind="video",
                file_size_mb=size_mb,
            )
        return ValidationResult(
            True,
            f"Valid video container ({ext.upper()}, {size_mb:.2f} MB).",
            media_kind="video",
            file_size_mb=size_mb,
        )

    allowed = ", ".join(SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS)
    return ValidationResult(
        False,
        f"Unsupported file type '.{ext}'. Allowed types: {allowed}.",
    )


def validate_coordinates(lat: float, lon: float) -> Tuple[bool, str]:
    """Validate geographic latitude and longitude ranges."""
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False, "Coordinates must be numeric."

    if not (-90.0 <= lat_f <= 90.0):
        return False, f"Latitude {lat_f} is out of valid range [-90, 90]."
    if not (-180.0 <= lon_f <= 180.0):
        return False, f"Longitude {lon_f} is out of valid range [-180, 180]."
    return True, "Coordinates valid."


def validate_disaster_type(disaster_type: str) -> Tuple[bool, str]:
    """Validate selected disaster category."""
    if disaster_type not in SUPPORTED_DISASTER_TYPES:
        return False, f"Unsupported disaster type '{disaster_type}'."
    return True, "Valid disaster type."


def sanitize_text_input(text: Optional[str], max_length: int = 500) -> str:
    """Strip unsafe control characters and bound length for user text inputs."""
    if not text:
        return ""
    cleaned = "".join(ch for ch in str(text) if ch.isprintable() or ch in ("\n", "\t"))
    return cleaned.strip()[:max_length]
