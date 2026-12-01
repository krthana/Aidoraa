"""File upload magic-byte verification, size checks, and input sanitization."""

import re
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, status

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: str, max_length: int = 500) -> str:
    cleaned = CONTROL_CHARS_RE.sub("", value or "").strip()
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    return cleaned[:max_length]


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload.bin").name
    safe = SAFE_FILENAME_RE.sub("_", base)
    return safe[:120] or "upload.bin"


def detect_media_kind_and_validate(
    filename: str,
    content: bytes,
    max_bytes: int,
) -> Tuple[str, str]:
    """
    Validate file extension, non-empty size, max size, and magic-byte header.
    Returns (media_kind: 'image'|'video', safe_filename).
    """
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    header = content[:16]

    if ext in ALLOWED_IMAGE_EXTENSIONS:
        is_png = header.startswith(b"\x89PNG\r\n\x1a\n")
        is_jpeg = header.startswith(b"\xff\xd8\xff")
        is_webp = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
        is_tiff = header.startswith(b"II*\x00") or header.startswith(b"MM\x00*")
        if not (is_png or is_jpeg or is_webp or is_tiff):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content does not match a valid image signature (PNG/JPEG/WEBP/TIFF).",
            )
        return "image", safe_name

    # Video checks
    is_mp4_mov = len(header) >= 12 and b"ftyp" in header[4:12]
    is_avi = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if not (is_mp4_mov or is_avi):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not match a valid video signature (MP4/MOV/AVI).",
        )
    return "video", safe_name
