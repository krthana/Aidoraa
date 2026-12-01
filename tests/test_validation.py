"""Tests for input validation, upload limits, and coordinate checks."""

import io
from PIL import Image

from disaster_ai.validation import (
    sanitize_text_input,
    validate_coordinates,
    validate_disaster_type,
    validate_uploaded_media,
)


def _make_png_bytes(width: int = 32, height: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 40, 90)).save(buf, format="PNG")
    return buf.getvalue()


def test_valid_image_upload():
    res = validate_uploaded_media("flood_aerial.png", _make_png_bytes(), max_image_mb=5)
    assert res.valid is True
    assert res.media_kind == "image"


def test_reject_corrupted_image():
    res = validate_uploaded_media("bad.png", b"not-an-image", max_image_mb=5)
    assert res.valid is False


def test_reject_oversized_image():
    big_bytes = b"x" * (2 * 1024 * 1024)
    res = validate_uploaded_media("huge.jpg", big_bytes, max_image_mb=1)
    assert res.valid is False
    assert "exceeds" in res.message.lower()


def test_reject_unsupported_extension():
    res = validate_uploaded_media("payload.exe", b"MZ...", max_image_mb=10)
    assert res.valid is False
    assert "unsupported" in res.message.lower()


def test_reject_empty_file():
    res = validate_uploaded_media("empty.png", b"")
    assert res.valid is False


def test_coordinate_validation():
    assert validate_coordinates(13.0827, 80.2707)[0] is True
    assert validate_coordinates(95.0, 80.2707)[0] is False
    assert validate_coordinates(13.0827, -185.0)[0] is False
    assert validate_coordinates("abc", 80.0)[0] is False


def test_disaster_type_and_text_sanitization():
    assert validate_disaster_type("Flood")[0] is True
    assert validate_disaster_type("Meteorite")[0] is False
    cleaned = sanitize_text_input("  Operator\x00One  ", max_length=12)
    assert cleaned == "OperatorOne"
