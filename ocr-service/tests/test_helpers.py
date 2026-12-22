import base64
import io

import pytest
from PIL import Image

from app import decode_data_url, normalize_for_compare


def test_normalize_persian_variants():
    assert normalize_for_compare("كِتاب  ي") == normalize_for_compare("کتاب ی")


def test_decode_valid_image():
    image = Image.new("RGB", (120, 120), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    decoded = decode_data_url("data:image/png;base64," + encoded)
    assert decoded.size == (120, 120)
    assert decoded.mode == "RGB"


def test_reject_non_image_data_url():
    with pytest.raises(ValueError):
        decode_data_url("data:text/plain;base64,SGVsbG8=")
