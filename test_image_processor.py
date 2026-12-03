"""Unit tests for uploaded-image validation (no model download required)."""

import unittest
from io import BytesIO

from PIL import Image

from image_processor import ImageValidationError, open_uploaded_image


def make_png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (4, 3), color="blue").save(buffer, format="PNG")
    return buffer.getvalue()


class OpenUploadedImageTests(unittest.TestCase):
    def test_valid_png_is_returned_as_rgb(self) -> None:
        image = open_uploaded_image(make_png(), "photo.PNG")
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (4, 3))

    def test_unsupported_extension_is_rejected(self) -> None:
        with self.assertRaisesRegex(ImageValidationError, "Unsupported file type"):
            open_uploaded_image(make_png(), "photo.gif")

    def test_corrupted_image_is_rejected(self) -> None:
        with self.assertRaisesRegex(ImageValidationError, "not a valid"):
            open_uploaded_image(b"not an image", "photo.jpg")

    def test_mismatched_extension_and_content_is_rejected(self) -> None:
        with self.assertRaisesRegex(ImageValidationError, "contents do not match"):
            open_uploaded_image(make_png(), "photo.jpg")

    def test_empty_file_is_rejected(self) -> None:
        with self.assertRaisesRegex(ImageValidationError, "empty"):
            open_uploaded_image(b"", "photo.png")


if __name__ == "__main__":
    unittest.main()
