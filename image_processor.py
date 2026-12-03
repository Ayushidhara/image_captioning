"""Image upload validation and safe conversion for model inference."""

from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an uploaded file is unsupported or is not a usable image."""


def open_uploaded_image(image_bytes: bytes, filename: str) -> Image.Image:
    """Validate an uploaded image and return an EXIF-corrected RGB copy."""
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError("Unsupported file type. Please upload a JPG, JPEG, or PNG image.")
    if not image_bytes:
        raise ImageValidationError("The uploaded file is empty. Please choose another image.")

    try:
        with Image.open(BytesIO(image_bytes)) as candidate:
            if candidate.width * candidate.height > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    "This image has too many pixels to process safely. Please choose a smaller image."
                )
            candidate.verify()

        with Image.open(BytesIO(image_bytes)) as candidate:
            expected_format = EXPECTED_FORMATS[extension]
            if candidate.format != expected_format:
                raise ImageValidationError(
                    "The file contents do not match a supported JPG, JPEG, or PNG image."
                )
            image = ImageOps.exif_transpose(candidate).convert("RGB")
            image.load()
            return image
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            "The uploaded file is not a valid, readable image. Please try another file."
        ) from exc
