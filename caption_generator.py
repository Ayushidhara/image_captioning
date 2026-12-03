"""Load the pretrained BLIP model once and generate image captions."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


class CaptionGenerator:
    """Run image caption inference using the pretrained BLIP base checkpoint."""

    MODEL_ID = "Salesforce/blip-image-captioning-base"

    def __init__(
        self,
        processor: BlipProcessor,
        model: BlipForConditionalGeneration,
        device: torch.device,
    ) -> None:
        self.processor = processor
        self.model = model
        self.device = device

    @classmethod
    def load(cls) -> "CaptionGenerator":
        """Download/load BLIP and choose CUDA when it is available."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = BlipProcessor.from_pretrained(cls.MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(cls.MODEL_ID)
        model.to(device)
        model.eval()
        return cls(processor, model, device)

    def generate_caption(self, image: Image.Image, sample: bool = False) -> str:
        """Generate one English caption; sampling can vary a regenerated result."""
        inputs: Any = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = inputs.to(self.device)

        generation_options: dict[str, Any] = {
            "max_new_tokens": 40,
            "repetition_penalty": 1.1,
        }
        if sample:
            generation_options.update(
                {
                    "do_sample": True,
                    "top_p": 0.9,
                    "temperature": 0.8,
                }
            )
        else:
            generation_options.update({"do_sample": False, "num_beams": 4})

        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation_options)

        caption = self.processor.decode(output[0], skip_special_tokens=True).strip()
        if not caption:
            raise RuntimeError("The model returned an empty caption.")
        return caption
