"""
GPT-4o Vision service for describing images and charts.

Converts visual content into searchable text descriptions so they
can be embedded and retrieved alongside regular text.
"""

import base64

from rag_bot.config import IngestionConfig
from rag_bot.logger import get_logger

logger = get_logger(__name__)


class VisionDescriber:
    """Converts images to rich text descriptions using GPT-4o vision."""

    def __init__(self, config: IngestionConfig):
        self.config = config
        self._client = None

    @property
    def client(self):
        """Lazy-load OpenAI client — avoids errors when not needed."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def describe(self, image_bytes: bytes, context: str = "") -> str | None:
        """
        Send image bytes to GPT-4o, get structured text description.

        Args:
            image_bytes: Raw PNG/JPG bytes.
            context:     Surrounding text to help GPT-4o understand
                         the image (e.g., section heading, caption).

        Returns:
            Text description or None if it fails.
        """
        try:
            b64 = base64.b64encode(image_bytes).decode("utf-8")

            prompt = self.config.vision_prompt
            if context:
                prompt += f"\n\nContext from the surrounding document: {context}"

            response = self.client.chat.completions.create(
                model=self.config.vision_model,
                max_tokens=self.config.vision_max_tokens,
                temperature=0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            logger.warning(f"Vision description failed: {e}")
            return None

    def describe_file(self, path: str, context: str = "") -> str | None:
        """Convenience: describe an image file on disk."""
        with open(path, "rb") as f:
            return self.describe(f.read(), context)
