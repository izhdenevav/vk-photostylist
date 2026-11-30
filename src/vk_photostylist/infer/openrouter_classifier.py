from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from vk_photostylist.infer.prompts import build_system_prompt
from vk_photostylist.infer.styles import Style, get_style_values


DEFAULT_MODEL = "openrouter/free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class ClassificationResult:
    style: Style
    raw_output: str
    valid_json: bool
    attempts: int


class OpenRouterClassifier:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        retry_on_invalid_json: bool = True,
    ) -> None:
        load_dotenv()

        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY не найден. "
                "Добавьте ключ в .env или передайте api_key вручную."
            )

        self.model = model
        self.retry_on_invalid_json = retry_on_invalid_json

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=OPENROUTER_BASE_URL,
        )

        self.system_prompt = build_system_prompt()

    def classify(self, user_text: str) -> Style:
        """
        На вход: строка пользователя

        На выход:Style enum
        """
        result = self.classify_detailed(user_text)

        return result.style

    def classify_detailed(
        self,
        user_text: str,
    ) -> ClassificationResult:
        """
        Возвращает:
        - выбранный стиль;
        - сырой ответ модели;
        - был ли JSON валидным;
        - количество попыток.
        """

        user_text = user_text.strip()

        if not user_text:
            return ClassificationResult(
                style=Style.DEFAULT,
                raw_output="",
                valid_json=False,
                attempts=0,
            )

        raw_output = self._request(user_text)

        style = self._parse_response(raw_output)

        if style is not None:
            return ClassificationResult(
                style=style,
                raw_output=raw_output,
                valid_json=True,
                attempts=1,
            )

        if not self.retry_on_invalid_json:
            return ClassificationResult(
                style=Style.DEFAULT,
                raw_output=raw_output,
                valid_json=False,
                attempts=1,
            )

        retry_output = self._retry_request(
            user_text=user_text,
            invalid_output=raw_output,
        )

        retry_style = self._parse_response(retry_output)

        if retry_style is not None:
            return ClassificationResult(
                style=retry_style,
                raw_output=retry_output,
                valid_json=True,
                attempts=2,
            )

        return ClassificationResult(
            style=Style.DEFAULT,
            raw_output=retry_output,
            valid_json=False,
            attempts=2,
        )

    def _request(
        self,
        user_text: str,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": user_text,
                },
            ],
            temperature=0,
            max_tokens=50,
        )

        if not response.choices:
            return ""

        content = response.choices[0].message.content

        if content is None:
            return ""

        return content.strip()

    def _retry_request(
        self,
        user_text: str,
        invalid_output: str,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": user_text,
                },
                {
                    "role": "assistant",
                    "content": invalid_output,
                },
                {
                    "role": "user",
                    "content": (
                        "Предыдущий ответ имеет неверный формат. "
                        'Верни только JSON вида {"style": "<style>"}. '
                        "Без Markdown, комментариев и дополнительного текста."
                    ),
                },
            ],
            temperature=0,
            max_tokens=50,
        )

        content = response.choices[0].message.content

        if content is None:
            return ""

        return content.strip()

    @staticmethod
    def _parse_response(
        raw_output: str,
    ) -> Style | None:
        try:
            data: Any = json.loads(raw_output)
        except json.JSONDecodeError:
            return None

        if not isinstance(data, dict):
            return None

        if set(data.keys()) != {"style"}:
            return None

        style = data.get("style")

        if not isinstance(style, str):
            return None

        if style not in get_style_values():
            return None

        return Style(style)