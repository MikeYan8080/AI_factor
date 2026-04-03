from __future__ import annotations

import json
import os
from typing import Any

from loguru import logger
from openai import OpenAI


class DeepSeekClient:
    """DeepSeek API 客户端 (支持DashScope和DeepSeek官方API)"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ):
        self.api_key = (
            api_key or os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "API key not found. Set DASHSCOPE_API_KEY or DEEPSEEK_API_KEY environment variable."
            )

        dashscope_key = os.environ.get("DASHSCOPE_API_KEY")
        if dashscope_key and dashscope_key == self.api_key:
            self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            self.model = "deepseek-v3"
        else:
            self.base_url = base_url
            self.model = model

        self.temperature = temperature
        self.max_tokens = max_tokens

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
        )

        return response.choices[0].message.content

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        content = self.chat(messages, temperature, max_tokens)

        try:
            json_str = self._extract_json(content)
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Raw response: {content}")
            raise

    def _extract_json(self, content: str) -> str:
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            return content[start:end].strip()
        elif "```" in content:
            start = content.find("```") + 3
            end = content.find("```", start)
            return content[start:end].strip()
        else:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                return content[start:end]

        return content
