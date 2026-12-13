"""
CoForge GPT-4o mini LLM API client for DocuMind.

IMPORTANT INTEGRATION NOTE:
This module isolates all communication with the CoForge internal LLM endpoint:
    https://quasarmarket.coforge.com/qag/llmrouter-api/v2/chat/completion

Because CoForge's internal LLM Router API may differ from the public OpenAI
API in authentication headers, optional parameters, or response envelope,
clearly marked TODO adapter sections are provided below.

Never hardcode API keys, and never silently switch to another LLM provider.
"""

from typing import Dict, Optional, Tuple

import requests

from config.settings import Settings


class LLMAPIError(Exception):
    """Raised when the CoForge LLM API configuration or request fails."""


class CoForgeLLMClient:
    """HTTP client for invoking GPT-4o mini via the CoForge internal API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate_configuration(self) -> None:
        """Ensure required LLM API settings are present."""
        errors = self.settings.validate_llm_config()
        if errors:
            joined = " ".join(errors)
            raise LLMAPIError(
                f"LLM API is not fully configured: {joined} "
                "Please update your .env file with CoForge LLM credentials."
            )

    def _build_headers(self) -> Dict[str, str]:
        """
        Build HTTP headers for the CoForge LLM Router API.

        TODO (CoForge Integration):
        Confirm the exact authentication header expected by
        `https://quasarmarket.coforge.com/qag/llmrouter-api/v2/chat/completion`.
        For example, if the endpoint uses `X-API-Key` instead of
        `Authorization: Bearer`, update COFORGE_LLM_AUTH_HEADER and
        COFORGE_LLM_AUTH_PREFIX in `.env`.
        """
        header_name = self.settings.coforge_llm_auth_header or "Authorization"
        prefix = self.settings.coforge_llm_auth_prefix
        api_key = self.settings.coforge_llm_api_key

        auth_value = f"{prefix} {api_key}".strip() if prefix else api_key
        return {
            "Content-Type": "application/json",
            header_name: auth_value,
        }

    def _build_payload(self, system_prompt: str, user_prompt: str) -> Dict[str, object]:
        """
        Build the request JSON payload for GPT-4o mini.

        TODO (CoForge Integration):
        Verify whether the CoForge LLM Router v2 endpoint accepts `temperature`
        and `max_tokens` (or `max_completion_tokens`) and whether `model` must
        exactly be `GPT-4o-mini` or another internal identifier.
        """
        payload: Dict[str, object] = {
            "model": self.settings.coforge_llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        if self.settings.llm_temperature is not None:
            payload["temperature"] = self.settings.llm_temperature

        if self.settings.llm_max_tokens is not None:
            payload["max_tokens"] = self.settings.llm_max_tokens

        return payload

    def _extract_answer_text(self, response_json: object) -> str:
        """
        Extract the generated text from the CoForge LLM Router JSON response.

        TODO (CoForge Integration):
        Adjust this extraction logic if the CoForge router wraps the completion
        in a custom field (for example, `data.choices` or `response`).
        """
        if not isinstance(response_json, dict):
            raise LLMAPIError(
                "Unexpected LLM API response format: expected a JSON object."
            )

        # Standard chat completion envelope: {"choices": [{"message": {"content": "..."}}]}
        choices = response_json.get("choices")
        if isinstance(choices, list) and len(choices) > 0:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    return message["content"].strip()
                if isinstance(first_choice.get("text"), str):
                    return first_choice["text"].strip()

        # Alternative direct fields sometimes used by internal wrappers
        for key in ("answer", "content", "response", "output"):
            value = response_json.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        raise LLMAPIError(
            "Could not extract generated text from CoForge LLM API response. "
            "Update `_extract_answer_text` in llm/llm_client.py to match the response schema."
        )

    def generate_answer(self, system_prompt: str, user_prompt: str) -> str:
        """Send a system + user prompt to GPT-4o mini and return the generated answer."""
        self.validate_configuration()

        url = self.settings.coforge_llm_api_url
        headers = self._build_headers()
        payload = self._build_payload(system_prompt, user_prompt)
        timeout = self.settings.api_timeout_seconds

        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=timeout
            )
        except requests.Timeout as exc:
            raise LLMAPIError(
                f"CoForge LLM API request timed out after {timeout} seconds."
            ) from exc
        except requests.RequestException as exc:
            raise LLMAPIError(
                f"Failed to connect to CoForge LLM API ({url}): {exc}"
            ) from exc

        if response.status_code >= 400:
            preview = response.text[:300].strip()
            raise LLMAPIError(
                f"CoForge LLM API returned HTTP {response.status_code}: {preview}"
            )

        try:
            response_json = response.json()
        except ValueError as exc:
            raise LLMAPIError("CoForge LLM API did not return valid JSON.") from exc

        answer = self._extract_answer_text(response_json)
        if not answer:
            raise LLMAPIError("CoForge LLM API returned an empty answer.")
        return answer

    def test_connection(self) -> Tuple[bool, str]:
        """Verify LLM configuration and send a minimal test prompt to GPT-4o mini."""
        try:
            self.validate_configuration()
            reply = self.generate_answer(
                system_prompt="You are a helpful assistant.",
                user_prompt="Reply with the single word: OK",
            )
            return True, f"LLM API connection successful. Response: {reply}"
        except LLMAPIError as exc:
            return False, str(exc)
        except Exception as exc:
            return False, f"Unexpected error testing LLM API: {exc}"
