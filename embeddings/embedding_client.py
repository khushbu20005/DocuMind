"""
Company Text Embedding API client for DocuMind.

IMPORTANT INTEGRATION NOTE:
This module isolates all communication with the CoForge Text Embedding model.
Because the exact CoForge internal embedding endpoint URL, authentication
header format, and JSON request/response schema depend on your company setup,
clearly marked TODO adapter sections are provided below.

Never hardcode API keys here, and never silently switch to another provider.
"""

from typing import Dict, List, Optional, Tuple

import requests
from langchain_core.embeddings import Embeddings

from config.settings import Settings


class EmbeddingAPIError(Exception):
    """Raised when the CoForge Embedding API configuration or request fails."""


class CoForgeEmbeddingClient(Embeddings):
    """
    LangChain-compatible embedding client for the CoForge Text Embedding model.

    Note on inheritance:
    We inherit from LangChain's `Embeddings` base class only because LangChain's
    FAISS integration expects `embed_documents(texts)` and `embed_query(text)`
    from an `Embeddings` instance.
    """

    def __init__(self, settings: Settings, batch_size: int = 16) -> None:
        self.settings = settings
        self.batch_size = batch_size
        # Dimension is learned dynamically from actual API responses (never hardcoded).
        self.detected_dimension: Optional[int] = None

    def validate_configuration(self) -> None:
        """Ensure required embedding environment variables are configured."""
        errors = self.settings.validate_embedding_config()
        if errors:
            joined = " ".join(errors)
            raise EmbeddingAPIError(
                f"Embedding API is not fully configured: {joined} "
                "Please update your .env file with CoForge embedding credentials."
            )

    def _build_headers(self) -> Dict[str, str]:
        """
        Build HTTP headers for the CoForge Embedding API.

        TODO (CoForge Integration):
        Verify the exact authentication header required by your company's
        embedding endpoint (e.g., 'Authorization: Bearer <key>' or 'X-API-Key: <key>').
        You can adjust COFORGE_EMBEDDING_AUTH_HEADER and COFORGE_EMBEDDING_AUTH_PREFIX
        in your .env file without modifying this code.
        """
        header_name = self.settings.coforge_embedding_auth_header or "Authorization"
        prefix = self.settings.coforge_embedding_auth_prefix
        api_key = self.settings.coforge_embedding_api_key

        auth_value = f"{prefix} {api_key}".strip() if prefix else api_key
        return {
            "Content-Type": "application/json",
            header_name: auth_value,
        }

    def _build_payload(self, texts: List[str]) -> Dict[str, object]:
        """
        Build the JSON request body for the CoForge Embedding API.

        TODO (CoForge Integration):
        Confirm the exact request-body fields expected by the CoForge Text
        Embedding endpoint. Common fields are 'model' and 'input', but internal
        enterprise routers sometimes use 'texts' or 'encoding_format'.
        """
        return {
            "model": self.settings.coforge_embedding_model,
            "input": texts,
        }

    def _parse_embeddings_response(
        self, response_json: object, expected_count: int
    ) -> List[List[float]]:
        """
        Extract and validate embedding vectors from the API JSON response.

        TODO (CoForge Integration):
        Adjust this parser if the CoForge embedding endpoint returns vectors under
        a custom key (for example, 'vectors' or 'result.embeddings').
        """
        if not isinstance(response_json, dict):
            raise EmbeddingAPIError(
                "Unexpected embedding API response format: expected a JSON object."
            )

        raw_vectors: List[List[float]] = []

        # Standard list-of-objects format: {"data": [{"embedding": [...]}, ...]}
        if isinstance(response_json.get("data"), list):
            for item in response_json["data"]:
                if isinstance(item, dict) and isinstance(item.get("embedding"), list):
                    raw_vectors.append(item["embedding"])
        # Alternative flat format: {"embeddings": [[...], [...]]}
        elif isinstance(response_json.get("embeddings"), list):
            raw_vectors = response_json["embeddings"]
        else:
            raise EmbeddingAPIError(
                "Could not find embedding vectors in API response. "
                "Update `_parse_embeddings_response` in embeddings/embedding_client.py "
                "to match the CoForge Embedding API schema."
            )

        if len(raw_vectors) != expected_count:
            raise EmbeddingAPIError(
                f"Embedding count mismatch: sent {expected_count} texts, "
                f"received {len(raw_vectors)} vectors."
            )

        validated_vectors: List[List[float]] = []
        for idx, vector in enumerate(raw_vectors):
            if not isinstance(vector, list) or len(vector) == 0:
                raise EmbeddingAPIError(
                    f"Invalid embedding vector at index {idx}: vector is empty."
                )
            try:
                float_vector = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise EmbeddingAPIError(
                    f"Embedding vector at index {idx} contains non-numeric values."
                ) from exc

            if self.detected_dimension is None:
                self.detected_dimension = len(float_vector)
            elif len(float_vector) != self.detected_dimension:
                raise EmbeddingAPIError(
                    f"Inconsistent embedding dimension: expected {self.detected_dimension}, "
                    f"got {len(float_vector)} at index {idx}."
                )

            validated_vectors.append(float_vector)

        return validated_vectors

    def _request_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Send a single batch request to the CoForge Text Embedding API."""
        self.validate_configuration()

        if not texts:
            return []

        url = self.settings.coforge_embedding_api_url
        headers = self._build_headers()
        payload = self._build_payload(texts)
        timeout = self.settings.api_timeout_seconds

        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=timeout
            )
        except requests.Timeout as exc:
            raise EmbeddingAPIError(
                f"Embedding API request timed out after {timeout} seconds."
            ) from exc
        except requests.RequestException as exc:
            raise EmbeddingAPIError(
                f"Failed to connect to CoForge Embedding API ({url}): {exc}"
            ) from exc

        if response.status_code >= 400:
            preview = response.text[:300].strip()
            raise EmbeddingAPIError(
                f"Embedding API returned HTTP {response.status_code}: {preview}"
            )

        try:
            response_json = response.json()
        except ValueError as exc:
            raise EmbeddingAPIError(
                "Embedding API did not return valid JSON."
            ) from exc

        return self._parse_embeddings_response(response_json, expected_count=len(texts))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Convert a list of document chunks into embedding vectors using batching.
        """
        if not texts:
            return []

        all_vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batch_vectors = self._request_embeddings(batch)
            all_vectors.extend(batch_vectors)

        return all_vectors

    def embed_query(self, text: str) -> List[float]:
        """
        Convert a user query into an embedding vector.

        Uses the exact same model and endpoint configuration as `embed_documents`
        so query vectors and stored document vectors live in the same vector space.
        """
        if not text or not text.strip():
            raise EmbeddingAPIError("Cannot embed an empty query.")

        vectors = self._request_embeddings([text])
        return vectors[0]

    def test_connection(self) -> Tuple[bool, str]:
        """Verify configuration and test a minimal embedding call."""
        try:
            self.validate_configuration()
            vector = self.embed_query("DocuMind embedding connection check.")
            return (
                True,
                f"Embedding API connection successful (vector dimension: {len(vector)}).",
            )
        except EmbeddingAPIError as exc:
            return False, str(exc)
        except Exception as exc:
            return False, f"Unexpected error testing embedding API: {exc}"
