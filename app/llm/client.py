"""
LLM client abstraction supporting multiple providers.

Supported providers:
1. Ollama (default) - Free, runs locally
2. Anthropic - Paid API

WHY abstraction layer:
- Easy to switch between providers via config
- Consistent interface for all LLM operations
- Can add more providers (OpenAI, HuggingFace) later

WHY async wrappers:
- LLM API calls are I/O-bound and can take 200ms-2s+
- Synchronous calls inside async endpoints block the event loop
- This prevents concurrent request handling under load
- Using asyncio.to_thread wraps sync calls to run in thread pool
"""

from typing import Optional, Protocol
from dataclasses import dataclass
import asyncio
import httpx

from app.config import get_settings
from app.utils.logger import logger


@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    """Protocol defining the LLM client interface."""

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024
    ) -> LLMResponse:
        """Generate a response from the LLM (sync)."""
        ...

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024
    ) -> LLMResponse:
        """Generate a response from the LLM (async, non-blocking)."""
        ...

    def is_available(self) -> bool:
        """Check if the LLM provider is available."""
        ...


class OllamaClient:
    """
    Client for Ollama (local LLM server).

    Ollama runs models locally for free:
    - Install: https://ollama.ai
    - Run: ollama run llama3.2
    - API available at http://localhost:11434
    """

    def __init__(self):
        settings = get_settings()
        self.base_url = settings.OLLAMA_BASE_URL
        self.default_model = settings.OLLAMA_MODEL

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        model: Optional[str] = None
    ) -> LLMResponse:
        """Generate a response using Ollama."""
        model = model or self.default_model

        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "num_predict": max_tokens
                        }
                    }
                )
                response.raise_for_status()
                data = response.json()

                return LLMResponse(
                    content=data["message"]["content"],
                    model=model,
                    input_tokens=data.get("prompt_eval_count", 0),
                    output_tokens=data.get("eval_count", 0)
                )

        except httpx.ConnectError:
            logger.error(
                "Cannot connect to Ollama. Is it running?",
                event_type="llm_connection_error",
                provider="ollama",
                base_url=self.base_url
            )
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Please ensure Ollama is running: ollama serve"
            )
        except Exception as e:
            logger.error(
                f"Ollama error: {str(e)}",
                event_type="llm_error",
                provider="ollama",
                error=str(e)
            )
            raise

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        model: Optional[str] = None
    ) -> LLMResponse:
        """
        Async wrapper for generate() that runs in thread pool.

        WHY asyncio.to_thread:
        - Ollama client uses httpx sync client
        - Wrapping in to_thread prevents blocking the event loop
        - Allows concurrent request handling in FastAPI
        """
        return await asyncio.to_thread(
            self.generate,
            prompt,
            system_prompt,
            max_tokens,
            model
        )

    def is_available(self) -> bool:
        """Check if Ollama is running and the model is available."""
        try:
            with httpx.Client(timeout=5.0) as client:
                # Check if Ollama is running
                response = client.get(f"{self.base_url}/api/tags")
                if response.status_code != 200:
                    return False

                # Check if our model is available
                data = response.json()
                models = [m["name"].split(":")[0] for m in data.get("models", [])]
                return self.default_model.split(":")[0] in models

        except Exception:
            return False

    def list_models(self) -> list:
        """List available models in Ollama."""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []


class AnthropicClient:
    """
    Client for Anthropic Claude API.

    Requires ANTHROPIC_API_KEY in environment.
    """

    def __init__(self):
        settings = get_settings()
        self.api_key = settings.ANTHROPIC_API_KEY

        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        import anthropic
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        model: Optional[str] = None
    ) -> LLMResponse:
        """Generate a response using Anthropic Claude."""
        settings = get_settings()
        model = model or settings.GENERATION_MODEL

        try:
            kwargs = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]
            }

            if system_prompt:
                kwargs["system"] = system_prompt

            response = self.client.messages.create(**kwargs)

            return LLMResponse(
                content=response.content[0].text,
                model=model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens
            )

        except Exception as e:
            logger.error(
                f"Anthropic error: {str(e)}",
                event_type="llm_error",
                provider="anthropic",
                error=str(e)
            )
            raise

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        model: Optional[str] = None
    ) -> LLMResponse:
        """
        Async wrapper for generate() that runs in thread pool.

        WHY asyncio.to_thread:
        - Anthropic Python SDK uses sync HTTP client
        - Wrapping in to_thread prevents blocking the event loop
        - Allows concurrent request handling in FastAPI
        """
        return await asyncio.to_thread(
            self.generate,
            prompt,
            system_prompt,
            max_tokens,
            model
        )

    def is_available(self) -> bool:
        """
        Check if Anthropic API is reachable.

        WHY lightweight check:
        - Full messages.create adds cost on every health check
        - We just need to verify API key is valid and service is up
        - Using count_tokens is much cheaper than generation
        - Falls back to assuming available if client was created successfully
        """
        try:
            # Use count_tokens as a lightweight connectivity check
            # This validates API key without incurring generation costs
            settings = get_settings()
            self.client.messages.count_tokens(
                model=settings.GENERATION_MODEL,
                messages=[{"role": "user", "content": "health check"}]
            )
            return True
        except AttributeError:
            # count_tokens may not be available in older SDK versions
            # If client was created successfully, assume API is reachable
            return True
        except Exception:
            return False


def get_llm_client() -> LLMClient:
    """
    Get the appropriate LLM client based on configuration.

    Priority:
    1. Use provider specified in LLM_PROVIDER
    2. Default to Ollama (free, local)
    """
    settings = get_settings()
    provider = settings.LLM_PROVIDER.lower()

    if provider == "anthropic":
        if not settings.ANTHROPIC_API_KEY:
            logger.warning(
                "Anthropic requested but no API key. Falling back to Ollama.",
                event_type="llm_fallback"
            )
            return OllamaClient()
        return AnthropicClient()

    # Default to Ollama
    return OllamaClient()


# Cached client instance
_llm_client: Optional[LLMClient] = None


def get_client() -> LLMClient:
    """Get the singleton LLM client."""
    global _llm_client
    if _llm_client is None:
        _llm_client = get_llm_client()
    return _llm_client
