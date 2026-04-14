"""
Reasoning Module - Core Abstraction

Provides clean separation between:
- Deterministic data processing (tools)
- Non-deterministic reasoning (LLM)

Design Principles:
- NO RAW DATA ACCESS - Only summaries/metadata
- NO TRAINING DECISIONS - Only explanations
- STRUCTURED I/O - JSON in, JSON + text out
- CACHEABLE - Deterministic enough to cache
- REASONING ONLY - No execution, no side effects

Architecture:
    Tool → Generates Summary → Reasoning Module → Returns Explanation

    Tool: "Here's what I found: {stats}"
    Reasoning: "Based on these stats, this means..."

Usage:
    from reasoning import get_reasoner

    reasoner = get_reasoner()
    result = reasoner.explain_data(
        summary={"rows": 1000, "columns": 20, "missing": 50}
    )
"""

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class ToolCall:
    """Unified tool-call representation across all providers."""
    id: str
    name: str
    arguments: dict  # already parsed from JSON


@dataclass
class ChatResponse:
    """Unified LLM response across all providers."""
    content: Optional[str]
    tool_calls: Optional[List[ToolCall]]
    tokens_used: Optional[int]
    raw_message: Any  # kept opaque; needed for append_assistant_message


class ReasoningBackend(ABC):
    """Abstract base class for reasoning backends."""

    context_window: int = 128000
    rate_limits: Dict[str, Any] = field(default_factory=lambda: {
        "tpm": 500000,
        "rpm": 500,
        "min_interval": 0.1,
    })

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048
    ) -> str:
        """Generate reasoning response."""
        pass

    @abstractmethod
    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 4096,
    ) -> ChatResponse:
        """Make a tool-enabled chat completion and return a unified ChatResponse."""
        pass

    def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate structured JSON response."""
        schema_str = json.dumps(schema, indent=2)
        structured_prompt = f"""{prompt}

Respond with valid JSON matching this schema:
{schema_str}

Your response must be valid JSON only, no other text."""

        response_text = self.generate(structured_prompt, system_prompt)

        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            json_match = re.search(r'```json\s*\n(.*?)\n```', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))

            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))

            raise ValueError(f"Failed to extract JSON from response: {response_text[:200]}...")

    def append_assistant_message(
        self,
        messages: List[Dict[str, Any]],
        response: ChatResponse,
    ) -> None:
        """Append the raw assistant turn to the message list (OpenAI/Groq/Mistral format)."""
        messages.append(response.raw_message)

    def format_tool_result(
        self,
        tool_call_id: str,
        content: str,
        tool_name: str = "",
    ) -> Dict[str, Any]:
        """Return a provider-formatted tool-result message (OpenAI/Groq/Mistral format)."""
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": content,
        }


class MistralBackend(ReasoningBackend):
    """Mistral reasoning backend."""

    context_window = 128000
    rate_limits = {"tpm": 500000, "rpm": 500, "min_interval": 0.1}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "mistral-large-latest",
    ):
        api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError(
                "Mistral API key required. Set MISTRAL_API_KEY env var or pass api_key"
            )
        # Support both new SDK (v1.x) and old SDK (v0.x)
        try:
            from mistralai import Mistral  # New SDK (v1.x)
            self.client = Mistral(api_key=api_key.strip())
            self._new_sdk = True
        except ImportError:
            from mistralai.client import MistralClient  # Old SDK (v0.x)
            self.client = MistralClient(api_key=api_key.strip())
            self._new_sdk = False
        self.model_name = model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> str:
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self._new_sdk:
            response = self.client.chat.complete(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return response.choices[0].message.content

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 4096,
    ) -> ChatResponse:
        if self._new_sdk:
            response = self.client.chat.complete(
                model=self.model_name,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=0.1,
                max_tokens=max_tokens,
            )
        else:
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=0.1,
                max_tokens=max_tokens,
            )

        msg = response.choices[0].message
        tokens_used = response.usage.total_tokens if hasattr(response, "usage") and response.usage else None

        raw_tcs = msg.tool_calls or []
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments)
                if isinstance(tc.function.arguments, str)
                else tc.function.arguments,
            )
            for tc in raw_tcs
        ] or None

        return ChatResponse(
            content=msg.content if isinstance(msg.content, str) else None,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            raw_message=msg,
        )


class GeminiBackend(ReasoningBackend):
    """Gemini reasoning backend."""

    context_window = 1000000
    rate_limits = {"tpm": 32000, "rpm": 15, "min_interval": 1.0}

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        try:
            import google.generativeai as genai
            import google.ai.generativelanguage as glm
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. "
                "Install with: pip install google-generativeai"
            )

        api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Google API key required. Set GOOGLE_API_KEY env var or pass api_key"
            )

        genai.configure(api_key=api_key)
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        self._genai = genai
        self._glm = glm
        self.model = genai.GenerativeModel(
            model,
            generation_config={"temperature": 0.1},
            safety_settings=safety_settings,
        )
        self.model_name = model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048
    ) -> str:
        """Generate reasoning response."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        response = self.model.generate_content(
            full_prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens
            }
        )

        return response.text

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 4096,
    ) -> ChatResponse:
        """Gemini tool-calling via start_chat / send_message."""
        # Build Gemini history from messages (skip system — prepend to first user msg)
        system_text = ""
        history = []
        last_user_content = None

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                system_text = content
            elif role == "user":
                text = (system_text + "\n\n" + content if system_text else content)
                system_text = ""  # Only prepend once
                last_user_content = text
                history.append({"role": "user", "parts": [text]})
            elif role == "assistant":
                raw = msg
                # May be a protobuf Content or a dict
                if hasattr(raw, "parts"):
                    history.append(raw)
                else:
                    history.append({"role": "model", "parts": [content or ""]})
            elif role == "tool":
                # Convert tool result to Gemini function_response format
                tool_name = msg.get("name", "")
                glm = self._glm
                func_resp = glm.Part(
                    function_response=glm.FunctionResponse(
                        name=tool_name,
                        response={"result": content},
                    )
                )
                history.append({"role": "function", "parts": [func_resp]})

        # Build Gemini-format tool declarations from OpenAI-format tools
        gemini_tools = self._convert_tools_to_gemini(tools)

        model_with_tools = self._genai.GenerativeModel(
            self.model_name,
            generation_config={"temperature": 0.1, "max_output_tokens": max_tokens},
            tools=gemini_tools,
        )

        # Start chat with all history except last user message
        chat_history = history[:-1] if history else []
        chat = model_with_tools.start_chat(history=chat_history)

        # Send last user message
        user_msg = last_user_content or ""
        response = chat.send_message(user_msg)

        # Extract tool calls from response
        tool_calls: Optional[List[ToolCall]] = None
        content: Optional[str] = None
        raw_parts = []

        candidate = response.candidates[0] if response.candidates else None
        if candidate:
            for part in candidate.content.parts:
                if hasattr(part, "function_call") and part.function_call.name:
                    fc = part.function_call
                    tc_id = f"gemini_{fc.name}_{len(raw_parts)}"
                    args = {k: v for k, v in fc.args.items()}
                    tool_calls = tool_calls or []
                    tool_calls.append(ToolCall(id=tc_id, name=fc.name, arguments=args))
                    raw_parts.append(part)
                elif hasattr(part, "text") and part.text:
                    content = (content or "") + part.text

        tokens_used: Optional[int] = None
        if hasattr(response, "usage_metadata"):
            um = response.usage_metadata
            tokens_used = getattr(um, "total_token_count", None)

        return ChatResponse(
            content=content,
            tool_calls=tool_calls or None,
            tokens_used=tokens_used,
            raw_message=candidate.content if candidate else None,
        )

    def _convert_tools_to_gemini(
        self, tools: List[Dict[str, Any]]
    ) -> List[Any]:
        """Convert OpenAI-format tool definitions to Gemini FunctionDeclaration list."""
        genai = self._genai
        declarations = []
        for tool in tools:
            func = tool.get("function", {})
            params = func.get("parameters", {})
            declarations.append(
                genai.protos.FunctionDeclaration(
                    name=func.get("name", ""),
                    description=func.get("description", ""),
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            k: self._schema_to_gemini(v)
                            for k, v in params.get("properties", {}).items()
                        },
                        required=params.get("required", []),
                    ),
                )
            )
        return [genai.protos.Tool(function_declarations=declarations)]

    def _schema_to_gemini(self, schema: Dict[str, Any]) -> Any:
        """Convert a single JSON Schema property to a Gemini Schema."""
        genai = self._genai
        type_map = {
            "string": genai.protos.Type.STRING,
            "number": genai.protos.Type.NUMBER,
            "integer": genai.protos.Type.INTEGER,
            "boolean": genai.protos.Type.BOOLEAN,
            "array": genai.protos.Type.ARRAY,
            "object": genai.protos.Type.OBJECT,
        }
        t = type_map.get(schema.get("type", "string"), genai.protos.Type.STRING)
        return genai.protos.Schema(type=t, description=schema.get("description", ""))

    def append_assistant_message(
        self,
        messages: List[Dict[str, Any]],
        response: ChatResponse,
    ) -> None:
        """Gemini: store raw Content object so history reconstruction works."""
        messages.append({"role": "assistant", "_gemini_content": response.raw_message})

    def format_tool_result(
        self,
        tool_call_id: str,
        content: str,
        tool_name: str = "",
    ) -> Dict[str, Any]:
        """Gemini tool result format (no tool_call_id)."""
        return {
            "role": "tool",
            "name": tool_name,
            "content": content,
        }


class GroqBackend(ReasoningBackend):
    """Groq reasoning backend."""

    context_window = 32768
    rate_limits = {"tpm": 12000, "rpm": 30, "min_interval": 0.5}

    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.3-70b-versatile"):
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "groq not installed. "
                "Install with: pip install groq"
            )

        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY env var or pass api_key"
            )

        self.client = Groq(api_key=api_key)
        self.model_name = model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048
    ) -> str:
        """Generate reasoning response."""
        messages: List[Dict[str, Any]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )

        return response.choices[0].message.content

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 4096,
    ) -> ChatResponse:
        import re as _re
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=False,
                temperature=0.1,
                max_tokens=max_tokens,
            )
        except Exception as e:
            error_str = str(e)
            if "rate_limit" in error_str.lower() or "429" in error_str:
                if "tokens per day" in error_str or "TPD" in error_str:
                    raise ValueError(f"Groq daily quota exhausted. Please wait for reset.\n{error_str[:500]}")
                retry_delay = 60
                delay_match = _re.search(r'retry.*?(\d+).*?second', error_str, _re.IGNORECASE)
                if delay_match:
                    retry_delay = int(delay_match.group(1))
                import time
                time.sleep(retry_delay)
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    parallel_tool_calls=False,
                    temperature=0.1,
                    max_tokens=max_tokens,
                )
            else:
                raise

        msg = response.choices[0].message
        tokens_used = response.usage.total_tokens if hasattr(response, "usage") and response.usage else None

        raw_tcs = msg.tool_calls or []
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments)
                if isinstance(tc.function.arguments, str)
                else tc.function.arguments,
            )
            for tc in raw_tcs
        ] or None

        return ChatResponse(
            content=msg.content,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            raw_message=msg,
        )


class OpenAIBackend(ReasoningBackend):
    """OpenAI / Ollama reasoning backend (OpenAI-compatible API)."""

    context_window = 128000
    rate_limits = {"tpm": 32000, "rpm": 15, "min_interval": 0.1}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai not installed. Install with: pip install openai")

        if base_url:
            self.client = OpenAI(base_url=base_url, api_key=api_key or "ollama")
            # Ollama has no real limits
            self.context_window = 32768
            self.rate_limits = {"tpm": 9999999, "rpm": 9999, "min_interval": 0.0}
        else:
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var")
            self.client = OpenAI(api_key=api_key)
        self.model_name = model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048
    ) -> str:
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages,
            temperature=temperature, max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 4096,
    ) -> ChatResponse:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=False,
            temperature=0.1,
            max_tokens=max_tokens,
        )

        msg = response.choices[0].message
        tokens_used = response.usage.total_tokens if hasattr(response, "usage") and response.usage else None

        raw_tcs = msg.tool_calls or []
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments)
                if isinstance(tc.function.arguments, str)
                else tc.function.arguments,
            )
            for tc in raw_tcs
        ] or None

        return ChatResponse(
            content=msg.content,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            raw_message=msg,
        )


class ReasoningEngine:
    """
    Main reasoning engine.

    Delegates to appropriate backend (Mistral, Gemini, Groq, OpenAI, Ollama).
    Provides high-level reasoning capabilities.
    """

    def __init__(
        self,
        backend: Optional[ReasoningBackend] = None,
        provider: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        mistral_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
    ):
        """
        Initialize reasoning engine.

        Args:
            backend: Custom backend instance (takes priority over provider)
            provider: 'mistral', 'gemini', 'groq', 'openai', or 'ollama'
            groq_api_key: Optional Groq API key (falls back to GROQ_API_KEY env var)
            google_api_key: Optional Google API key (falls back to GOOGLE_API_KEY env var)
            mistral_api_key: Optional Mistral API key (falls back to MISTRAL_API_KEY env var)
            openai_api_key: Optional OpenAI API key (falls back to OPENAI_API_KEY env var)
        """
        if backend:
            self.backend = backend
            self.provider = provider or "custom"
            return

        provider = provider or os.getenv("LLM_PROVIDER", "mistral")
        self.provider = provider

        if provider == "mistral":
            self.backend = MistralBackend(
                api_key=mistral_api_key,
                model=os.getenv("MISTRAL_MODEL", "mistral-large-latest"),
            )
        elif provider == "groq":
            self.backend = GroqBackend(
                api_key=groq_api_key,
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            )
        elif provider == "gemini":
            self.backend = GeminiBackend(
                api_key=google_api_key,
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            )
        elif provider == "openai":
            self.backend = OpenAIBackend(
                api_key=openai_api_key,
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            )
        elif provider == "ollama":
            self.backend = OpenAIBackend(
                model=os.getenv("OLLAMA_MODEL", "llama3.2"),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def reason(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1
    ) -> str:
        """General-purpose reasoning."""
        return self.backend.generate(prompt, system_prompt, temperature)

    def reason_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Structured reasoning with JSON output."""
        return self.backend.generate_structured(prompt, schema, system_prompt)


# Singleton instance
_reasoning_engine: Optional[ReasoningEngine] = None


def get_reasoner(
    backend: Optional[ReasoningBackend] = None,
    provider: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    google_api_key: Optional[str] = None,
    mistral_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> ReasoningEngine:
    """
    Get singleton reasoning engine.

    Args:
        backend: Custom backend instance
        provider: 'mistral', 'gemini', 'groq', 'openai', or 'ollama'
        groq_api_key: Optional Groq API key
        google_api_key: Optional Google API key
        mistral_api_key: Optional Mistral API key
        openai_api_key: Optional OpenAI API key

    Returns:
        ReasoningEngine instance
    """
    global _reasoning_engine

    if _reasoning_engine is None or backend is not None:
        _reasoning_engine = ReasoningEngine(
            backend=backend,
            provider=provider,
            groq_api_key=groq_api_key,
            google_api_key=google_api_key,
            mistral_api_key=mistral_api_key,
            openai_api_key=openai_api_key,
        )

    return _reasoning_engine


def reset_reasoner() -> None:
    """Reset singleton (for testing)."""
    global _reasoning_engine
    _reasoning_engine = None
