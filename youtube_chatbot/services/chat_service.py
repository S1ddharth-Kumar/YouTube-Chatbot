"""Chat chain that answers questions strictly from transcript context."""

from __future__ import annotations

import json
import os
import re
from typing import Sequence
from urllib import error, request

from youtube_chatbot.models import ChatAnswer, KnowledgeBase, RetrievedChunk, SourceSnippet
from youtube_chatbot.prompts import ANSWER_PROMPT
from youtube_chatbot.services.logging_service import LoggingService
from youtube_chatbot.services.youtube_service import VideoProcessingError


class ChatService:
    """Build and execute the retrieval-augmented answer chain."""

    def __init__(self, model_name: str, temperature: float, top_k: int) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k
        self.logging_service = LoggingService()

    def ask(
        self,
        question: str,
        history: list[dict],
        knowledge_base: KnowledgeBase,
        *,
        log_query: bool = True,
    ) -> ChatAnswer:
        """Retrieve evidence, generate an answer, and optionally persist a debug log."""
        source_documents = self.retrieve_documents(
            knowledge_base=knowledge_base,
            question=question,
        )
        answer_text = self.generate_answer(
            question=question,
            history=history,
            knowledge_base=knowledge_base,
            source_documents=source_documents,
        )
        sources = self.build_source_snippets(source_documents)
        retrieved_chunks = self.build_retrieved_chunks(source_documents)
        log_path = None
        if log_query:
            log_path = self.logging_service.log_chat_interaction(
                video_id=knowledge_base.metadata.video_id,
                question=question,
                answer=answer_text,
                retrieved_chunks=retrieved_chunks,
                model_name=self.model_name,
                chunking_strategy=knowledge_base.chunking_strategy,
                vector_store_kind=knowledge_base.vector_store_kind,
            )

        return ChatAnswer(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
            log_path=log_path,
        )

    def retrieve_documents(self, knowledge_base: KnowledgeBase, question: str):
        """Fetch the top-k transcript chunks for the current question."""
        return knowledge_base.vector_store.similarity_search(question, k=self.top_k)

    @staticmethod
    def format_documents(documents) -> str:
        """Combine retrieved chunks into a single context block for the LLM."""
        formatted_chunks = []
        for document in documents:
            chunk_index = int(document.metadata.get("chunk_index", 0))
            timestamp = ChatService.extract_timestamp(document.page_content)
            formatted_chunks.append(
                f"[Chunk {chunk_index} | {timestamp}]\n{document.page_content}"
            )
        return "\n\n".join(formatted_chunks)

    @staticmethod
    def format_chat_history(history: Sequence[dict]) -> str:
        """Flatten previous messages into a simple string for the prompt."""
        if not history:
            return "No prior conversation."

        formatted_messages = []
        for message in history:
            role = message["role"].capitalize()
            formatted_messages.append(f"{role}: {message['content']}")
        return "\n".join(formatted_messages)

    @staticmethod
    def build_source_snippets(documents) -> list[SourceSnippet]:
        """Extract short, readable source cards from retrieved documents."""
        snippets = []
        for document in documents:
            text = document.page_content.strip().replace("\n", " ")
            timestamp = ChatService.extract_timestamp(text)
            preview = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", text).strip()
            snippets.append(
                SourceSnippet(
                    timestamp=timestamp,
                    preview=preview[:260] + ("..." if len(preview) > 260 else ""),
                    chunk_index=int(document.metadata.get("chunk_index", 0)),
                )
            )
        return snippets

    @staticmethod
    def build_retrieved_chunks(documents) -> list[RetrievedChunk]:
        """Return the raw retrieved chunks for logging and evaluation."""
        retrieved_chunks = []
        for document in documents:
            retrieved_chunks.append(
                RetrievedChunk(
                    timestamp=ChatService.extract_timestamp(document.page_content),
                    content=document.page_content.strip(),
                    chunk_index=int(document.metadata.get("chunk_index", 0)),
                )
            )
        return retrieved_chunks

    @staticmethod
    def extract_timestamp(text: str) -> str:
        """Read the first transcript timestamp embedded in a chunk."""
        timestamp_match = re.search(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", text)
        return timestamp_match.group(1) if timestamp_match else "Transcript"

    def generate_answer(
        self,
        *,
        question: str,
        history: Sequence[dict],
        knowledge_base: KnowledgeBase,
        source_documents,
    ) -> str:
        """Render the prompt and send it to an OpenAI-compatible chat endpoint."""
        api_key, base_url = self.resolve_llm_config()
        prompt_messages = ANSWER_PROMPT.format_messages(
            question=question,
            chat_history=self.format_chat_history(history),
            video_title=knowledge_base.metadata.title,
            context=self.format_documents(source_documents),
        )
        messages = [
            {
                "role": "user" if message.type == "human" else message.type,
                "content": str(message.content),
            }
            for message in prompt_messages
        ]
        response_payload = self.post_chat_completion(
            api_key=api_key,
            base_url=base_url,
            messages=messages,
        )
        return self.read_message_content(response_payload)

    @staticmethod
    def resolve_llm_config() -> tuple[str, str]:
        """Read the Groq OpenAI-compatible endpoint configuration.

        Streamlit secrets take precedence so the app can be deployed to
        Streamlit Community Cloud without a local environment file. When no
        Streamlit runtime is available (e.g. the CLI), environment variables
        are used as a fallback.
        """
        secrets = {}

        def _get_secret(key: str) -> str | None:
            try:
                import streamlit as st

                value = st.secrets.get(key)
                return str(value) if value is not None else None
            except Exception:
                return None

        for key in ("GROQ_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
            value = _get_secret(key)
            if value:
                secrets[key] = value
                break

        for key in ("GROQ_BASE_URL", "OPENAI_BASE_URL", "LLM_BASE_URL"):
            value = _get_secret(key)
            if value:
                secrets[key] = value
                break

        api_key = (
            secrets.get("GROQ_API_KEY")
            or secrets.get("LLM_API_KEY")
            or secrets.get("OPENAI_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not api_key:
            raise VideoProcessingError(
                "GROQ_API_KEY is missing. Add it to your Streamlit Cloud secrets "
                "(.streamlit/secrets.toml locally, or Settings > Secrets on "
                "Streamlit Community Cloud) to use GPT OSS through Groq."
            )

        base_url = (
            secrets.get("GROQ_BASE_URL")
            or secrets.get("OPENAI_BASE_URL")
            or secrets.get("LLM_BASE_URL")
            or os.getenv("GROQ_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://api.groq.com/openai/v1"
        )
        return api_key, base_url.rstrip("/")

    def post_chat_completion(
        self,
        *,
        api_key: str,
        base_url: str,
        messages: list[dict[str, str]],
    ) -> dict:
        """Call a chat-completions endpoint compatible with the OpenAI API."""
        body = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        http_request = request.Request(
            url=f"{base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "youtube-chat/0.1 (Streamlit; Groq GPT-OSS client)",
            },
            method="POST",
        )

        try:
            with request.urlopen(http_request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            if "1010" in details:
                raise VideoProcessingError(
                    "Groq blocked the request with Cloudflare error 1010. "
                    "This is usually a network or access-policy issue rather than a model problem. "
                    "Try disabling VPN/proxy, switching networks, or verifying that access to api.groq.com "
                    "is allowed from your machine."
                ) from exc
            raise VideoProcessingError(
                "The language model request failed. "
                f"Endpoint details: {details}"
            ) from exc
        except error.URLError as exc:
            raise VideoProcessingError(
                "I could not reach the configured LLM endpoint. "
                "Check OPENAI_BASE_URL or your network settings."
            ) from exc

    @staticmethod
    def read_message_content(response_payload: dict) -> str:
        """Extract the assistant text from an OpenAI-style chat completion response."""
        choices = response_payload.get("choices") or []
        if not choices:
            raise VideoProcessingError(
                "The LLM endpoint returned no choices, so no answer could be generated."
            )

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
            if text_parts:
                return "\n".join(part for part in text_parts if part)

        raise VideoProcessingError(
            "The LLM endpoint returned an unsupported response format."
        )
