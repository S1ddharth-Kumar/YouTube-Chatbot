"""Chat chain that answers questions strictly from transcript context."""

from __future__ import annotations

import json
import os
import re
from typing import Sequence
from urllib import error, request

from langchain_core.runnables import RunnableLambda, RunnableParallel

from youtube_chatbot.models import ChatAnswer, KnowledgeBase, SourceSnippet
from youtube_chatbot.prompts import ANSWER_PROMPT
from youtube_chatbot.services.youtube_service import VideoProcessingError


class ChatService:
    """Build and execute the retrieval-augmented answer chain."""

    def __init__(self, model_name: str, temperature: float, top_k: int) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k

    def build_chain(self, knowledge_base: KnowledgeBase):
        """Create an LCEL chain that retrieves sources and answers in one pass."""
        self.resolve_llm_config()
        retriever = knowledge_base.vector_store.as_retriever(
            search_kwargs={"k": self.top_k}
        )

        retrieval_stage = RunnableParallel(
            question=RunnableLambda(lambda payload: payload["question"]),
            chat_history=RunnableLambda(
                lambda payload: self.format_chat_history(payload["history"])
            ),
            video_title=RunnableLambda(
                lambda payload: payload["knowledge_base"].metadata.title
            ),
            source_documents=RunnableLambda(lambda payload: payload["question"]) | retriever,
        )

        answer_stage = RunnableParallel(
            answer=RunnableLambda(
                lambda payload: self.generate_answer(payload)
            ),
            sources=RunnableLambda(
                lambda payload: self.build_source_snippets(payload["source_documents"])
            ),
        )

        return retrieval_stage | answer_stage

    def ask(
        self,
        chain,
        question: str,
        history: list[dict],
        knowledge_base: KnowledgeBase,
    ) -> ChatAnswer:
        """Invoke the chain and convert the result into a typed response."""
        result = chain.invoke(
            {
                "question": question,
                "history": history,
                "knowledge_base": knowledge_base,
            }
        )
        return ChatAnswer(answer=result["answer"], sources=result["sources"])

    @staticmethod
    def format_documents(documents) -> str:
        """Combine retrieved chunks into a single context block for the LLM."""
        return "\n\n".join(document.page_content for document in documents)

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
            timestamp_match = re.search(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", text)
            timestamp = timestamp_match.group(1) if timestamp_match else "Transcript"
            preview = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", text).strip()
            snippets.append(
                SourceSnippet(
                    timestamp=timestamp,
                    preview=preview[:260] + ("..." if len(preview) > 260 else ""),
                    chunk_index=int(document.metadata.get("chunk_index", 0)),
                )
            )
        return snippets

    def generate_answer(self, payload: dict) -> str:
        """Render the prompt and send it to an OpenAI-compatible chat endpoint."""
        api_key, base_url = self.resolve_llm_config()
        prompt_messages = ANSWER_PROMPT.format_messages(
            question=payload["question"],
            chat_history=payload["chat_history"],
            video_title=payload["video_title"],
            context=self.format_documents(payload["source_documents"]),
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
        """Read the Groq OpenAI-compatible endpoint configuration from the environment."""
        api_key = (
            os.getenv("GROQ_API_KEY")
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not api_key:
            raise VideoProcessingError(
                "GROQ_API_KEY is missing. Add it to your .env file to use GPT OSS through Groq."
            )

        base_url = (
            os.getenv("GROQ_BASE_URL")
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
