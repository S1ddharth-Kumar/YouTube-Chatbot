"""Streamlit entry point for VidChat.

Simple one-page flow:
  1. Paste a YouTube URL and click "Build" (side by side).
  2. The transcript is fetched, chunked, and embedded into a knowledge base.
  3. Four suggested commands are shown, plus a text box to ask anything.
"""

from __future__ import annotations

import streamlit as st

from youtube_chatbot.config import APP_TITLE, DEFAULT_CHAT_GREETING
from youtube_chatbot.services.chat_service import ChatService
from youtube_chatbot.services.vector_store import KnowledgeBaseService
from youtube_chatbot.services.youtube_service import VideoProcessingError, YouTubeIngestionService
from youtube_chatbot.ui import (
    build_default_settings,
    inject_app_styles,
    render_active_video_card,
    render_assistant_message,
    render_empty_state,
    render_landing_header,
    render_prompt_pills,
)

URL_KEY = "video_url"


def initialise_session_state() -> None:
    """Create the keys the app relies on during the session."""
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}],
    )
    st.session_state.setdefault("video_cache", {})
    st.session_state.setdefault("active_cache_key", None)
    st.session_state.setdefault("active_entry", None)
    st.session_state.setdefault(URL_KEY, "")


def build_default_messages() -> list[dict]:
    """Create the default greeting used when a video is first prepared."""
    return [{"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}]


def reset_chat_for_new_video(cache_entry: dict) -> None:
    """Reset the conversation when the user switches to another video."""
    starting_messages = build_default_messages()
    st.session_state.messages = list(starting_messages)
    cache_entry["messages"] = list(starting_messages)


def save_messages(cache_entry: dict) -> None:
    """Persist the current conversation back into the session cache."""
    cache_entry["messages"] = list(st.session_state.messages)


def refresh_chat_runtime(cache_entry: dict, settings: dict) -> None:
    """Rebuild the model runtime so the current settings always take effect."""
    cache_entry["chat_service"] = ChatService(
        model_name=settings["llm_model"],
        temperature=settings["temperature"],
        top_k=settings["top_k"],
    )


def build_video(url: str, settings: dict, status=None) -> None:
    """Ingest a video and prepare a retrievable knowledge base for chat."""
    ingestion_service = YouTubeIngestionService()
    knowledge_service = KnowledgeBaseService()
    video_id = ingestion_service.extract_video_id(url)
    cache_key = knowledge_service.build_cache_key(
        video_id=video_id,
        vector_store_kind=settings["vector_store_kind"],
        embedding_model=settings["embedding_model"],
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        chunking_strategy=settings["chunking_strategy"],
    )

    def _write(message: str) -> None:
        if status is not None:
            status.write(message)

    if cache_key in st.session_state.video_cache:
        activate_cached_video(cache_key)
        refresh_chat_runtime(st.session_state.active_entry, settings)
        return

    _write("Validating the YouTube link and reading the transcript.")
    video_bundle = ingestion_service.ingest(url)

    _write("Chunking the transcript and creating embeddings.")
    knowledge_base = knowledge_service.load_or_create(
        video_bundle=video_bundle,
        vector_store_kind=settings["vector_store_kind"],
        embedding_model=settings["embedding_model"],
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        chunking_strategy=settings["chunking_strategy"],
    )

    _write("Wiring up the chat and saving the session cache.")
    cache_entry = {
        "video_bundle": video_bundle,
        "knowledge_base": knowledge_base,
    }
    refresh_chat_runtime(cache_entry, settings)

    st.session_state.video_cache[knowledge_base.cache_key] = cache_entry
    st.session_state.active_cache_key = knowledge_base.cache_key
    st.session_state.active_entry = cache_entry
    reset_chat_for_new_video(cache_entry)


def activate_cached_video(cache_key: str) -> None:
    """Point the session at a previously prepared video."""
    st.session_state.active_cache_key = cache_key
    st.session_state.active_entry = st.session_state.video_cache[cache_key]
    cached_messages = (
        st.session_state.active_entry.get("messages")
        or build_default_messages()
    )
    st.session_state.messages = list(cached_messages)


def ask_question(question: str) -> None:
    """Append a user message, run the chain, and render the assistant reply."""
    active_entry = st.session_state.active_entry
    if not active_entry:
        st.warning("Build a video knowledge base first, then ask your question.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    chat_service: ChatService = active_entry["chat_service"]
    knowledge_base = active_entry["knowledge_base"]

    with st.chat_message("assistant"):
        with st.spinner("Reading the transcript and preparing an answer..."):
            answer = chat_service.ask(
                question=question,
                history=st.session_state.messages[:-1],
                knowledge_base=knowledge_base,
            )
        render_assistant_message(
            answer.answer,
            answer.sources,
            retrieved_chunks=answer.retrieved_chunks,
            log_path=answer.log_path,
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.answer,
            "sources": answer.sources,
            "retrieved_chunks": answer.retrieved_chunks,
            "log_path": answer.log_path,
        }
    )
    save_messages(active_entry)


def render_input_bar(labels: dict[str, str]) -> str:
    """Show the YouTube URL box with a Build button next to it.

    Uses a CSS flex layout for perfect alignment.
    """
    st.markdown(
        f'<div class="vc-label" style="margin-bottom:8px;">{labels["input"]}</div>',
        unsafe_allow_html=True,
    )

    with st.form("video-build-form", border=False):
        st.markdown('<div class="vc-form-row">', unsafe_allow_html=True)
        url = st.text_input(
            labels["input"],
            key=URL_KEY,
            label_visibility="hidden",
            placeholder=labels["placeholder"],
        )
        submitted = st.form_submit_button(labels["button"], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        return url.strip()
    return None


def main() -> None:
    """Render the Streamlit interface."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    inject_app_styles()
    initialise_session_state()

    settings = build_default_settings()
    active_entry = st.session_state.active_entry
    if active_entry:
        refresh_chat_runtime(active_entry, settings)

    render_landing_header(active_entry)

    url = render_input_bar(
        {
            "input": "YouTube video",
            "placeholder": "https://youtube.com/watch?v=...",
            "button": "Build",
        }
    )
    if url:
        built = False
        try:
            with st.status("Building your video knowledge base", expanded=True) as status:
                build_video(url=url, settings=settings, status=status)
                status.update(label="Ready", state="complete")
            built = True
        except VideoProcessingError as error:
            st.error(str(error))
        except Exception as error:
            st.error(
                "Something unexpected happened while building the video "
                f"knowledge base. Details: {error}"
            )
        if built:
            st.rerun()

    if not st.session_state.active_entry:
        render_empty_state()
        st.markdown(
            '<div class="vc-note"><i class="fa-solid fa-clock"></i>Works with public YouTube videos &amp; timestamps</div>',
            unsafe_allow_html=True,
        )
        return

    render_active_video_card(st.session_state.active_entry)

    pill = render_prompt_pills("chat", is_ready=True)
    if pill:
        ask_question(pill)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant_message(
                    message["content"],
                    message.get("sources", []),
                    retrieved_chunks=message.get("retrieved_chunks", []),
                    log_path=message.get("log_path"),
                )
            else:
                st.markdown(message["content"])

    user_question = st.chat_input("Ask anything about the current video...")
    if user_question:
        ask_question(user_question)
        save_messages(st.session_state.active_entry)


if __name__ == "__main__":
    main()