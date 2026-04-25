"""Streamlit entry point for the YouTube Intelligence Chatbot."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from youtube_chatbot.config import APP_TITLE, DEFAULT_CHAT_GREETING, PROJECT_ROOT
from youtube_chatbot.services.chat_service import ChatService
from youtube_chatbot.services.vector_store import KnowledgeBaseService
from youtube_chatbot.services.youtube_service import VideoProcessingError, YouTubeIngestionService
from youtube_chatbot.ui import (
    render_active_video_card,
    inject_app_styles,
    render_assistant_message,
    render_empty_chat_state,
    render_main_header,
    render_prompt_pills,
    render_sidebar,
)


load_dotenv(PROJECT_ROOT / ".env")


def initialise_session_state() -> None:
    """Create the keys the app relies on during the session."""
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}],
    )
    st.session_state.setdefault("video_cache", {})
    st.session_state.setdefault("active_cache_key", None)
    st.session_state.setdefault("active_entry", None)


def build_default_messages() -> list[dict]:
    """Create the default greeting used when a video is first prepared."""
    return [
        {"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}
    ]


def reset_chat_for_new_video(cache_entry: dict) -> None:
    """Reset the conversation when the user switches to another video."""
    starting_messages = build_default_messages()
    st.session_state.messages = list(starting_messages)
    cache_entry["messages"] = list(starting_messages)


def refresh_chat_runtime(cache_entry: dict, settings: dict) -> None:
    """Rebuild the model runtime so the active settings always take effect."""
    chat_service = ChatService(
        model_name=settings["llm_model"],
        temperature=settings["temperature"],
        top_k=settings["top_k"],
    )
    cache_entry["chat_service"] = chat_service
    cache_entry["chat_chain"] = chat_service.build_chain(
        knowledge_base=cache_entry["knowledge_base"]
    )


def build_or_load_knowledge_base(url: str, settings: dict) -> None:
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
    )

    if cache_key in st.session_state.video_cache:
        activate_cached_video(cache_key)
        refresh_chat_runtime(st.session_state.active_entry, settings)
        return

    with st.status("Preparing your video knowledge base", expanded=True) as status:
        st.write("Validating the YouTube link and reading the transcript.")
        video_bundle = ingestion_service.ingest(url)

        st.write("Chunking the transcript and creating embeddings.")
        knowledge_base = knowledge_service.load_or_create(
            video_bundle=video_bundle,
            vector_store_kind=settings["vector_store_kind"],
            embedding_model=settings["embedding_model"],
            chunk_size=settings["chunk_size"],
            chunk_overlap=settings["chunk_overlap"],
        )

        st.write("Wiring up the chat chain and saving the session cache.")
        cache_entry = {
            "video_bundle": video_bundle,
            "knowledge_base": knowledge_base,
        }
        refresh_chat_runtime(cache_entry, settings)

        st.session_state.video_cache[knowledge_base.cache_key] = cache_entry
        st.session_state.active_cache_key = knowledge_base.cache_key
        st.session_state.active_entry = cache_entry
        reset_chat_for_new_video(cache_entry)

        status.update(label="Knowledge base ready", state="complete", expanded=False)


def activate_cached_video(cache_key: str) -> None:
    """Point the session at a previously prepared video."""
    st.session_state.active_cache_key = cache_key
    st.session_state.active_entry = st.session_state.video_cache[cache_key]
    cached_messages = st.session_state.active_entry.get("messages") or build_default_messages()
    st.session_state.messages = list(cached_messages)


def main() -> None:
    """Render the Streamlit interface."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_app_styles()
    initialise_session_state()

    settings = render_sidebar()
    if st.session_state.active_entry:
        refresh_chat_runtime(st.session_state.active_entry, settings)

    active_entry = st.session_state.active_entry
    render_main_header(active_entry)

    controls = st.columns([5.3, 1.2], gap="medium")
    with controls[0]:
        url = st.text_input(
            "YouTube URL",
            placeholder="Paste a YouTube link...",
            label_visibility="collapsed",
            key="youtube-url",
        )
    with controls[1]:
        build_clicked = st.button("Build", use_container_width=True)

    if build_clicked:
        if not url.strip():
            st.warning("Paste a YouTube URL first so I know which video to process.")
        else:
            try:
                build_or_load_knowledge_base(url=url.strip(), settings=settings)
                st.success("The video is ready for questions.")
            except VideoProcessingError as error:
                st.error(str(error))
            except Exception as error:  # pragma: no cover
                st.error(
                    "Something unexpected happened while building the video knowledge base. "
                    f"Details: {error}"
                )

    active_entry = st.session_state.active_entry
    if active_entry:
        render_active_video_card(active_entry)
    else:
        render_empty_chat_state()

    quick_prompt = render_prompt_pills(is_ready=bool(active_entry))
    st.markdown(
        """
        <div class="yc-chat-heading">
            <div class="yc-section-label">Conversation</div>
            <h2 class="yc-section-title">Ask the transcript</h2>
            <div class="yc-section-copy">
                Questions and answers stay focused on the current video.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant_message(message["content"], message.get("sources", []))
            else:
                st.markdown(message["content"])

    user_question = quick_prompt or st.chat_input("Ask something about the current video...")
    if user_question:
        if not st.session_state.active_entry:
            st.warning("Build a video knowledge base first, then ask your question.")
            return

        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        active_entry = st.session_state.active_entry
        chat_service: ChatService = active_entry["chat_service"]
        knowledge_base = active_entry["knowledge_base"]

        with st.chat_message("assistant"):
            with st.spinner("Reading the transcript and preparing an answer..."):
                answer = chat_service.ask(
                    chain=active_entry["chat_chain"],
                    question=user_question,
                    history=st.session_state.messages[:-1],
                    knowledge_base=knowledge_base,
                )
            render_assistant_message(answer.answer, answer.sources)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer.answer,
                "sources": answer.sources,
            }
        )
        st.session_state.active_entry["messages"] = list(st.session_state.messages)


if __name__ == "__main__":
    main()
