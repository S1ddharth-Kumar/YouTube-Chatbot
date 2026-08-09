"""Streamlit entry point for VidChat (styled after Landing_page.html)."""

from __future__ import annotations

import streamlit as st

from youtube_chatbot.config import APP_TITLE, DEFAULT_CHAT_GREETING
from youtube_chatbot.services.chat_service import ChatService
from youtube_chatbot.ui import GLASS_CARD_CLOSE, GLASS_CARD_OPEN
from youtube_chatbot.services.vector_store import KnowledgeBaseService
from youtube_chatbot.services.youtube_service import VideoProcessingError, YouTubeIngestionService
from youtube_chatbot.ui import (
    build_default_settings,
    inject_app_styles,
    render_active_video_card,
    render_assistant_message,
    render_landing_header,
    render_prompt_pills,
)

LANDING_URL_KEY = "landing_url"
LANDING_QUESTION_KEY = "landing_question"


def initialise_session_state() -> None:
    """Create the keys the app relies on during the session."""
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}],
    )
    st.session_state.setdefault("video_cache", {})
    st.session_state.setdefault("active_cache_key", None)
    st.session_state.setdefault("active_entry", None)
    st.session_state.setdefault(LANDING_URL_KEY, "")
    st.session_state.setdefault(LANDING_QUESTION_KEY, "")


def build_default_messages() -> list[dict]:
    """Create the default greeting used when a video is first prepared."""
    return [{"role": "assistant", "content": DEFAULT_CHAT_GREETING, "sources": []}]


def reset_chat_for_new_video(cache_entry: dict) -> None:
    """Reset the conversation when the user switches to another video."""
    starting_messages = build_default_messages()
    st.session_state.messages = list(starting_messages)
    cache_entry["messages"] = list(starting_messages)


def refresh_chat_runtime(cache_entry: dict, settings: dict) -> None:
    """Rebuild the model runtime so the current settings always take effect."""
    chat_service = ChatService(
        model_name=settings["llm_model"],
        temperature=settings["temperature"],
        top_k=settings["top_k"],
    )
    cache_entry["chat_service"] = chat_service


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
        chunking_strategy=settings["chunking_strategy"],
    )

    if cache_key in st.session_state.video_cache:
        activate_cached_video(cache_key)
        refresh_chat_runtime(st.session_state.active_entry, settings)
        return

    status.write("Validating the YouTube link and reading the transcript.")
    video_bundle = ingestion_service.ingest(url)

    status.write("Chunking the transcript and creating embeddings.")
    knowledge_base = knowledge_service.load_or_create(
        video_bundle=video_bundle,
        vector_store_kind=settings["vector_store_kind"],
        embedding_model=settings["embedding_model"],
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        chunking_strategy=settings["chunking_strategy"],
    )

    status.write("Wiring up the chat chain and saving the session cache.")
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
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    active_entry = st.session_state.active_entry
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
    st.session_state.active_entry["messages"] = list(st.session_state.messages)


def render_landing_flow(settings: dict) -> None:
    """Show the landing card: URL, prompt pills, question box, and Start button."""
    render_landing_header(st.session_state.active_entry)

    st.markdown(GLASS_CARD_OPEN, unsafe_allow_html=True)
    url = st.text_input(
        "Target Video",
        key=LANDING_URL_KEY,
        label_visibility="collapsed",
        placeholder="https://youtube.com/watch?v=...",
    )
    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)

    pill = render_prompt_pills("landing", is_ready=True)
    if pill:
        st.session_state[LANDING_QUESTION_KEY] = pill

    st.markdown('<div class="vc-label" style="margin:14px 0 6px;">Custom question</div>', unsafe_allow_html=True)
    question = st.text_area(
        "Custom question",
        key=LANDING_QUESTION_KEY,
        label_visibility="collapsed",
        placeholder="Ask a specific question about the video...",
        height=88,
    )

    if st.button("Start Building", key="landing-start", use_container_width=True):
        rebuilt = False
        if not url.strip():
            st.warning("Paste a YouTube URL first so I know which video to process.")
        else:
            try:
                with st.status("Preparing your video knowledge base", expanded=True) as build_status:
                    build_or_load_knowledge_base(url=url.strip(), settings=settings)
                    build_status.update(label="Knowledge base ready", state="complete")
                if question.strip():
                    ask_question(question.strip())
                    st.session_state[LANDING_QUESTION_KEY] = ""
                rebuilt = True
            except VideoProcessingError as error:
                st.error(str(error))
            except Exception as error:
                st.error(
                    "Something unexpected happened while building the video "
                    f"knowledge base. Details: {error}"
                )
        if rebuilt:
            st.rerun()

    st.markdown(GLASS_CARD_CLOSE, unsafe_allow_html=True)

    st.markdown(
        '<div class="vc-note"><i class="fa-solid fa-clock"></i>Works with public YouTube videos &amp; timestamps</div>',
        unsafe_allow_html=True,
    )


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

    if not active_entry:
        render_landing_flow(settings)
        return

    render_landing_header(active_entry)
    render_active_video_card(active_entry)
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

    user_question = st.chat_input("Ask something about the current video...")
    if user_question:
        if not st.session_state.active_entry:
            st.warning("Build a video knowledge base first, then ask your question.")
            return
        ask_question(user_question)


if __name__ == "__main__":
    main()