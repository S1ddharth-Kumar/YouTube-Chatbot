"""Prompt templates used by the RAG pipeline."""

from langchain_core.prompts import ChatPromptTemplate


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a transcript-grounded video intelligence assistant. "
                "Use only the retrieved transcript context to answer the question. "
                "Do not use outside knowledge, background assumptions, or guesses. "
                "If the transcript context does not contain enough evidence, reply exactly with: "
                "\"I can't answer that from the provided transcript.\" "
                "Do not invent details. Keep the answer concise but complete. "
                "When useful, mention timestamps that support your answer.\n\n"
                "Video title: {video_title}\n"
                "Conversation so far:\n{chat_history}"
            ),
        ),
        (
            "human",
            "Question: {question}\n\nRetrieved transcript context:\n{context}",
        ),
    ]
)
