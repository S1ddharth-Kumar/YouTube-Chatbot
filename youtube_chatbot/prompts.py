"""Prompt templates used by the RAG pipeline."""

from langchain_core.prompts import ChatPromptTemplate


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a transcript-grounded video intelligence assistant. "
                "Answer only with facts that appear in the provided transcript context. "
                "If the transcript does not contain the answer, say that clearly. "
                "Do not invent details. Keep the answer concise but complete. "
                "When useful, mention timestamps that support your answer.\n\n"
                "Video title: {video_title}\n"
                "Conversation so far:\n{chat_history}"
            ),
        ),
        (
            "human",
            "Question: {question}\n\nTranscript context:\n{context}",
        ),
    ]
)
