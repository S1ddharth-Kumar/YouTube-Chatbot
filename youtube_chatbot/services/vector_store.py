"""Vector store creation and reuse for transcript chunks."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from youtube_chatbot.config import INDEX_DIR
from youtube_chatbot.models import KnowledgeBase, VideoBundle


class KnowledgeBaseService:
    """Turn transcript text into a searchable local knowledge base."""

    def load_or_create(
        self,
        video_bundle: VideoBundle,
        vector_store_kind: str,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        chunking_strategy: str,
    ) -> KnowledgeBase:
        """Load an existing index from disk or build one if needed."""
        cache_key = self.build_cache_key(
            video_id=video_bundle.metadata.video_id,
            vector_store_kind=vector_store_kind,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_strategy=chunking_strategy,
        )
        index_path = INDEX_DIR / cache_key
        embeddings = self.build_embeddings(embedding_model)

        documents = self.build_documents(
            transcript_text=video_bundle.transcript_text,
            metadata=video_bundle.metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_strategy=chunking_strategy,
        )

        if vector_store_kind == "chroma":
            vector_store = self.load_or_create_chroma(
                index_path=index_path,
                embeddings=embeddings,
                documents=documents,
                cache_key=cache_key,
            )
        else:
            vector_store = self.load_or_create_faiss(
                index_path=index_path,
                embeddings=embeddings,
                documents=documents,
            )

        return KnowledgeBase(
            metadata=video_bundle.metadata,
            vector_store=vector_store,
            vector_store_kind=vector_store_kind,
            cache_key=cache_key,
            index_path=str(index_path),
            chunk_count=len(documents),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_strategy=chunking_strategy,
            transcript_language=video_bundle.transcript_language,
            transcript_text=video_bundle.transcript_text,
        )

    @staticmethod
    def build_cache_key(
        video_id: str,
        vector_store_kind: str,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        chunking_strategy: str,
    ) -> str:
        """Create a deterministic folder name for a specific indexing setup."""
        digest = hashlib.sha1(
            (
                f"{video_id}:{vector_store_kind}:{embedding_model}:"
                f"{chunk_size}:{chunk_overlap}:{chunking_strategy}"
            ).encode(
                "utf-8"
            )
        ).hexdigest()[:12]
        return f"{video_id}-{vector_store_kind}-{digest}"

    @staticmethod
    def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
        """Initialise the embedding model once for vector indexing and retrieval."""
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    @staticmethod
    def build_documents(
        transcript_text: str,
        metadata,
        chunk_size: int,
        chunk_overlap: int,
        chunking_strategy: str,
    ) -> list[Document]:
        """Split the transcript into overlapping chunks while keeping timestamps in the text."""
        if chunking_strategy == "fixed":
            chunks = KnowledgeBaseService.build_fixed_chunks(
                transcript_text=transcript_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            chunks = splitter.split_text(transcript_text)

        documents = []
        for index, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "video_id": metadata.video_id,
                        "title": metadata.title,
                        "author": metadata.author,
                        "chunk_index": index,
                    },
                )
            )
        return documents

    @staticmethod
    def build_fixed_chunks(
        transcript_text: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[str]:
        """Create fixed-width overlapping chunks for chunking experiments."""
        step = max(chunk_size - chunk_overlap, 1)
        chunks: list[str] = []
        for start in range(0, len(transcript_text), step):
            chunk = transcript_text[start : start + chunk_size].strip()
            if not chunk:
                continue
            chunks.append(chunk)
            if start + chunk_size >= len(transcript_text):
                break
        return chunks

    @staticmethod
    def load_or_create_faiss(index_path: Path, embeddings, documents: list[Document]):
        """Use a local FAISS index for a lightweight offline vector store."""
        if (index_path / "index.faiss").exists():
            return FAISS.load_local(
                str(index_path),
                embeddings,
                allow_dangerous_deserialization=True,
            )

        index_path.mkdir(parents=True, exist_ok=True)
        vector_store = FAISS.from_documents(documents, embeddings)
        vector_store.save_local(str(index_path))
        return vector_store

    @staticmethod
    def load_or_create_chroma(
        index_path: Path,
        embeddings,
        documents: list[Document],
        cache_key: str,
    ):
        """Use Chroma when the user wants a persisted database-style store."""
        index_path.mkdir(parents=True, exist_ok=True)
        existing_files = any(index_path.iterdir())
        if existing_files:
            return Chroma(
                collection_name=cache_key,
                embedding_function=embeddings,
                persist_directory=str(index_path),
            )

        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=cache_key,
            persist_directory=str(index_path),
        )
        return vector_store
