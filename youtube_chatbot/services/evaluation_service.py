"""Evaluation helpers for answer quality, retrieval quality, and chunking experiments."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from youtube_chatbot.config import EVALUATION_DIR, TRANSCRIPT_DIR
from youtube_chatbot.models import KnowledgeBase, RetrievedChunk, VideoBundle, VideoMetadata
from youtube_chatbot.services.chat_service import ChatService
from youtube_chatbot.services.logging_service import LoggingService
from youtube_chatbot.services.vector_store import KnowledgeBaseService


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
}

ABSTENTION_PATTERNS = (
    "i can't answer that from the provided transcript",
    "i cannot answer that from the provided transcript",
    "the transcript does not say",
    "the provided transcript does not contain",
    "not in the provided transcript",
    "not mentioned in the transcript",
)


@dataclass(slots=True)
class EvaluationExample:
    """A single labeled benchmark example."""

    example_id: str
    question: str
    reference_answer: str
    answer_keywords: list[str]
    evidence_substrings: list[str]
    should_abstain: bool = False


@dataclass(slots=True)
class QuestionEvaluation:
    """Per-question evaluation details for debugging and analysis."""

    example_id: str
    question: str
    answer: str
    reference_answer: str
    accurate: bool
    accuracy_score: float
    hallucinated: bool
    abstained: bool
    should_abstain: bool
    retrieval_precision_at_k: float | None
    retrieval_recall_at_k: float | None
    matched_evidence: list[str]
    matched_keywords: list[str]
    retrieved_chunks: list[RetrievedChunk]


@dataclass(slots=True)
class EvaluationReport:
    """Aggregated results for one retrieval experiment."""

    dataset_name: str
    dataset_path: str
    video_id: str
    chunking_strategy: str
    vector_store_kind: str
    top_k: int
    total_questions: int
    accuracy: float
    hallucination_rate: float
    retrieval_precision_at_k: float
    retrieval_recall_at_k: float
    abstention_success_rate: float
    questions: list[QuestionEvaluation]
    log_path: str | None = None

    def to_dict(self) -> dict:
        """Convert the report into plain Python structures."""
        return asdict(self)


class EvaluationService:
    """Run answer and retrieval benchmarks against a cached transcript."""

    def __init__(self) -> None:
        self.knowledge_service = KnowledgeBaseService()
        self.logging_service = LoggingService()

    def list_datasets(self) -> list[dict]:
        """Return lightweight metadata for all local evaluation datasets."""
        datasets = []
        for dataset_path in sorted(EVALUATION_DIR.glob("*.json")):
            dataset = self.read_json(dataset_path)
            datasets.append(
                {
                    "dataset_name": dataset.get("dataset_name", dataset_path.stem),
                    "dataset_path": str(dataset_path),
                    "video_id": dataset.get("video_id", ""),
                    "question_count": len(dataset.get("examples", [])),
                    "description": dataset.get("description", ""),
                }
            )
        return datasets

    def find_dataset_for_video(self, video_id: str) -> Path | None:
        """Pick the first bundled benchmark that matches the active video."""
        for dataset in self.list_datasets():
            if dataset["video_id"] == video_id:
                return Path(dataset["dataset_path"])
        return None

    def load_dataset(self, dataset_path: Path) -> tuple[dict, list[EvaluationExample]]:
        """Read a JSON benchmark file and convert examples into dataclasses."""
        payload = self.read_json(dataset_path)
        examples = [
            EvaluationExample(
                example_id=example["id"],
                question=example["question"],
                reference_answer=example["reference_answer"],
                answer_keywords=list(example.get("answer_keywords", [])),
                evidence_substrings=list(example.get("evidence_substrings", [])),
                should_abstain=bool(example.get("should_abstain", False)),
            )
            for example in payload.get("examples", [])
        ]
        return payload, examples

    def load_cached_video_bundle(
        self,
        video_id: str,
        *,
        dataset_metadata: dict | None = None,
    ) -> VideoBundle:
        """Build a video bundle from the cached transcript JSON on disk."""
        transcript_path = TRANSCRIPT_DIR / f"{video_id}.json"
        payload = self.read_json(transcript_path)
        dataset_metadata = dataset_metadata or {}
        title = dataset_metadata.get("video_title") or f"Cached transcript {video_id}"
        metadata = VideoMetadata(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            title=title,
            author=dataset_metadata.get("video_author", "Unknown creator"),
            length_seconds=int(dataset_metadata.get("video_length_seconds", 0)),
            thumbnail_url=None,
        )
        return VideoBundle(
            metadata=metadata,
            transcript_text=payload["transcript_text"],
            transcript_segments=list(payload["segments"]),
            transcript_language=payload.get("language", "unknown"),
        )

    def run_experiment(
        self,
        *,
        dataset_path: Path,
        knowledge_base: KnowledgeBase,
        chat_service: ChatService,
    ) -> EvaluationReport:
        """Evaluate one knowledge base configuration against a benchmark dataset."""
        dataset_metadata, examples = self.load_dataset(dataset_path)
        question_results: list[QuestionEvaluation] = []

        for example in examples:
            response = chat_service.ask(
                question=example.question,
                history=[],
                knowledge_base=knowledge_base,
                log_query=False,
            )
            retrieval_precision, retrieval_recall, matched_evidence = self.score_retrieval(
                retrieved_chunks=response.retrieved_chunks,
                evidence_substrings=example.evidence_substrings,
            )
            (
                accuracy_score,
                accurate,
                hallucinated,
                abstained,
                matched_keywords,
            ) = self.score_answer(
                answer=response.answer,
                example=example,
            )
            question_results.append(
                QuestionEvaluation(
                    example_id=example.example_id,
                    question=example.question,
                    answer=response.answer,
                    reference_answer=example.reference_answer,
                    accurate=accurate,
                    accuracy_score=accuracy_score,
                    hallucinated=hallucinated,
                    abstained=abstained,
                    should_abstain=example.should_abstain,
                    retrieval_precision_at_k=retrieval_precision,
                    retrieval_recall_at_k=retrieval_recall,
                    matched_evidence=matched_evidence,
                    matched_keywords=matched_keywords,
                    retrieved_chunks=response.retrieved_chunks,
                )
            )

        total_questions = max(len(question_results), 1)
        retrieval_rows = [
            row
            for row in question_results
            if row.retrieval_precision_at_k is not None and row.retrieval_recall_at_k is not None
        ]
        abstention_rows = [row for row in question_results if row.should_abstain]

        report = EvaluationReport(
            dataset_name=dataset_metadata.get("dataset_name", dataset_path.stem),
            dataset_path=str(dataset_path),
            video_id=knowledge_base.metadata.video_id,
            chunking_strategy=knowledge_base.chunking_strategy,
            vector_store_kind=knowledge_base.vector_store_kind,
            top_k=chat_service.top_k,
            total_questions=len(question_results),
            accuracy=round(
                sum(1 for row in question_results if row.accurate) / total_questions,
                3,
            ),
            hallucination_rate=round(
                sum(1 for row in question_results if row.hallucinated) / total_questions,
                3,
            ),
            retrieval_precision_at_k=round(
                sum(row.retrieval_precision_at_k for row in retrieval_rows) / max(len(retrieval_rows), 1),
                3,
            ),
            retrieval_recall_at_k=round(
                sum(row.retrieval_recall_at_k for row in retrieval_rows) / max(len(retrieval_rows), 1),
                3,
            ),
            abstention_success_rate=round(
                sum(1 for row in abstention_rows if row.abstained) / max(len(abstention_rows), 1),
                3,
            ),
            questions=question_results,
        )
        report.log_path = self.logging_service.log_evaluation_report(
            report.to_dict(),
            video_id=knowledge_base.metadata.video_id,
            label=f"{report.dataset_name}-{report.chunking_strategy}",
        )
        return report

    def compare_chunking_strategies(
        self,
        *,
        dataset_path: Path,
        video_bundle: VideoBundle,
        settings: dict,
    ) -> dict:
        """Run the same evaluation set with fixed and recursive chunking."""
        reports = []
        for strategy in ("fixed", "recursive"):
            knowledge_base = self.knowledge_service.load_or_create(
                video_bundle=video_bundle,
                vector_store_kind=settings["vector_store_kind"],
                embedding_model=settings["embedding_model"],
                chunk_size=settings["chunk_size"],
                chunk_overlap=settings["chunk_overlap"],
                chunking_strategy=strategy,
            )
            chat_service = ChatService(
                model_name=settings["llm_model"],
                temperature=settings["temperature"],
                top_k=settings["top_k"],
            )
            reports.append(
                self.run_experiment(
                    dataset_path=dataset_path,
                    knowledge_base=knowledge_base,
                    chat_service=chat_service,
                )
            )

        winner = sorted(
            reports,
            key=lambda report: (
                report.accuracy,
                -report.hallucination_rate,
                report.retrieval_recall_at_k,
                report.retrieval_precision_at_k,
            ),
            reverse=True,
        )[0]
        comparison = {
            "winner": winner.chunking_strategy,
            "reason": self.build_chunking_explanation(winner, reports),
            "reports": [report.to_dict() for report in reports],
        }
        comparison["log_path"] = self.logging_service.log_evaluation_report(
            comparison,
            video_id=video_bundle.metadata.video_id,
            label=f"chunking-comparison-{winner.chunking_strategy}",
        )
        return comparison

    @staticmethod
    def build_chunking_explanation(
        winner: EvaluationReport,
        reports: list[EvaluationReport],
    ) -> str:
        """Explain the observed chunking result in plain language."""
        loser = next(report for report in reports if report.chunking_strategy != winner.chunking_strategy)
        if winner.chunking_strategy == "recursive":
            return (
                "Recursive chunking performed better because it preserved sentence boundaries and "
                "kept related transcript evidence together, which improved answer accuracy and recall. "
                f"It reached accuracy {winner.accuracy:.3f} versus {loser.accuracy:.3f} for fixed chunking."
            )
        return (
            "Fixed chunking performed better in this run because the uniform windows reduced context drift "
            "for this transcript and improved precision without hurting recall too much. "
            f"It reached accuracy {winner.accuracy:.3f} versus {loser.accuracy:.3f} for recursive chunking."
        )

    @staticmethod
    def score_retrieval(
        *,
        retrieved_chunks: list[RetrievedChunk],
        evidence_substrings: list[str],
    ) -> tuple[float | None, float | None, list[str]]:
        """Measure how many gold evidence phrases appear in the retrieved chunks."""
        if not evidence_substrings:
            return None, None, []

        matched_evidence: set[str] = set()
        relevant_chunks = 0
        for chunk in retrieved_chunks:
            chunk_text = chunk.content.lower()
            chunk_is_relevant = False
            for evidence in evidence_substrings:
                if evidence.lower() in chunk_text:
                    matched_evidence.add(evidence)
                    chunk_is_relevant = True
            if chunk_is_relevant:
                relevant_chunks += 1

        precision = relevant_chunks / max(len(retrieved_chunks), 1)
        recall = len(matched_evidence) / max(len(evidence_substrings), 1)
        return round(precision, 3), round(recall, 3), sorted(matched_evidence)

    def score_answer(
        self,
        *,
        answer: str,
        example: EvaluationExample,
    ) -> tuple[float, bool, bool, bool, list[str]]:
        """Heuristically score correctness and hallucination without another judge model."""
        answer_lower = answer.lower()
        abstained = any(pattern in answer_lower for pattern in ABSTENTION_PATTERNS)
        matched_keywords = [
            keyword
            for keyword in example.answer_keywords
            if self.normalize_text(keyword) in self.normalize_text(answer)
        ]

        if example.should_abstain:
            accuracy_score = 1.0 if abstained else 0.0
            accurate = abstained
            hallucinated = not abstained
            return accuracy_score, accurate, hallucinated, abstained, matched_keywords

        keyword_recall = len(matched_keywords) / max(len(example.answer_keywords), 1)
        token_f1 = self.compute_token_f1(answer, example.reference_answer)
        accuracy_score = round((0.65 * keyword_recall) + (0.35 * token_f1), 3)
        accurate = accuracy_score >= 0.6 and keyword_recall >= 0.5
        hallucinated = (not abstained) and accuracy_score < 0.4
        return accuracy_score, accurate, hallucinated, abstained, matched_keywords

    @staticmethod
    def compute_token_f1(prediction: str, reference: str) -> float:
        """Compute a lightweight overlap score for free-form answers."""
        predicted_tokens = EvaluationService.tokenize(prediction)
        reference_tokens = EvaluationService.tokenize(reference)
        if not predicted_tokens or not reference_tokens:
            return 0.0

        shared_tokens = set(predicted_tokens) & set(reference_tokens)
        if not shared_tokens:
            return 0.0

        precision = len(shared_tokens) / len(set(predicted_tokens))
        recall = len(shared_tokens) / len(set(reference_tokens))
        return 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize text before keyword and overlap checks."""
        return [
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in STOP_WORDS
        ]

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize free-form text for substring comparisons."""
        return " ".join(EvaluationService.tokenize(text))

    @staticmethod
    def read_json(path: Path) -> dict:
        """Read a JSON file using UTF-8."""
        return json.loads(path.read_text(encoding="utf-8"))
