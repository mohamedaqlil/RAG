"""Evaluate retrieval quality using source overlap and recall."""

from pathlib import Path

from src.io import load_dataset, load_results
from src.models import (
    AnsweredQuestion,
    RagDataset,
    StudentSearchResults,
)


def range_iou(
    ref_start: int, ref_end: int, ret_start: int, ret_end: int
) -> float:
    """Calculate intersection over union for two character ranges."""
    intersection_start = max(ref_start, ret_start)
    intersection_end = min(ref_end, ret_end)
    intersection_length = max(0, intersection_end - intersection_start)

    ref_length = ref_end - ref_start
    ret_length = ret_end - ret_start
    union = ref_length + ret_length - intersection_length

    if union == 0:
        return 0.0

    return intersection_length / union


def ranges_overlap(
    ref_start: int, ref_end: int, ret_start: int, ret_end: int
) -> bool:
    """Check whether two character ranges meet the required IoU threshold."""
    return range_iou(ref_start, ref_end, ret_start, ret_end) >= 0.05


def recall_at_k(
    dataset: RagDataset, student_search_results: StudentSearchResults
) -> float:
    """Average the share of reference sources found per answered question."""
    search_by_id = {
        result.question_id: result
        for result in student_search_results.search_results
    }
    question_recalls: list[float] = []

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue

        result = search_by_id.get(question.question_id)
        retrieved = (
            result.retrieved_sources[:student_search_results.k]
            if result is not None else []
        )
        found = sum(
            any(
                candidate.file_path == reference.file_path
                and ranges_overlap(
                    reference.first_character_index,
                    reference.last_character_index,
                    candidate.first_character_index,
                    candidate.last_character_index,
                )
                for candidate in retrieved
            )
            for reference in question.sources
        )
        question_recalls.append(found / len(question.sources))

    return (
        sum(question_recalls) / len(question_recalls)
        if question_recalls else 0.0
    )


def evaluate(
    student_search_results_path: str | Path, dataset_path: str | Path
) -> float:
    """Load retrieval results and a dataset, then calculate recall at k."""
    dataset = load_dataset(dataset_path)
    student_results = load_results(student_search_results_path)
    recall = recall_at_k(dataset, student_results)
    return recall
