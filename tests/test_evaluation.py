import pytest

from duplexflow.evaluation.consistency import select_best_candidate


def test_paired_candidate_selection():
    candidates = [
        {"scRMSD": 2.0, "scTM": 0.5, "sequence_index": 0},
        {"scRMSD": 3.0, "scTM": 0.8, "sequence_index": 1},
    ]
    result = select_best_candidate(candidates)
    assert result["sequence_index"] == 0
    assert result["scTM"] == 0.5


def test_missing_candidate_is_not_reported_as_valid():
    with pytest.raises(ValueError):
        select_best_candidate([])
