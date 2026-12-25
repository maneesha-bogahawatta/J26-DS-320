from src.audit_caviar_pair_tracking import best_unique_matches, iou


def test_pair_audit_never_counts_one_detected_person_as_both_fighters():
    truth = [[0, 0, 10, 10], [8, 0, 18, 10]]
    detections = [[4, 0, 14, 10]]
    matches = best_unique_matches(truth, detections, minimum_iou=.3)
    assert len(matches) == 1


def test_pair_audit_requires_overlap_and_distinct_detections():
    truth = [[0, 0, 10, 10], [20, 0, 30, 10]]
    detections = [[0, 0, 10, 10], [20, 0, 30, 10], [100, 100, 110, 110]]
    matches = best_unique_matches(truth, detections, minimum_iou=.3)
    assert {(ground_truth, prediction) for ground_truth, prediction, _ in matches} == {(0, 0), (1, 1)}
    assert iou(truth[0], detections[2]) == 0


def test_pair_audit_prefers_two_valid_matches_over_one_strong_overlap():
    truth = [[0, 0, 10, 10], [6, 0, 16, 10]]
    detections = [[2, 0, 12, 10], [0, 0, 6, 10]]
    matches = best_unique_matches(truth, detections, minimum_iou=.3)
    assert {(ground_truth, prediction) for ground_truth, prediction, _ in matches} == {(0, 1), (1, 0)}
