from src.audit_redid_pair_annotations import coverage


def test_pair_coverage_requires_actual_fight_participant_ids():
    people = {1: {'a', 'b'}, 2: {'a', 'other'}, 3: {'other'}}
    assert coverage([1, 2, 3, 4], people, 'a', 'b') == dict(
        frames=4, either=2, both=1)


def test_pair_coverage_has_no_future_frame_dependency():
    early = {1: {'a'}, 2: {'a', 'b'}}
    later = {**early, 3: {'a', 'b'}, 4: {'b'}}
    assert coverage([1, 2], early, 'a', 'b') == coverage([1, 2], later, 'a', 'b')
