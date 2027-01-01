from src.redid_rgb_contact_pilot import causal_change, first_warning_audit, target


def test_contact_targets_exclude_boundary_and_post_contact():
    assert target(2.0) == 1
    assert target(4.0) == 0
    assert target(3.0) is None
    assert target(-0.2) is None
    assert target(10.0, control=True) == 0


def test_causal_change_uses_only_past_in_same_segment():
    records = [{'t_s': t, 'segment_id': segment} for t, segment in
               [(0., 0), (1.2, 0), (2.4, 0), (3.6, 0), (4.8, 1), (6., 1), (7.2, 1)]]
    context = {'records': records}
    scores = [0.1, 0.2, 0.3, 0.5, 0.9, 0.8, 0.7]
    before = causal_change([{'records': records[:4]}], [scores[:4]])[0]
    after = causal_change([context], [scores])[0]
    assert before == after[:4]
    assert after[3] == 0.5-0.2
    assert after[4] is None
    assert after[5] is None
    assert after[6] is not None


def test_first_warning_does_not_reward_repeated_later_alarm():
    summary = {'sources': [
        {'source': 'fight', 'contact_s': 10., 'warnings': [2., 8.]},
        {'source': 'fight2', 'contact_s': 10., 'warnings': [8.]},
        {'source': 'control', 'contact_s': None, 'warnings': [2.]},
    ]}
    result = first_warning_audit(summary)
    assert (result['events'], result['timely'], result['premature']) == (2, 1, 1)
