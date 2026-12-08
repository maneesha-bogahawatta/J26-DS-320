from src.prepare_temporal_controls import choose_sources


def test_controls_are_fixed_source_separated_weak_validation_windows():
    def row(key, group, split='val', intervals='[]', duration='60'):
        return dict(video_id=key, leakage_group=group, split=split, annotation_status='weak',
            intervals=intervals, duration_s=duration)

    rows = [row('normal_a', 'new_1'), row('normal_b', 'new_1'), row('normal_c', 'new_2'),
        row('previous', 'seen'), row('protected', 'test', split='test'), row('short', 'short', duration='41'),
        row('fight', 'fight', intervals='[[4.0, 8.0]]'), row('f_conflict', 'conflict')]
    windows = choose_sources(rows, {'seen'}, 2, 40.)
    assert windows == choose_sources(list(reversed(rows)), {'seen'}, 2, 40.)
    assert {source['leakage_group'] for source, _, _ in windows} == {'new_1', 'new_2'}
    assert [(start, end) for _, start, end in windows] == [(10., 50.), (10., 50.)]
